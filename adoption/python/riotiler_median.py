"""PoC: rio-tiler / TiTiler `pixel_selection=median` mosaics with rankwise.

rio-tiler's MedianMethod stacks every asset's tile into a masked array and calls
numpy.ma.median. This builds N local Cloud-Optimized GeoTIFFs (uint16, 3 bands, nodata 0
over a random 40% of each scene, like cloud-masked Landsat/Sentinel-2 L2A), reads a
256x256 web-mercator tile through rio_tiler.mosaic.mosaic_reader with the stock
MedianMethod and with a rankwise-backed one, and checks the tiles are identical.

Local files from the page cache are the best case for I/O, so the speedup here is an
upper bound for a TiTiler deployment reading from object storage.

  python adoption/python/riotiler_median.py [--assets 20]
"""
import argparse, os, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rio_tiler.io import Reader
from rio_tiler.mosaic import mosaic_reader
from rio_tiler.mosaic.methods.defaults import MedianMethod
from rio_tiler.mosaic.methods.base import MosaicMethodBase
import rankwise as rw
THREADS = int(os.environ.get("RW_THREADS", "1"))  # rankwise threads per call; the stock libraries are single-threaded

ap = argparse.ArgumentParser()
ap.add_argument("--assets", type=int, default=20)
ap.add_argument("--size", type=int, default=1024)
ap.add_argument("--tilesize", type=int, default=256)
ap.add_argument("--concurrent", type=int, default=0, help="serve this many tile requests at once (thread pool, as TiTiler does)")
args = ap.parse_args()


@dataclass
class RankwiseMedianMethod(MosaicMethodBase):
    """Drop-in MedianMethod: same output, rankwise instead of numpy.ma.median."""
    enforce_data_type: bool = True
    stack: list = field(default_factory=list, init=False)

    @property
    def data(self):
        if not self.stack:
            return None
        dtype = self.stack[0].dtype
        if dtype == np.uint16:
            # uint16 straight in: masked values get a sentinel outside the data, as nodata
            frames = [np.where(a.mask, 0, a.data) for a in self.stack] \
                if all((a.data[~a.mask] != 0).all() for a in self.stack) else None
        else:
            frames = None
        if frames is not None:
            med = rw.median(frames, axis=0, nodata=0, threads=THREADS)                    # float64, as np.ma.median
            out = np.ma.masked_invalid(med)
        else:
            frames = [np.where(a.mask, np.nan, a.data.astype(np.float64)) for a in self.stack]
            out = np.ma.masked_invalid(rw.nanmedian(frames, threads=THREADS))
        if self.enforce_data_type:
            out = out.astype(dtype)
        return out

    def feed(self, array):
        self.stack.append(array)


@dataclass
class CachedMedianMethod(MedianMethod):
    """Stock numpy.ma.median, computed once (mosaic_reader reads .data twice)."""
    _cache: object = field(default=None, init=False)

    @property
    def data(self):
        if self._cache is None:
            self._cache = MedianMethod.data.fget(self)
        return self._cache


tmp = tempfile.mkdtemp()
rng = np.random.default_rng(0)
paths = []
H = W = args.size
res = 30.0
x0, y0 = -13_600_000.0, 6_050_000.0          # web mercator, near Seattle
for k in range(args.assets):
    p = os.path.join(tmp, f"scene_{k:02d}.tif")
    data = rng.integers(7000, 20000, (3, H, W), dtype=np.uint16)
    clouds = rng.random((H // 32, W // 32)) < 0.4
    data[:, np.kron(clouds, np.ones((32, 32), bool))] = 0
    with rasterio.open(p, "w", driver="COG", width=W, height=H, count=3, dtype="uint16",
                       crs="EPSG:3857", transform=from_origin(x0, y0, res, res), nodata=0,
                       blocksize=256, compress="deflate") as dst:
        dst.write(data)
    paths.append(p)

with Reader(paths[0]) as r:
    tms = r.tms
    minzoom = r.minzoom
    gb = r.get_geographic_bounds("EPSG:4326")
    lon, lat = (gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2
z = minzoom + 2
t = tms.tile(lon, lat, z)


def reader(asset, x, y, z, **kw):
    with Reader(asset) as src:
        return src.tile(x, y, z, tilesize=args.tilesize, **kw)


def timed(method, reps=5):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        img, _ = mosaic_reader(paths, reader, t.x, t.y, t.z, pixel_selection=method(), threads=0)
        dt = time.perf_counter() - t0
        best = dt if best is None or dt < best else best
    return best, img


def timeit_read():
    t0 = time.perf_counter()
    for p in paths:
        reader(p, t.x, t.y, t.z)
    return time.perf_counter() - t0


def timed_reduce_only(method, reps=5):
    imgs = [reader(p, t.x, t.y, t.z) for p in paths]
    best = None
    for _ in range(reps):
        m = method()
        for im in imgs:
            m.feed(im.array)
        t0 = time.perf_counter()
        d = m.data
        dt = time.perf_counter() - t0
        best = dt if best is None or dt < best else best
    return best


def throughput(method, n_requests=16, workers=4):
    """Wall time for n_requests tiles served by a pool of `workers` threads; each request reads
    its assets with rio-tiler's default 20 reader threads."""
    def one(_):
        return mosaic_reader(paths, reader, t.x, t.y, t.z, pixel_selection=method())[0]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(workers)))                       # warm-up
        t0 = time.perf_counter()
        list(ex.map(one, range(n_requests)))
        return time.perf_counter() - t0


if args.concurrent:
    n = 4 * args.concurrent
    a = throughput(MedianMethod, n, args.concurrent)
    c = throughput(CachedMedianMethod, n, args.concurrent)
    b = throughput(RankwiseMedianMethod, n, args.concurrent)
    print(f"{args.assets} assets, {n} tiles over {args.concurrent} concurrent requests: "
          f"stock {n / a:5.1f} tiles/s, stock-once {n / c:5.1f} tiles/s, rankwise {n / b:5.1f} tiles/s "
          f"({a / b:.2f}x vs stock, {c / b:.2f}x vs stock-once)")
    raise SystemExit


for th in (1,):
    t_read = min(timeit_read() for _ in range(5))
    tb, ib = timed(MedianMethod)
    tc, _ = timed(CachedMedianMethod)
    ta, ia = timed(RankwiseMedianMethod)
    rb, ra = timed_reduce_only(MedianMethod), timed_reduce_only(RankwiseMedianMethod)
    same = np.array_equal(ib.array.data[~ib.array.mask], ia.array.data[~ia.array.mask]) and \
        np.array_equal(ib.array.mask, ia.array.mask)
    print(f"{args.assets} assets, {args.tilesize}px tile, 3 bands uint16, 40% nodata")
    print(f"  median step only : numpy.ma {rb*1e3:7.1f} ms   rankwise {ra*1e3:6.1f} ms   ({rb/ra:.0f}x)")
    print(f"  reading the {args.assets} tiles alone: {t_read*1e3:7.1f} ms")
    print(f"  whole tile, stock MedianMethod (computes the median twice): {tb*1e3:7.1f} ms")
    print(f"  whole tile, stock median computed once:                   {tc*1e3:7.1f} ms")
    print(f"  whole tile, rankwise:                                      {ta*1e3:7.1f} ms"
          f"   ({tb/ta:.2f}x vs stock, {tc/ta:.2f}x vs stock-once)")
    print(f"  tiles identical: {same}")
