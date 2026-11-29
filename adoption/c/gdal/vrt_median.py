"""Black-box estimate: GDAL's `median` VRT pixel function (GDAL >= 3.11) and rankwise.

GDAL's MedianKernel pushes every pixel's sources into a std::vector<double> and std::sorts
it. Patching it needs a GDAL build, so this measures the stock function end to end (through
the GDAL that rasterio bundles) next to the `mean` pixel function over the same sources,
which costs the same reads and per-pixel plumbing but no sort. The difference is the
median's own cost; a rankwise-backed kernel would cost the `mean` time plus rankwise's time
on the same pixels (measured here on the same data). It also checks rankwise's median is
identical to GDAL's output.

  GDAL_NUM_THREADS=1 python adoption/c/gdal/vrt_median.py [--sources 31] [--size 2048]
"""
import argparse, os, tempfile, time
os.environ.setdefault("GDAL_NUM_THREADS", "1")
import numpy as np
import rasterio
from rasterio.transform import from_origin
import rankwise as rw

ap = argparse.ArgumentParser()
ap.add_argument("--sources", type=int, default=31)
ap.add_argument("--size", type=int, default=2048)
args = ap.parse_args()
n, s = args.sources, args.size
tmp = tempfile.mkdtemp()
rng = np.random.default_rng(0)
paths, arrays = [], []
for k in range(n):
    a = rng.normal(1000, 50, (s, s)).astype(np.float32)
    a[np.kron(rng.random((s // 64, s // 64)) < 0.3, np.ones((64, 64), bool))] = np.nan
    p = os.path.join(tmp, f"src_{k:02d}.tif")
    with rasterio.open(p, "w", driver="GTiff", width=s, height=s, count=1, dtype="float32", crs="EPSG:32610",
                       transform=from_origin(500000, 5300000, 30, 30), tiled=True, blockxsize=256, blockysize=256) as d:
        d.write(a, 1)
    paths.append(p); arrays.append(a)


def vrt(func):
    srcs = "".join(f"<SimpleSource><SourceFilename relativeToVRT='0'>{p}</SourceFilename><SourceBand>1</SourceBand>"
                   f"<SrcRect xOff='0' yOff='0' xSize='{s}' ySize='{s}'/><DstRect xOff='0' yOff='0' xSize='{s}' ySize='{s}'/>"
                   f"</SimpleSource>" for p in paths)
    x = (f"<VRTDataset rasterXSize='{s}' rasterYSize='{s}'><SRS>EPSG:32610</SRS>"
         f"<GeoTransform>500000, 30, 0, 5300000, 0, -30</GeoTransform>"
         f"<VRTRasterBand dataType='Float32' band='1' subClass='VRTDerivedRasterBand'>"
         f"<PixelFunctionType>{func}</PixelFunctionType>{srcs}</VRTRasterBand></VRTDataset>")
    p = os.path.join(tmp, f"{func}.vrt")
    open(p, "w").write(x)
    return p


def read(path, reps=3):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        with rasterio.open(path) as d:
            out = d.read(1)
        dt = time.perf_counter() - t0
        best = (dt, out) if best is None or dt < best[0] else best
    return best


t_med, med = read(vrt("median"))
t_mean, _ = read(vrt("mean"))
t_rw = min((lambda: (lambda t0: (rw.nanmedian(arrays), time.perf_counter() - t0)[1])(time.perf_counter()))() for _ in range(5))
ours = rw.nanmedian(arrays)
print(f"GDAL {rasterio.__gdal_version__}, {n} float32 sources of {s}x{s} (30% NaN), one thread")
print(f"  VRT median pixel function: {t_med:6.2f} s")
print(f"  VRT mean pixel function:   {t_mean:6.2f} s   (same reads and plumbing, no sort)")
print(f"  rankwise nanmedian on the same pixels: {t_rw:6.3f} s")
print(f"  estimated rankwise-backed median VRT: {t_mean + t_rw:6.2f} s  ->  {t_med / (t_mean + t_rw):.1f}x")
print(f"  rankwise identical to GDAL's median output: {np.array_equal(med, ours, equal_nan=True)}")
