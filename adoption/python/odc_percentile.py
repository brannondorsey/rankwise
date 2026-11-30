"""PoC: Open Data Cube percentile composites (odc-algo xr_quantile_bands) with rankwise.

odc-algo's np_percentile (behind xr_quantile / xr_quantile_bands, which odc-stats uses for
annual percentile products) sorts the whole time stack, then takes the round(q * (valid - 1))-th
valid value per pixel, and returns nodata where fewer than 3 observations are valid.
That is NumPy's method="nearest" over the valid values, which rankwise computes directly on
uint16 with nodata=. This times xr_quantile_bands([0.1, 0.5, 0.9]) on a year of
cloud-masked uint16 scenes (3 bands), stock and patched, and checks the outputs are identical.

  python adoption/python/odc_percentile.py [--scenes 40] [--size 2048]
"""
import argparse, os, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import xarray as xr
import odc.algo._percentile as op
from odc.algo._masking import keep_good_np
import rankwise as rw
THREADS = int(os.environ.get("RW_THREADS", "1"))  # rankwise threads per call; the stock libraries are single-threaded

ap = argparse.ArgumentParser()
ap.add_argument("--scenes", type=int, default=40)
ap.add_argument("--size", type=int, default=2048)
ap.add_argument("--chunks", type=int, default=0, help="dask chunk size in x/y (0 = plain NumPy)")
args = ap.parse_args()

_np_percentile = op.np_percentile


def rw_np_percentile(xx, percentile, nodata):
    if xx.dtype != np.uint16 or np.isnan(nodata) or xx.shape[0] > 512:
        return _np_percentile(xx, percentile, nodata)
    valid_counts = (xx != nodata).sum(axis=0)
    out = rw.quantile(xx, percentile, axis=0, method="nearest", nodata=int(nodata), threads=THREADS)
    out = np.where(np.isnan(out), nodata, out).astype(xx.dtype) if out.dtype.kind == "f" else out
    return keep_good_np(out, valid_counts >= 3, nodata)


rng = np.random.default_rng(0)
T, S = args.scenes, args.size
bands = {}
for b in ("red", "nir", "swir1"):
    x = rng.integers(7000, 25000, (T, S, S), dtype=np.uint16)
    clouds = np.kron(rng.random((T, S // 64, S // 64)) < 0.45, np.ones((1, 64, 64), bool))
    x[clouds] = 0                                       # nodata = 0, as Landsat C2 / S2 L2A fill
    bands[b] = xr.DataArray(x, dims=("time", "y", "x"))
ds = xr.Dataset(bands)
if args.chunks:
    ds = ds.chunk({"time": -1, "y": args.chunks, "x": args.chunks})   # dask threads = all cores
print(f"{T} scenes x 3 bands x {S}x{S} uint16, 45% nodata; xr_quantile_bands([0.1, 0.5, 0.9])"
      + (f"; dask chunks {args.chunks}x{args.chunks}, threaded scheduler" if args.chunks else "") + f"; rankwise threads={THREADS}")

res = {}
for label, f in (("odc-algo", _np_percentile), ("rankwise", rw_np_percentile)):
    op.np_percentile = f
    best = None
    for _ in range(2):
        t0 = time.perf_counter()
        r = op.xr_quantile_bands(ds, [0.1, 0.5, 0.9], nodata=0).compute()
        dt = time.perf_counter() - t0
        best = (dt, r) if best is None or dt < best[0] else best
    res[label] = best
    print(f"  {label:9s} {best[0]:7.2f} s")
op.np_percentile = _np_percentile
a, b = res["odc-algo"][1], res["rankwise"][1]
same = all(np.array_equal(a[v].values, b[v].values) and a[v].dtype == b[v].dtype for v in a.data_vars)
print(f"  {res['odc-algo'][0] / res['rankwise'][0]:.1f}x end to end; identical (values and dtype): {same}")


def rw_quantile_bands(src, quantiles, nodata):
    """xr_quantile_bands with every quantile from one rankwise pass per band (odc-algo re-sorts
    the stack once per quantile)."""
    data_vars = {}
    for band, xx in src.data_vars.items():
        x = np.asarray(xx.data)
        valid = (x != nodata).sum(axis=0) >= 3
        qs = rw.quantile(x, list(quantiles), axis=0, method="nearest", nodata=int(nodata), threads=THREADS)
        for q, y in zip(quantiles, qs):
            y = np.where(np.isnan(y), nodata, y).astype(x.dtype) if y.dtype.kind == "f" else y
            data_vars[f"{band}_pc_{int(100 * q)}"] = xr.DataArray(np.where(valid, y, nodata).astype(x.dtype),
                                                                   dims=xx.dims[1:], attrs=xx.attrs)
    return xr.Dataset(data_vars=data_vars, coords={d: src.coords[d] for d in xx.dims[1:] if d in src.coords}, attrs=src.attrs)


if not args.chunks:
    best1 = min((lambda t0: (rw_quantile_bands(ds, [0.1, 0.5, 0.9], 0), time.perf_counter() - t0)[1])(time.perf_counter()) for _ in range(2))
    c = rw_quantile_bands(ds, [0.1, 0.5, 0.9], 0)
    same = all(np.array_equal(a[v].values, c[v].values) and a[v].dtype == c[v].dtype for v in a.data_vars)
    print(f"  one rankwise pass for all quantiles: {best1:.2f} s ({res['odc-algo'][0] / best1:.1f}x); identical: {same}")
