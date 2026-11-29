"""PoC: xclim percentile thresholds and ensemble percentiles with rankwise.

xclim computes every percentile through xclim.core.utils.calc_perc (a full np.sort along
the sample axis, then Hyndman & Fan interpolation). This patches calc_perc with a
rankwise.nanquantile call (same H&F alpha/beta, mapped to NumPy's method names) and times:

  1. percentile_doy: the 90th percentile of daily Tmax per calendar day over a 30-year,
     5-day window baseline (150 samples per cell and day, H&F method 8): the threshold
     behind TX90p, WSDI and the other ETCCDI percentile indices.
  2. tx90p with bootstrap=True: the in-base bootstrap ETCCDI requires, which recomputes
     percentile_doy once per base-period year.
  3. ensemble_percentiles: p10/p50/p90 across a 30-member ensemble of daily fields.

  python adoption/python/xclim_percentiles.py [--grid 50]
"""
import argparse, os, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import xarray as xr
import rankwise as rw
THREADS = int(os.environ.get("RW_THREADS", "1"))  # rankwise threads per call; the stock libraries are single-threaded
import xclim
import xclim.core.utils as xu
from xclim.core.calendar import percentile_doy
from xclim.ensembles import ensemble_percentiles

ap = argparse.ArgumentParser()
ap.add_argument("--grid", type=int, default=50, help="grid is grid x grid cells")
ap.add_argument("--years", type=int, default=30)
ap.add_argument("--skip-bootstrap", action="store_true")
ap.add_argument("--only-ensemble", action="store_true")
ap.add_argument("--chunks", type=int, default=0, help="dask-chunk the ensemble along time (0 = plain NumPy)")
args = ap.parse_args()

METHOD = {(1.0, 1.0): "linear", (1 / 3, 1 / 3): "median_unbiased", (3 / 8, 3 / 8): "normal_unbiased",
          (0.5, 0.5): "hazen", (0.0, 0.0): "weibull", (0.0, 1.0): "interpolated_inverted_cdf"}

_orig_calc_perc = xu.calc_perc


def rw_calc_perc(arr, percentiles=None, alpha=1.0, beta=1.0, copy=True):
    """calc_perc with rankwise: same signature, percentiles on the last axis."""
    if percentiles is None:
        percentiles = [50.0]
    method = METHOD.get((alpha, beta))
    if method is None or arr.shape[-1] > 512 or arr.dtype not in (np.float32, np.float64):
        return _orig_calc_perc(arr, percentiles, alpha, beta, copy)
    q = np.asarray(percentiles, dtype=np.float64) / 100.0
    res = rw.nanquantile(arr, q, axis=-1, method=method, threads=THREADS)  # (nq, ...), no copy of arr
    return np.moveaxis(res, 0, -1)


def tasmax(ny, nx, years, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range(f"{1981}-01-01", f"{1981 + years - 1}-12-31", freq="D")
    doy = t.dayofyear.values
    clim = 288 + 12 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    data = clim[:, None, None] + rng.gamma(4, 1.5, (len(t), ny, nx)) - 6
    da = xr.DataArray(data.astype(np.float32), dims=("time", "lat", "lon"),
                      coords={"time": t, "lat": np.arange(ny), "lon": np.arange(nx)},
                      attrs={"units": "K", "standard_name": "air_temperature"})
    return da


def best(f, reps):
    b = None
    for _ in range(reps):
        t0 = time.perf_counter(); r = f(); dt = time.perf_counter() - t0
        b = (dt, r) if b is None or dt < b[0] else b
    return b


_in_perc = [0.0]


def _timed(fn):
    def g(*a, **k):
        t0 = time.perf_counter(); r = fn(*a, **k); _in_perc[0] += time.perf_counter() - t0
        return r
    return g


def compare(name, f, reps=2):
    out = {}
    import xclim.ensembles._base as eb
    for label, fn in (("xclim", _orig_calc_perc), ("rankwise", rw_calc_perc)):
        xu.calc_perc = eb.calc_perc = _timed(fn)
        _in_perc[0] = 0.0
        dt, r = best(f, reps)
        out[label] = (dt, np.asarray(r.values if hasattr(r, "values") else r))
        print(f"  {label:9s} {dt:8.2f} s   (inside calc_perc: {_in_perc[0] / reps:.2f} s per run)")
    xu.calc_perc = eb.calc_perc = _orig_calc_perc
    a, b = out["xclim"][1], out["rankwise"][1]
    ok = np.isnan(a) == np.isnan(b)
    diff = np.nanmax(np.abs(a.astype(np.float64) - b)) if np.isfinite(a).any() else 0.0
    exact = np.array_equal(a, b, equal_nan=True)
    print(f"  {name}: {out['xclim'][0] / out['rankwise'][0]:.1f}x end to end; "
          f"identical={exact}, NaN pattern same={ok.all()}, max |diff|={diff:.3g}")
    return out


def rw_percentile_doy(arr, window=5, per=10.0, alpha=1 / 3, beta=1 / 3):
    """percentile_doy without the rolling/unstack/stack copies: for each day of year the
    window's days are passed to rankwise as a list of (lat, lon) frames (views, no copy).
    Days outside the series are simply absent, as their NaN would be."""
    from xclim.core.calendar import adjust_doy_calendar, build_climatology_bounds
    per_list = [int(per)] if np.isscalar(per) else [int(x) for x in per]
    q = np.asarray(per_list, np.float64) / 100.0
    method = METHOD[(alpha, beta)]
    data = arr.transpose("time", ...).values
    doy = arr.time.dt.dayofyear.values
    half = window // 2
    T = data.shape[0]
    days = np.unique(doy)
    out = np.empty((len(days), len(q)) + data.shape[1:], np.result_type(data.dtype, np.float64))
    for i, d in enumerate(days):
        idx = [j for t in np.flatnonzero(doy == d) for j in range(t - half, t + half + 1) if 0 <= j < T]
        rw.nanquantile([data[j] for j in idx], q, method=method, out=out[i], threads=THREADS)
    dims = ("dayofyear", "percentiles") + tuple(x for x in arr.dims if x != "time")
    p = xr.DataArray(out, dims=dims, coords={"dayofyear": days, "percentiles": per_list,
                                              **{k: arr.coords[k] for k in dims[2:] if k in arr.coords}})
    if p.dayofyear.max() == 366:
        p = adjust_doy_calendar(p.sel(dayofyear=(p.dayofyear < 366)), arr)
    p.attrs.update(arr.attrs.copy())
    p.attrs["climatology_bounds"] = build_climatology_bounds(arr)
    p.attrs.update(window=window, alpha=alpha, beta=beta)
    return p.rename("per")


ny = nx = args.grid
tx = tasmax(ny, nx, args.years)
print(f"tasmax: {args.years} years daily on {ny}x{nx} cells ({tx.nbytes / 1e6:.0f} MB)")

if not args.only_ensemble:
    print("1. percentile_doy(per=90, window=5)  [H&F method 8, 150 samples per cell-day]")
    compare("percentile_doy", lambda: percentile_doy(tx, window=5, per=90).compute())

    print("1b. percentile_doy rewritten around rankwise frame lists (no xarray reshaping)")
    ref_dt, ref = best(lambda: percentile_doy(tx, window=5, per=90).compute(), 2)
    new_dt, new = best(lambda: rw_percentile_doy(tx, window=5, per=90), 3)
    new = new.transpose(*ref.dims)
    print(f"  xclim {ref_dt:.2f} s -> rankwise frame lists {new_dt:.2f} s ({ref_dt / new_dt:.1f}x); "
          f"identical={np.array_equal(ref.values, new.values, equal_nan=True)}")

    if not args.skip_bootstrap:
        from xclim.compute import tx90p
        yrs = min(args.years, 10)
        tb = tx.sel(time=slice("1981", str(1980 + yrs)))
        ti = tx.sel(time=slice("1981", str(1980 + 2 * yrs)))
        print(f"2. tx90p(bootstrap=True): {yrs}-year base period, {2 * yrs}-year index period")
        def boot():
            per = percentile_doy(tb, window=5, per=90).sel(percentiles=90)
            return tx90p(ti, per, freq="YS", bootstrap=True).compute()
        compare("tx90p bootstrap", boot, reps=1)

print("3. ensemble_percentiles(values=[10,50,90]) over 30 members, 1 year daily")
rng = np.random.default_rng(1)
ens = xr.DataArray(
    (tx.isel(time=slice(0, 365)).values[None] + rng.normal(0, 2, (30, 365, ny, nx))).astype(np.float32),
    dims=("realization", "time", "lat", "lon"))
ens = ens.transpose("time", "lat", "lon", "realization")      # members contiguous, as after concat on the last axis
ens_r = xr.DataArray(np.ascontiguousarray(np.moveaxis(ens.values, -1, 0)), dims=("realization", "time", "lat", "lon"))
if args.chunks:
    ens_r = ens_r.chunk({"realization": -1, "time": args.chunks})
compare("ensemble_percentiles", lambda: ensemble_percentiles(ens_r, values=[10, 50, 90], split=False).compute())
