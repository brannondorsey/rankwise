"""PoC: ccdproc image combination with rankwise.

The astropy CCD Data Reduction Guide builds every master calibration frame with

    ccdproc.combine(files, method="average", sigma_clip=True,
                    sigma_clip_low_thresh=5, sigma_clip_high_thresh=5,
                    sigma_clip_func=np.ma.median, sigma_clip_dev_func=mad_std)

and `method="median"` for the median variant. This times both end to end (FITS files on
disk in, CCDData out, ccdproc's own tiling) with stock ccdproc 2.5 and with a ~40-line
patch that sends the two order-statistic steps to rankwise:

  * Combiner.sigma_clipping: the mask from astropy.stats.sigma_clip(cenfunc=np.ma.median,
    stdfunc=mad_std, maxiters=1) -> rankwise.clip_combine(method="mad", maxiters=1, mask=...),
    in float32 arithmetic for float32 data as astropy's Python path does.
  * Combiner.median_combine: bottleneck.nanmedian + astropy's MAD uncertainty ->
    rankwise.nanmedian + rankwise.mad(nan_policy="omit").

and checks the masters (data, mask, uncertainty) are identical.

  python adoption/python/ccdproc_combine.py [--frames 20] [--size 4096]
"""
import argparse, os, tempfile, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
from astropy.nddata import CCDData
from astropy.stats import mad_std
import ccdproc
from ccdproc import Combiner
import rankwise as rw
THREADS = int(os.environ.get("RW_THREADS", "1"))  # rankwise threads per call; the stock libraries are single-threaded

ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=int, default=20)
ap.add_argument("--size", type=int, default=4096)
args = ap.parse_args()

# ------------------------------------------------------------------ the proposed patch
_orig_sigma_clipping = Combiner.sigma_clipping
_orig_median_combine = Combiner.median_combine
_MAD_FUNCS = {mad_std}


def rw_sigma_clipping(self, low_thresh=3, high_thresh=3, func="mean", dev_func="std", **kwd):
    med = func in (np.ma.median, np.median, np.nanmedian, "median")
    spread = "mad" if dev_func in _MAD_FUNCS or dev_func == "mad_std" else \
             "std" if dev_func in (np.ma.std, np.std, np.nanstd, "std") else None
    if not med or spread is None or kwd.get("axis", 0) != 0 or self.data_arr.shape[0] > 512:
        return _orig_sigma_clipping(self, low_thresh, high_thresh, func, dev_func, **kwd)
    data = self.data_arr.data
    mask = np.zeros(data.shape, bool)
    rw.clip_combine(data, method="mad" if spread == "mad" else "sigma",
                    sigma_lower=low_thresh if low_thresh is not None else np.inf,
                    sigma_upper=high_thresh if high_thresh is not None else np.inf,
                    maxiters=kwd.get("maxiters", 1), mask=mask, threads=THREADS,
                    # astropy's Python path (callable cenfunc/stdfunc) keeps float32 data in float32
                    precision="f32" if data.dtype == np.float32 else None)
    self.data_arr.mask |= mask


def rw_median_combine(self, median_func=None, scale_to=None, uncertainty_func=ccdproc.core.sigma_func):
    if median_func is not None or uncertainty_func is not ccdproc.core.sigma_func or len(self.data_arr) > 512:
        return _orig_median_combine(self, median_func, scale_to, uncertainty_func)
    data = self._get_nan_substituted_data(self._get_scaled_data(scale_to))
    masked_values = np.isnan(data).sum(axis=0)
    medianed = rw.nanmedian(data, axis=0, threads=THREADS)
    uncertainty = rw.mad(data, axis=0, nan_policy="omit", threads=THREADS) * 1.482602218505602
    uncertainty /= np.sqrt(len(self.data_arr) - masked_values)
    out = CCDData(np.asarray(medianed, dtype=self.dtype), mask=masked_values == len(self.data_arr),
                  unit=self.unit, uncertainty=ccdproc.combiner.StdDevUncertainty(np.asarray(uncertainty)))
    out.meta["NCOMBINE"] = len(self.data_arr)
    return out


def patch(on):
    Combiner.sigma_clipping = rw_sigma_clipping if on else _orig_sigma_clipping
    Combiner.median_combine = rw_median_combine if on else _orig_median_combine


# ------------------------------------------------------------------ data: flats on disk
rng = np.random.default_rng(0)
tmp = tempfile.mkdtemp()
n, s = args.frames, args.size
yy, xx = np.mgrid[0:s, 0:s] / s
vign = (1 - 0.3 * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2)).astype(np.float32)
paths = []
for k in range(n):
    level = 20000 * (1 + 0.05 * rng.standard_normal())
    img = (vign * level + rng.normal(0, np.sqrt(level), (s, s))).astype(np.float32)
    cr = rng.random((s, s)) < 2e-4                                   # cosmic rays
    img[cr] += rng.uniform(2000, 30000, cr.sum()).astype(np.float32)
    p = os.path.join(tmp, f"flat_{k:02d}.fits")
    CCDData(img, unit="adu").write(p, overwrite=True)
    paths.append(p)


def inv_median(a):
    return 1 / np.median(a)


recipes = {
    "average + sigma clip (guide recipe)": dict(method="average", scale=inv_median, sigma_clip=True,
                                                sigma_clip_low_thresh=5, sigma_clip_high_thresh=5,
                                                sigma_clip_func=np.ma.median, sigma_clip_dev_func=mad_std),
    "median": dict(method="median"),
}

print(f"{n} flats of {s}x{s} float32 FITS ({n * s * s * 4 / 1e9:.1f} GB), ccdproc {ccdproc.__version__}")
for name, kw in recipes.items():
    res = {}
    for on in (False, True):
        patch(on)
        best = None
        for _ in range(2):
            t0 = time.perf_counter()
            m = ccdproc.combine(paths, dtype=np.float32, **kw)
            dt = time.perf_counter() - t0
            best = (dt, m) if best is None or dt < best[0] else best
        res[on] = best
    patch(False)
    a, b = res[False][1], res[True][1]
    same = (np.array_equal(a.data, b.data, equal_nan=True)
            and np.array_equal(np.asarray(a.mask), np.asarray(b.mask))
            and np.allclose(a.uncertainty.array, b.uncertainty.array, rtol=1e-6, equal_nan=True))
    exact_unc = np.array_equal(a.uncertainty.array, b.uncertainty.array, equal_nan=True)
    if not same:
        d = a.data != b.data
        print(f"    differing output pixels: {d.sum()} of {d.size}; max |diff| {np.nanmax(np.abs(a.data - b.data)):.3g}; "
              f"mask differs at {(np.asarray(a.mask) != np.asarray(b.mask)).sum()}")
    print(f"  {name:38s} ccdproc {res[False][0]:6.2f} s  ->  rankwise {res[True][0]:6.2f} s  "
          f"({res[False][0] / res[True][0]:.1f}x)   identical data+mask: {same}, uncertainty bit-identical: {exact_unc}")
