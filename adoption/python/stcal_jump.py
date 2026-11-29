"""PoC: JWST/Roman jump detection (stcal) with rankwise.

The two-point-difference jump finder takes the nanmedian of every pixel's first
differences along the group axis. This script times stcal's full detect_jumps_data
on a synthetic NIRCam-like ramp, with and without rankwise patched into that median,
and checks the flags are identical.

  python adoption/python/stcal_jump.py [--ngroups 10] [--nints 1] [--size 2048]
"""
import argparse, os, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import rankwise as rw
import stcal.jump.twopoint_difference as tpd
from stcal.jump.jump import detect_jumps_data
from stcal.jump.jump_class import JumpData

DQ = {"GOOD": 0, "DO_NOT_USE": 1, "SATURATED": 2, "JUMP_DET": 4, "NO_GAIN_VALUE": 8, "REFERENCE_PIXEL": 2**31}

ap = argparse.ArgumentParser()
ap.add_argument("--ngroups", type=int, default=10)
ap.add_argument("--nints", type=int, default=1)
ap.add_argument("--size", type=int, default=2048)
ap.add_argument("--showers", action="store_true", help="enable snowball/shower search (NIRCam/MIRI defaults)")
args = ap.parse_args()

rng = np.random.default_rng(0)
ny = nx = args.size
ng, ni = args.ngroups, args.nints
flux = rng.gamma(1.5, 20, (ny, nx)).astype(np.float32)          # DN / group
rn = np.full((ny, nx), 10.0, np.float32)
gain = np.full((ny, nx), 2.0, np.float32)
ramp = np.cumsum(rng.poisson(flux * 2.0, (ni, ng, ny, nx)) / 2.0, axis=1, dtype=np.float32)
ramp += rng.normal(0, 10, ramp.shape).astype(np.float32)
# cosmic rays: ~0.5% of pixels per group get a step
hits = rng.random(ramp.shape) < 0.005
ramp += np.cumsum(hits * rng.uniform(100, 5000, ramp.shape).astype(np.float32), axis=1)
gdq0 = np.zeros(ramp.shape, np.uint8)
gdq0[ramp > 60000] = DQ["SATURATED"]
pdq0 = np.zeros((ny, nx), np.uint32)


def run():
    jd = JumpData(gain2d=gain, rnoise2d=rn, dqflags=DQ)
    jd.nframes = 1
    jd.dt_group = np.ones(1)
    jd.n_reads_groupdiff = np.ones(1) * 2
    jd.init_arrays_from_arrays(ramp.copy(), gdq0.copy(), pdq0.copy())
    jd.max_cores = "none"
    jd.expand_large_events = args.showers
    jd.find_showers = args.showers
    jd.only_use_ints = True
    t = time.perf_counter()
    gdq, pdq, *_ = detect_jumps_data(jd)
    return time.perf_counter() - t, gdq


# --- the patch: route stcal's nanmedian over first differences through rankwise ----------
_np_nanmedian = np.nanmedian
median_time = [0.0]


def timed_nanmedian(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    t = time.perf_counter()
    r = _np_nanmedian(a, axis=axis, out=out, overwrite_input=overwrite_input, keepdims=keepdims)
    median_time[0] += time.perf_counter() - t
    return r


def rw_nanmedian(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    t = time.perf_counter()
    if axis == (0, 1) and a.ndim in (3, 4) and not keepdims and a.dtype in (np.float32, np.float64) \
            and a.shape[0] * a.shape[1] <= 512:
        a2 = a.reshape((a.shape[0] * a.shape[1],) + a.shape[2:])       # a view: axes 0,1 are adjacent
        r = rw.nanmedian(a2, axis=0, out=out)
    else:
        r = _np_nanmedian(a, axis=axis, out=out, overwrite_input=overwrite_input, keepdims=keepdims)
    median_time[0] += time.perf_counter() - t
    return r


class _NP:  # a numpy namespace whose nanmedian is replaced, for stcal's modules only
    def __init__(self, f): self._f = f
    def __getattr__(self, k): return self._f if k == "nanmedian" else getattr(np, k)


import stcal.jump.jump as jmod
warnings.filterwarnings("ignore")
results = {}
for label, f in [("numpy", timed_nanmedian), ("rankwise", rw_nanmedian)]:
    tpd.np = _NP(f); jmod.np = _NP(f)
    best = None
    for _ in range(3):
        median_time[0] = 0.0
        t, gdq = run()
        if best is None or t < best[0]:
            best = (t, median_time[0], gdq)
    results[label] = best
    print(f"{label:9s} detect_jumps_data {best[0]:7.2f} s   of which nanmedian {best[1]:6.2f} s")
tpd.np = np; jmod.np = np

same = np.array_equal(results["numpy"][2], results["rankwise"][2])
print(f"group DQ identical: {same}")
print(f"end-to-end speedup: {results['numpy'][0] / results['rankwise'][0]:.2f}x"
      f"   median share before: {results['numpy'][1] / results['numpy'][0]:.0%}")
