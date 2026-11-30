"""Probe: scipy.ndimage.median_filter with small 2-D windows (the path behind
skimage.filters.median, skimage.filters.threshold_local(method="median"), ccdproc's
cosmicray_median and librosa's HPSS) against rankwise with the window offsets as frames.

  python adoption/python/scipy_median_filter.py
"""
import os, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import scipy, scipy.ndimage as ndi
import rankwise as rw
THREADS = int(os.environ.get("RW_THREADS", "1"))

PAD = {"reflect": "symmetric", "nearest": "edge", "mirror": "reflect", "wrap": "wrap"}


def rw_median_filter(a, size, mode="reflect"):
    """scipy.ndimage.median_filter(a, size=(k, k), mode=mode) for 2-D a and odd k."""
    k = size
    h = k // 2
    p = np.pad(a, h, mode=PAD[mode])
    H, W = a.shape
    frames = [p[dy:dy + H, dx:dx + W] for dy in range(k) for dx in range(k)]
    if a.dtype == np.uint8:
        frames = [f.astype(np.uint16) for f in frames]   # rankwise reduces uint16 (copies here: a real port would widen once)
        return rw.select_ranks(frames, [k * k // 2], threads=THREADS)[0].astype(np.uint8)
    return rw.select_ranks(frames, [k * k // 2], threads=THREADS)[0]


def best(f, reps=3):
    b, r = 1e9, None
    for _ in range(reps):
        t = time.perf_counter(); r = f(); b = min(b, time.perf_counter() - t)
    return b, r


rng = np.random.default_rng(0)
print(f"scipy {scipy.__version__}, 4000x3000 image, one core (rankwise threads={THREADS})")
for dtype in (np.float32, np.uint8):
    img = (rng.random((3000, 4000)) * 255).astype(dtype)
    for k in (3, 5, 7):
        for mode in ("reflect", "nearest"):
            ta, a = best(lambda: ndi.median_filter(img, size=k, mode=mode), 1 if k > 3 else 2)
            tb, b = best(lambda: rw_median_filter(img, k, mode))
            print(f"  {np.dtype(dtype).name:7s} {k}x{k} mode={mode:7s}: scipy {ta:6.2f} s, rankwise {tb:6.3f} s "
                  f"({ta / tb:5.1f}x), identical: {np.array_equal(a, b)}")
