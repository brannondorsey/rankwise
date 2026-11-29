"""PoC: librosa harmonic/percussive separation (HPSS) with rankwise.

librosa.decompose.hpss runs two scipy.ndimage.median_filter calls over the spectrogram, a
31-wide median along time and a 31-tall median along frequency (Fitzgerald 2010). This
patches median_filter for that case (a 1-D kernel along one axis, mode="reflect") with
rankwise: the 31 window offsets of a reflect-padded copy are 31 frames. It times
librosa.effects.hpss (STFT, HPSS, two inverse STFTs) on 3 minutes of audio and checks the
separated signals are bit-identical.

  python adoption/python/librosa_hpss.py [--seconds 180]
"""
import argparse, os, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import scipy.ndimage
import librosa
import rankwise as rw
THREADS = int(os.environ.get("RW_THREADS", "1"))  # rankwise threads per call; the stock libraries are single-threaded

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=180)
args = ap.parse_args()

_scipy_median_filter = scipy.ndimage.median_filter
spent = [0.0]


def timed_scipy(input, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0, **kw):
    t = time.perf_counter()
    r = _scipy_median_filter(input, size=size, footprint=footprint, output=output, mode=mode, cval=cval, origin=origin, **kw)
    spent[0] += time.perf_counter() - t
    return r


def rw_median_filter(input, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0, **kw):
    """scipy.ndimage.median_filter for a 1-D kernel along one axis (what librosa uses)."""
    t = time.perf_counter()
    a = np.asarray(input)
    sizes = [size] * a.ndim if np.isscalar(size) else list(size or [])
    axes = [i for i, s in enumerate(sizes) if s != 1]
    if (footprint is not None or kw or origin != 0 or mode != "reflect" or len(axes) != 1
            or a.dtype not in (np.float32, np.float64) or sizes[axes[0]] % 2 == 0 or sizes[axes[0]] > 512
            or a.shape[axes[0]] <= sizes[axes[0]] // 2 or not np.isfinite(a).all()):
        r = _scipy_median_filter(input, size=size, footprint=footprint, output=output, mode=mode, cval=cval, origin=origin, **kw)
    else:
        ax, k = axes[0], sizes[axes[0]]
        h, n = k // 2, a.shape[ax]
        pad = [(0, 0)] * a.ndim
        pad[ax] = (h, h)
        p = np.pad(a, pad, mode="symmetric")            # scipy "reflect" = numpy "symmetric"
        # the k window offsets of the padded copy, as k views (no copies)
        frames = [p[(slice(None),) * ax + (slice(j, j + n),)] for j in range(k)]
        r = rw.median(frames, out=output, threads=THREADS)
    spent[0] += time.perf_counter() - t
    return r


sr = 22050
rng = np.random.default_rng(0)
t = np.arange(int(args.seconds * sr)) / sr
y = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 330 * t)        # harmonic part
y += (rng.random(t.size) < 4 / sr) * rng.normal(0, 1, t.size) * 5                  # clicks
y += 0.05 * rng.standard_normal(t.size)
y = y.astype(np.float32)

res = {}
for label, f in (("scipy", timed_scipy), ("rankwise", rw_median_filter)):
    scipy.ndimage.median_filter = f
    best = None
    for _ in range(2):
        spent[0] = 0.0
        t0 = time.perf_counter()
        h, p = librosa.effects.hpss(y)
        dt = time.perf_counter() - t0
        if best is None or dt < best[0]:
            best = (dt, spent[0], h, p)
    res[label] = best
    print(f"{label:9s} librosa.effects.hpss({args.seconds:.0f} s of audio): {best[0]:6.2f} s, of which median filters {best[1]:5.2f} s")
scipy.ndimage.median_filter = _scipy_median_filter
a, b = res["scipy"], res["rankwise"]
print(f"end to end {a[0] / b[0]:.1f}x; median filters {a[1] / b[1]:.0f}x; "
      f"harmonic and percussive signals bit-identical: {np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3])}")
