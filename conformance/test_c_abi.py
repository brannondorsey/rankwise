"""The C example builds and matches Python on the same data (milestone M6)."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import rankwise as rw
from helpers import identical

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("cc") is None or shutil.which("make") is None,
                    reason="needs a Unix C toolchain (the Rust lib is MSVC-built on Windows)")
def test_c_example_matches_python(tmp_path):
    subprocess.run(["make", "-s", "-C", str(ROOT / "examples" / "c")], check=True)
    rng = np.random.default_rng(5)
    n, h, w = 31, 64, 75
    x = rng.normal(1000, 30, (n, h, w)).astype(np.float32)
    x[rng.random(x.shape) < 0.03] += 8000
    x.tofile(tmp_path / "frames.f32")
    r = subprocess.run([str(ROOT / "examples" / "c" / "stack"), str(tmp_path / "frames.f32"), str(n), str(h * w),
                        str(tmp_path / "m.f32"), str(tmp_path / "c.f32"), str(tmp_path / "r.u16")],
                       check=True, capture_output=True, text=True)
    assert "integrated" in r.stdout
    med = np.fromfile(tmp_path / "m.f32", np.float32).reshape(h, w)
    clipped = np.fromfile(tmp_path / "c.f32", np.float32).reshape(h, w)
    rej = np.fromfile(tmp_path / "r.u16", np.uint16).reshape(h, w)
    assert np.array_equal(med, np.median(x, axis=0))
    out, lo, hi = rw.sigma_clip_mean(x, axis=0, sigma=(3, 3), maxiters=5, return_counts=True)
    assert np.array_equal(clipped, out)
    assert np.array_equal(rej, lo + hi)


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("cc") is None or shutil.which("make") is None,
                    reason="needs a Unix C toolchain (the Rust lib is MSVC-built on Windows)")
def test_c_rolling_and_groups_match_python():
    """rw_rolling_median_f32, rw_rolling_quantile_f32 and rw_group_median_f32 against the Python
    package on the same frames, NaN included."""
    import ctypes
    import warnings

    subprocess.run(["make", "-s", "-C", str(ROOT / "examples" / "c")], check=True)
    lib = ctypes.CDLL(str(ROOT / "target" / "release" / ("librankwise.dylib" if sys.platform == "darwin"
                                                          else "librankwise.so")))
    sz, i32, p = ctypes.c_size_t, ctypes.c_int32, ctypes.c_void_p
    lib.rw_rolling_median_f32.argtypes = [p, sz, sz, sz, i32, sz, sz, p]
    lib.rw_rolling_quantile_f32.argtypes = [p, sz, sz, sz, i32, sz, sz, p, sz, i32, p]
    lib.rw_group_median_f32.argtypes = [p, sz, sz, p, sz, i32, p]
    rng = np.random.default_rng(7)
    n, npix = 40, 37
    x = rng.normal(0, 1, (n, npix)).astype(np.float32)
    x[rng.random(x.shape) < 0.2] = np.nan
    frames = (p * n)(*[x[k].ctypes.data for k in range(n)])
    qs = np.array([0.1, 0.5, 0.9])
    for w, center, mc, step in ((5, False, 5, 1), (6, True, 2, 1), (7, False, 1, 3)):
        count = -(-n // step)
        out = np.full((count, npix), -1, np.float32)
        assert lib.rw_rolling_median_f32(frames, n, npix, w, center, mc, step, out.ctypes.data) == 0
        identical(out, rw.rolling(x, w, center=center, min_count=mc, step=step))
        outs = np.full((len(qs), count, npix), -1, np.float32)
        optrs = (p * len(qs))(*[outs[j].ctypes.data for j in range(len(qs))])
        assert lib.rw_rolling_quantile_f32(frames, n, npix, w, center, mc, step, qs.ctypes.data, len(qs), 6,
                                           optrs) == 0  # RW_Q_LINEAR
        for j, q in enumerate(qs):
            identical(outs[j], rw.rolling(x, w, func="quantile", q=float(q), center=center, min_count=mc, step=step))
    labels = ((np.arange(n) * 7) % 5).astype(np.uint32)
    g = np.full((5, npix), -1, np.float32)
    for omit in (0, 1):
        assert lib.rw_group_median_f32(frames, n, npix, labels.ctypes.data, 5, omit, g.ctypes.data) == 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            want = np.stack([(np.nanmedian if omit else np.median)(x[labels == k], axis=0) for k in range(5)])
        identical(g, want)
