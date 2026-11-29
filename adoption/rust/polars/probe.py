"""Probe: how fast is polars' own list/array median, and what would a rankwise kernel do?
(Python-level timing of polars' Rust kernels; the rankwise number is the same kernel a
polars PR would call, run on a zero-copy NumPy view of the column's values buffer.)"""
import os, time
os.environ.setdefault("POLARS_MAX_THREADS", "1")
THREADS = int(os.environ.get("RW_THREADS", "1"))
import numpy as np, polars as pl, rankwise as rw

def best(f, reps=3):
    b = 1e9
    for _ in range(reps):
        t = time.perf_counter(); r = f(); b = min(b, time.perf_counter() - t)
    return b, r

rng = np.random.default_rng(0)
rows = 2_000_000
for width in (5, 31, 101):
    vals = rng.random((rows, width))
    s = pl.Series("a", vals)                     # Array(Float64, width)
    t_arr, r_arr = best(lambda: s.arr.median())
    t_list, r_list = best(lambda: s.arr.to_list().list.median()) if width <= 31 else (float("nan"), None)
    df = pl.DataFrame({f"c{i}": vals[:, i] for i in range(width)})
    t_h, r_h = best(lambda: df.select(pl.concat_list(pl.all()).list.median()).to_series())
    view = s.to_numpy()                          # zero-copy (rows, width) for Array without nulls
    t_rw, r_rw = best(lambda: rw.median(view, axis=1, threads=THREADS))
    cols = [df[c].to_numpy() for c in df.columns]  # zero-copy column buffers as frames
    t_rwh, r_rwh = best(lambda: rw.median(cols, threads=THREADS))
    ok = np.array_equal(r_arr.to_numpy(), r_rw) and np.array_equal(r_h.to_numpy(), r_rwh)
    print(f"[polars threads {os.environ['POLARS_MAX_THREADS']}, rankwise threads {THREADS}] width {width:3d}, {rows/1e6:.0f}M rows: arr.median {t_arr:6.3f}s  list.median {t_list:6.3f}s  "
          f"concat_list(...).list.median {t_h:6.3f}s | rankwise arr {t_rw:6.3f}s ({t_arr/t_rw:.0f}x)  "
          f"horizontal {t_rwh:6.3f}s ({t_h/t_rwh:.0f}x)  identical={ok}")
