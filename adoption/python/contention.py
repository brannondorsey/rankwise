"""Does rankwise's per-core advantage survive a fully loaded machine?

Runs one kernel in a loop and prints its best time. Launch it alone, then as one copy per
core at the same time (adoption/python/contention.sh): if the kernel were memory-bandwidth
bound, the loaded per-copy time would rise well above the alone time.

  python contention.py KERNEL   (rw_median | rw_sigma | rw_u16_nodata | np_median | bn_median)
"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import rankwise as rw
import bottleneck as bn

k = sys.argv[1]
rng = np.random.default_rng(os.getpid())
a = rng.normal(1000, 30, (31, 2048, 2048)).astype(np.float32)
u = rng.integers(1, 20000, (31, 2048, 2048), dtype=np.uint16)
u[rng.random(u.shape) < 0.5] = 0
f = {"rw_median": lambda: rw.median(a, axis=0),
     "rw_sigma": lambda: rw.sigma_clip_mean(a, axis=0, sigma=3, maxiters=5),
     "rw_u16_nodata": lambda: rw.median(u, axis=0, nodata=0),
     "np_median": lambda: np.median(a, axis=0),
     "bn_median": lambda: bn.median(a, axis=0)}[k]
reps = 12 if k.startswith("rw") else 3
t_end = time.time() + float(os.environ.get("SECONDS_MIN", "0"))
best = 1e9
while True:
    for _ in range(reps):
        t0 = time.perf_counter(); f(); best = min(best, time.perf_counter() - t0)
    if time.time() >= t_end:
        break
print(f"{k} {best:.4f}")
