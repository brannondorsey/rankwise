"""Black-box estimate for Siril (no Siril source read: rankwise reproduces Siril's presets
clean-room, so its developers stay out of Siril's code).

Times siril-cli stacking 31 float32 FITS frames (2048x2048) three ways: a plain mean with
no rejection (reads, normalization plumbing and accumulation, no per-pixel sort), a median,
and sigma-clipped mean (rej s 3 3). The gap between the plain mean and the other two is what
their per-pixel order statistics cost. A rankwise-backed Siril would pay roughly the plain
mean's time plus rankwise's time for the same stack with preset="siril" (measured here).

  python adoption/c/siril/blackbox.py [--threads 1]
"""
import argparse, os, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "bench"))
import common  # noqa: E402  (pins thread pools to 1)
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402
import rankwise as rw  # noqa: E402
from common import astro_stack  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=1)
args = ap.parse_args()
os.environ["RAYON_NUM_THREADS"] = str(args.threads)   # common.py pinned it to 1; rankwise caps threads= by it


def siril(work, lines):
    script = work / "s.ssf"
    script.write_text("\n".join(["requires 1.2.0", f"setcpu {args.threads}"] + lines) + "\n")
    t = time.perf_counter()
    subprocess.run(["siril-cli", "-d", str(work), "-s", str(script)], check=True, capture_output=True)
    return time.perf_counter() - t


work = Path(tempfile.mkdtemp(prefix="rw-siril-bb-"))
(work / "lights").mkdir()
st = (astro_stack(31, 2048, 2048, seed=1) / 65535.0).astype(np.float32)
for k, f in enumerate(st):
    fits.writeto(work / "lights" / f"light_{k + 1:05d}.fit", f, overwrite=True)
siril(work, ["cd lights", "convert light -out=../seq"])
base = min(siril(work, ["cd seq"]) for _ in range(3))
res = {}
for op, cmd in [("plain mean", "stack light_ rej n -nonorm -out=mean"),
                ("median", "stack light_ med -nonorm -out=med"),
                ("sigma clip 3/3", "stack light_ rej s 3 3 -nonorm -out=sig")]:
    siril(work, ["cd seq", cmd])
    res[op] = min(siril(work, ["cd seq", cmd]) for _ in range(3)) - base


def best(f, reps=5):
    b = 1e9
    for _ in range(reps):
        t0 = time.perf_counter(); f(); b = min(b, time.perf_counter() - t0)
    return b


frames = list(st)
t_med = best(lambda: rw.median(frames, threads=args.threads))
t_sig = best(lambda: rw.clip_combine(frames, method="sigma", sigma=3, preset="siril", threads=args.threads))
print(f"Siril 1.2.1, 31 x 2048x2048 float32 FITS from the page cache, {args.threads} thread(s), startup subtracted")
print(f"  plain mean (no rejection): {res['plain mean']:5.2f} s   <- reads + plumbing floor")
for op, t_rw in (("median", t_med), ("sigma clip 3/3", t_sig)):
    est = res["plain mean"] + t_rw
    print(f"  {op:15s} Siril {res[op]:5.2f} s; rankwise kernel {t_rw:5.3f} s; estimated with rankwise {est:5.2f} s "
          f"({res[op] / est:.1f}x)")
