"""Reach (GitHub files calling the operation) vs end-to-end speedup, one core."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path

for f in fm.findSystemFonts():
    if "Inter" in f:
        fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Inter"
LANG = {"Python": "#257de0", "C": "#f47230", "Rust": "#00b894", "JS": "#f2a600"}
pts = [  # label, files on GitHub calling the op, end-to-end speedup (1 core), language, label offset
    ("scipy/skimage small median filters", 22080, 25, "Python", (8, -4)),
    ("librosa HPSS", 16580, 8.7, "Python", (8, -4)),
    ("polars list/arr median", 1355, 7, "Rust", (8, -4)),
    ("JWST jump step (stcal)", 547, 1.04, "Python", (8, -4)),
    ("ccdproc combine (median)", 428, 14, "Python", (8, 2)),
    ("ImageMagick median stack", 344, 10, "C", (8, -10)),
    ("FFmpeg tmedian", 300, 2.6, "C", (8, -4)),
    ("Siril rejection stacking", 237, 2.2, "C", (8, -4)),
    ("xclim ensemble_percentiles", 217, 24, "Python", (8, 2)),
    ("imageproc median_filter", 123, 18, "Rust", (8, -10)),
    ("odc-algo percentiles", 25, 29.5, "Python", (8, -4)),
    ("rio-tiler median mosaic", 21, 2.4, "Python", (8, -4)),
    ("image-js medianFilter", 17, 28, "JS", (8, -12)),
]
fig, ax = plt.subplots(figsize=(9, 6.2), dpi=200)
fig.patch.set_facecolor("#ffffff"); ax.set_facecolor("#ffffff")
for label, n, s, lang, off in pts:
    ax.scatter([n], [s], s=70, color=LANG[lang], edgecolors="#ffffff", linewidths=2, zorder=3)
    ax.annotate(label, (n, s), xytext=off, textcoords="offset points", fontsize=8.5, color="#191919", va="center")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(10, 200000); ax.set_ylim(0.8, 60)
ax.set_xticks([10, 100, 1000, 10000, 100000]); ax.set_xticklabels(["10", "100", "1k", "10k", "100k"], fontsize=8.5, color="#666666")
ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1×", "2×", "5×", "10×", "20×", "50×"], fontsize=8.5, color="#666666")
ax.set_xlabel("Files on GitHub calling the operation (code search)", fontsize=9, color="#666666")
ax.set_ylabel("End-to-end speedup, one core", fontsize=9, color="#666666")
ax.grid(color="#eeeeee", linewidth=0.8); ax.set_axisbelow(True)
for sname in ("top", "right"):
    ax.spines[sname].set_visible(False)
for sname in ("left", "bottom"):
    ax.spines[sname].set_color("#cccccc")
h = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=7) for c in LANG.values()]
ax.legend(h, LANG.keys(), ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 0.99), fontsize=9)
fig.text(0.01, 0.975, "Reach and gain: who calls each operation, and how much faster it gets", fontsize=12.5, weight="semibold", color="#191919")
fig.text(0.01, 0.948, "Up and to the right gains most. odc-algo is few repos but continental production runs; JWST's 1.04× is the production config.",
         fontsize=8.5, color="#666666")
fig.tight_layout(rect=(0, 0, 1, 0.955))
out = Path(__file__).with_name("reach.png"); fig.savefig(out, facecolor="#ffffff"); print(out)
