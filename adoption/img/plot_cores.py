"""1 core vs all 4 cores: end-to-end speedup per project (adoption/README.md, "All cores")."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path

for f in fm.findSystemFonts():
    if "Inter" in f:
        fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Inter"
ONE, ALL = "#257de0", "#f47230"
rows = [  # label, 1 core, 4 cores, how the 4 cores are used
    ("ccdproc · median combine", 14.2, 15.1, "rankwise threads; ccdproc is serial"),
    ("ccdproc · sigma-clip recipe", 2.5, 2.6, "rankwise threads; ccdproc is serial"),
    ("librosa · HPSS", 8.7, 9.6, "rankwise threads; librosa is serial"),
    ("ImageMagick · median, PPM", 10.1, 4.6, "both OpenMP"),
    ("ImageMagick · median, PNG", 4.4, 2.1, "both OpenMP"),
    ("odc-algo · percentiles", 8.6, 8.2, "both under dask"),
    ("xclim · ensemble_percentiles", 26.2, 4.3, "both under dask"),
    ("rio-tiler · median tile", 3.4, 1.7, "4 concurrent requests"),
    ("libvips · bandrank, uchar", 19.5, 16.3, "both libvips threads"),
    ("FFmpeg · tmedian r=2, H.264", 2.6, 3.0, "both FFmpeg threads"),
    ("FFmpeg · tmedian r=2, raw", 9.3, 7.1, "both FFmpeg threads"),
    ("Siril · sigma clip (est.)", 2.3, 2.2, "both threaded"),
    ("polars · horizontal median", 36, 119, "rankwise threads; polars op is serial"),
    ("image-js · medianFilter 7×7 RGB", 96, 218, "rankwise threads; JS is serial"),
]
fig, ax = plt.subplots(figsize=(9.5, 6.4), dpi=200)
fig.patch.set_facecolor("#ffffff"); ax.set_facecolor("#ffffff")
y = list(range(len(rows)))[::-1]
for yi, (label, a, b, how) in zip(y, rows):
    ax.plot([a, b], [yi, yi], color="#c8c8c8", linewidth=2, zorder=1, solid_capstyle="round")
    ax.scatter([a], [yi], s=46, color=ONE, zorder=3, edgecolors="#ffffff", linewidths=1.5)
    ax.scatter([b], [yi], s=46, color=ALL, zorder=3, edgecolors="#ffffff", linewidths=1.5)
    ax.text(max(a, b) * 1.18, yi, f"{a:g}× → {b:g}×   {how}", va="center", fontsize=8, color="#666666")
ax.set_xscale("log"); ax.set_xlim(1, 5000)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=9, color="#191919")
ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
ax.set_xticklabels(["1×", "2×", "5×", "10×", "20×", "50×", "100×", "200×"], fontsize=8.5, color="#666666")
ax.grid(axis="x", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", color="#cccccc")
h = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=7) for c in (ONE, ALL)]
ax.legend(h, ["1 core", "4 cores"], ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 0.985), fontsize=9)
fig.text(0.01, 0.975, "End-to-end speedup with rankwise: one core vs all four", fontsize=12.5, weight="semibold", color="#191919")
fig.text(0.01, 0.948, "Where the project already uses every core, the gap narrows; where it is serial, it widens until other work dominates.",
         fontsize=8.5, color="#666666")
fig.tight_layout(rect=(0, 0, 1, 0.955))
out = Path(__file__).with_name("cores.png"); fig.savefig(out, facecolor="#ffffff"); print(out)
