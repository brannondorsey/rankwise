"""Chart of the headline end-to-end speedup per project, in ranking order (adoption/README.md)."""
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
rows = [  # rank, label, lang, speedup, note
    (1, "ccdproc · median combine", "Python", 14.2, ""),
    (2, "librosa · HPSS", "Python", 8.7, ""),
    (3, "ImageMagick · -evaluate-sequence median", "C", 10.1, "1 thread"),
    (4, "odc-algo · percentile composite", "Python", 8.6, ""),
    (5, "rio-tiler · median mosaic tile", "Python", 3.4, "local COGs"),
    (6, "xclim · ensemble_percentiles", "Python", 23.7, ""),
    (7, "libvips · bandrank", "C", 19.5, ""),
    (8, "image-js · medianFilter 3×3", "JS", 28, "WASM 15×"),
    (9, "imageproc · median_filter 3×3", "Rust", 18.5, ""),
    (10, "polars · horizontal median", "Rust", 36, ""),
    (11, "GDAL · median pixel function", "C", 3.8, "estimated"),
    (12, "FFmpeg · tmedian (with H.264 decode)", "C", 2.6, ""),
    (13, "stcal · JWST jump step", "Python", 1.04, "production config"),
    (14, "ndarray-stats · quantile_axis", "Rust", 52, "no known consumer"),
    (15, "Siril · sigma-clip stacking", "C", 2.3, "estimated"),
    (16, "Observable Plot · rolling median", "JS", 167, "chart-scale: ms"),
    (17, "sharp · .median(3)", "JS", 9.5, ""),
    (18, "danfo.js · median(axis=1)", "JS", 0.95, ""),
    (19, "astra_lite · median of 5", "Rust", 0.62, "slower"),
]
fig, ax = plt.subplots(figsize=(9, 7.2), dpi=200)
fig.patch.set_facecolor("#ffffff")
ax.set_facecolor("#ffffff")
y = list(range(len(rows)))[::-1]
for yi, (rank, label, lang, s, note) in zip(y, rows):
    ax.barh(yi, s - 1 if s >= 1 else s - 1, left=1, height=0.62, color=LANG[lang], linewidth=0)
    txt = f"{s:g}×" + (f"  {note}" if note else "")
    xpos = max(s, 1) * 1.08
    ax.text(xpos, yi, txt, va="center", ha="left", fontsize=8.5, color="#191919" if not note else "#666666")
ax.set_xscale("log")
ax.set_xlim(0.5, 2500)
ax.axvline(1, color="#999999", linewidth=1)
ax.set_yticks(y)
ax.set_yticklabels([f"{r[0]}. {r[1]}" for r in rows], fontsize=9, color="#191919")
ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100])
ax.set_xticklabels(["0.5×", "1×", "2×", "5×", "10×", "20×", "50×", "100×"], fontsize=8.5, color="#666666")
ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", color="#cccccc")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in LANG.values()]
ax.legend(handles, LANG.keys(), ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 0.985), fontsize=9, handlelength=1.2, columnspacing=1.2)
fig.text(0.01, 0.975, "End-to-end speedup with rankwise, one core, in ranking order", fontsize=12.5, weight="semibold", color="#191919")
fig.text(0.01, 0.948, "Ranked by impact, ease and merge odds, not by speedup. Outputs identical where checked; GDAL and Siril are estimates.",
         fontsize=8.5, color="#666666")
fig.tight_layout(rect=(0, 0, 1, 0.955))
out = Path(__file__).with_name("speedups.png")
fig.savefig(out, facecolor="#ffffff")
print(out)
