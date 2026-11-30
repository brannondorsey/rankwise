# Who would gain most: how often each affected operation is called

This study asks how much real usage sits behind each PoC (see [README.md](README.md)). That
means finding who calls the operation, how often per run, and what each call costs before and
after rankwise.

**Sources.** All data is from 2026-11-30.

* **GitHub code search** gives file counts for each call pattern. These are approximate and
  exclude forks.
* **A sample of up to 300 hits per query** (2,471 repositories) gives distinct repositories,
  stars, last push, and whether the call sits in a loop.
* **The libraries' own code** shows the internal call graph.
* **Download counts** come from pypistats, npm and crates.io.
* **JWST's CRDS parameter files** show the production jump-step settings.

Scripts are in [`usage/`](usage); raw counts are in [`results/usage/`](results/usage).

<img src="img/reach.png" alt="Files on GitHub calling each operation against its end-to-end speedup" width="100%">

## Most to gain

1. **librosa HPSS.**
   * **Breadth.** About 16,600 files call `effects.hpss`, `decompose.hpss`, `effects.harmonic`
     or `effects.percussive`. That is roughly 6% of the files that import librosa (11.4 M
     downloads a month). The 1,200-file sample covered 610 repositories, 255 of them pushed this
     year.
   * **Depth.** Each call runs two 31-wide median filters over the whole spectrogram, at 42 ms
     per second of audio. That is 2.5 s per minute of audio, 85% of `effects.hpss`.
     * 12% of the files call both `harmonic` and `percussive`, which runs the full HPSS twice.
     * polymath (1.6k★) calls `hpss` twice per track and runs over whole music libraries.
   * **Typical callers.** Users run it per track over libraries and datasets: music-library
     tools, audio-reactive video (stable-diffusion-videos, lucid-sonic-dreams) and dubbing
     pipelines.
   * **Gain.** 8.7× end to end, bit-identical. An hour of audio drops from 151 s of median
     filtering to 4 s.
   * **Change.** One function (`decompose.hpss`).
   * **Verdict.** This is the largest reach × gain of any project-level candidate.

2. **odc-algo percentiles (Digital Earth Australia, Africa and Pacific).**
   * **Breadth.** Only 25 files and 13 repositories. But those include the national programmes'
     production configs:
     * `dea-config` runs `fc-percentiles` and `tcw-percentiles`.
     * `digitalearthafrica/config` runs `fc_percentiles`.
     * Digital Earth Pacific, dea-intertidal and AusEFlux also call it.
   * **Depth.** Every tile of every year of a continental product runs
     `xr_quantile_bands([0.1, 0.5, 0.9])` per band. odc-algo re-sorts the whole time stack once
     per quantile.
   * **Gain.**
     * 9× as a drop-in for `np_percentile`.
     * **29.5×** (32 s → 1.1 s per 2048² tile, 40 scenes × 3 bands) if one rankwise call
       computes all three quantiles. Identical output.
     * 8× under dask on all cores.
   * **Verdict.** Few callers, but the most compute per caller. The question is how much of their
     runs is spent here rather than in S3 reads.

3. **Small median filters in scipy and scikit-image.** No single project, but the biggest
   audience.
   * **Breadth.**
     * 22,000 files call `scipy.ndimage.median_filter`.
     * `skimage.filters.median` (≈1.0–1.4k files) defaults to it.
     * So do `threshold_local(method="median")`, ccdproc's `cosmicray_median` and librosa.
   * **Gain.** 19–51× for 3×3 to 7×7 windows on 12 MP images, identical output
     (`python/scipy_median_filter.py`).
   * **Who would adopt.** SciPy will not take the dependency. The realistic path is a drop-in
     `rankwise.ndimage.median_filter` that rankwise ships, offered to scikit-image as an
     optional fast path.

4. **ccdproc.**
   * **Breadth.** Narrow but central. `combine`/`Combiner` appear in about a third of the files
     that import ccdproc (247 + 181 of 746). The median recipe is the more common one: 213
     files against 161 for average.
   * **Depth.** One call per master frame, typically 5–20 a night per instrument. Each takes
     40–50 s for 20 × 16 MP frames; the median recipe drops to 3–4 s.
   * **Typical callers.** indi-allsky (491★) builds dark libraries this way on Raspberry Pis, but
     it uses the sigma-clip average recipe, which only gains 2.5×. Observatory pipelines (SOAR
     Goodman, ASPIRED, astropop) and the astropy CCD guide also call it.
   * **Verdict.** Minutes per night per user: valuable, but small in aggregate.

**Lower in aggregate gain:**

* **ImageMagick `-evaluate-sequence median`.** 344 files. That is about 10% of all
  `-evaluate-sequence` uses, as one-off photo stacks. The `EVALUATE_MEDIAN` hits are mostly PHP
  stubs.
* **FFmpeg `tmedian`.** Real products use it in their filter graphs: HeyGen's hyperframes fills
  masked regions with it, and Toonflow builds clean backgrounds with `tmedian=radius=4`. But
  only about 300 files call it, and FFmpeg won't take the dependency.
* **xclim.**
  * `ensemble_percentiles` appears in 28% of xclim-importing files and `percentile_doy` in 15%
    (xscen, xhydro, icclim, Finch services).
  * Gains are 24× on NumPy but about 4× under dask, which is how big ensembles run.
  * `percentile_doy` needs the frame-list rewrite to get 6–7.5×.
* **polars.**
  * `list.median()` appears in 1,210 files and `arr.median()` in 145. Both together are 0.3% of
    polars importers.
  * Horizontal median (`concat_list(...).list.median()`) appears in 139 files, e.g. PayPal's
    gators row statistics.
  * 7–119× on the operation.
* **JWST (stcal).**
  * It runs on every exposure (547 files call `Detector1Pipeline`).
  * CRDS context `jwst_1623.pmap` enables snowball flagging for NIRCam and NIRSpec (29 of 61
    NIRISS files) and shower flagging for some MIRI modes. That path dominates the step.
  * Real gain is about 4%.
* **rio-tiler median mosaics.** 21 files, about 1% of rio-tiler users. It is opt-in
  (`pixel_selection=median`).
* **Small or no audience.**
  * imageproc `median_filter`: 123 files, 3% of `use imageproc`.
  * image-js `medianFilter`: 17 files.
  * libvips `bandrank`: almost all hits are bindings and changelogs.
  * Siril: about 2× only.

## How often the operation runs inside each library

| Library | Operation | Public APIs that reach it | Calls per run | Share of library users calling it (GitHub files) |
|---|---|---|---|---|
| librosa | 2 × `scipy.ndimage.median_filter` | `decompose.hpss`, `effects.hpss` / `harmonic` / `percussive` (each computes both filters) | 1–2 per track | ~6% |
| odc-algo | `np.sort` of the time stack | `xr_quantile`, `xr_quantile_bands` → odc-stats `fc-`, `tcw-`, `cloud_proba-percentiles` | 1 per quantile × band × tile × year | 8% |
| scipy / skimage | `ndimage.median_filter` | `skimage.filters.median` (default), `threshold_local(method="median")`, TV-L1 optical flow, ccdproc `cosmicray_median` | 1 per image or frame | 3.7% of `scipy.ndimage` files |
| ccdproc | `nanmedian` + MAD, or `sigma_clip` | `combine()`, `Combiner.median_combine` / `sigma_clipping` | 1 per master frame per memory tile | ~33% |
| xclim | `calc_perc` (full sort) | `percentile_doy`, `ensemble_percentiles`; bootstrapped indices recompute `percentile_doy` once per base year | 1 per threshold or ensemble statistic per dask chunk | 28% / 15% |
| rio-tiler | `numpy.ma.median` | `MedianMethod` behind TiTiler's `pixel_selection=median` (computed twice per tile) | 2 per tile request | ~1% |
| stcal | `nanmedian` of first differences | jump step in `calwebb_detector1` (JWST) and Roman | 1 per row per pass, every exposure | 547 files call the pipeline |
| ImageMagick | per-pixel `qsort` of 512-byte structs | `-evaluate-sequence median`, `MagickEvaluateImages`, Imagick `evaluateImages(EVALUATE_MEDIAN)` | 1 per pixel | ~10% of `-evaluate-sequence` uses |
| FFmpeg | per-pixel `AV_QSORT` | `tmedian`, `xmedian` filters | 1 per pixel per frame | ~300 files |
| polars | per-row Series + quickselect | `list.median`, `arr.median` (no `median_horizontal`) | 1 per row | 0.3% |
