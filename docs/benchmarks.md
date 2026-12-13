# Benchmarks

Every number here comes from the scripts in [`bench/`](../bench) and the JSON they wrote to [`bench/results/`](../bench/results). Regenerate this page with `python bench/report.py` and the charts with `python bench/figures.py`.

## Method

* **Machine:** Intel(R) Xeon(R) Processor @ 2.10GHz, 4 vCPUs (cloud VM, KVM), ISAs available: avx512, avx2, scalar.
* **One core for every tool.** Scripts run under `taskset -c 1`, and thread pools are pinned with `OMP_NUM_THREADS`, `NUMBA_NUM_THREADS`, `RAYON_NUM_THREADS` and friends set to 1 before any import. rankwise runs with `threads=1`.
* **Same input for everyone.** Each tool gets the same array, already in RAM. Siril reads its own FITS files (from the page cache) and is marked as such.
* **Timing:** best of N runs after a warm-up. rankwise's sub-second runs, which this VM's noise affects most, keep their best over interleaved rounds spread across the measurement (the noise comes in bursts of seconds); other tools take the best of 3, or 2 or 1 for runs of tens of seconds.
* **Every result is checked**, not just timed: medians against `np.median`, quantiles against `np.quantile`/`np.nanquantile`, sigma clipping against astropy's mask.
* **Like for like.** NaN-aware tools are compared with rankwise's NaN-aware functions; ccdproc's `Combiner.sigma_clipping` does a single pass and is labeled so.
* The machine is a shared cloud VM; repeated runs vary by about ±15%.

## Astro stack: 31 × 2048 × 2048 float32

<picture><source media="(prefers-color-scheme: dark)" srcset="img/bench_astro_dark.png"><img alt="Astro stacking benchmark" src="img/bench_astro_light.png"></picture>

| Tool | Operation | Seconds | ns / pixel | vs rankwise AVX-512 | Check |
|---|---|---|---|---|---|
| rankwise · AVX-512 · f32 bounds | sigma-clipped mean | 0.141 | 33.7 | 1.0× | astropy kept counts identical on 100% of pixels |
| rankwise · AVX-512 | sigma-clipped mean | 0.175 | 41.8 | 1.2× | astropy kept counts identical on 100% of pixels |
| rankwise · AVX2 | sigma-clipped mean | 0.263 | 62.7 | 1.9× | astropy kept counts identical on 100% of pixels |
| rankwise · scalar | sigma-clipped mean | 0.748 | 178.4 | 5.3× | astropy kept counts identical on 100% of pixels |
| reducers 0.4 | sigma-clipped mean | 3.5 | 833.4 | 24.8× | mean differs from astropy's by up to 1.9% |
| imcombiners 0.1 | sigma-clipped mean | 4.01 | 955.5 | 28.4× | mean differs from astropy's by up to 1.9% |
| astropy 8.0 sigma_clip | sigma-clipped mean | 4.82 | 1148.4 | 34.1× | mean differs from astropy's by up to 0% |
| ccdproc 2.5 Combiner (1 pass) | sigma-clipped mean | 9.54 | 2274.4 | 67.6× | mean differs from astropy's by up to 49% |
| NumPy 2.5 nanmedian/nanstd loop | sigma-clipped mean | 36.1 | 8595.9 | 255.3× | astropy kept counts identical on 100% of pixels |
| rankwise · AVX-512 | median | 0.0716 | 17.1 | 1.0× | identical to np.median |
| rankwise · AVX2 | median | 0.0951 | 22.7 | 1.3× | identical to np.median |
| rankwise · scalar | median | 0.248 | 59.2 | 3.5× | identical to np.median |
| reducers 0.4 | median | 1.55 | 369.5 | 21.6× | identical to np.median |
| imcombiners 0.1 | median | 1.63 | 389.2 | 22.8× | identical to np.median |
| Bottleneck 1.6 | median | 2.21 | 527.9 | 30.9× | identical to np.median |
| NumPy 2.5 median | median | 2.98 | 710.5 | 41.6× | identical to np.median |
| ccdproc 2.5 Combiner | median | 8.2 | 1954.8 | 114.5× | identical to np.median |
| numbagg 0.9 (nanmedian) | median | 12.6 | 3010.2 | 176.3× | identical to np.median |
| Siril 1.2.1 (reads FITS) | median | 2.72 | 647.4 | — | own I/O |
| Siril 1.2.1 (reads FITS) | sigma-clipped mean | 3.44 | 821.0 | — | own I/O |

reducers and imcombiners clip differently from astropy (they do not re-apply the final bounds to values rejected earlier), so their means differ from astropy's on some pixels. ccdproc runs one pass. The f32-bounds row is rankwise's opt-in float32 center/spread/bounds mode.

## Stack depth sweep: 1024 × 1024 float32

<picture><source media="(prefers-color-scheme: dark)" srcset="img/bench_sweep_dark.png"><img alt="Depth sweep" src="img/bench_sweep_light.png"></picture>

| Frames | rankwise median | rankwise σ-clip | reducers median | imcombiners median | reducers σ-clip | imcombiners σ-clip | NumPy median | NumPy σ-clip | median speedup | σ-clip speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 2.2 | 12.9 | 92 | 83 | 187 | 187 | 139 | 775 | 37.4× | 14.4× |
| 15 | 4.0 | 19.7 | 205 | 198 | 438 | 471 | 287 | 2912 | 48.9× | 22.3× |
| 31 | 14.0 | 39.1 | 380 | 357 | 839 | 945 | 753 | 9024 | 25.5× | 21.5× |
| 63 | 40.2 | 84.9 | 638 | 674 | 1660 | 1905 | 1724 | 17874 | 15.9× | 19.6× |
| 127 | 94.5 | 220.8 | 1195 | 1198 | 3714 | 3768 | 3392 | 40359 | 12.6× | 16.8× |
| 255 | 230.8 | 508.6 | 2273 | 2314 | 8055 | 8626 | 6682 | 102177 | 9.9× | 15.8× |
| 511 | 614.6 | 1221.9 | 4454 | 5001 | 17453 | 18738 | 13882 | 205755 | 7.2× | 14.3× |

ns per output pixel, one core, AVX-512. Speedup is against the faster of reducers and imcombiners.

## Weather ensemble: p10 / p50 / p90 of 31 members, 721 × 1440

<picture><source media="(prefers-color-scheme: dark)" srcset="img/bench_ensemble_dark.png"><img alt="Ensemble quantile benchmark" src="img/bench_ensemble_light.png"></picture>

| Tool | Function | Seconds per lead time | ns / cell | Identical to NumPy |
|---|---|---|---|---|
| rankwise · AVX-512 | quantile | 0.017 | 16.4 | yes |
| rankwise · AVX2 | quantile | 0.0273 | 26.3 | yes |
| rankwise · scalar | quantile | 0.0834 | 80.3 | yes |
| NumPy 2.5 quantile | quantile | 1.25 | 1205.2 | yes |
| rankwise · AVX-512 | nanquantile | 0.0322 | 31.0 | yes |
| rankwise · AVX2 | nanquantile | 0.0539 | 51.9 | yes |
| rankwise · scalar | nanquantile | 0.0952 | 91.7 | yes |
| fastnanquantile 0.0.2 | nanquantile | 0.968 | 932.1 | no |
| numbagg 0.9 nanquantile | nanquantile | 5.66 | 5446.9 | no |
| NumPy 2.5 nanquantile | nanquantile | 54.9 | 52870.2 | yes |

Synthetic GEFS-shaped data (heavy-tailed members in kelvin); the nanquantile rows add 2% NaN. The p10/p50/p90 network keeps 162 of 186 comparators. numbagg and fastnanquantile interpolate differently from NumPy, so their results differ in the last bits.

## Real data: NOAA GEFS 2 m temperature

https://data.dynamical.org/noaa/gefs/forecast-35-day/latest.zarr init 2026-11-01T00, temperature_2m, CONUS, leads 0-240 h (CC BY 4.0); array 31 × 81 × 121 × 257 (members × leads × lat × lon).

| Tool | Seconds | ns / cell | Identical to np.quantile |
|---|---|---|---|
| rankwise · AVX-512 | 0.0296 | 11.8 | yes |
| rankwise · AVX2 | 0.0473 | 18.8 | yes |
| rankwise · portable | 0.116 | 45.9 | yes |
| fastnanquantile 0.0.2 | 2.24 | 888.7 | yes |
| NumPy 2.5 quantile | 2.85 | 1130.5 | yes |
| numbagg 0.9 nanquantile | 11 | 4375.4 | yes |

## Real data: Landsat composite, 90 uint16 scenes, 2048 × 2048, clouds as nodata

<img alt="Landsat 8/9 over Seattle and Tacoma: one cloudy scene, the median with clouds, and the median with clouds as nodata" src="img/landsat.jpg">

Landsat C2 L2 SR, WRS-2 046/027, 2023-01-04 to 2024-12-24, via Microsoft Planetary Computer (USGS, public domain). 65% of the red-band values are flagged by QA_PIXEL as cloud, cirrus or shadow and set to the fill value 0. rankwise reads the uint16 data with `nodata=0`; the baselines get float32 with NaN, converted once and not timed.

| Tool | Seconds | ns / pixel | Identical to np.nanmedian |
|---|---|---|---|
| rankwise · AVX-512 (uint16, nodata=0) | 0.211 | 50.3 | yes |
| rankwise · AVX2 (uint16, nodata=0) | 0.286 | 68.1 | yes |
| rankwise · portable (uint16, nodata=0) | 0.897 | 213.9 | yes |
| Bottleneck 1.6 nanmedian (float32) | 5.18 | 1234.3 | yes |
| numbagg 0.9 nanmedian (float32) | 22.5 | 5352.9 | yes |
| NumPy 2.5 nanmedian (float32) | 24.5 | 5832.1 | yes |

## End to end: read 31 FITS files, then stack

The same 31 float32 FITS files of 2048 × 2048 (the astro set), from the page cache. The Python pipelines read them with astropy.io.fits (memmap, byte-swapped) into one array, then reduce it; Siril reads them itself. Seconds:

| Tool | Operation | Read | Reduce | Total | vs rankwise |
|---|---|---|---|---|---|
| rankwise · AVX-512 | median | 0.124 | 0.0904 | 0.214 | 1.0× |
| reducers 0.4 | median | 0.124 | 1.49 | 1.61 | 7.5× |
| Siril 1.2.1 | median | own I/O | — | 2.72 | 12.7× |
| rankwise · AVX-512 | sigma-clipped mean | 0.124 | 0.162 | 0.286 | 1.0× |
| Siril 1.2.1 | sigma-clipped mean | own I/O | — | 3.44 | 12.1× |
| reducers 0.4 | sigma-clipped mean | 0.124 | 3.48 | 3.6 | 12.6× |

Reading takes 0.12 s, longer than rankwise's median itself, so end to end rankwise is 8× faster than reducers for the median and 13× for sigma clipping, rather than the kernel-only ratios above.

## Power-of-two strides

A contiguous stack of 2^k-byte frames puts every frame's current cache line in the same set; NumPy's 2 MiB pages keep that conflict in L2. rankwise reads 8–47 such frames skewed and 48 or more through its tile ([design](design.md#memory-layout-deep-stacks-and-the-power-of-two-stride)). rankwise AVX-512, ns per pixel, best of four interleaved rounds.

<picture><source media="(prefers-color-scheme: dark)" srcset="img/bench_stride_dark.png"><img alt="Time on power-of-two strides relative to padded frames, before and after skewed reads" src="img/bench_stride_light.png"></picture>

31 frames:

| Frame | Stride | Read path | Median | Sigma clip |
|---|---|---|---|---|
| 1024x1024 | exactly 2^k | skewed | 14.5 | 38.0 |
| 1024x1024 | +64 B | direct | 12.0 | 35.8 |
| 1024x1024 | +4096 B | direct | 10.9 | 34.5 |
| 2048x2048 | exactly 2^k | skewed | 17.6 | 39.8 |
| 2048x2048 | +64 B | direct | 13.2 | 35.5 |
| 2048x2048 | +4096 B | direct | 11.1 | 34.1 |
| 721x1440 | not 2^k | direct | 7.1 | 31.9 |
| 721x1440 | +64 B | direct | 6.6 | 30.3 |
| 721x1440 | +4096 B | direct | 7.3 | 31.8 |

1024 × 1024 frames by depth, exactly 2^k against +64 B:

| Frames | 2^k path | 2^k median | padded median | ratio | 2^k σ-clip | padded σ-clip | ratio |
|---|---|---|---|---|---|---|---|
| 8 | skewed | 2.3 | 1.8 | 1.29× | 13.4 | 12.3 | 1.09× |
| 16 | skewed | 4.5 | 3.5 | 1.27× | 20.2 | 18.5 | 1.09× |
| 24 | skewed | 9.3 | 7.3 | 1.28× | 29.0 | 27.1 | 1.07× |
| 31 | skewed | 14.0 | 11.5 | 1.22× | 38.6 | 35.4 | 1.09× |
| 40 | skewed | 21.4 | 18.7 | 1.14× | 58.6 | 49.5 | 1.18× |
| 47 | skewed | 27.2 | 23.1 | 1.17× | 63.1 | 56.8 | 1.11× |
| 63 | staged | 39.8 | 33.7 | 1.18× | 102.5 | 95.7 | 1.07× |

## Moving windows and groups: 1000 × 256 × 256 float32

<picture><source media="(prefers-color-scheme: dark)" srcset="img/bench_rolling_dark.png"><img alt="Moving-window benchmark" src="img/bench_rolling_light.png"></picture>

| Case | Tool | Seconds | ns / output | Identical |
|---|---|---|---|---|
| rolling w=7 | rankwise · AVX-512 | 0.294 | 4.49 | yes |
| rolling w=7 | rankwise · AVX2 | 0.362 | 5.52 | yes |
| rolling w=7 | rankwise · scalar | 0.772 | 11.78 | yes |
| rolling w=7 | bottleneck 1.6.0 move_median | 4.19 | 63.94 | yes |
| rolling w=7 | pandas 3.0.5 | 16.4 | 249.65 | no |
| rolling w=7 | NumPy windows + nanmedian | 21.7 | 331.58 | yes |
| rolling w=31 | rankwise · AVX-512 | 0.482 | 7.36 | yes |
| rolling w=31 | rankwise · AVX2 | 0.573 | 8.74 | yes |
| rolling w=31 | rankwise · scalar | 1.73 | 26.45 | yes |
| rolling w=31 | bottleneck 1.6.0 move_median | 5.7 | 87.04 | yes |
| rolling w=31 | pandas 3.0.5 | 23.4 | 356.79 | no |
| rolling w=31 | NumPy windows + nanmedian | 87.5 | 1335.09 | yes |
| rolling w=101 | rankwise · AVX-512 | 0.85 | 12.96 | yes |
| rolling w=101 | rankwise · AVX2 | 1.3 | 19.80 | yes |
| rolling w=101 | rankwise · scalar | 4.48 | 68.43 | yes |
| rolling w=101 | bottleneck 1.6.0 move_median | 6.13 | 93.53 | yes |
| rolling w=101 | pandas 3.0.5 | 31.4 | 479.19 | no |
| groupby | rankwise · AVX-512 | 0.0106 | 13.53 | yes |
| groupby | rankwise · AVX2 | 0.0169 | 21.50 | yes |
| groupby | rankwise · scalar | 0.0391 | 49.71 | yes |
| groupby | NumPy (loop over months) | 0.449 | 571.30 | yes |
| groupby | xarray 2026.9.0 groupby | 0.879 | 1117.12 | yes |

Trailing windows with `min_periods=1`; "identical" compares with `rw.rolling(x, w, min_count=1)`, which matches xarray's `rolling(...).median()`. pandas is timed on 4096 pixels and scaled; it computes in float64 and returns float64, hence "no". groupby: the median of each month over 30 years of monthly frames.

