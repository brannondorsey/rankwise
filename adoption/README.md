# Adoption PoCs: open-source projects rankwise can speed up

Each PoC runs a project's own code path (released package, or a source patch for C) with
and without rankwise, end to end where possible, and checks the outputs are identical.
One core, AVX-512 Xeon cloud VM (noisy, ±15%), 2026-11-29. "Identical" means bit-identical
output unless stated.

## Ranking

<img src="img/speedups.png" alt="End-to-end speedup per project in ranking order" width="100%">

Scores are 1–5. **Impact** is how much a real workload of that project gets faster
end to end (not how fast the kernel gets). **Ease** is the size of the change. **Merge** is how
likely the maintainers are to take it. All three assume rankwise is on PyPI, conda-forge,
crates.io and npm; today it is on none of them. No maintainer will take an unpublished
dependency, so publishing comes first.

| # | Project | Lang | What changes | End to end, before → after | Impact | Ease | Merge |
|---|---|---|---|---|---|---|---|
| 1 | [ccdproc](https://github.com/astropy/ccdproc) `combine` | Py | `median_combine` + MAD uncertainty, `sigma_clipping` mask | median: 53.4 → 3.8 s (**14×**); guide's sigma-clip recipe: 46.5 → 18.6 s (2.5×) | 4 | 5 | 3 |
| 2 | [librosa](https://github.com/librosa/librosa) `effects.hpss` | Py | the two `scipy.ndimage.median_filter` calls | 3 min of audio: 8.8 → 1.0 s (**8.7×**) | 4 | 5 | 2 |
| 3 | [ImageMagick](https://github.com/ImageMagick/ImageMagick) `-evaluate-sequence median` | C | median path of `EvaluateImages` (argmedian of channel sums) | 15 × 12 MP, PPM: 33.0 → 3.3 s (**10×**) on 1 thread, 10.5 → 2.3 s (4.6×) on 4; PNG: 4.4× / 2.1× | 4 | 4 | 2 |
| 4 | [odc-algo](https://github.com/opendatacube/odc-algo) `xr_quantile_bands` | Py | `np_percentile` → `quantile(method="nearest", nodata=)` on uint16 | 40 scenes × 3 bands × 2048²: 30.8 → 3.6 s (**8.6×**) | 3 | 5 | 3 |
| 5 | [rio-tiler](https://github.com/cogeotiff/rio-tiler) / TiTiler `MedianMethod` | Py | `numpy.ma.median` | 20-asset tile: 467 → 139 ms (**3.4×**); 2.4× against stock with its double computation fixed | 3 | 5 | 3 |
| 6 | [xclim](https://github.com/Ouranosinc/xclim) percentiles | Py | `calc_perc` | `ensemble_percentiles`: **24×**; `percentile_doy`: 1.5× (xarray reshaping dominates), **6.2×** with a frame-list rewrite; bootstrapped `tx90p`: 1.2× | 3 | 4 | 3 |
| 7 | [libvips](https://github.com/libvips/libvips) `bandrank` | C | insertion sort per pixel | 15 × 12 MP RGB: 8.9 → 0.45 s (**20×**), float 17× | 2 | 4 | 2 |
| 8 | [image-js](https://github.com/image-js/image-js) `medianFilter` | JS | per-pixel gather + quickselect | 12 MP: 28–96× native, 15–37× WebAssembly | 3 | 4 | 2 |
| 9 | [imageproc](https://github.com/image-rs/imageproc) `median_filter` | Rust | sliding histogram, for radius ≤ 3 | 12 MP: 3×3 **18×**, 5×5 11×, 7×7 4.5×; slower from 15×15 up | 2 | 4 | 2 |
| 10 | [polars](https://github.com/pola-rs/polars) `arr.median`, horizontal median | Rust | per-row Series + quickselect | 2M rows: `arr.median` 7–12×; `concat_list(...).list.median` 17–50× | 2 | 3 | 1 |
| 11 | [GDAL](https://github.com/OSGeo/gdal) `median` VRT pixel function | C | `std::vector` + `std::sort` per pixel | 31 × 2048²: 2.9 → ~0.8 s (**~3.8×**, estimated, not patched) | 2 | 3 | 1 |
| 12 | [FFmpeg](https://github.com/FFmpeg/FFmpeg) `tmedian` | C | `AV_QSORT` per pixel | 1080p raw: 5× (radius 1) to 31× (radius 7); with H.264 decode: 2.6–10.6× | 2 | 4 | 1 |
| 13 | [stcal](https://github.com/spacetelescope/stcal) (JWST jump step) | Py | nanmedian of first differences | 2048², 5–20 groups: 1.6–2.0×; with snowball/shower flagging on (production NIRCam/MIRI): **1.04×** | 2 | 5 | 2 |
| 14 | [ndarray-stats](https://github.com/rust-ndarray/ndarray-stats) `quantile_axis_skipnan_mut` | Rust | quickselect per lane | 17–74× (q90 within 1 ulp); no known hot-path consumer | 1 | 4 | 2 |
| 15 | [Siril](https://gitlab.com/free-astro/siril) stacking | C | rejection / median | ~1.8× median, ~2.3× sigma clip (estimated: reads and plumbing take 1.34 s of 2.5–3.5 s) | 2 | 2 | 1 |
| 16 | [Observable Plot](https://github.com/observablehq/plot) / [Arquero](https://github.com/uwdata/arquero) rolling median | JS | `d3.median` per window | 1M points: 35–167× native, 6–27× WebAssembly; but chart-scale data takes milliseconds | 1 | 4 | 1 |
| 17 | [sharp](https://github.com/lovell/sharp) `.median()` | JS | libvips rank filter | 12 MP: 3.6–9.5×; the change would belong in libvips (C) | 1 | 2 | 1 |
| 18 | [danfo.js](https://github.com/javascriptdata/danfojs) `median({axis: 1})` | JS | mathjs median per row | **1–2×**: copying the nested-array rows out costs as much as the median | 1 | 4 | 1 |
| 19 | [astra_lite](https://github.com/art-den/astra_lite) average-of-medians | Rust | hand-written `median5` | **0.62× (slower)**: the compiler already vectorizes the 5-input network | — | — | — |
| 20 | [reducers](https://crates.io/crates/reducers) / [imcombiners](https://github.com/ysbach/imcombiners) | Rust | their own SIMD kernels | 16–23× per `docs/benchmarks.md`; they compete with rankwise, so adoption is unlikely | 2 | 3 | 1 |

### What to pursue

See [USAGE.md](USAGE.md) for how often each operation is called on GitHub and inside each
library. By reach × gain the order is librosa, odc-algo, small scipy/scikit-image median
filters, then ccdproc.


1. **Publish rankwise** (wheels + conda-forge, crates.io, npm). Every row above depends on it.
2. **ccdproc**: a 14× faster median master frame and the same optional-accelerator pattern it
   already uses for Bottleneck. Open the PR as "use rankwise if installed".
3. **librosa HPSS** and **odc-algo**: small and self-contained, with 8–9× end to end. Offer them
   as optional fast paths.
4. **rio-tiler**: TiTiler users can register the `MosaicMethod` subclass today without any
   upstream change. Separately, `mosaic_reader` reads `pixel_selection.data` twice, so the median
   is computed twice. That is a dependency-free fix worth sending on its own.
5. **ImageMagick**: as an optional `--with-rankwise` delegate. This is the largest user base on
   the list, but the hardest merge.

### Patterns

* **Where it pays off.** It pays off where the median or quantile *is* the workload: stacking
  calibration frames, median compositing, separable or small 2-D median filters, and ensemble
  percentiles. Treating window offsets as frames turns any small median filter into a rankwise
  call (librosa, image-js, imageproc, libvips, sharp).
* **Where it doesn't.** It doesn't pay off when another step dominates (JWST's snowball/shower
  flagging, xclim's xarray reshaping and bootstrap machinery, Siril's I/O), when converting the
  data layout costs more than the median saves (danfo.js), or when a fixed, tiny n is already
  compiled into a vectorized network (astra_lite).
* **Large windows.** Histogram methods win from radius ≈ 7 (imageproc). A real patch should
  keep both and switch between them.

## All cores (4 vCPUs)

<img src="img/cores.png" alt="End-to-end speedup on one core and on all four cores" width="100%">

**Under full load, the kernel's speedup holds.** Running one copy per core at once
(`python/contention.sh`), rankwise's median, sigma clip and uint16 nodata median ran 0.95–1.14×
their single-copy time, which is within noise. NumPy's median slowed 1.08× and Bottleneck's
1.24×. This VM has a lot of memory bandwidth per core, though. The median of 31 frames streams
about 9 GB/s per core, so on a desktop with two DDR5 channels it would stop scaling at around
8 cores. That figure is a calculation, not a measurement.

**End to end, two things happen**, depending on whether the project already uses every core:

* **The project is serial** (ccdproc, librosa, polars `arr.median`, image-js). rankwise's
  `threads=` widens the kernel gap, but other serial work caps the end-to-end gain: FITS reads in
  ccdproc, the STFT in librosa. ccdproc median goes from 14× to 15×, librosa from 8.7× to 9.6×,
  and odc-algo on NumPy from 8.6× to 9.9×. When the median is all there is, the gain grows a lot:
  polars horizontal median goes from 36× to 119×, image-js from 96× to 218×.
* **The project already parallelizes** (OpenMP, dask, libvips/FFmpeg threads, a tile server).
  Both sides scale, so the ratio stays put or shrinks where the remaining work scales worse than
  the median did:
  * ImageMagick: 10× → 4.6× (PPM), 4.4× → 2.1× (PNG).
  * xclim `ensemble_percentiles` under dask: 26× → 4.3×. Dask's per-chunk overhead now
    dominates the rankwise side.
  * rio-tiler with 4 concurrent tile requests: 3.4× → 1.7× (1.4× against stock with the
    double computation fixed).
  * Holding up: odc-algo under dask 8.2×, libvips 16× (uchar) and 11× (float), FFmpeg 3–23×,
    Siril still about 2× (estimated).

**Effect on the ranking.** The order barely changes. ccdproc, librosa and odc-algo keep their
gains. ImageMagick (2–5× with OpenMP) and rio-tiler (1.4–1.7× under load) are smaller wins than
the single-core table suggests. xclim's ensemble gain falls to ~4× for dask users.

### C API gaps the PoCs ran into

* **Only float32 for selection.** There is no `rw_select_ranks_u16` or u8 variant, so FFmpeg
  and libvips widen every 8- and 16-bit row to float and narrow it back. The Rust core already
  has `select_ranks_frames::<u16>`.
* **No float64 entry points.** GDAL's pixel functions work in double.
* **No row stride.** FFmpeg and libvips make one call per row.
* **`rw_arg_f32` gives only the lower median.** ImageMagick needs rank n/2, so even N keeps
  the stock path.

## Reproduce

Data is synthetic (generated by each script) except where noted; each script prints
before/after times and the identity check.

| PoC | Command |
|---|---|
| ccdproc | `taskset -c 1 python adoption/python/ccdproc_combine.py --frames 20 --size 4096` |
| librosa | `taskset -c 1 python adoption/python/librosa_hpss.py` |
| odc-algo | `taskset -c 1 python adoption/python/odc_percentile.py` |
| rio-tiler | `taskset -c 1 python adoption/python/riotiler_median.py --assets 20` |
| xclim | `taskset -c 1 python adoption/python/xclim_percentiles.py --grid 50` |
| stcal | `taskset -c 1 python adoption/python/stcal_jump.py --size 2048 --ngroups 10 [--showers]` |
| ImageMagick | apply `c/imagemagick/evaluate-sequence-median-rankwise.patch`, configure with `CPPFLAGS=-I<rankwise.h dir> LIBS="<librankwise.a> -lpthread -ldl -lm"`, then `c/imagemagick/bench.sh BASE RW DIR` |
| FFmpeg | apply `c/ffmpeg/tmedian-rankwise.patch`, `--extra-cflags=-I... --extra-libs=<librankwise.a>`, then `c/ffmpeg/bench.sh BASE RW clip.mp4 clip.yuv` |
| libvips | apply `c/libvips/bandrank-rankwise.patch`, meson with `-Dc_args=-I... -Dcpp_link_args="-L... -lrankwise"`, then `c/libvips/bench.sh BASE_PREFIX RW_PREFIX DIR` |
| GDAL | `python adoption/c/gdal/vrt_median.py` (uses rasterio's bundled GDAL 3.12) |
| Siril | `python adoption/c/siril/blackbox.py` (needs `siril-cli`; black box, no Siril source read) |
| Rust | `cd adoption/rust && cargo build --release && ./target/release/{ndarray_stats,imageproc_median,average_of_medians}` |
| polars | `python adoption/rust/polars/probe.py` (polars' Rust kernels via its Python API; rankwise on a zero-copy view) |
| All cores | `RW_THREADS=4` on any Python PoC (rankwise `threads=`); `--chunks 512` (odc) / `--chunks 30` (xclim) for dask; `--concurrent 4` (rio-tiler); `VIPS_CONCURRENCY=4` (libvips); `c/ffmpeg/bench_threads.sh` (FFmpeg built with `--enable-pthreads`); `c/siril/blackbox.py --threads 4`; `python/contention.sh` (kernel under full load). Raw output: `results/allcores.txt` |
| JS | `node rankwise-js/scripts/build.mjs --all`, `cd adoption/js && npm install`, then `node {image-js-median,plot-window-median,arquero-rolling-median,danfo-median,sharp-median}.mjs` (`RANKWISE_BACKEND=wasm` for WebAssembly) |

The single-thread FFmpeg builds were configured with `--disable-autodetect`, which also turns
off threading; the all-cores builds add `--enable-pthreads`. The Rust PoCs build rankwise without fat LTO,
and the JS addon was built with `--dev`. Both are a few percent slower than a release build.
