# Changelog

## Unreleased

* **Moving windows.** `rolling(a, window, func=...)` with xarray's `rolling` semantics (trailing
  or centered windows, `min_count` as `min_periods`, `step`): frames past either end and NaN are
  skipped, so results equal `np.nanmedian` (and friends) over the NaN-padded
  `sliding_window_view`, value and dtype (uint8/uint16 promoted to float32, as xarray does).
  Median, quantiles (13 methods), min, max, ptp, ranks, IQR, MAD and every rejection method.
  Each lane keeps its window sorted and moves it with one branch-free delete-and-insert pass
  instead of a sort. Rust: `Rolling`, `reduce_rolling_raw`,
  `rolling_frames`; C: `rw_rolling_median_f32`, `rw_rolling_quantile_f32`. Safe code like the
  rest of the engine: windows stage frames through `InRows` and write through per-window
  `OutRow` views; Miri runs them in CI.
* **Grouped reductions.** `groupby_reduce(a, labels, func=...)` runs any reduction on each
  group of frames (views, no copies; one call per group) and returns `(result, groups)`;
  arg-variants report indices along the original axis. Rust: `reduce_groups_raw` and
  `group_frames` run all groups on one set of workers; C: `rw_group_median_f32`.
* **Fix:** `mad` of a slice whose median is infinite (so a deviation is `inf − inf`, NaN) could
  give inf; SciPy gives NaN.
* **Fix:** IQR of uint16 data widened to float32 (normalization in Rust, and `rolling`'s
  float32 promotion) interpolated and scaled in float64; it now follows float32, as quantiles
  and MAD already did, so `rolling(u16, func="iqr")` equals SciPy on the float32 windows.

## 0.2.0 (2026-12-09)

### Performance (since the first 0.1.0 draft)

* **Sigma clipping.** astropy-convention clipping takes its spread from anchored partial
  sums built once per block: each pass costs a few gathers instead of two masked passes over
  the stack. A lane takes two-pass sums once its kept range has dropped the median the sums
  are anchored at (where they would cancel) or has two values left (σ = 1 then puts the
  bounds exactly on them, so σ must round like astropy's). `cenfunc="mean"` still divides
  the range's sum once. Centers, end scans and the final re-application gather every lane
  at once instead of walking lanes in scalar code; f64 statistics run both halves of a
  block as one instruction stream; one division per pass. Siril's convention keeps its
  exact float32 arithmetic.
* **Every reduction.** The per-frame load loops no longer branch on the missing-value mode
  and normalization (a jump table per frame); the mode is resolved once per block. Direct
  reads prefetch 512 bytes ahead in every frame (skewed reads do not). Medians, ranks and
  order-statistic quantiles in the data's own dtype are stored as vectors, and `nanmedian`
  gathers each lane's middle ranks at once.
* **Build.** The clip kernel is its own function per vector type, compiled only for the
  (data, statistics) dtype pairs that can occur: a release build takes half as long.
* Outputs are bit-identical to before in a differential of 47,952 output hashes (every op,
  dtype, data kind, layout and ISA). Against astropy's own `sigma_clip` (3,740 randomized
  cases: 2 to 98 frames, σ = 1 to 3, both centers), the masks differ only on tie-heavy
  float64 data, where values sit exactly on a bound: 1,290 of 15.3 M pixels, against
  2,986 before. Continuous data, float32 and uint16 match everywhere.

First full release of the production library, rebuilt from the `lanestat-proto` prototype,
including the first JavaScript release on npm.

* **Core.** One generic kernel compiled for AVX-512, AVX2, NEON and a portable fallback,
  chosen at runtime (`RANKWISE_ISA` overrides). Rank-pruned Batcher networks,
  register-resident up to 32 frames, hybrid beyond; up to 512 frames. `Isa` is
  `#[non_exhaustive]`, so new instruction sets can arrive in minor releases.
* **Statistics.** `select_ranks`; median and the 13 NumPy quantile methods, with NumPy's
  arithmetic for every form of `q` and for `out=`; min/max/ptp; argmin/argmax/argmedian and
  `argselect`; trimmed mean, IQR and MAD with SciPy's definitions (`nan_policy` and
  `keepdims` included); NaN-aware variants for floats and `nodata` for uint16.
* **Rejection.** Sigma, MAD, median-sigma, winsorized and percentile clipping with low/high
  reject counts and an optional rejection map; astropy-identical decisions by default;
  Siril and PixInsight presets; per-frame normalization and weights in the same pass.
* **Inputs.** float32, float64 and uint16 (uint8 widened), any axis of a strided array or a
  list of frames, no whole-array copies; deep stacks and non-unit strides read through an
  in-cache tile; 8–47 frames that start in the same cache set (power-of-two frame strides)
  read skewed, a few cache lines apart per group of 8; full blocks start vector-aligned
  however the frames are aligned.
* **Bindings.** Rust crate (`ndarray` and `rayon` features), C ABI with a cbindgen header
  (enum-valued arguments are validated: out-of-range values return `RW_ERR_PARAM`), and an
  abi3 Python wheel that releases the GIL and runs on NumPy 1.24 and later (bit-identity is
  checked against the pinned NumPy 2.5.3).
* **JavaScript.** The `@rankwise-js/rankwise` npm package for Node, Bun, Deno and browsers: the Python
  package's API on TypedArrays, with two backends behind it. Natively, a Node-API addon
  (napi-rs) works on the caller's arrays in place, with AVX-512/AVX2/NEON and `threads`. It
  ships as one optional dependency per platform with `os`/`cpu`/`libc`, so package managers
  install only the matching one, and every region a call touches is bounds-checked.
  Everywhere else, WebAssembly: a simd128 backend in the core (x86's `minps` semantics on every
  host) and a portable build. The Node entry loads the addon and falls back to WebAssembly,
  saying why; browsers resolve a WebAssembly-only entry. `rw.backend`, `RANKWISE_BACKEND` and
  `init({ backend })` expose and override the choice. Identical to NumPy, SciPy and astropy on
  every backend in Node, Bun, Deno and Chromium; the install flow is tested against a local npm
  registry. Examples for Node, Bun, worker threads and the browser.
* **Memory safety.** The kernels are safe Rust: vectors carry a zero-sized proof of CPU
  support, so SIMD operations are safe methods, and buffers are slices. `unsafe` is confined
  to intrinsic wrappers, the rank gathers (indices clamped into the buffer),
  `#[target_feature]` entry, the lane view of vector slices and one module for caller memory
  (row views that bounds-check before every access, handed to threads one disjoint unit at a
  time); 403 `unsafe` keywords became 61. Every write the engine makes to caller memory goes
  through one bounds-checked function, and `reduce_frames` builds its row views from borrowed
  slices without `unsafe`. `Sample` is sealed, so no type can claim another dtype (a one-byte
  `Sample` with `DTYPE = F64` would make safe code read out of bounds). Misaligned frames are
  staged rather than read in place. `rw_status_string` takes an `int32_t`, so an out-of-range
  code is no longer undefined. An `out=` that shares memory with the input (or with itself)
  is computed through a temporary in Python, and refused by the JavaScript and C entry
  points, instead of racing with the threads reading it. The Python extension takes the
  arrays themselves, not addresses: it reads each array's memory from NumPy's own
  `ndarray.__array_struct__` and checks every frame, output and rejection-map layout against
  it (in bounds, outputs writeable, no write overlapping a read, another write or itself)
  before any kernel runs.
* **Verification.** 1,207-test conformance suite against NumPy 2.5.3, SciPy 1.18.1 and
  astropy 8.0.2 on every ISA; exhaustive 0-1 principle tests; black-box checks against
  Siril 1.2.1; real-data checks on CCD calibration frames against astropy, ccdproc and Siril,
  real Landsat scenes and real NOAA GEFS forecasts.
  Miri runs in CI on the portable ISA and on AVX2 (`rankwise/tests/miri.rs`): misaligned
  frames and outputs, direct, skewed and staged reads, interleaved frames (forwards and
  reversed), strided and reversed outputs and rejection maps, rank gathers, several rows on two
  threads, each against an independent reference; Miri checks every access for bounds,
  alignment and provenance and detects data races.

Differences from the prototype: NaN-safe everywhere (no panics, no `unwrap` on NaN),
quantiles exact at fractional ranks, sigma-clip bounds in float64, no thread pool built per
call (single-threaded calls start none; `threads=` runs on rayon's global pool in the Python
wheel, capped at its size, scoped threads in Rust without `rayon` and in C), separate low/high
reject counts, `rw_*` symbols.
