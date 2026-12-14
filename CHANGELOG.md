# Changelog

## Unreleased

* **Deep stacks: up to 65,535 frames** (was 512), on every ISA and for every operation. On
  AVX-512, stacks past 768 frames (where the buffer outgrows L1) sort with a register-blocked
  bitonic network: chunks of 32 sort in registers, then each merge stage's layers are split
  evenly into passes of at most four, and a pass of `r` layers loads groups of 2^r wires (8 or
  16), runs its layers on them in registers and stores them back, so the buffer is read once
  per three or four layers instead of twice per comparator. Rank pruning works per group;
  selecting only the minimum (or, at a power of two, the maximum) keeps the hybrid network,
  whose pruned form is a tournament.
* Memory at depth: the network cache is capped at 64 MiB (a 65,535-frame network is 27 MB;
  rank sets varied in a loop grew it to gigabytes), quantile tables per count of valid
  values are built only up to 8 MiB and computed per lane beyond, and `Staging::Skew` uses a
  tile from 96 frames (its read-ahead ring grows as n²).
* PixInsight's Sn counts the distance between equal infinities as +inf (it could return
  −inf, a negative scale, when the stack held repeated infinities and `mask_infinite=False`).
* Staging tiles are no larger than the row they stage (inputs that collapse into many short
  rows each allocated and cleared a full tile).
* PixInsight's winsorized preset computes Sn in O(n log n) (was O(n²)).
* JavaScript: `maxFrames` is 65,535. The native backend reads an array split along its first
  axis as one region, so stacks deeper than its 8,190-array limit per call go in as one array
  with a `shape` (frame lists stay under that limit).
* The deep network is safe code like the rest of the kernels: its passes and the interpreted
  networks past 512 wires mask each wire to the power-of-two buffer, which lets the compiler
  drop the bounds checks.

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
