# Conformance

"Identical" means the same dtype, the same shape and equal values under IEEE equality, with
NaN equal to NaN and ±0 equal. The suite in [`conformance/`](../conformance) checks this on
every ISA the CPU supports (forced one at a time), against pinned references:
NumPy 2.5.3, SciPy 1.18.1 and astropy 8.0.2 (`conformance/requirements.txt`).

```bash
pip install -r conformance/requirements.txt
maturin build --release -m rankwise-py/Cargo.toml -o dist && pip install --find-links dist rankwise
python -m pytest conformance -q          # 1,178 tests, about a minute
```

## What is checked

| rankwise | Reference | Bar | Status |
|---|---|---|---|
| `median`, `nanmedian` | `np.median`, `np.nanmedian` | identical | ✅ |
| `quantile`, `nanquantile`, `percentile`, `nanpercentile`, all 13 methods | the same NumPy call, same form of `q`, same `out` | identical | ✅ |
| `quantile(..., weights=w)` and the `nan` / percentile variants, `weighted_median` | NumPy's `weights=` with `method="inverted_cdf"`: per-frame and per-value weights, every form of `q`, any axis | identical (ties: integer weights, see below) | ✅ |
| `min`, `max`, `nanmin`, `nanmax`, `ptp` | NumPy | identical | ✅ |
| `argmin`, `argmax`, `nanargmin`, `nanargmax` | NumPy (first occurrence; first NaN wins) | identical; all-NaN gives −1 + warning (`strict=True` raises) | ✅ |
| `argmedian`, `argselect` | `np.argsort(a, axis, kind="stable")` at the rank(s) | identical | ✅ |
| `select_ranks` | `np.sort(a, axis)[ranks]` | identical | ✅ |
| `iqr`, `mad` | `scipy.stats.iqr`, `scipy.stats.median_abs_deviation` | identical (propagate and omit) | ✅ |
| `trimmed_mean` | `scipy.stats.trim_mean` (propagate and omit) | within 1 ulp of an exact float64 reference | ✅ |
| `sigma_clip_mean` (std and mad_std, median and mean center) | `astropy.stats.sigma_clip(..., axis=...)` | identical masks and kept counts; mean within 1 ulp of float64 | ✅ |
| Siril presets | `siril-cli` 1.2.1 | identical reject maps where definitions allow | see [presets](presets.md) |
| C ABI | the Python package on the same data | identical | ✅ |

The matrix: every stack depth 1–17 plus 31–33, 63–65, 127–129, 255, 256, 511 and 512; pixel
counts that leave partial vectors (1, 7, 15, 16, 17, 33, 1001); float32, float64 and uint16
(uint8 is widened); frame lists, memory-mapped files, every axis, negative, odd and
power-of-two strides (direct, skewed and staged reads), Fortran order; NaN densities from none to whole all-NaN slices, ±inf,
±0, heavy ties, subnormals and ±FLT_MAX; q at 0, 1, 0.5, k/(n−1), 1/3 and random, as a Python
float, a list, float64 and float32 arrays, `np.float64` and `np.float32`, with and without
`out=`; one and several threads; xarray `apply_ufunc` with dask. Hypothesis adds random
shapes, values and q. The Rust side adds exhaustive 0-1 principle tests for n ≤ 20 and oracle
tests on every ISA, including NEON (CI runs on aarch64; locally under qemu), and checks that
direct, skewed and staged reads agree bit for bit at every frame alignment, thread count and
block tail.

## Real data

`bench/ccd_real.py` runs the rejection checks on real calibration frames: 10 bias, 10 dark
(90 s) and 10 flat frames of 4109 × 4096 from an Apogee Aspen CG16M (Zenodo 3245296, M. Craig,
CC BY 4.0), 16.8 million pixels per stack.

| rankwise | Reference | Bias, dark and flat |
|---|---|---|
| `sigma_clip_mean(sigma=3, stdfunc="std")` | astropy `sigma_clip(..., axis=0)` | identical masks on every pixel; means bit-identical to the float64 mean of the kept values, rounded once |
| `sigma_clip_mean(sigma=5, stdfunc="mad_std")` | the same | identical masks; means bit-identical |
| `clip_combine(method="mad", sigma=5, maxiters=1)` on float64 | ccdproc 2.5.1 `Combiner.sigma_clipping(func=np.ma.median, dev_func=mad_std)` + `average_combine` | identical masks and means |
| Siril presets | `siril-cli` 1.2.1 | see [presets](presets.md#real-frames) |

The ccdproc comparison found a bug that the synthetic suite had missed:
`clip_combine(method="mad")` clipped with the standard deviation, because the Python wrapper
always passed its default `stdfunc="std"`. It is fixed and covered by a conformance test.
On these stacks rankwise took about 1 s per call on one core, astropy 6–9 s and ccdproc 21 s
(single runs, not the benchmark method).

## NumPy behaviours rankwise reproduces

Matching NumPy bit for bit meant reproducing some behaviours that are easy to miss:

* **How `q` is passed changes the arithmetic.** `type(q) in (int, float)` is a "weak" scalar:
  float32 data interpolates in float32, with `t` rounded to float32 and `(1 − t)` formed in
  float64 then rounded. A list or float64 array interpolates in float64. A float32 array
  computes even the virtual index in float32. A Python `int` with `method="linear"` takes an
  order statistic and keeps the input dtype (so `np.quantile(u16, 1)` is uint16).
* **`out=` changes the arithmetic too.** NumPy's `_lerp` runs the `t >= 0.5` branch as
  `subtract(..., dtype=out.dtype)`, so with a float32 `out` that subtraction happens in
  float32 even when the rest ran in float64. (The handoff note said "float64 math, rounded
  once"; that holds only for the `t < 0.5` branch.)
* **`np.nanquantile` does not do that**: it builds its result with `apply_along_axis`, so
  `out=` is a single cast at the end, and the result dtype is the *first slice's*: if that
  slice is all-NaN, an array-`q` float32 call returns float32, not float64.
* **`np.nanmedian` on 2-D and larger input averages the middle value with itself** for odd
  counts (it goes through `np.ma.median`): `(x + x) / 2`, which is `inf` for |x| > FLT_MAX/2.
  On 1-D input it does not. rankwise does the same in both cases.
* **Clamped quantile indices keep NumPy's weight.** For `q = 1` NumPy's weight is `n`, not 0;
  with an infinite maximum `inf − inf` makes the result NaN, as in NumPy.
* **Weighted quantiles** (`weights=`, `method="inverted_cdf"` only): the cumulative weights
  are summed one by one in float64 in sorted order (`cumsum`), divided by their total, cast to
  `q`'s dtype (so a float32 `q` compares in float32), and zeros become −1 so leading zero
  weights are never picked; the result is the first value whose cdf reaches `q`, in the
  input's dtype. Negative weights raise up front; weights totalling zero, inf or NaN raise
  after the division (for `nanquantile`, the weights of the slice's valid values), and a slice
  with NaN gives NaN. `np.percentile` divides `q` by 100 in `q`'s dtype first.
* **`scipy.stats.iqr` uses `scipy.stats.quantile`, not NumPy's**: `(1 − g)·y[j] + g·y[j+1]`
  in the data's float dtype, and its `scale="normal"` constant is 1.3489795003921636.

## astropy behaviours rankwise reproduces

* Center, spread and bounds in float64 (data converted), population std, `0.5 * (upper +
  lower)` medians, keep `bound_lo <= x <= bound_hi`.
* Passes are cumulative, and stop when nothing changes, when nothing would be kept, or after
  `maxiters`. `maxiters=0` iterates until nothing changes, like `None`: astropy's `SigmaClip`
  stores `maxiters or np.inf`. (In Rust and C, a cap of 0 still runs one pass.)
* The final mask applies the *last* bounds to every finite value, so a value rejected early
  can come back. NaN and ±inf are masked before clipping.
* The one difference is how the sums are formed. astropy sums in the order its partial sort
  leaves the buffer. rankwise sums the mean in sorted order, and takes the standard deviation
  from partial sums of `x - median` and its square, anchored at the stack's median (two-pass
  sums once a pixel's kept range has dropped that median or has two values left). Sums of
  float32 and uint16 data in float64 are exact over the dynamic range of real images, so
  their masks agree. With float64 data a value exactly on a bound can be decided
  differently: on tie-heavy small-integer data a randomized sweep found 1,290 such pixels of
  15.3 M (the earlier two-pass build: 2,986); on continuous data, none. The suite has not
  found one.

## Known differences

* **Signed zeros**: equal under `==`; the sign bit can differ from NumPy and between ISAs.
* **`median(..., out=float64)` on float32 data**: NumPy averages in float64; rankwise averages
  in float32 and casts. Pass a float32 `out` (or none) for identical results.
* **`trimmed_mean`** sums the kept values in sorted order in float64; SciPy sums them in the
  order `np.partition` leaves them, in the data's dtype. For float32 rankwise is more accurate
  (it agrees with SciPy to the float32 rounding of SciPy's own error); for float64 the two can
  differ in the last bit. Neither is bit for bit.
* **`nanargmin`/`nanargmax` on all-NaN slices** return −1 and warn; NumPy raises
  (`strict=True` restores that).
* **Weighted quantiles with ties**: NumPy sorts with an unstable `argsort`, so the order in
  which equal values' weights are summed depends on its sort implementation; rankwise sums them
  in frame order (a stable sort, the same on every ISA). Results can differ only where `q`
  lands within rounding of a cumulative weight at or after a run of equal values (summed in
  another order, the run's weights can round differently, and every later cumulative weight
  carries that difference); with ties and integer (or other exactly summed) weights the values
  are identical. Where +0.0 and −0.0 tie, which zero NumPy returns depends on its sort, so the
  sign of a zero result can differ.
* **`np.nanquantile(..., weights=w)` with 1-D `w` on 2-D+ input** raises `IndexError` in NumPy
  2.5.3; rankwise treats it as `w` broadcast along the axis (the result NumPy gives for
  broadcast weights).
* **Weighted quantiles take `q` as float32 or float64**: a float16 or longdouble `q` raises
  (NumPy would compare in that dtype).

### WebAssembly and JavaScript

The JS package runs every case of `rankwise-js/test/make_fixtures.py` on every backend that
loads: the Node-API addon (AVX-512, AVX2, scalar) and both WebAssembly builds. The 591 cases are
built from the same value families as this suite, against NumPy 2.5.3, SciPy 1.18.1 and astropy
8.0.2. Each backend runs them through in-place, zero-copy and caller-supplied outputs, plus
streamed chunks for WebAssembly. That makes 8,154 checks, all identical, on each of Node 22,
Bun 1.4 and Deno 2.9, and 5,239 (WebAssembly) in Chromium 153. The core's oracle tests also run
on `wasm32-wasip1` with simd128. JS-only differences:

* **Indices** (`argmin`, `argmedian`, ...) are Int32Array, not int64.
* **`q` as a JS number** behaves like a Python float; JS cannot tell `1` from `1.0`, so NumPy's
  Python-int rule (`q=1` keeps integer dtype under `linear`) is not reproduced.
* **`nanquantile` on float32 with a list `q`** always returns float64; NumPy returns float32
  when the first slice is all-NaN (an `apply_along_axis` artifact the Python package copies).
* **No warnings** for all-NaN slices (NumPy's `RuntimeWarning`).
* **No weighted quantiles yet**: `weights=` is in the Python, Rust and C APIs only; the JS
  quantile functions throw a `TypeError` when given `weights`.
* **Signed zeros**: WebAssembly follows x86 on every host; the native addon follows its ISA, as the
  other libraries do (see design.md).
