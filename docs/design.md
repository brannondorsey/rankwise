# Design and design log

rankwise reduces one axis of an array by giving every SIMD lane its own slice. This page
explains how the kernel is put together and records where each algorithm came from.

## The one idea

A reduction like "median of 31 frames, per pixel" is millions of short, independent
problems. rankwise loads frame `k` of 16 neighbouring pixels into register `k` (AVX-512,
float32), so lane `j` of registers `0..n` is pixel `j`'s whole stack. A sorting network is a
fixed sequence of compare-exchanges, and a compare-exchange of two registers is one `vminps`
and one `vmaxps`: it advances all 16 stacks at once and never branches on pixel values.

![Every SIMD lane sorts its own pixel](img/lanes.svg)

Lanes per register:

| dtype | AVX-512 | AVX2 | NEON | WebAssembly simd128 | portable |
|---|---|---|---|---|---|
| float32 | 16 | 8 | 4 | 4 | 8 |
| float64 | 8 | 4 | 2 | 2 | 4 |
| uint16 | 32 | 16 | 8 | 8 | 16 |

## Pipeline per block of lanes

1. **Plan** (once per call, `plan.rs`). Validate shapes, strides, dtypes and parameters;
   resolve the ISA; collapse the non-reduced dimensions into rows of pixels; build the
   networks and, for quantiles, NumPy's index/weight table for every possible valid count.
2. **Load** `n` vectors (`engine.rs`). Frames with unit pixel stride are read in place; any
   other layout (the reduced axis innermost, as `xr.apply_ufunc` produces, or a dtype that
   must widen) goes through an in-cache tile. Per-frame `x * scale[k] + offset[k]` is applied
   here, two roundings, the same on every ISA.
3. **Missing values.** One compare per frame ORs a NaN (or non-finite, or `nodata`) mask.
   Only when a block has any does a second pass replace them with +inf and count each lane's
   valid values `m`. A real +inf stays valid because `m` comes from the mask, not the values.
4. **Sort or select** (`net.rs`). Blocks without missing values run the network pruned to
   the ranks the operation needs; blocks with missing values, where each lane may need
   different ranks, run the full network and gather lane by lane.
5. **Epilogue** (`engine.rs`, `clip.rs`). Median, quantiles, IQR, MAD, trimmed mean,
   arg-variants or rejection; then outputs are written in their dtype with one rounding.

Min, max, range and argmin/argmax skip the network: they are one streaming pass.

## Networks

* **Batcher odd-even merge sort** (K. E. Batcher, "Sorting networks and their applications",
  AFIPS 1968), generated for the next power of two and restricted to the real wires.
* **Rank pruning.** A backwards liveness pass drops every comparator that cannot reach a
  requested output: 152 of 186 comparators for a median of 31 frames, 1,206 of 1,464 at 127.
  Removing a dead comparator never changes a live output, whatever ran before it, which is
  what lets the next point work.

![Rank pruning](img/network.svg)

* **Register-resident networks.** `build.rs` emits each network for n ≤ 32 as straight-line
  code over local variables. Inlined into a `#[target_feature]` function, the whole stack
  lives in the 32 zmm registers. The prototype interpreted a comparator list over a buffer in
  L1, which cost two loads and two stores per comparator; this alone made the median 2.5×
  faster than the prototype.
* **Hybrid networks for deep stacks.** Batcher's first log2(32) merge levels sort each
  aligned block of 32 wires independently, so for n > 32 rankwise sorts each block with the
  register-resident network and then interprets only the remaining (pruned) merge levels.
* **Blocked bitonic networks for deep stacks (AVX-512).** Once the buffer of `n` vectors
  outgrows L1 (48 KiB: past 768 float32 frames on AVX-512), the interpreted merge levels, two
  loads and two stores per comparator, dominate. Such stacks use the flip variant of Batcher's
  bitonic sort instead (every comparator puts the minimum on the lower wire, so padding wires
  past `n` act as +inf and are never loaded or stored): after the chunk sorts, merge stage `s`
  is a flip layer (wire `i` against `i ^ (2^s − 1)`) and then half-cleaners down to stride 1. Each stage's layers are split as evenly as possible into passes of at
  most four (stage 6 runs 3 + 3, stage 10 runs 4 + 3 + 3), and a pass of `r` layers runs on
  groups of 2^r wires that meet only each other in those layers: load the group, run the
  layers in registers, store it back. The buffer is then read once per three or four layers.
  Groups that reach past `n` drop the layers that only pair them with padding, and rank
  pruning keeps a group only if a needed rank depends on it. Group-level pruning cannot shrink
  the network to a tournament the way Batcher's comparator-level pruning does for the minimum
  (and, at a power of two, the maximum), so those two keep the hybrid network (2–2.7× faster
  there); every other rank set leaves Batcher within 1.4× of the deep network's comparators.
  Against the hybrid network (forced with `RANKWISE_DEEP_NET=65535`) the median is about 1.3×
  faster at 1,024 frames and 1.4–1.8× from 2,048 to 16,384 (bitonic has ~15% more
  comparators, but they run from registers); the
  crossover measured between 768 and 900 frames. On AVX2 (16 registers, groups of 8) the
  hybrid won at every depth tried up to 2,400 frames, so AVX2, NEON (unmeasured) and the
  portable fallback keep the hybrid network at every depth. `RANKWISE_DEEP_NET` (a frame
  threshold, any ISA) and `RANKWISE_DEEP_GROUP` (log2 group width) override the defaults for
  measuring other CPUs. Indices and counts ride in the sort dtype's lanes (uint16
  for uint16 data), which caps a stack at 65,535 frames.
* **Bitonic merges for MAD.** The deviations |x − median| of an already sorted stack fall,
  then rise: a bitonic (valley) sequence, which a half-cleaner cascade of n/2·log2 n
  comparators sorts. That is how both `mad()` and MAD-based clipping avoid a second full sort.

The 0-1 principle tests (`rankwise/tests/networks.rs`) check every network exhaustively for
n ≤ 20: full sorts, pruned selections and the bitonic merger. The blocked networks are checked
the same way for n ≤ 16 with chunks of 1 to 8 and groups up to 16 wires, and their
register-blocked execution against their comparator lists (chunks of 1 and 16, n up to 1,025).
The shipping chunk of 32 never reaches a merge stage at n ≤ 16; the oracle (`tests/oracle.rs`,
513 to 65,535 frames on every ISA, plus a CI run that forces the deep network from 41 frames)
and the conformance suite cover it.

## SIMD and dispatch

* `simd/` defines a small `Vector` trait (load, store, min, max, add, sub, mul, compare,
  select, NaN/non-finite masks) with implementations for AVX-512 (F/BW/DQ/VL, opmask
  registers), AVX2, NEON, WebAssembly simd128 and a portable array fallback. Kernels are generic over it and
  `#[inline(always)]`; `arch.rs` instantiates them inside one `#[target_feature]` function
  per ISA and dtype, so every intrinsic inlines into code compiled for that ISA. No nightly.
* **Memory safety.** The kernels are safe Rust; `unsafe` is confined to a few audited
  boundaries, each with a `// SAFETY:` comment (`clippy::undocumented_unsafe_blocks` and
  `unsafe_op_in_unsafe_fn` are denied in the core crate):
  * *Instructions.* Every vector and mask carries a zero-sized token of its ISA, obtainable
    only by runtime detection (`Avx2::detect`), from code already compiled with the feature
    (`Avx2::enabled`), or where the feature is part of the build (NEON, simd128). A vector in
    hand proves its instructions can run, so all `Vector` methods are safe. Intrinsics are
    called through `value_intrinsics!` wrappers (plain values in and out, checked by a sealed
    `Pod` bound, so no pointers; token required; each list marked `unsafe` and vouched for
    ISA membership), and `arch.rs` enters the `#[target_feature]` entry points with the token
    as proof. The rank gathers (`gather_rank`) clamp their indices into the buffer first.
  * *Memory.* Vectors are read and written through slices: `simd::lanes` views `[V]` as its
    lanes (checked size and alignment), and loads/stores are bounds-checked copies that
    compile to plain vector moves. Buffers, the staging tile, the skew ring and scratch are
    typed `Vec`s; comparator networks index slices (the generated networks take `&mut [V; N]`).
    Interpreted networks index a `[V; P]` (`P`, the wire count rounded up to a power of two)
    with wire types the compiler can bound: an enum of exactly `P` values up to 512, `u16`
    masked with `P - 1` past it. The blocked bitonic network masks its wires the same way, so
    neither pays a bounds check per comparator.
  * *Caller memory.* `reduce_raw` is the one place a contract on caller memory enters
    (`rows::Trusted::new`; `reduce_frames` builds the same `Trusted` from its borrows, below);
    `rows.rs` turns it into row views whose reads and writes check the pixel range first. The
    direct path borrows frames as slices, so misaligned frames are staged instead. The
    caller's addresses stay pointers from `reduce_raw`'s arguments (or the borrowed slices) to
    every access (no integer is turned back into a pointer, so Miri's strict-provenance mode
    applies). `Trusted` is neither `Copy`, `Send` nor `Sync`: `Trusted::units` checks that the
    units are disjoint, and threads take units and their views from the resulting
    `rows::Units`, which hands out each one once and whose `unsafe impl Sync` is where that
    argument is written down. Every output and rejection-map element the engine writes goes
    through one function, `OutRow::write`, after it checks the pixel range and the element
    size; rejection-map rows are `bool` rows, so every write to them is 0 or 1.
    `reduce_frames` takes no contract on faith: `Trusted::borrowed` builds the same views from
    its borrowed slices, without `unsafe`, after checking that the plan reaches only their
    elements. Its element type is a `Sample`, a sealed trait (`f32`, `f64`, `u16`), so the
    dtype the engine reads is the slices' own.
  * *Formal verification.* [Anneal](https://github.com/google/anneal) (0.2.0-alpha) was tried
    on the guard in front of that write (`OutRow::holds`). It does not apply yet: its stable
    profile admits pointer-free scalar code only (no raw pointers, slices, SIMD intrinsics or
    FFI, which is every `unsafe` here), its automation needs call-free bodies (`wrapping_sub`
    is a call), and the call-free rewrite of the guard is not proved by the automatic checker
    (`autoVerifyAcyclic` returns false) and runs out of memory as a symbolic-execution `rfl`.
    Miri remains the check for the `unsafe` code.
* The ISA is chosen per call: an explicit request, else `rankwise.set_isa()` /
  `rw_set_isa()`, else the `RANKWISE_ISA` environment variable (`scalar`, `avx2`, `avx512`,
  `neon`, `auto`), else the fastest the CPU supports (`is_x86_feature_detected!`). The test
  suites force every available ISA.
* **Determinism.** Results are identical across ISAs and thread counts: selections are
  exact; sums use four accumulators keyed by rank (`k % 4`), the same order on every ISA; no
  FMA anywhere. Signed zeros compare equal, but their sign bit can differ between ISAs
  (x86 `minps` and NEON `fmin` order −0 and +0 differently). The simd128 kernels use
  `pmin`/`pmax` with swapped operands, which is `minps`/`maxps` exactly, so WebAssembly gives
  x86's sign bits on every host, arm64 included.
* **WebAssembly.** A module cannot detect features at run time, so simd128 is compiled in:
  `rankwise-js` ships a `+simd128` build and a portable one, and the JS loader validates a
  one-instruction SIMD module to pick between them. Without shared memory there are no
  threads (`threads` is ignored); JS spreads work over one instance per worker instead. On
  wasm the per-block helpers, epilogues and each unrolled network are `inline(never)`
  instead of `inline(always)` (simd128 is module-wide, so no target features are lost): one
  426 KB function per ISA kept V8 in its baseline compiler for seconds, and splitting it cut
  the optimizing compile of the whole module from 2.3 s to 0.3 s and roughly halved first calls.
  Native builds are unchanged. Unrolled networks go to 24 frames, as on NEON: 16, 24 and 32
  measured within a few percent in V8, interpreted networks 1.4× slower. See
  [javascript.md](javascript.md).
* **Threads.** The core is single-threaded over a range of pixels; `threads=` splits rows
  and pixel ranges across rayon's global pool (Python wheel; at most `min(threads, pool size)`
  at once, the pool sized to the visible CPUs or `RAYON_NUM_THREADS`) or up to `threads`
  scoped threads (plain Rust, C). It is ignored on WebAssembly without shared memory.

## Rejection

`clip.rs` keeps per-lane rank bounds `[lo, hi)` into the sorted stack. Each pass computes the
center (the middle ranks of every lane, fetched with one vector gather), the spread and the
bounds, then walks each lane's bounds inward from the ends, one gather per step for all
lanes (rejections are few, so this is usually zero or one step). Lanes stop independently;
the block stops when every lane has. In astropy mode the last bounds are re-applied to every
finite value, exactly as `astropy.stats.sigma_clip(..., axis=...)` builds its mask.

* **Spread from anchored partial sums.** astropy's standard deviation does not re-sum the
  stack every pass. One pass per block builds partial sums of `y = x - median` and `y²`
  outward from the median rank, so the sum over any kept range `[lo, hi)` is
  `P[hi] - P[lo]`: four gathers per pass instead of two masked passes over all `n`
  registers. While the range keeps the median's ranks, both terms add only kept values, so
  nothing cancels against a rejected outlier, and the shift is a kept value, so
  `(median − mean)² ≤ cnt·σ²`: the second moment loses at most a factor of `cnt` in relative
  precision. A lane whose range has dropped one of those values would cancel badly (the
  median can sit far above a tight cluster that survives it), so it takes two-pass sums
  for the rest of the clip. So does a lane with two values left: σ = 1 puts its bounds
  exactly on them, and only two-pass sums round σ as astropy does. `cenfunc="mean"`
  divides the range's sum once, as before.
  Siril's convention keeps two-pass sums, whose float32 rounding is what reproduces
  `siril-cli`. The combined mean is still the masked sum over the final range, in the same
  order as before, so outputs only change where a decision does.
* **Both halves at once.** With f64 statistics on f32 data a block's 16 lanes are two f64
  vectors. A pass is a chain of dependent gathers, a division, a square root and compares,
  so the two halves run as one `Pair` vector: two independent chains in one instruction
  stream instead of one after the other. Each pass divides once (by the count, then
  multiplies), because a 512-bit f64 division holds the divider about as long as the rest of
  the pass.
* **Its own function.** The clip kernel is a `#[target_feature]` function per vector type,
  like the networks, rather than inlined into the per-ISA block loop, and only for the
  (data, statistics) dtype pairs that can occur (`arch::ClipCompute`): the block loop already
  holds every other kernel, and adding the rejection code to it multiplied the build time.

Weighted means and the rejection map re-scan the unsorted block, still in L1: because every
v0.1 rejection decides by value, "kept" is exactly `v_lo <= x <= v_hi`, so frame identity
never has to ride through the network.

Precision: center, spread and bounds run in float64 by default, as astropy's C code does.
`precision="f32"` runs them in float32: about 15% faster on this machine, and decisions can
differ from astropy where a value sits within rounding of a bound (1 pixel in 4.2 M in the
benchmark).

## Memory layout, deep stacks and the power-of-two stride

The direct path streams `n` frames at once, one cache line per frame per block, and
prefetches every frame 512 bytes ahead: with the hardware prefetchers alone a median of 31
frames of 2048×2048 ran at 11 ns/px, against 8 with the prefetch. Two things break that:

* **Deep stacks.** More concurrent streams than the hardware prefetchers track leave the
  loads latency-bound. From 96 frames rankwise copies each frame's next run of pixels
  (768 KiB of tile for all frames together) into an L2-resident tile, one frame at a time,
  and runs the kernel on the tile: 1.7–1.9× faster at 127 frames.
* **Power-of-two frame strides.** A contiguous stack of 1024×1024 or 2048×2048 float32
  frames puts frame starts 4 or 16 MiB apart, so the `n` lines one block needs all map to the
  same cache set, and the lines the prefetchers fetch ahead for one stream evict another's.
  L2 is physically indexed, so how bad this is depends on the page size: NumPy madvises
  large arrays onto 2 MiB pages, which keeps the conflict (31 frames of 1024×1024: 1.6× the
  time of frames padded by one cache line), while 4 KiB pages scatter most of it.
  rankwise counts how many frames start in one L2 set and picks a read path:
  * **8–47 frames: skewed reads.** Frames are split into groups of 8, and group `g` is read
    `g` cache lines ahead of the block being sorted, so at most 8 streams share a set at any
    moment. Each lead load goes straight into a slot-major ring (slot `i` holds block `i` of
    every frame, contiguous) and the network sorts the slot in place, so skewing adds no
    copy; each slot also carries the OR of its missing-value masks. Of group sizes 4, 6, 8,
    12 and one frame per group, 8 was the best or within noise of it at every depth.
  * **48 frames and up: the staging tile.** Skewed and staged reads tie at 63 frames and
    staging wins beyond (more streams than the prefetchers track, see above).

  Time on 2^k strides ÷ time on frames padded by 64 bytes:

  | Frames (1024×1024, 2 MiB pages) | 8 | 16 | 24 | 31 | 40 | 47 | 63 |
  |---|---|---|---|---|---|---|---|
  | median, previous build (direct reads) | 0.98 | 1.22 | 1.33 | 1.63 | 1.61 | 1.92 | 1.08 |
  | median, skewed reads | 1.29 | 1.27 | 1.28 | 1.22 | 1.14 | 1.17 | 1.18 |
  | sigma clip, skewed reads | 1.09 | 1.09 | 1.07 | 1.09 | 1.18 | 1.11 | 1.07 |

  (63 frames are staged in both builds.) Skewed reads of cache-resident data cost the same as
  direct ones, so the remaining 7–29% is on the memory side (each ratio
  is the best of four interleaved rounds on a noisy VM). With 4 KiB pages
  a 1.3× gap at 31 frames remains that skewing does not touch; its cause is not identified
  (no hardware counters on this VM). Padding frames by 64 bytes when you allocate them is
  still the fastest layout.

Both thresholds were measured on a 2 MiB-L2 Sapphire Rapids-class core
([benchmarks](benchmarks.md#power-of-two-strides)). `Staging::{Never, Always, Skew}` in Rust
(`staging="never"|"always"|"skew"` in Python's `describe()`) force a path, `describe()` shows
the one chosen, and `RANKWISE_TILE_BYTES` sets the tile size, for measuring other CPUs;
`cargo run --release --example stridebench` reproduces the table with 2 MiB pages from Rust.

## Errors

Everything is validated before a kernel runs. Rust returns `rankwise::Result`, C returns
`rw_status` (with `catch_unwind` at every entry point, so no panic crosses the FFI), Python
raises `ValueError` / `TypeError`. Lanes that end up with no valid values produce −1 for the
arg-variants and NaN otherwise (0 when cast into an integer output), except that select, min,
max and ptp of uint16 data with `nodata` write the `nodata` value (into float outputs too, unless
normalization made the stack float). Python warns like NumPy.

## Design log: provenance

| Piece | Source |
|---|---|
| Batcher odd-even merge sort, bitonic half-cleaners | Batcher 1968 (public literature) |
| Rank pruning | standard liveness analysis, written for this project |
| NumPy quantile/median arithmetic | NumPy 2.5.3 source (BSD-3), reproduced from reading, checked bit for bit |
| SciPy `iqr`, `trim_mean`, `median_abs_deviation` | SciPy 1.18.1 source (BSD-3), same |
| astropy `sigma_clip` fast path | astropy 8.0.2 `compute_bounds.c` (BSD-3), same |
| Siril presets | Siril documentation plus black-box comparison with `siril-cli` 1.2.1 (`bench/siril/compare_presets.py`); no Siril (GPLv3) code was read or copied |
| PixInsight winsorized preset | the publicly documented behaviour of PCL's `WinsorizedSigmaClippingRejection`; no PCL code was copied. Check the PCL license and validate against PixInsight before 1.0 |
| Rousseeuw–Croux Sn | Rousseeuw & Croux, JASA 1993 |

Lane-per-stack sorting networks are a different method from the single-array median of Texas
Instruments' US9665542 (column, row and diagonal sorts within one image); get a legal review
before 1.0 anyway.
