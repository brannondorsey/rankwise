//! The block engine: load L pixels from n frames into n registers, handle missing values,
//! run the network, then hand the sorted block to the operation's epilogue.

use crate::arch::{Arch, SortVec};
use crate::layout::Space;
use crate::net::NetPlan;
use crate::quantile::{Lerp, QIdx, ScipyLinear};
use crate::rows::{Frames, OutRow, RowIo};
use crate::simd::pair::Pair;
use crate::simd::{lanes, lanes_mut, Element, FVector, Isa, Lanes, Mask, Rows, Vector};
use crate::spec::{ArgRank, DType};
use crate::wquant::{Scratch as WScratch, WBlk, Weights};
use core::any::{Any, TypeId};

/// "No index" marker that every sort dtype represents exactly.
pub(crate) const SENTINEL: usize = 65535;

pub(crate) use crate::simd::MAXL;

/// Frames per group in skewed reads: groups of 8 were fastest from 16 to 47 frames (2 MiB
/// pages, 2 MiB 16-way L2), against 4, 16 and one frame per group.
const SKEW_GROUP: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Missing {
    None,
    Nan,
    NonFinite,
    NoData(u16),
}

/// Per-operation data the epilogues need.
#[derive(Debug, Clone)]
pub(crate) enum Kern {
    Select {
        ranks: Vec<usize>,
    },
    Median {
        omit: bool,
    },
    Quantile {
        tabs: Vec<Vec<QIdx>>,
        lerp: Lerp,
        omit: bool,
    },
    Iqr {
        tlo: Vec<(usize, usize, f64)>,
        thi: Vec<(usize, usize, f64)>,
        sp: ScipyLinear,
        scale: f64,
        omit: bool,
    },
    Mad {
        scale: f64,
        omit: bool,
    },
    TrimMean {
        lo: usize,
        hi: usize,
        p: f64,
        omit: bool,
    },
    MinMax {
        which: u8,
        omit: bool,
    },
    Arg {
        max: bool,
        omit: bool,
    },
    ArgRank {
        rank: ArgRank,
        omit: bool,
    },
    Clip(crate::clip::ClipPlan),
    /// Weighted quantiles (`wquant.rs`); `qs` already rounded to the comparison dtype.
    WQuantile {
        qs: Vec<f64>,
        f32cmp: bool,
        omit: bool,
    },
}

impl Kern {
    #[inline(always)]
    pub fn streaming(&self) -> bool {
        matches!(self, Kern::MinMax { .. } | Kern::Arg { .. })
    }
    #[inline(always)]
    pub fn needs_raw(&self) -> bool {
        match self {
            Kern::ArgRank { .. } => true,
            Kern::Clip(c) => c.needs_raw(),
            // which frames were missing, to sort them after every valid value
            Kern::WQuantile { omit, .. } => *omit,
            _ => false,
        }
    }
    /// Whether a block with missing values needs the full network (per-lane ranks) rather
    /// than the fixed-rank one.
    #[inline(always)]
    pub fn per_lane_ranks(&self) -> bool {
        match self {
            Kern::Select { .. } => false,
            Kern::Median { omit }
            | Kern::Quantile { omit, .. }
            | Kern::Iqr { omit, .. }
            | Kern::TrimMean { omit, .. } => *omit,
            Kern::Mad { .. } => true,
            Kern::ArgRank { rank, omit } => *omit || matches!(rank, ArgRank::Median),
            Kern::Clip(_) | Kern::WQuantile { .. } => true,
            Kern::MinMax { .. } | Kern::Arg { .. } => false,
        }
    }
}

pub(crate) struct Job {
    pub n: usize,
    /// dtype in memory.
    pub in_dtype: DType,
    /// dtype the network sorts (u16 data with normalization is widened to f32).
    pub sdt: DType,
    /// Collapsed layout of the frames, outputs and rejection map. The addresses themselves
    /// stay pointers and live in [`crate::rows::Trusted`], never in the job.
    pub space: Space,
    pub missing: Missing,
    /// uint16 `nodata` of input widened to a float sort dtype (normalization): staging turns
    /// it into NaN before `x * scale + offset` can make it look like data.
    pub stage_nodata: Option<u16>,
    pub norm: Option<(Vec<f64>, Vec<f64>)>,
    /// One weight per frame (clipped means, weighted quantiles).
    pub weights: Option<Vec<f64>>,
    /// dtype of the weight map (weighted quantiles with one weight per value). Its frames are
    /// laid out like the input, in the rejection map's slot of `space` (the two never come
    /// together), and are staged with the data as float64.
    pub weight_map: Option<DType>,
    /// Full sorting network for `(value, frame)` pairs (weighted quantiles).
    pub net_pairs: Option<std::sync::Arc<crate::net::Comparators>>,
    /// Set by a weighted block whose weights total zero, inf or NaN (NumPy raises; the call
    /// returns an error once every output is written).
    pub bad_weights: std::sync::atomic::AtomicBool,
    pub kern: Kern,
    pub net_fast: NetPlan,
    pub net_full: NetPlan,
    pub net_bitonic: NetPlan,
    /// Read through an in-cache tile (non-unit pixel stride, dtype conversion, or the
    /// power-of-two frame-stride fix).
    pub staged: bool,
    /// Read frame `k` a few cache lines ahead into a small ring (frames whose starts share
    /// cache-set bits), so the lines one block needs never pile into one set.
    pub skew: bool,
    pub isa: Isa,
    pub threads: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Unit {
    pub row: usize,
    pub p0: usize,
    pub p1: usize,
}

/// Store a vector's lanes as f64.
#[inline(always)]
pub(crate) fn lanes_f64<S: Vector>(v: S, out: &mut [f64; MAXL]) {
    // a view of the vector itself: no zeroed MAXL-element temporary per call
    let va = [v];
    let a = lanes(&va);
    for i in 0..S::L {
        out[i] = a[i].to_f64();
    }
}

/// The lanes of a vector of whole numbers (counts, ranks, frame indices) as `usize`.
#[inline(always)]
pub(crate) fn lanes_usize<S: Vector>(v: S) -> [usize; MAXL] {
    let va = [v];
    let a = lanes(&va);
    let mut r = [0usize; MAXL];
    for i in 0..S::L {
        r[i] = a[i].whole_to_usize();
    }
    r
}

/// Lanes with fewer than `k` valid values (`m < k`), as bits.
#[inline(always)]
fn fewer_than<S: Vector>(m: S, k: usize) -> u64 {
    m.lt(S::splat(m.token(), S::E::from_usize(k))).bits()
}

/// Element `lane` of vector `k` of a buffer of vectors.
#[inline(always)]
pub(crate) fn at<S: Lanes>(buf: &[S], k: usize, lane: usize) -> S::E {
    debug_assert!(k < buf.len() && lane < S::L);
    // `get` rather than indexing: ranks never leave the stack, and without a panic path the
    // per-lane loops vectorize (AVX-512 masked gathers). Out of range would read zero.
    match buf.get(k) {
        Some(v) => lanes(core::slice::from_ref(v))[lane % S::L],
        None => S::E::ZERO,
    }
}

#[inline(always)]
pub(crate) fn miss_mask<S: Vector>(x: S, mode: Missing) -> S::M {
    match mode {
        Missing::None => S::mask_none(x.token()),
        Missing::Nan => x.nan_mask(),
        Missing::NonFinite => x.nonfinite_mask(),
        Missing::NoData(v) => x.eq(S::splat(x.token(), S::E::from_f64(v as f64))),
    }
}

/// A missing-value test resolved at compile time. Per-frame loops take one of these as a type
/// parameter, chosen once per block by [`by_missing!`]: a `match` on [`Missing`] inside the
/// loop compiled to a jump table per frame (three taken branches per frame with the
/// normalization check), about as much time as the loads themselves.
pub(crate) trait MissK {
    fn mask<S: Vector>(x: S, nodata: S) -> S::M;
}
pub(crate) struct MNone;
pub(crate) struct MNan;
pub(crate) struct MNonFinite;
pub(crate) struct MNoData;
impl MissK for MNone {
    #[inline(always)]
    fn mask<S: Vector>(x: S, _nd: S) -> S::M {
        S::mask_none(x.token())
    }
}
impl MissK for MNan {
    #[inline(always)]
    fn mask<S: Vector>(x: S, _nd: S) -> S::M {
        x.nan_mask()
    }
}
impl MissK for MNonFinite {
    #[inline(always)]
    fn mask<S: Vector>(x: S, _nd: S) -> S::M {
        x.nonfinite_mask()
    }
}
impl MissK for MNoData {
    #[inline(always)]
    fn mask<S: Vector>(x: S, nd: S) -> S::M {
        x.eq(nd)
    }
}

/// The `nodata` value as a vector (unused by the other modes).
#[inline(always)]
pub(crate) fn nodata_vec<S: Vector>(t: S::Token, mode: Missing) -> S {
    match mode {
        Missing::NoData(v) => S::splat(t, S::E::from_f64(v as f64)),
        _ => S::splat(t, S::E::ZERO),
    }
}

/// Call `$f::<$S, K, NORM>(args)` with the missing-value mode `K` and the normalization flag
/// resolved here, once, instead of inside the function's per-frame loop.
macro_rules! by_missing {
    ($mode:expr, $norm:expr, $f:ident::<$S:ty>($($a:expr),* $(,)?)) => {
        match ($mode, $norm) {
            (Missing::None, false) => $f::<$S, MNone, false>($($a),*),
            (Missing::None, true) => $f::<$S, MNone, true>($($a),*),
            (Missing::Nan, false) => $f::<$S, MNan, false>($($a),*),
            (Missing::Nan, true) => $f::<$S, MNan, true>($($a),*),
            (Missing::NonFinite, false) => $f::<$S, MNonFinite, false>($($a),*),
            (Missing::NonFinite, true) => $f::<$S, MNonFinite, true>($($a),*),
            (Missing::NoData(_), false) => $f::<$S, MNoData, false>($($a),*),
            (Missing::NoData(_), true) => $f::<$S, MNoData, true>($($a),*),
        }
    };
}

/// [`by_missing!`] with normalization left to a runtime check (`NORM = true`): half the
/// instances, for kernels whose per-frame work dwarfs one predictable branch.
macro_rules! by_missing_k {
    ($mode:expr, $f:ident::<$S:ty>($($a:expr),* $(,)?)) => {
        match $mode {
            Missing::None => $f::<$S, MNone, true>($($a),*),
            Missing::Nan => $f::<$S, MNan, true>($($a),*),
            Missing::NonFinite => $f::<$S, MNonFinite, true>($($a),*),
            Missing::NoData(_) => $f::<$S, MNoData, true>($($a),*),
        }
    };
}

/// Bytes ahead of the block being loaded that direct reads prefetch in every frame. With the
/// hardware prefetchers alone a median of 31 frames of 2048×2048 ran at 11 ns/px against
/// 8 with this (quantiles and clipping gain similarly); 256 and 512 bytes tied, 1024 was
/// slower. Skewed reads do not prefetch: more lines in flight per cache set is what they
/// avoid, and prefetching there made the median 1.3x slower.
const PREFETCH: usize = 512;

#[inline(always)]
fn prefetch<E>(p: *const E) {
    // SAFETY: a prefetch is only a hint: it never faults, whatever the address, and reads
    // nothing into the program. SSE is part of x86-64.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(p as *const i8)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

/// Load full vectors at element offset `off` of frames `ks` into `dst[k]`, normalize them,
/// and return the OR of their missing-value masks. `sc`/`of` are the per-frame scale and
/// offset (read only when `NORM`); `pf` prefetches [`PREFETCH`] bytes ahead.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn load_run<S: Vector, K: MissK, const NORM: bool>(
    frames: &Frames<S::E>,
    ks: core::ops::Range<usize>,
    off: usize,
    dst: &mut [S],
    sc: &[S::E],
    of: &[S::E],
    nd: S,
    pf: bool,
) -> S::M {
    let t = nd.token();
    let mut mm = S::mask_none(t);
    let dst = &mut dst[ks.clone()];
    let rows = frames.block(ks.clone(), off, S::L);
    // Zips of slice iterators only: they compile to one counted loop.
    macro_rules! body {
        ($pf:expr) => {
            if NORM {
                let (sc, of) = (&sc[ks.clone()], &of[ks.clone()]);
                for (((d, row), &s), &o) in dst.iter_mut().zip(rows).zip(sc).zip(of) {
                    if $pf {
                        prefetch(row.as_ptr().wrapping_byte_add(PREFETCH));
                    }
                    let x = norm::<S>(S::load(t, row), s, o);
                    mm = mm.or(K::mask(x, nd));
                    *d = x;
                }
            } else {
                for (d, row) in dst.iter_mut().zip(rows) {
                    if $pf {
                        prefetch(row.as_ptr().wrapping_byte_add(PREFETCH));
                    }
                    let x = S::load(t, row);
                    mm = mm.or(K::mask(x, nd));
                    *d = x;
                }
            }
        };
    }
    if pf {
        body!(true)
    } else {
        body!(false)
    }
    mm
}

/// Replace the missing values of a block with +inf (the integer maximum) so they sort last,
/// and return each lane's count of valid values. Four counters keyed by `k % 4` keep the
/// dependency chains short; the counts are exact.
#[inline(always)]
fn fill_missing<S: Vector, K: MissK, const _NORM: bool>(bp: &mut [S], nd: S) -> S {
    let t = nd.token();
    let n = bp.len();
    let one = S::splat(t, S::E::from_usize(1));
    let big = S::splat(t, S::E::MAX);
    let z = S::splat(t, S::E::ZERO);
    let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
    macro_rules! step {
        ($c:ident, $x:expr) => {{
            let p: &mut S = $x;
            let x = *p;
            let mm = K::mask(x, nd);
            *p = S::select(mm, big, x);
            $c = S::select(mm, $c.add(one), $c);
        }};
    }
    let (chunks, r) = bp.as_chunks_mut::<4>();
    for c in chunks {
        step!(c0, &mut c[0]);
        step!(c1, &mut c[1]);
        step!(c2, &mut c[2]);
        step!(c3, &mut c[3]);
    }
    if let Some(x) = r.get_mut(0) {
        step!(c0, x);
    }
    if let Some(x) = r.get_mut(1) {
        step!(c1, x);
    }
    if let Some(x) = r.get_mut(2) {
        step!(c2, x);
    }
    S::splat(t, S::E::from_usize(n)).sub(c0.add(c1).add(c2.add(c3)))
}

#[inline(always)]
fn is_float<E: Element>() -> bool {
    TypeId::of::<E>() == TypeId::of::<f32>() || TypeId::of::<E>() == TypeId::of::<f64>()
}

/// NumPy's median of the pair of middle values, as f64 (exact in the result dtype).
#[inline(always)]
fn np_mid<E: Element>(a: E, b: E) -> f64 {
    if TypeId::of::<E>() == TypeId::of::<f32>() {
        let (a, b) = (a.to_f64() as f32, b.to_f64() as f32);
        ((a + b) * 0.5) as f64
    } else {
        (a.to_f64() + b.to_f64()) * 0.5
    }
}

/// The value written for "no valid data" in an output of dtype `out`: the `nodata` value for
/// integer data (in every output when the sort dtype is integer; in integer outputs when
/// normalization widened it to float), NaN otherwise.
#[inline(always)]
pub(crate) fn fill_value(job: &Job, out: DType) -> f64 {
    match (job.missing, job.stage_nodata) {
        (Missing::NoData(v), _) if !job.sdt.is_float() => v as f64,
        (_, Some(v)) if !out.is_float() => v as f64,
        _ => f64::NAN,
    }
}

/// Block context handed to epilogues.
pub(crate) struct Blk<'a, S: Vector> {
    /// The sorted block: `n` vectors.
    pub buf: &'a [S],
    /// The block before sorting (`n` vectors), when the operation needs it.
    pub raw: &'a [S],
    pub m: S,
    pub any_missing: bool,
    pub lanes: usize,
    pub p: usize,
    pub outs: &'a [OutRow<'a>],
    /// One row per frame (rejection map).
    pub mask: &'a [OutRow<'a>],
}

/// Work buffers for MAD and clipping, one per compute vector type, sized on first use.
pub(crate) struct Scratch<A: Arch> {
    pub f32: Vec<A::F32>,
    pub f64: Vec<A::F64>,
    pub pair: Vec<Pair<A::F64>>,
}

impl<A: Arch> Scratch<A> {
    fn new() -> Self {
        Scratch { f32: vec![], f64: vec![], pair: vec![] }
    }
}

/// The first `len` vectors of `v`, zero-filled when it first grows.
#[inline(always)]
pub(crate) fn scratch<C: Vector>(v: &mut Vec<C>, len: usize, t: C::Token) -> &mut [C] {
    if v.len() < len {
        v.resize(len, C::splat(t, C::E::ZERO));
    }
    &mut v[..len]
}

/// Process one unit of work: one row, pixels `p0..p1`.
#[inline(always)]
pub(crate) fn run_unit<A: Arch, S: SortVec<Token = A::Token>>(job: &Job, io: RowIo<'_>, u: Unit, t: S::Token) {
    // Skewed reads get their own instantiation: a runtime branch in the block loop cost the
    // direct path 6%.
    if job.skew && !job.staged && !job.kern.streaming() {
        run_unit_in::<A, S, true>(job, io, u, t)
    } else {
        run_unit_in::<A, S, false>(job, io, u, t)
    }
}

// On WebAssembly simd128 is a module-wide feature, so a call boundary loses nothing; it
// keeps each function small enough for the engine's optimizing tier (see docs/javascript.md).
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
fn run_unit_in<A: Arch, S: SortVec<Token = A::Token>, const SKEW: bool>(
    job: &Job,
    io: RowIo<'_>,
    u: Unit,
    t: S::Token,
) {
    let n = job.n;
    let l = S::L;
    let esz = core::mem::size_of::<S::E>();
    let zero = S::splat(t, S::E::ZERO);

    // The block buffer and ring slots hold `net_len(n)` vectors so interpreted network levels
    // run without bounds checks; only the first `n` are data.
    let np = crate::net::net_len(n);
    let mut buf: Vec<S> = vec![zero; np];
    let mut raw: Vec<S> = if job.kern.needs_raw() { vec![zero; n] } else { vec![] };
    // Staging tile: n rows of `ts` elements.
    let tile_px = if job.staged {
        // Large enough that each frame's copy streams a long run from memory (the hardware
        // prefetcher ramps up once per run), small enough that the tile stays in L2.
        let budget = tile_budget();
        // a weight map is staged with the data, as float64
        let per = esz + if job.weight_map.is_some() { 8 } else { 0 };
        let target = budget / (n * per).max(1);
        // ... and no larger than the unit: a unit can be one short row, and many short rows
        // would each allocate and clear a full tile
        ((target / l).max(1) * l).min(16384).max(l).min((u.p1 - u.p0).div_ceil(l) * l)
    } else {
        u.p1 - u.p0
    };
    // Rows are a whole number of vectors plus at least one cache line (no power-of-two row
    // stride), and the tile is vector-aligned, so tile loads never split a cache line.
    let ts = tile_px.div_ceil(l) * l + if job.staged { l.max(64 / esz) } else { 0 };
    let mut tile: Vec<S> = if job.staged { vec![zero; n * ts / l] } else { vec![] };
    // Weight map tile: n rows of `ts` float64 weights, staged with the data (reading the map's
    // frames in place would double the concurrent streams).
    let mut wtile: Vec<f64> = if job.weight_map.is_some() { vec![0.0; n * ts] } else { vec![] };
    let mut wsc = matches!(job.kern, Kern::WQuantile { .. }).then(|| WScratch::<S>::new(t, n, io.outs.len()));
    let mut scratch = Scratch::<A>::new();
    let mut pad = [S::E::ZERO; MAXL];

    let scale_off: Option<(Vec<S::E>, Vec<S::E>)> = job
        .norm
        .as_ref()
        .map(|(s, o)| (s.iter().map(|&x| S::E::from_f64(x)).collect(), o.iter().map(|&x| S::E::from_f64(x)).collect()));
    let has_norm = scale_off.is_some();
    let (sc, of): (&[S::E], &[S::E]) = match &scale_off {
        Some((s, o)) => (s, o),
        None => (&[], &[]),
    };
    let nd: S = nodata_vec::<S>(t, job.missing);

    // Skewed reads (frames whose starts share cache-set bits). Frames are split into `ng`
    // contiguous groups of `gw`; group g is read g cache lines ahead of the block being sorted,
    // so at most `gw` lines in flight share a cache set. Lead loads go straight into a
    // slot-major ring (slot i holds block i of every frame, contiguous) that is sorted in
    // place, so skewing adds no copy. Each slot carries the OR of its missing-value masks.
    let skew = SKEW;
    let line = (64 / (l * esz)).max(1);
    let gw = if skew { SKEW_GROUP } else { n.max(1) };
    let ng = n.div_ceil(gw).max(1);
    let rr = ((ng - 1) * line + 1).next_power_of_two();
    // Slots are `n + 1` apart (not a power of two, so they spread over cache sets); each is
    // sliced `np` long and may overlap the next slot's first vectors, which the network never
    // touches (wires past `n`).
    let sstride = n + 1;
    let mut ring: Vec<S> = if skew { vec![zero; (rr - 1) * sstride + np.max(sstride)] } else { vec![] };
    let mut rmask: Vec<S::M> = vec![S::mask_none(t); if skew { rr } else { 0 }];

    let mut t0 = u.p0;
    while t0 < u.p1 {
        let t1 = (t0 + tile_px).min(u.p1);
        let cnt = t1 - t0;
        if job.staged {
            io.frames.stage(t0, cnt, lanes_mut(&mut tile), ts);
            if let Some(w) = &io.weights {
                w.stage(t0, cnt, &mut wtile, ts);
            }
            if let Some(v) = job.stage_nodata {
                // Every uint16 value is exact in the float sort dtype, so equality finds the marker.
                let (nd, nan) = (S::E::from_f64(v as f64), S::E::from_f64(f64::NAN));
                for row in lanes_mut(&mut tile).chunks_exact_mut(ts).take(n) {
                    for x in &mut row[..cnt] {
                        if *x == nd {
                            *x = nan;
                        }
                    }
                }
            }
        }
        // Staged rows are `ts` long, so a block at the end of the tile loads whole vectors.
        let frames: Frames<S::E> = if job.staged {
            Frames::tile(lanes(&tile), n, ts, ts)
        } else {
            io.frames.direct(t0, cnt).expect("direct reads are planned only for contiguous, aligned frames")
        };
        // Direct reads start with a short head block so the full blocks after it are
        // vector-aligned and no load splits a cache line (NumPy puts large arrays 16 bytes
        // into a line). On the machine measured this was within noise; it costs one partial
        // block per row.
        let va = l * esz;
        let a0 = frames.addr0();
        let head = if job.staged || !a0.is_multiple_of(esz) { 0 } else { ((va - a0 % va) % va / esz).min(cnt) };
        let nfull = (cnt - head) / l;
        // Load block j (pixels head + j*l..) of group g into its slot (a macro, not a closure,
        // so it inlines with the caller's target features).
        macro_rules! lead {
            ($g:expr, $j:expr, $head:expr) => {{
                let (g, j, head) = ($g, $j, $head);
                let slot = j & (rr - 1);
                let sb = &mut ring[slot * sstride..][..n];
                let ks = g * gw..((g + 1) * gw).min(n);
                let mm =
                    by_missing!(job.missing, has_norm, load_run::<S>(&frames, ks, head + j * l, sb, sc, of, nd, false));
                rmask[slot] = rmask[slot].or(mm);
            }};
        }
        if skew {
            for g in 1..ng {
                for j in 0..(g * line).min(nfull) {
                    lead!(g, j, head);
                }
            }
        }
        let mut b = 0;
        while b < cnt {
            let lanes = if b < head { head - b } else { (cnt - b).min(l) };
            let full = lanes == l || job.staged;
            let blk_p = t0 + b;
            if job.kern.streaming() {
                by_missing_k!(
                    job.missing,
                    streaming::<S>(nd, job, &frames, b, lanes, full, &mut pad, &scale_off, &io.outs, blk_p)
                );
                b += lanes;
                continue;
            }
            // ---- load
            let mut anym = S::mask_none(t);
            let bp: &mut [S] = if skew && lanes == l {
                let i = (b - head) / l;
                for g in 0..ng {
                    if i + g * line < nfull {
                        lead!(g, i + g * line, head);
                    }
                }
                let slot = i & (rr - 1);
                anym = rmask[slot];
                rmask[slot] = S::mask_none(t);
                &mut ring[slot * sstride..][..np]
            } else if full {
                let buf = &mut buf[..np];
                anym =
                    by_missing!(job.missing, has_norm, load_run::<S>(&frames, 0..n, b, buf, sc, of, nd, !job.staged));
                buf
            } else {
                let buf = &mut buf[..np];
                for (k, (row, dst)) in frames.block(0..n, b, lanes).zip(buf.iter_mut()).enumerate() {
                    pad[..lanes].copy_from_slice(row);
                    let mut x = S::load(t, &pad);
                    if let Some((s, o)) = &scale_off {
                        x = norm::<S>(x, s[k], o[k]);
                    }
                    anym = anym.or(miss_mask(x, job.missing));
                    *dst = x;
                }
                buf
            };
            let any_missing = anym.any();
            if !raw.is_empty() {
                raw.copy_from_slice(&bp[..n]);
            }
            let m = if any_missing {
                by_missing_k!(job.missing, fill_missing::<S>(&mut bp[..n], nd))
            } else {
                S::splat(t, S::E::from_usize(n))
            };
            if let Some(wsc) = wsc.as_mut() {
                let w = match &job.weights {
                    Some(f) if wtile.is_empty() => Weights::Frames(f),
                    _ => Weights::Map { tile: &wtile, ts, off: b },
                };
                let wb = WBlk { buf: bp, raw: &raw, m, any_missing, lanes, p: blk_p, outs: &io.outs, w };
                S::wquant::<A>(t, job, wb, wsc);
                b += lanes;
                continue;
            }
            let plan = if any_missing && job.kern.per_lane_ranks() { &job.net_full } else { &job.net_fast };
            S::apply_net(t, bp, plan);
            let blk = Blk { buf: &bp[..n], raw: &raw, m, any_missing, lanes, p: blk_p, outs: &io.outs, mask: &io.mask };
            epilogue::<A, S>(job, &blk, &mut scratch);
            b += lanes;
        }
        t0 = t1;
    }
}

/// Staging tile size in bytes (all frames together). `RANKWISE_TILE_BYTES` overrides it for
/// experiments.
fn tile_budget() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("RANKWISE_TILE_BYTES").ok().and_then(|s| s.parse().ok()).unwrap_or(768 * 1024))
}

#[inline(always)]
fn norm<S: Vector>(x: S, s: S::E, o: S::E) -> S {
    // x * s + o, two roundings. Only float sort dtypes carry normalization.
    if TypeId::of::<S::E>() == TypeId::of::<f32>() || TypeId::of::<S::E>() == TypeId::of::<f64>() {
        x.mul(S::splat(x.token(), s)).add(S::splat(x.token(), o))
    } else {
        x
    }
}

/// min / max / range / argmin / argmax: one pass over the frames, no network.
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
#[allow(clippy::too_many_arguments)]
fn streaming<S: Vector, K: MissK, const NORM: bool>(
    nd: S,
    job: &Job,
    frames: &Frames<S::E>,
    b: usize,
    lanes: usize,
    full: bool,
    pad: &mut [S::E; MAXL],
    scale_off: &Option<(Vec<S::E>, Vec<S::E>)>,
    outs: &[OutRow],
    p: usize,
) {
    let n = job.n;
    let t = nd.token();
    // A macro, not a closure: a closure here was not inlined into the `#[target_feature]`
    // caller and ran every load as a call (2.3x slower than np.max).
    macro_rules! load {
        ($row:expr, $k:expr) => {{
            let (row, k) = ($row, $k);
            let mut x = if full {
                S::load(t, row)
            } else {
                pad[..lanes].copy_from_slice(row);
                S::load(t, &pad[..])
            };
            if NORM {
                if let Some((s, o)) = scale_off {
                    x = norm::<S>(x, s[k], o[k]);
                }
            }
            x
        }};
    }
    let w = if full { S::L } else { lanes };
    let mut vals = [0f64; MAXL];
    match job.kern {
        Kern::MinMax { which, omit } => {
            let hi_fill = S::splat(t, S::E::MAX);
            let lo_fill = S::splat(t, lowest::<S::E>());
            let mut mn = hi_fill;
            let mut mx = lo_fill;
            let mut seen_missing = S::mask_none(t);
            let mut seen_valid = S::mask_none(t);
            for (k, row) in frames.block(0..n, b, w).enumerate() {
                let x = load!(row, k);
                let mm = K::mask(x, nd);
                seen_missing = seen_missing.or(mm);
                if omit {
                    seen_valid = seen_valid.or(K::mask(x, nd).not());
                    mn = mn.min(S::select(mm, hi_fill, x));
                    mx = mx.max(S::select(mm, lo_fill, x));
                } else {
                    mn = if k == 0 { x } else { mn.min(x) };
                    mx = if k == 0 { x } else { mx.max(x) };
                }
            }
            let r = match which {
                0 => mn,
                1 => mx,
                _ => mx.sub(mn),
            };
            lanes_f64(r, &mut vals);
            let bad = if omit { seen_valid.bits() ^ lane_bits(S::L) } else { seen_missing.bits() };
            if bad != 0 {
                let f = fill_value(job, outs[0].dtype());
                for (i, v) in vals.iter_mut().enumerate().take(lanes) {
                    if (bad >> i) & 1 == 1 {
                        *v = f;
                    }
                }
            }
            outs[0].put(p, &vals, lanes);
        }
        Kern::Arg { max, omit } => {
            let mut best = S::splat(t, S::E::ZERO);
            let mut idx = S::splat(t, S::E::from_usize(SENTINEL));
            let mut frozen = S::mask_none(t); // propagate: a NaN was seen
            let mut found = S::mask_none(t); // omit: a valid value was seen
            for (k, row) in frames.block(0..n, b, w).enumerate() {
                let x = load!(row, k);
                let kv = S::splat(t, S::E::from_usize(k));
                let mm = K::mask(x, nd);
                if k == 0 && !omit {
                    best = x;
                    idx = kv;
                    frozen = mm;
                    continue;
                }
                let better = if max { x.gt(best) } else { x.lt(best) };
                let upd = if omit {
                    let valid = mm.not();
                    valid.and(better.or(found.not()))
                } else {
                    better.or(mm).andnot(frozen)
                };
                best = S::select(upd, x, best);
                idx = S::select(upd, kv, idx);
                if omit {
                    found = found.or(mm.not());
                } else {
                    frozen = frozen.or(mm);
                }
            }
            // frame indices (or SENTINEL) are whole numbers, exact as f64
            lanes_f64(idx, &mut vals);
            for v in &mut vals[..lanes] {
                if *v >= n as f64 {
                    *v = -1.0;
                }
            }
            outs[0].put(p, &vals, lanes);
        }
        _ => unreachable!(),
    }
}

#[inline(always)]
fn lane_bits(l: usize) -> u64 {
    if l >= 64 {
        u64::MAX
    } else {
        (1u64 << l) - 1
    }
}

#[inline(always)]
fn lowest<E: Element>() -> E {
    if TypeId::of::<E>() == TypeId::of::<f32>() || TypeId::of::<E>() == TypeId::of::<f64>() {
        E::from_f64(f64::NEG_INFINITY)
    } else {
        E::ZERO
    }
}

/// Dispatch the block to the operation's epilogue.
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
fn epilogue<A: Arch, S: SortVec<Token = A::Token>>(job: &Job, blk: &Blk<S>, sc: &mut Scratch<A>) {
    let n = job.n;
    let lanes = blk.lanes;
    let mut vals = [0f64; MAXL];
    // Valid values per lane: all n unless the block has missing values. Computed only where
    // used: as a select at the top, the conversion ran for every block.
    macro_rules! ms {
        () => {
            if blk.any_missing {
                lanes_usize(blk.m)
            } else {
                [n; MAXL]
            }
        };
    }
    match &job.kern {
        Kern::Select { ranks } => {
            for (j, &r) in ranks.iter().enumerate() {
                if !blk.any_missing && blk.outs[j].put_vec(blk.p, blk.buf[r], lanes) {
                    continue;
                }
                let fill = fill_value(job, blk.outs[j].dtype());
                lanes_f64(blk.buf[r], &mut vals);
                if blk.any_missing {
                    let short = fewer_than(blk.m, r + 1); // rank r is missing
                    for (i, v) in vals.iter_mut().enumerate().take(lanes) {
                        if (short >> i) & 1 == 1 {
                            *v = fill;
                        }
                    }
                }
                blk.outs[j].put(blk.p, &vals, lanes);
            }
        }
        Kern::Median { omit } => {
            // np.nanmedian on 2-D+ input goes through np.ma.median, which averages the
            // middle value with itself for odd counts: (x + x) / 2 (inf near FLT_MAX).
            let t = blk.m.token();
            if !blk.any_missing && is_float::<S::E>() {
                // np_mid in the data's own dtype, lane-wise: (a + b) * 0.5
                let hi = blk.buf[n / 2];
                let v = if n % 2 == 1 && !omit {
                    hi
                } else {
                    blk.buf[(n - 1) / 2].add(hi).mul(S::splat(t, S::E::from_f64(0.5)))
                };
                if blk.outs[0].put_vec(blk.p, v, lanes) {
                    return;
                }
            }
            if !blk.any_missing || !omit {
                let mut lo = [S::E::ZERO; MAXL];
                let mut hi = [S::E::ZERO; MAXL];
                blk.buf[(n - 1) / 2].store(&mut lo);
                blk.buf[n / 2].store(&mut hi);
                if n % 2 == 1 && !omit {
                    for i in 0..S::L {
                        vals[i] = hi[i].to_f64();
                    }
                } else {
                    for i in 0..S::L {
                        vals[i] = np_mid(lo[i], hi[i]);
                    }
                }
                if blk.any_missing {
                    let short = fewer_than(blk.m, n);
                    for (i, v) in vals.iter_mut().enumerate().take(lanes) {
                        if (short >> i) & 1 == 1 {
                            *v = f64::NAN;
                        }
                    }
                }
            } else if is_float::<S::E>() {
                // Per-lane ranks (m - 1) / 2 and m / 2 (truncated by the gather), every lane at
                // once; (m - 1) / 2 == m / 2 for odd m: np.ma.median's (x + x) / 2.
                let half = S::splat(t, S::E::from_f64(0.5));
                let z = S::splat(t, S::E::ZERO);
                let rows = Rows::of(blk.buf);
                let lo = S::gather_rows(rows, blk.m.sub(S::splat(t, S::E::from_usize(1))).max(z).mul(half));
                let hi = S::gather_rows(rows, blk.m.mul(half));
                let v = S::select(blk.m.eq(z), S::splat(t, S::E::from_f64(f64::NAN)), lo.add(hi).mul(half));
                if blk.outs[0].put_vec(blk.p, v, lanes) {
                    return;
                }
                lanes_f64(v, &mut vals);
            } else {
                let ms = lanes_usize(blk.m);
                for i in 0..lanes {
                    let m = ms[i];
                    // (m - 1) / 2 == m / 2 for odd m: np.ma.median's (x + x) / 2
                    vals[i] =
                        if m == 0 { f64::NAN } else { np_mid(at(blk.buf, (m - 1) / 2, i), at(blk.buf, m / 2, i)) };
                }
            }
            blk.outs[0].put(blk.p, &vals, lanes);
        }
        Kern::Quantile { tabs, lerp, omit } => {
            for (j, tab) in tabs.iter().enumerate() {
                if !blk.any_missing || !omit {
                    match tab[n] {
                        QIdx::Take(i0) if !blk.any_missing && blk.outs[j].put_vec(blk.p, blk.buf[i0], lanes) => {
                            continue;
                        }
                        QIdx::Take(i0) => lanes_f64(blk.buf[i0], &mut vals),
                        QIdx::Lerp { i0, i1, t } => {
                            let mut a = [0f64; MAXL];
                            let mut b = [0f64; MAXL];
                            lanes_f64(blk.buf[i0], &mut a);
                            lanes_f64(blk.buf[i1], &mut b);
                            lerp_lanes(lerp, &a, &b, t, &mut vals, S::L);
                        }
                        QIdx::Empty => vals = [f64::NAN; MAXL],
                    }
                    if blk.any_missing {
                        let short = fewer_than(blk.m, n);
                        for (i, v) in vals.iter_mut().enumerate().take(lanes) {
                            if (short >> i) & 1 == 1 {
                                *v = f64::NAN;
                            }
                        }
                    }
                } else {
                    // Per-lane ranks and weights: gather lane by lane, interpolate as a block.
                    let ms = lanes_usize(blk.m);
                    let mut a = [0f64; MAXL];
                    let mut b = [0f64; MAXL];
                    let mut t = [0f64; MAXL];
                    let mut special = 0u64; // lanes that take a value as is (or are empty)
                    for i in 0..lanes {
                        match tab[ms[i]] {
                            QIdx::Take(i0) => {
                                a[i] = at(blk.buf, i0, i).to_f64();
                                special |= 1 << i;
                            }
                            QIdx::Lerp { i0, i1, t: w } => {
                                a[i] = at(blk.buf, i0, i).to_f64();
                                b[i] = at(blk.buf, i1, i).to_f64();
                                t[i] = w;
                            }
                            QIdx::Empty => {
                                a[i] = f64::NAN;
                                special |= 1 << i;
                            }
                        }
                    }
                    lerp_lanes_var(lerp, &a, &b, &t, &mut vals, S::L);
                    if special != 0 {
                        for i in 0..lanes {
                            if (special >> i) & 1 == 1 {
                                vals[i] = a[i];
                            }
                        }
                    }
                }
                blk.outs[j].put(blk.p, &vals, lanes);
            }
        }
        Kern::Iqr { tlo, thi, sp, scale, omit } => {
            let ms = ms!();
            let f32m = sp.f32;
            // Without missing values every lane has all n values: the same ranks everywhere,
            // so whole vectors convert at once instead of four lookups per lane.
            let mut whole = [[0f64; MAXL]; 4];
            if !blk.any_missing {
                let ((j0, j1, _), (k0, k1, _)) = (tlo[n], thi[n]);
                for (w, r) in whole.iter_mut().zip([j0, j1, k0, k1]) {
                    lanes_f64(blk.buf[r], w);
                }
            }
            for i in 0..lanes {
                let m = if *omit { ms[i] } else { n };
                if m == 0 || (!*omit && ms[i] < n) {
                    vals[i] = f64::NAN;
                    continue;
                }
                let (j0, j1, g0) = tlo[m];
                let (k0, k1, g1) = thi[m];
                let (q0, q1) = if blk.any_missing {
                    (
                        sp.eval(at(blk.buf, j0, i).to_f64(), at(blk.buf, j1, i).to_f64(), g0),
                        sp.eval(at(blk.buf, k0, i).to_f64(), at(blk.buf, k1, i).to_f64(), g1),
                    )
                } else {
                    (sp.eval(whole[0][i], whole[1][i], g0), sp.eval(whole[2][i], whole[3][i], g1))
                };
                vals[i] = if f32m {
                    let mut d = (q1 as f32) - (q0 as f32);
                    if *scale != 1.0 {
                        d /= *scale as f32;
                    }
                    d as f64
                } else {
                    let mut d = q1 - q0;
                    if *scale != 1.0 {
                        d /= *scale;
                    }
                    d
                };
            }
            blk.outs[0].put(blk.p, &vals, lanes);
        }
        Kern::Mad { scale, omit } => {
            let ms = ms!();
            if job.sdt == DType::F32 {
                let len = crate::net::net_len(n);
                mad::<S, A::F32>(job, blk, scratch(&mut sc.f32, len, blk.m.token()), *scale, *omit, &ms, &mut vals);
            } else {
                let len = crate::net::net_len(n);
                mad::<S, A::F64>(job, blk, scratch(&mut sc.f64, len, blk.m.token()), *scale, *omit, &ms, &mut vals);
            }
            blk.outs[0].put(blk.p, &vals, lanes);
        }
        Kern::TrimMean { p, omit, .. } if *omit && blk.any_missing => {
            // scipy.stats.trim_mean(..., nan_policy="omit"): each lane trims int(p * m) of its
            // m valid values from each end (sorted first; missing values sort last).
            let ms = lanes_usize(blk.m);
            for i in 0..lanes {
                let m = ms[i];
                let l = (p * m as f64) as usize;
                let h = m.saturating_sub(l);
                vals[i] = if h > l {
                    let mut acc = 0f64;
                    for k in l..h {
                        acc += at(blk.buf, k, i).to_f64();
                    }
                    acc / (h - l) as f64
                } else {
                    f64::NAN
                };
            }
            blk.outs[0].put(blk.p, &vals, lanes);
        }
        Kern::TrimMean { lo, hi, .. } => {
            let mut acc = [0f64; MAXL];
            let mut tmp = [0f64; MAXL];
            for &v in &blk.buf[*lo..*hi] {
                lanes_f64(v, &mut tmp);
                for i in 0..S::L {
                    acc[i] += tmp[i];
                }
            }
            let c = (*hi - *lo) as f64;
            for i in 0..S::L {
                vals[i] = acc[i] / c;
            }
            // scipy.stats.trim_mean propagates NaN (nan_policy="propagate"), even when the NaN
            // would fall in the trimmed tail. (Under omit, blocks with missing values take the
            // per-lane arm above.)
            if blk.any_missing || hi == lo {
                let short = if blk.any_missing { fewer_than(blk.m, n) } else { 0 };
                for (i, v) in vals.iter_mut().enumerate().take(lanes) {
                    if (short >> i) & 1 == 1 || hi == lo {
                        *v = f64::NAN;
                    }
                }
            }
            blk.outs[0].put(blk.p, &vals, lanes);
        }
        Kern::ArgRank { rank, omit } => {
            argrank::<S>(job, blk, *rank, *omit, &ms!(), &mut vals);
            blk.outs[0].put(blk.p, &vals, lanes);
        }
        Kern::Clip(plan) => S::clip::<A>(blk.m.token(), job, plan, blk, sc),
        Kern::MinMax { .. } | Kern::Arg { .. } | Kern::WQuantile { .. } => unreachable!(),
    }
}

/// NumPy's `_lerp` for a whole block with a uniform weight `t`. Each arm is a straight loop
/// so the compiler vectorizes it.
#[inline(always)]
fn lerp_lanes(r: &Lerp, a: &[f64; MAXL], b: &[f64; MAXL], t: f64, out: &mut [f64; MAXL], l: usize) {
    let weak = matches!(r.form, crate::spec::QForm::Weak | crate::spec::QForm::WeakInt);
    let f32d = r.data == DType::F32;
    let f32c = r.compute == DType::F32;
    let f32s = r.sub_dtype == DType::F32;
    if !(t >= 0.5) {
        if f32c {
            let tc = t as f32;
            for i in 0..l {
                let d = if f32d { (b[i] as f32) - (a[i] as f32) } else { (b[i] - a[i]) as f32 };
                out[i] = ((a[i] as f32) + d * tc) as f64;
            }
        } else if f32d {
            for i in 0..l {
                let d = ((b[i] as f32) - (a[i] as f32)) as f64;
                out[i] = a[i] + d * t;
            }
        } else {
            for i in 0..l {
                out[i] = a[i] + (b[i] - a[i]) * t;
            }
        }
    } else if f32c {
        let omt = if weak { (1.0 - t) as f32 } else { 1.0f32 - t as f32 };
        for i in 0..l {
            let d = if f32d { (b[i] as f32) - (a[i] as f32) } else { (b[i] - a[i]) as f32 };
            let x = d * omt;
            out[i] = if f32s { ((b[i] as f32) - x) as f64 } else { b[i] - x as f64 };
        }
    } else {
        let omt = 1.0 - t;
        for i in 0..l {
            let d = if f32d { ((b[i] as f32) - (a[i] as f32)) as f64 } else { b[i] - a[i] };
            let x = d * omt;
            out[i] = if f32s { ((b[i] as f32) - (x as f32)) as f64 } else { b[i] - x };
        }
    }
}

/// `_lerp` with a weight per lane: both branches computed, then selected, so the loop has
/// no branches and vectorizes. Bit-identical to [`Lerp::eval`] lane by lane.
#[inline(always)]
fn lerp_lanes_var(r: &Lerp, a: &[f64; MAXL], b: &[f64; MAXL], t: &[f64; MAXL], out: &mut [f64; MAXL], l: usize) {
    let weak = matches!(r.form, crate::spec::QForm::Weak | crate::spec::QForm::WeakInt);
    let f32d = r.data == DType::F32;
    let f32s = r.sub_dtype == DType::F32;
    if r.compute == DType::F32 {
        for i in 0..l {
            let d = if f32d { (b[i] as f32) - (a[i] as f32) } else { (b[i] - a[i]) as f32 };
            let lo = (a[i] as f32) + d * (t[i] as f32);
            let omt = if weak { (1.0 - t[i]) as f32 } else { 1.0f32 - t[i] as f32 };
            let x = d * omt;
            let hi = if f32s { ((b[i] as f32) - x) as f64 } else { b[i] - x as f64 };
            out[i] = if t[i] >= 0.5 { hi } else { lo as f64 };
        }
    } else {
        for i in 0..l {
            let d = if f32d { ((b[i] as f32) - (a[i] as f32)) as f64 } else { b[i] - a[i] };
            let lo = a[i] + d * t[i];
            let x = d * (1.0 - t[i]);
            let hi = if f32s { ((b[i] as f32) - (x as f32)) as f64 } else { b[i] - x };
            out[i] = if t[i] >= 0.5 { hi } else { lo };
        }
    }
}

/// Lanes `g*C::L ..` of a sort-dtype vector as compute-dtype lanes.
#[inline(always)]
pub(crate) fn load_group<S: Vector, C: FVector<Token = S::Token>>(v: &S, g: usize) -> C {
    if let Some(&c) = (v as &dyn Any).downcast_ref::<C>() {
        return c; // same type: the whole vector
    }
    let e = &lanes(core::slice::from_ref(v))[g * C::L..][..C::L];
    let mut t = [C::splat(v.token(), C::E::ZERO)];
    for (d, &x) in lanes_mut(&mut t).iter_mut().zip(e) {
        *d = C::E::from_f64(x.to_f64());
    }
    t[0]
}

/// scipy.stats.median_abs_deviation: median(|x - median(x)|) / scale, in the data's float
/// dtype. The deviations of a sorted stack fall then rise, so a bitonic merger sorts them.
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
fn mad<S: SortVec, C: SortVec<Token = S::Token> + FVector>(
    job: &Job,
    blk: &Blk<S>,
    scratch: &mut [C],
    scale: f64,
    omit: bool,
    ms: &[usize; MAXL],
    vals: &mut [f64; MAXL],
) {
    let n = job.n;
    let t = blk.m.token();
    let groups = S::L / C::L;
    // `net_len(n)` vectors: the bitonic merger runs without bounds checks (only `n` are data)
    let d = &mut scratch[..crate::net::net_len(n)];
    // Without missing values every lane has all n values, so the middle ranks are the same in
    // every lane: read them as whole vectors instead of lane by lane.
    let uniform = !blk.any_missing;
    let (mut ulo, mut uhi) = ([S::E::ZERO; MAXL], [S::E::ZERO; MAXL]);
    if uniform {
        blk.buf[(n - 1) / 2].store(&mut ulo);
        blk.buf[n / 2].store(&mut uhi);
    }
    for g in 0..groups {
        // per-lane median in the compute dtype
        let mut med = [C::E::ZERO; MAXL];
        let mut mcnt = [C::E::ZERO; MAXL];
        for i in 0..C::L {
            let lane = g * C::L + i;
            let m = if omit { ms[lane] } else { n };
            mcnt[i] = C::E::from_usize(m);
            let (lo, hi) = if uniform {
                (ulo[lane], uhi[lane])
            } else if m == 0 {
                (S::E::ZERO, S::E::ZERO)
            } else {
                (at(blk.buf, (m - 1) / 2, lane), at(blk.buf, m / 2, lane))
            };
            med[i] = if m == 0 {
                C::E::ZERO
            } else if m % 2 == 1 {
                C::E::from_f64(hi.to_f64())
            } else {
                C::E::from_f64(np_mid(lo, hi))
            };
        }
        let medv = C::load(t, &med);
        let mv = C::load(t, &mcnt);
        let inf = C::splat(t, C::E::MAX);
        for (k, (dk, v)) in d.iter_mut().zip(blk.buf).enumerate() {
            let x: C = load_group::<S, C>(v, g);
            let dev = x.sub(medv).abs();
            let valid = C::splat(t, C::E::from_usize(k)).lt(mv);
            *dk = C::select(valid, dev, inf);
        }
        C::apply_net(t, d, &job.net_bitonic);
        let (mut dlo, mut dhi) = ([C::E::ZERO; MAXL], [C::E::ZERO; MAXL]);
        if uniform {
            d[(n - 1) / 2].store(&mut dlo);
            d[n / 2].store(&mut dhi);
        }
        for i in 0..C::L {
            let lane = g * C::L + i;
            if lane >= blk.lanes {
                break;
            }
            let m = if omit { ms[lane] } else { n };
            let bad = if omit { m == 0 } else { ms[lane] < n };
            if bad {
                vals[lane] = f64::NAN;
                continue;
            }
            let (lo, hi) = if uniform { (dlo[i], dhi[i]) } else { (at(d, (m - 1) / 2, i), at(d, m / 2, i)) };
            let r = if m % 2 == 1 { hi.to_f64() } else { np_mid(lo, hi) };
            vals[lane] = if TypeId::of::<C::E>() == TypeId::of::<f32>() {
                ((r as f32) / (scale as f32)) as f64
            } else {
                r / scale
            };
        }
    }
}

/// Which frame holds rank r in a stable argsort (NaN last): count values below the target,
/// then find the right occurrence of the target among equal values, in frame order.
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
fn argrank<S: Vector>(job: &Job, blk: &Blk<S>, rank: ArgRank, omit: bool, ms: &[usize; MAXL], vals: &mut [f64; MAXL]) {
    let n = job.n;
    let l = S::L;
    let t = blk.m.token();
    // Per-lane rank and target value.
    let mut rk = [S::E::ZERO; MAXL];
    let mut tv = [S::E::ZERO; MAXL];
    let mut nanreg = 0u64; // lanes whose rank lands in the missing tail
    let mut none = 0u64; // lanes with no answer (-1)
    for i in 0..l {
        let m = ms[i];
        let r = match rank {
            ArgRank::Fixed(r) => r,
            ArgRank::Median => {
                let c = if omit { m } else { n };
                if c == 0 {
                    none |= 1 << i;
                    0
                } else {
                    (c - 1) / 2
                }
            }
        };
        if r >= m {
            nanreg |= 1 << i;
            rk[i] = S::E::from_usize(r - m);
        } else {
            rk[i] = S::E::from_usize(r);
            tv[i] = at(blk.buf, r, i);
        }
    }
    let target = S::load(t, &tv);
    // occurrences of target strictly below it: count valid raw < target
    let one = S::splat(t, S::E::from_usize(1));
    let zero = S::splat(t, S::E::ZERO);
    let mut below = zero;
    for &x in &blk.raw[..n] {
        let mm = miss_mask(x, job.missing);
        below = S::select(x.lt(target).andnot(mm), below.add(one), below);
    }
    let mut want = [S::E::ZERO; MAXL];
    let mut bl = [S::E::ZERO; MAXL];
    below.store(&mut bl);
    for i in 0..l {
        want[i] = if (nanreg >> i) & 1 == 1 { rk[i] } else { S::E::from_usize(rk[i].to_usize() - bl[i].to_usize()) };
    }
    let wantv = S::load(t, &want);
    let mut occ = zero;
    let mut idx = S::splat(t, S::E::from_usize(SENTINEL));
    // lanes in the NaN region look for missing frames; others for frames equal to target
    let mut nr = [S::E::ZERO; MAXL];
    for i in 0..l {
        nr[i] = S::E::from_usize(((nanreg >> i) & 1) as usize);
    }
    let in_nan = S::load(t, &nr).eq(one);
    for (k, &x) in blk.raw[..n].iter().enumerate() {
        let mm = miss_mask(x, job.missing);
        let hit_val = x.eq(target).andnot(mm);
        let hit = mm.and(in_nan).or(hit_val.andnot(in_nan));
        let take = hit.and(occ.eq(wantv));
        idx = S::select(take, S::splat(t, S::E::from_usize(k)), idx);
        occ = S::select(hit, occ.add(one), occ);
    }
    let ix = lanes_usize(idx);
    for i in 0..blk.lanes {
        vals[i] = if (none >> i) & 1 == 1 || ix[i] >= n { -1.0 } else { ix[i] as f64 };
    }
}
