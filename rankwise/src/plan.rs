//! Validation and planning: turn an [`Op`] over a [`RawStack`] into a [`Job`], then run it.

use crate::arch;
use crate::clip::ClipPlan;
use crate::engine::{Job, Kern, Missing, Unit};
use crate::layout::{collapse, RawMask, RawOut, RawStack};
use crate::net;
use crate::netgen;
use crate::quantile::{quantile_index, Lerp, QIdx, ScipyLinear};
use crate::rolling::{Rolling, Windows};
use crate::rows::Trusted;
use crate::simd::{resolve_isa, Isa};
use crate::spec::{ArgRank, Combine, DType, NanPolicy, Op, Precision, Rejection};
use crate::{Error, Result, MAX_FRAMES};

/// Stacks at least this deep read through the staging tile: more concurrent frame streams
/// than the hardware prefetchers track make direct loads latency-bound (measured 1.7x faster
/// at 127 frames, slower at 63).
const DEEP_STAGE: usize = 96;

/// Stacks at least this deep whose frames collide in the L2 set bits read through the tile.
/// With 2 MiB pages (NumPy madvises large arrays) a contiguous stack of 2^k-byte frames
/// lands every stream in one L2 set: staging halved the time at 63 frames of 1024×1024.
const CONFLICT_STAGE: usize = 48;

/// Shallower stacks whose frames collide in the L2 set bits use skewed reads instead: at
/// least this many frames sharing a set is what makes the conflict cost (measured 1.4x at 31
/// frames of 1024×1024 on 2 MiB pages; skewed reads bring it to 1.1x of padded frames).
const SKEW_SHARE: usize = 8;

/// The most frames that start in one L2 set (address bits 6..16: 2048 sets of 64-byte lines,
/// as in a 2 MiB 16-way L2; with 2 MiB pages these bits are physical too).
fn set_share(frames: &[*const u8]) -> usize {
    let mut buckets = std::collections::HashMap::new();
    for &f in frames {
        *buckets.entry((f.addr() >> 6) & 0x7FF).or_insert(0usize) += 1;
    }
    buckets.values().copied().max().unwrap_or(0)
}

/// How kernels read the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Staging {
    /// Choose per call: a tile when the layout needs it (non-unit pixel stride, dtype
    /// conversion), when the stack is deep (96+ frames), or when 48+ frames collide in the L2
    /// set bits (power-of-two frame strides); skewed reads when 8 or more frames of a
    /// shallower stack collide; otherwise direct.
    #[default]
    Auto,
    /// Direct reads, except where the layout needs a tile.
    Never,
    /// Always through a tile.
    Always,
    /// Skewed reads (frame groups read a few cache lines apart), except where the layout
    /// needs a tile.
    Skew,
}

/// Per-frame normalization `x * scale[k] + offset[k]`, applied on load (two roundings).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Normalize {
    pub scale: Option<Vec<f64>>,
    pub offset: Option<Vec<f64>>,
}

/// Execution and missing-data options shared by every call.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Options {
    /// NaN handling (floats) or `nodata` handling (integers).
    pub nan: NanPolicy,
    /// Integer value that marks missing data (u16 input). Missing values are always
    /// omitted, as NaN is in the `nan*` functions.
    pub nodata: Option<f64>,
    pub normalize: Option<Normalize>,
    /// Per-frame weights for clipped means.
    pub weights: Option<Vec<f64>>,
    /// Force an ISA (default: `RANKWISE_ISA`, else the fastest available).
    pub isa: Option<Isa>,
    /// Worker threads; 0 or 1 runs on the calling thread.
    pub threads: usize,
    pub staging: Staging,
}

/// The dtype rankwise writes for `op` on `input` when the caller does not choose one.
pub fn natural_dtype(op: &Op, input: DType) -> DType {
    match op {
        Op::SelectRanks(_) | Op::Min | Op::Max | Op::Range => input,
        Op::Median => match input {
            DType::F32 => DType::F32,
            _ => DType::F64,
        },
        Op::Quantile(q) => Lerp::new(input, q.form, None, q.out_rounding).natural_dtype(
            q.method.is_discrete()
                || (q.form == crate::spec::QForm::WeakInt && q.method == crate::spec::QuantileMethod::Linear),
        ),
        Op::ArgMin | Op::ArgMax | Op::ArgRank(_) => DType::I64,
        Op::TrimMean(_) | Op::Iqr { .. } | Op::Mad { .. } => match input {
            DType::F32 => DType::F32,
            _ => DType::F64,
        },
        Op::Clip(_) => match input {
            DType::F64 => DType::F64,
            _ => DType::F32,
        },
    }
}

fn needed_union(tab: &[QIdx], n: usize, out: &mut Vec<usize>) {
    match tab[n] {
        QIdx::Take(i) => out.push(i),
        QIdx::Lerp { i0, i1, .. } => {
            out.push(i0);
            out.push(i1);
        }
        QIdx::Empty => {}
    }
}

/// Validate and plan. `outs` must have [`Op::n_outputs`] entries.
pub(crate) fn plan(stack: &RawStack, op: &Op, outs: &[RawOut], mask: Option<&RawMask>, opts: &Options) -> Result<Job> {
    let n = stack.frames.len();
    if n == 0 || n > MAX_FRAMES {
        return Err(Error::BadDepth(n));
    }
    let in_dtype = stack.dtype;
    if !matches!(in_dtype, DType::F32 | DType::F64 | DType::U16) {
        return Err(Error::DType(format!("input must be float32, float64 or uint16, got {}", in_dtype.name())));
    }
    if outs.len() != op.n_outputs() {
        return Err(Error::Shape(format!("{:?} writes {} outputs, got {}", op, op.n_outputs(), outs.len())));
    }
    if stack.shape.len() != stack.strides.len() {
        return Err(Error::Shape("input shape and strides differ in length".into()));
    }
    let isa = resolve_isa(opts.isa)?;
    let omit = opts.nan == NanPolicy::Omit || (in_dtype == DType::U16 && opts.nodata.is_some());
    let has_norm = opts.normalize.as_ref().map(|z| z.scale.is_some() || z.offset.is_some()).unwrap_or(false);
    let sdt = if in_dtype == DType::U16 && has_norm { DType::F32 } else { in_dtype };
    if let Some(v) = opts.nodata {
        if in_dtype != DType::U16 {
            return Err(Error::Param("nodata applies to integer input; floats use NaN".into()));
        }
        if !(v >= 0.0 && v <= 65535.0 && v.fract() == 0.0) {
            return Err(Error::Param(format!("nodata {v} is not a uint16 value")));
        }
    }
    let missing = match (sdt, op) {
        (DType::U16, _) => match opts.nodata {
            Some(v) => Missing::NoData(v as u16),
            None => Missing::None,
        },
        (_, Op::Clip(c)) if c.mask_infinite => Missing::NonFinite,
        _ => Missing::Nan,
    };
    let norm = if has_norm {
        let z = opts.normalize.as_ref().unwrap();
        let s = z.scale.clone().unwrap_or_else(|| vec![1.0; n]);
        let o = z.offset.clone().unwrap_or_else(|| vec![0.0; n]);
        if s.len() != n || o.len() != n {
            return Err(Error::Shape(format!("normalization needs {n} scales and offsets")));
        }
        Some((s, o))
    } else {
        None
    };
    if let Some(w) = &opts.weights {
        if w.len() != n {
            return Err(Error::Shape(format!("{} weights for {n} frames", w.len())));
        }
        if !matches!(op, Op::Clip(_)) {
            return Err(Error::Param("weights apply to clipped means only".into()));
        }
        if w.iter().any(|x| !(x.is_finite() && *x >= 0.0)) {
            return Err(Error::Param("weights must be finite and non-negative".into()));
        }
    }
    let unroll = arch::unroll_for(isa, sdt);
    let full_sort = || net::plan(n, None, unroll);
    let mut fast_needed: Option<Vec<usize>> = None;

    let kern = match op {
        Op::SelectRanks(r) => {
            if let Some(&bad) = r.iter().find(|&&k| k >= n) {
                return Err(Error::Param(format!("rank {bad} out of range for {n} frames")));
            }
            fast_needed = Some(r.clone());
            Kern::Select { ranks: r.clone() }
        }
        Op::Median => {
            fast_needed = Some(netgen::median_ranks(n));
            Kern::Median { omit }
        }
        Op::Quantile(q) => {
            if q.q.is_empty() {
                return Err(Error::Param("no quantiles requested".into()));
            }
            if q.q.iter().any(|x| !(*x >= 0.0 && *x <= 1.0)) {
                return Err(Error::Param("Quantiles must be in the range [0, 1]".into()));
            }
            let tabs: Vec<Vec<QIdx>> =
                q.q.iter().map(|&qq| (0..=n).map(|m| quantile_index(q.method, q.form, m, qq)).collect()).collect();
            let mut need = Vec::new();
            for t in &tabs {
                needed_union(t, n, &mut need);
            }
            fast_needed = Some(need);
            let lerp = Lerp::new(sdt_for_lerp(in_dtype, sdt), q.form, q.out_dtype, q.out_rounding);
            Kern::Quantile { tabs, lerp, omit }
        }
        Op::Iqr { lo, hi, scale } => {
            if !(lo.is_finite() && hi.is_finite()) {
                return Err(Error::Param("`rng` must not contain NaNs.".into()));
            }
            let (a, b) = if lo < hi { (lo / 100.0, hi / 100.0) } else { (hi / 100.0, lo / 100.0) };
            if a < 0.0 || b > 1.0 {
                return Err(Error::Param("Elements of `rng` must be in the range [0, 100].".into()));
            }
            // uint16 widened to float32 (normalization; moving windows' float32 promotion)
            // interpolates like float32 data, as quantiles and MAD do
            let sp = ScipyLinear { f32: sdt_for_lerp(in_dtype, sdt) == DType::F32 };
            let tlo: Vec<_> = (0..=n).map(|m| if m == 0 { (0, 0, 0.0) } else { sp.index(a, m) }).collect();
            let thi: Vec<_> = (0..=n).map(|m| if m == 0 { (0, 0, 0.0) } else { sp.index(b, m) }).collect();
            fast_needed = Some(vec![tlo[n].0, tlo[n].1, thi[n].0, thi[n].1]);
            Kern::Iqr { tlo, thi, sp, scale: *scale, omit }
        }
        Op::Mad { scale } => {
            if !(*scale > 0.0) {
                return Err(Error::Param("scale must be positive".into()));
            }
            Kern::Mad { scale: *scale, omit }
        }
        Op::TrimMean(p) => {
            if !(p.is_finite() && *p >= 0.0) {
                return Err(Error::Param("proportiontocut must be a non-negative number".into()));
            }
            let lo = (p * n as f64) as usize;
            if lo > n.saturating_sub(lo) {
                return Err(Error::Param("Proportion too big.".into()));
            }
            let hi = n - lo;
            fast_needed = Some((lo..hi).collect());
            Kern::TrimMean { lo, hi, p: *p, omit }
        }
        Op::Min => Kern::MinMax { which: 0, omit },
        Op::Max => Kern::MinMax { which: 1, omit },
        Op::Range => Kern::MinMax { which: 2, omit },
        Op::ArgMin => Kern::Arg { max: false, omit },
        Op::ArgMax => Kern::Arg { max: true, omit },
        Op::ArgRank(r) => {
            match r {
                ArgRank::Fixed(k) => {
                    if *k >= n {
                        return Err(Error::Param(format!("rank {k} out of range for {n} frames")));
                    }
                    fast_needed = Some(vec![*k]);
                }
                ArgRank::Median => fast_needed = Some(vec![(n - 1) / 2]),
            }
            Kern::ArgRank { rank: *r, omit }
        }
        Op::Clip(c) => {
            c.validate()?;
            if matches!(c.rejection, Rejection::MedianSigma { .. }) {
                // Its result is the mean of the stack with rejected values replaced by the
                // median; neither another combine nor weights is implemented for that stack.
                if c.combine != Combine::Mean {
                    return Err(Error::Param("median sigma clipping combines with the mean only".into()));
                }
                if opts.weights.is_some() {
                    return Err(Error::Param("weights are not supported with median sigma clipping".into()));
                }
            }
            if c.precision == Precision::F32 && sdt != DType::F32 {
                return Err(Error::Param("f32 precision needs float32 input".into()));
            }
            if opts.weights.is_some() && !matches!(c.combine, Combine::Mean | Combine::Sum) {
                return Err(Error::Param("weights apply to mean or sum combines".into()));
            }
            Kern::Clip(ClipPlan {
                rej: c.rejection,
                combine: c.combine,
                f32: c.precision == Precision::F32,
                weights: opts.weights.clone(),
                has_mask: mask.is_some(),
            })
        }
    };

    if let Some(m) = mask {
        if !matches!(op, Op::Clip(_)) {
            return Err(Error::Param("a rejection map applies to clipping only".into()));
        }
        if m.frames.len() != n {
            return Err(Error::Shape("rejection map needs one frame per input frame".into()));
        }
        if !matches!(m.dtype, DType::Bool | DType::U8) {
            return Err(Error::DType("rejection map must be bool or uint8".into()));
        }
    }

    let net_full = full_sort();
    let net_fast = match &fast_needed {
        Some(r) => net::plan(n, Some(r), unroll),
        None => net_full.clone(),
    };
    let net_bitonic = net::bitonic_plan(n);

    let out_strides: Vec<&[isize]> =
        outs.iter().map(|o| if o.ptr.is_null() { stack.strides_zero() } else { o.strides }).collect();
    let space = collapse(stack.shape, stack.strides, &out_strides, mask.map(|m| m.strides))?;
    let esz = in_dtype.size() as isize;
    // Direct reads borrow each row of each frame as a slice, which needs every row start
    // aligned for the dtype.
    let aligned = stack.frames.iter().all(|&p| p.addr().is_multiple_of(esz as usize))
        && space.outer_in.iter().all(|s| s % esz == 0);
    let need_stage = space.npix > 0 && (space.in_ps != esz || sdt != in_dtype || !aligned);
    let share = if n >= SKEW_SHARE { set_share(stack.frames) } else { 0 };
    let staged = match opts.staging {
        Staging::Always => true,
        Staging::Never | Staging::Skew => need_stage,
        Staging::Auto => need_stage || n >= DEEP_STAGE || (n >= CONFLICT_STAGE && share >= 16),
    };
    let skew = !staged
        && match opts.staging {
            Staging::Skew => true,
            Staging::Auto => share >= SKEW_SHARE,
            _ => false,
        };
    Ok(Job {
        n,
        in_dtype,
        sdt,
        space,
        missing,
        // widened uint16 (normalization) loses the marker in `missing`; staging keeps it
        stage_nodata: if in_dtype == DType::U16 && sdt != DType::U16 { opts.nodata.map(|v| v as u16) } else { None },
        norm,
        kern,
        net_fast,
        net_full,
        net_bitonic,
        staged,
        skew,
        isa,
        threads: opts.threads.max(1),
        windows: None,
    })
}

fn sdt_for_lerp(input: DType, sdt: DType) -> DType {
    if input == DType::U16 && sdt == DType::F32 {
        // normalized integers interpolate like float32 data
        DType::F32
    } else {
        input
    }
}

impl RawStack<'_> {
    fn strides_zero(&self) -> &'static [isize] {
        const Z: [isize; 32] = [0; 32];
        &Z[..self.shape.len().min(32)]
    }
}

/// Split the work into units for `threads` workers.
fn units(job: &Job) -> Vec<Unit> {
    if job.windows.as_ref().is_some_and(|w| w.roll.count == 0) {
        return vec![];
    }
    let rows = job.space.rows();
    let npix = job.space.npix;
    if npix == 0 || rows == 0 {
        return vec![];
    }
    let t = job.threads;
    let total = rows * npix;
    let target = if t <= 1 { usize::MAX } else { (total / (t * 8)).max(4096) };
    let mut v = Vec::new();
    for r in 0..rows {
        if npix <= target {
            v.push(Unit { row: r, p0: 0, p1: npix });
        } else {
            let chunk = target.div_ceil(64) * 64;
            let mut p = 0;
            while p < npix {
                let e = (p + chunk).min(npix);
                v.push(Unit { row: r, p0: p, p1: e });
                p = e;
            }
        }
    }
    v
}

pub(crate) fn execute(job: Trusted<'_>) -> Result<()> {
    execute_all(vec![job])
}

/// Run several jobs (the groups of a grouped reduction) on one set of workers: each worker
/// takes units from the first job with any left.
pub(crate) fn execute_all(jobs: Vec<Trusted<'_>>) -> Result<()> {
    let mut works = Vec::with_capacity(jobs.len());
    for job in jobs {
        let d = arch::Dispatch::new(job.isa).ok_or(Error::UnsupportedIsa(job.isa.name()))?;
        let us = units(&job);
        works.push((d, job.units(us)));
    }
    let total: usize = works.iter().map(|w| w.1.len()).sum();
    if total == 0 {
        return Ok(());
    }
    let threads = works.iter().map(|w| w.1.job().threads).max().unwrap_or(1);
    let run = || {
        for (d, work) in &works {
            while let Some((u, io)) = work.take() {
                arch::run(*d, work.job(), io, u);
            }
        }
    };
    // WebAssembly without shared memory has no threads: run on the calling thread (callers
    // parallelize with one instance per Web Worker / worker_thread instead).
    if threads <= 1 || total == 1 || cfg!(all(target_family = "wasm", not(target_feature = "atomics"))) {
        run();
        return Ok(());
    }
    let workers = threads.min(total);
    // rayon's global pool, at most `threads` workers at once. (Building a ThreadPool here
    // spawned and joined `threads` OS threads on every call.)
    #[cfg(feature = "rayon")]
    rayon::scope(|s| {
        for _ in 0..workers {
            s.spawn(|_| run());
        }
    });
    #[cfg(not(feature = "rayon"))]
    {
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(run);
            }
        });
    }
    Ok(())
}

/// Compute `op` over a raw strided stack.
///
/// # Safety
/// For the duration of the call: every frame pointer must be valid for reads of initialized
/// elements over `shape`/`strides`, which nothing writes; every non-null output (and every
/// rejection-map frame) must be valid for writes over its strides; and outputs must not
/// overlap inputs, each other or themselves. Debug builds check the overlap part and panic
/// before touching memory if it does not hold: exactly for contiguous layouts and any layouts
/// whose extents are apart, at any size; element by element otherwise, for calls of up to 2^20
/// elements read and written.
pub unsafe fn reduce_raw(
    stack: &RawStack,
    op: &Op,
    outs: &[RawOut],
    mask: Option<&RawMask>,
    opts: &Options,
) -> Result<()> {
    let job = plan(stack, op, outs, mask, opts)?;
    // Debug builds check that no output overlaps the input, another output or itself.
    #[cfg(debug_assertions)]
    crate::contract::check(&job, stack, outs, mask, None);
    // SAFETY: `job` was planned from these same arguments, and this function's contract is
    // `Trusted::new`'s.
    execute(unsafe { Trusted::new(&job, stack, outs, mask) })
}

/// Moving-window reduction ([`Rolling`]) over a raw strided stack.
///
/// `outs[j]` is output `j` of window 0, laid out over the non-reduced dimensions; window `t`'s
/// output `j` starts `t * out_window_strides[j]` bytes after it. Supported ops: median,
/// quantiles, rank selection, min / max / range, IQR, MAD and rejection (without weights or
/// a rejection map). Missing values are always skipped (as the `nan*` reductions do) and
/// windows with fewer than `min_count` valid values get NaN (`nodata` for integer outputs).
/// Normalization takes one scale and offset per frame of the stack. The stack may hold any
/// number of frames; the window at most [`MAX_FRAMES`].
///
/// # Safety
/// As [`reduce_raw`], with every output's layout extended over all `roll.count` windows.
/// Debug builds check the overlap part.
pub unsafe fn reduce_rolling_raw(
    stack: &RawStack,
    roll: &Rolling,
    op: &Op,
    outs: &[RawOut],
    out_window_strides: &[isize],
    opts: &Options,
) -> Result<()> {
    let job = plan_rolling(stack, roll, op, outs, out_window_strides, opts)?;
    #[cfg(debug_assertions)]
    crate::contract::check(&job, stack, outs, None, Some((roll.count, out_window_strides)));
    // SAFETY: `job` was planned from these same arguments (its windows from `roll` and
    // `out_window_strides`), and this function's contract is `Trusted::new`'s.
    execute(unsafe { Trusted::new(&job, stack, outs, None) })
}

/// Validate a moving-window reduction and plan it as a stack of one window, then hand it
/// every frame (normalization is per frame of the whole stack).
pub(crate) fn plan_rolling(
    stack: &RawStack,
    roll: &Rolling,
    op: &Op,
    outs: &[RawOut],
    out_window_strides: &[isize],
    opts: &Options,
) -> Result<Job> {
    let nf = stack.frames.len();
    let w = roll.window;
    if nf == 0 {
        return Err(Error::BadDepth(0));
    }
    if w == 0 || w > MAX_FRAMES {
        return Err(Error::BadDepth(w));
    }
    if roll.step == 0 {
        return Err(Error::Param("rolling step must be at least 1".into()));
    }
    if !(1..=w).contains(&roll.min_count) {
        return Err(Error::Param(format!("min_count must be in 1..={w}, got {}", roll.min_count)));
    }
    if out_window_strides.len() != outs.len() {
        return Err(Error::Shape(format!("{} window strides for {} outputs", out_window_strides.len(), outs.len())));
    }
    match op {
        Op::Median
        | Op::Quantile(_)
        | Op::SelectRanks(_)
        | Op::Min
        | Op::Max
        | Op::Range
        | Op::Iqr { .. }
        | Op::Mad { .. }
        | Op::Clip(_) => {}
        _ => return Err(Error::Param(format!("{op:?} has no moving-window form"))),
    }
    if opts.weights.is_some() {
        return Err(Error::Param("weights do not apply to moving windows".into()));
    }
    let mut o = opts.clone();
    o.nan = NanPolicy::Omit;
    let norm = match &opts.normalize {
        Some(z) if z.scale.is_some() || z.offset.is_some() => {
            let s = z.scale.clone().unwrap_or_else(|| vec![1.0; nf]);
            let of = z.offset.clone().unwrap_or_else(|| vec![0.0; nf]);
            if s.len() != nf || of.len() != nf {
                return Err(Error::Shape(format!("normalization needs {nf} scales and offsets")));
            }
            o.normalize = Some(Normalize { scale: Some(vec![1.0; w]), offset: Some(vec![0.0; w]) });
            Some((s, of))
        }
        _ => None,
    };
    // Planning reads the frame addresses only to choose a read path, which windows do not use.
    let frames_w: Vec<*const u8> = (0..w).map(|k| stack.frames[k.min(nf - 1)]).collect();
    let mut job = plan(&RawStack { frames: &frames_w, ..*stack }, op, outs, None, &o)?;
    job.norm = norm;
    job.windows = Some(Windows { roll: *roll, frames: nf, out_ts: out_window_strides.to_vec() });
    Ok(job)
}

/// Reduce each group of frames on its own: `groups[g]` lists the frames (indices into
/// `stack.frames`) of group `g`, and group `g`'s output `j` starts `g * out_group_strides[j]`
/// bytes after `outs[j]`. Per-frame weights and normalization follow their frames;
/// arg-variants report positions within the group. All groups run on one set of workers.
///
/// # Safety
/// As [`reduce_raw`], with every output's layout extended over all groups. Debug builds
/// check the overlap part.
pub unsafe fn reduce_groups_raw(
    stack: &RawStack,
    groups: &[Vec<usize>],
    op: &Op,
    outs: &[RawOut],
    out_group_strides: &[isize],
    opts: &Options,
) -> Result<()> {
    if out_group_strides.len() != outs.len() {
        return Err(Error::Shape(format!("{} group strides for {} outputs", out_group_strides.len(), outs.len())));
    }
    let nf = stack.frames.len();
    let mut frames = Vec::with_capacity(groups.len());
    let mut gouts = Vec::with_capacity(groups.len());
    for (g, idx) in groups.iter().enumerate() {
        check_group(g, idx, nf)?;
        frames.push(idx.iter().map(|&k| stack.frames[k]).collect::<Vec<_>>());
        gouts.push(
            outs.iter()
                .zip(out_group_strides)
                .map(|(o, &gs)| RawOut {
                    // null stays null ("not requested")
                    ptr: if o.ptr.is_null() { o.ptr } else { o.ptr.wrapping_offset((g as isize).wrapping_mul(gs)) },
                    ..*o
                })
                .collect::<Vec<_>>(),
        );
    }
    let stacks: Vec<RawStack> = frames.iter().map(|f| RawStack { frames: f, ..*stack }).collect();
    let mut jobs = Vec::with_capacity(groups.len());
    for ((st, go), idx) in stacks.iter().zip(&gouts).zip(groups) {
        jobs.push(plan(st, op, go, None, &group_opts(opts, idx, nf)?)?);
    }
    // Groups share the layout (and so `space`): one check covers every group's outputs.
    #[cfg(debug_assertions)]
    if let Some(j) = jobs.first() {
        crate::contract::check(j, stack, outs, None, Some((groups.len(), out_group_strides)));
    }
    let mut trusted = Vec::with_capacity(jobs.len());
    for ((j, st), go) in jobs.iter().zip(&stacks).zip(&gouts) {
        // SAFETY: each job was planned from its group's frames and outputs; this function's
        // contract makes every group's frames readable and its outputs writable, and no output
        // element of one group overlaps anything another group reads or writes.
        trusted.push(unsafe { Trusted::new(j, st, go, None) });
    }
    execute_all(trusted)
}

/// Fails unless group `g` lists between 1 and `MAX_FRAMES` frames of `nf`.
pub(crate) fn check_group(g: usize, idx: &[usize], nf: usize) -> Result<()> {
    if idx.is_empty() {
        return Err(Error::Param(format!("group {g} has no frames")));
    }
    if let Some(&bad) = idx.iter().find(|&&k| k >= nf) {
        return Err(Error::Param(format!("group {g} names frame {bad} of {nf}")));
    }
    Ok(())
}

/// `opts` for the group of frames `idx` of `nf`: per-frame weights and normalization follow
/// their frames.
pub(crate) fn group_opts(opts: &Options, idx: &[usize], nf: usize) -> Result<Options> {
    let pick = |v: &Option<Vec<f64>>, what: &str| -> Result<Option<Vec<f64>>> {
        match v {
            None => Ok(None),
            Some(v) if v.len() == nf => Ok(Some(idx.iter().map(|&k| v[k]).collect())),
            Some(v) => Err(Error::Shape(format!("{} {what} for {nf} frames", v.len()))),
        }
    };
    let mut o = opts.clone();
    o.weights = pick(&opts.weights, "weights")?;
    o.normalize = match &opts.normalize {
        Some(z) => Some(Normalize { scale: pick(&z.scale, "scales")?, offset: pick(&z.offset, "offsets")? }),
        None => None,
    };
    Ok(o)
}

/// Describe how a call would run: ISA, lanes, network size and path.
pub fn describe(stack: &RawStack, op: &Op, opts: &Options) -> Result<String> {
    let outs: Vec<RawOut> = (0..op.n_outputs()).map(|_| RawOut::none()).collect();
    let job = plan(stack, op, &outs, None, opts)?;
    Ok(format!(
        "isa={} lanes={} sort_dtype={} n={} comparators(fast)={} comparators(full)={} path={} rows={} pixels/row={}",
        job.isa,
        arch::lanes_for(job.isa, job.sdt),
        job.sdt.name(),
        job.n,
        job.net_fast.comparators(),
        job.net_full.comparators(),
        if job.staged {
            "staged"
        } else if job.skew {
            "skewed"
        } else {
            "direct"
        },
        job.space.rows(),
        job.space.npix,
    ))
}

/// Comparators in the network rankwise runs for ranks `needed` of `n` values.
pub fn network_size(n: usize, needed: Option<&[usize]>) -> usize {
    match needed {
        None => netgen::batcher(n).len(),
        Some(r) => netgen::prune(&netgen::batcher(n), n, r).len(),
    }
}
