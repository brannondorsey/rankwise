//! Safe API over frame lists: one slice per frame, every slice the same length.

use crate::layout::{RawMask, RawOut, RawStack};
use crate::plan::{check_group, execute, execute_all, group_opts, plan, plan_rolling, Options};
use crate::rolling::Rolling;
use crate::rows::Trusted;
use crate::spec::{Clip, DType, NanPolicy, Op, QForm, QuantileSpec};
use crate::{Error, Result};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for u16 {}
}

/// Input element types: `f32`, `f64`, `u16`. Sealed: frames are read as elements of `DTYPE`,
/// so only types that are exactly those bytes, valid for every bit pattern, implement it.
///
/// ```compile_fail
/// #[derive(Clone, Copy)]
/// struct Byte(u8);
/// // would read eight bytes per one-byte element
/// impl rankwise::Sample for Byte {
///     const DTYPE: rankwise::DType = rankwise::DType::F64;
/// }
/// ```
pub trait Sample: sealed::Sealed + Copy + Send + Sync + 'static {
    const DTYPE: DType;
}
impl Sample for f32 {
    const DTYPE: DType = DType::F32;
}
impl Sample for f64 {
    const DTYPE: DType = DType::F64;
}
impl Sample for u16 {
    const DTYPE: DType = DType::U16;
}

/// A caller-owned output buffer.
pub enum Out<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
    U16(&'a mut [u16]),
    I32(&'a mut [i32]),
    I64(&'a mut [i64]),
    /// Not requested.
    None,
}

impl Out<'_> {
    pub(crate) fn raw(&mut self) -> (RawOut<'static>, Option<usize>) {
        static S4: [isize; 1] = [4];
        static S8: [isize; 1] = [8];
        static S2: [isize; 1] = [2];
        let (ptr, dtype, strides, len): (*mut u8, DType, &'static [isize], usize) = match self {
            Out::F32(s) => (s.as_mut_ptr() as *mut u8, DType::F32, &S4, s.len()),
            Out::F64(s) => (s.as_mut_ptr() as *mut u8, DType::F64, &S8, s.len()),
            Out::U16(s) => (s.as_mut_ptr() as *mut u8, DType::U16, &S2, s.len()),
            Out::I32(s) => (s.as_mut_ptr() as *mut u8, DType::I32, &S4, s.len()),
            Out::I64(s) => (s.as_mut_ptr() as *mut u8, DType::I64, &S8, s.len()),
            Out::None => return (RawOut::none(), None),
        };
        (RawOut { ptr, dtype, strides }, Some(len))
    }
}

impl<'a> From<&'a mut [f32]> for Out<'a> {
    fn from(s: &'a mut [f32]) -> Self {
        Out::F32(s)
    }
}
impl<'a> From<&'a mut [f64]> for Out<'a> {
    fn from(s: &'a mut [f64]) -> Self {
        Out::F64(s)
    }
}
impl<'a> From<&'a mut [u16]> for Out<'a> {
    fn from(s: &'a mut [u16]) -> Self {
        Out::U16(s)
    }
}
impl<'a> From<&'a mut [i64]> for Out<'a> {
    fn from(s: &'a mut [i64]) -> Self {
        Out::I64(s)
    }
}
impl<'a> From<&'a mut Vec<f32>> for Out<'a> {
    fn from(s: &'a mut Vec<f32>) -> Self {
        Out::F32(s.as_mut_slice())
    }
}

/// Reduce a list of frames with any [`Op`]. `outs` needs [`Op::n_outputs`] entries, each as
/// long as a frame (or [`Out::None`] for optional outputs). `mask`, when given, receives the
/// rejection map (one slice per frame; clipping only).
pub fn reduce_frames<T: Sample>(
    frames: &[&[T]],
    op: &Op,
    outs: &mut [Out],
    mask: Option<&mut [&mut [bool]]>,
    opts: &Options,
) -> Result<()> {
    let n = frames.len();
    if n == 0 {
        return Err(Error::BadDepth(0));
    }
    let npix = frames[0].len();
    if let Some(i) = frames.iter().position(|f| f.len() != npix) {
        return Err(Error::Shape(format!("frame {i} has {} pixels, frame 0 has {npix}", frames[i].len())));
    }
    let ptrs: Vec<*const u8> = frames.iter().map(|f| f.as_ptr() as *const u8).collect();
    let shape = [npix];
    let strides = [core::mem::size_of::<T>() as isize];
    let stack = RawStack { dtype: T::DTYPE, frames: &ptrs, shape: &shape, strides: &strides };
    let mut raws = Vec::with_capacity(outs.len());
    for (j, o) in outs.iter_mut().enumerate() {
        let (r, len) = o.raw();
        if let Some(l) = len {
            if l != npix {
                return Err(Error::Shape(format!("output {j} has {l} elements, frames have {npix}")));
            }
        }
        raws.push(r);
    }
    let mut mask = mask;
    let mptrs: Vec<*mut u8> = match mask.as_deref_mut() {
        Some(m) => {
            if m.len() != n || m.iter().any(|s| s.len() != npix) {
                return Err(Error::Shape("rejection map must match the frames".into()));
            }
            m.iter_mut().map(|s| s.as_mut_ptr() as *mut u8).collect()
        }
        None => vec![],
    };
    let mstrides = [1isize];
    let rm = RawMask { frames: &mptrs, dtype: DType::Bool, strides: &mstrides };
    let job = plan(&stack, op, &raws, mask.is_some().then_some(&rm), opts)?;
    // The plan only described the layout; the borrows themselves are what `execute` touches.
    execute(Trusted::borrowed(&job, frames, outs, mask))
}

/// Check that `frames` are at least one, all one length; return that length.
fn frame_len<T: Sample>(frames: &[&[T]]) -> Result<usize> {
    let npix = frames.first().ok_or(Error::BadDepth(0))?.len();
    if let Some(i) = frames.iter().position(|f| f.len() != npix) {
        return Err(Error::Shape(format!("frame {i} has {} pixels, frame 0 has {npix}", frames[i].len())));
    }
    Ok(npix)
}

/// `frames` as a one-dimensional raw stack (the addresses only describe the layout to the
/// planner; the borrows are what runs).
fn with_stack<T: Sample, R>(frames: &[&[T]], npix: usize, f: impl FnOnce(&RawStack) -> R) -> R {
    let ptrs: Vec<*const u8> = frames.iter().map(|f| f.as_ptr() as *const u8).collect();
    let shape = [npix];
    let strides = [core::mem::size_of::<T>() as isize];
    f(&RawStack { dtype: T::DTYPE, frames: &ptrs, shape: &shape, strides: &strides })
}

/// Check that every requested output holds `per` results of `npix` values; return their raw
/// forms (layout only).
fn batch_outs(outs: &mut [Out], per: usize, npix: usize) -> Result<Vec<RawOut<'static>>> {
    let mut raws = Vec::with_capacity(outs.len());
    for (j, o) in outs.iter_mut().enumerate() {
        let (r, len) = o.raw();
        if let Some(l) = len {
            if Some(l) != per.checked_mul(npix) {
                return Err(Error::Shape(format!("output {j} has {l} elements, expected {per} × {npix}")));
            }
        }
        raws.push(r);
    }
    Ok(raws)
}

/// Moving-window reduction over a list of frames. Each output holds `roll.count` windows of
/// `npix` values, window `t` at `[t * npix .. (t + 1) * npix]`. See [`Rolling`]. The list may
/// hold any number of frames; the window at most [`crate::MAX_FRAMES`].
///
/// ```
/// use rankwise::{rolling_frames, Op, Options, Out, Rolling};
/// let frames: Vec<Vec<f32>> = (0..6).map(|k| vec![k as f32; 2]).collect();
/// let views: Vec<&[f32]> = frames.iter().map(|f| f.as_slice()).collect();
/// let mut out = vec![0f32; 6 * 2];
/// // trailing median of 3 frames; the first two windows are short
/// rolling_frames(&views, &Rolling::trailing(3, 6), &Op::Median, &mut [Out::F32(&mut out)], &Options::default()).unwrap();
/// assert!(out[0].is_nan() && out[2].is_nan());
/// assert_eq!(&out[4..], &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]);
/// ```
pub fn rolling_frames<T: Sample>(
    frames: &[&[T]],
    roll: &Rolling,
    op: &Op,
    outs: &mut [Out],
    opts: &Options,
) -> Result<()> {
    let npix = frame_len(frames)?;
    let raws = batch_outs(outs, roll.count, npix)?;
    let steps: Vec<isize> = raws.iter().map(|r| (npix * r.dtype.size()) as isize).collect();
    let job = with_stack(frames, npix, |st| plan_rolling(st, roll, op, &raws, &steps, opts))?;
    execute(Trusted::borrowed(&job, frames, outs, None))
}

/// Reduce groups of frames: `labels[k]` is frame `k`'s group (`0..ngroups`, every group
/// non-empty). Each output holds `ngroups` results of `npix` values, group `g` at
/// `[g * npix .. (g + 1) * npix]`. Returns `ngroups`. All groups run on one set of workers.
///
/// ```
/// use rankwise::{group_frames, Op, Options, Out};
/// let frames: Vec<Vec<f32>> = (0..6).map(|k| vec![k as f32; 2]).collect();
/// let views: Vec<&[f32]> = frames.iter().map(|f| f.as_slice()).collect();
/// let mut out = vec![0f32; 2 * 2];
/// // even and odd frames
/// let g = group_frames(&views, &[0, 1, 0, 1, 0, 1], &Op::Median, &mut [Out::F32(&mut out)], &Options::default()).unwrap();
/// assert_eq!(g, 2);
/// assert_eq!(out, vec![2.0, 2.0, 3.0, 3.0]);
/// ```
pub fn group_frames<T: Sample>(
    frames: &[&[T]],
    labels: &[usize],
    op: &Op,
    outs: &mut [Out],
    opts: &Options,
) -> Result<usize> {
    let npix = frame_len(frames)?;
    let nf = frames.len();
    if labels.len() != nf {
        return Err(Error::Shape(format!("{} labels for {nf} frames", labels.len())));
    }
    let ng = labels.iter().max().map_or(0, |&m| m + 1);
    let mut groups = vec![Vec::new(); ng];
    for (k, &g) in labels.iter().enumerate() {
        groups[g].push(k);
    }
    for (g, idx) in groups.iter().enumerate() {
        check_group(g, idx, nf)?;
    }
    batch_outs(outs, ng, npix)?;
    // Each group's frames, and its own part of every output.
    let gframes: Vec<Vec<&[T]>> = groups.iter().map(|idx| idx.iter().map(|&k| frames[k]).collect()).collect();
    let mut gouts: Vec<Vec<Out>> = (0..ng).map(|_| Vec::with_capacity(outs.len())).collect();
    for o in outs.iter_mut() {
        split_out(o, npix, &mut gouts);
    }
    let mut jobs = Vec::with_capacity(ng);
    for ((fr, go), idx) in gframes.iter().zip(&mut gouts).zip(&groups) {
        let raws: Vec<RawOut> = go.iter_mut().map(|o| o.raw().0).collect();
        let o = group_opts(opts, idx, nf)?;
        jobs.push(with_stack(fr, npix, |st| plan(st, op, &raws, None, &o))?);
    }
    let trusted = jobs.iter().zip(&gframes).zip(&mut gouts).map(|((j, fr), go)| Trusted::borrowed(j, fr, go, None));
    execute_all(trusted.collect())?;
    Ok(ng)
}

/// Push part `g` (`npix` values) of `o` onto `dst[g]`, for every `g`.
fn split_out<'a>(o: &'a mut Out<'_>, npix: usize, dst: &mut [Vec<Out<'a>>]) {
    macro_rules! split {
        ($s:expr, $v:ident) => {{
            let mut rest: &'a mut [_] = $s;
            for d in dst.iter_mut() {
                let (head, tail) = core::mem::take(&mut rest).split_at_mut(npix);
                d.push(Out::$v(head));
                rest = tail;
            }
        }};
    }
    match o {
        Out::F32(s) => split!(s, F32),
        Out::F64(s) => split!(s, F64),
        Out::U16(s) => split!(s, U16),
        Out::I32(s) => split!(s, I32),
        Out::I64(s) => split!(s, I64),
        Out::None => dst.iter_mut().for_each(|d| d.push(Out::None)),
    }
}

/// `np.median(stack, axis=0)` over a list of frames.
pub fn median_frames(frames: &[&[f32]], out: &mut [f32]) -> Result<()> {
    reduce_frames(frames, &Op::Median, &mut [Out::F32(out)], None, &Options::default())
}

/// `np.nanmedian(stack, axis=0)` over a list of frames.
pub fn nanmedian_frames(frames: &[&[f32]], out: &mut [f32]) -> Result<()> {
    let o = Options { nan: NanPolicy::Omit, ..Options::default() };
    reduce_frames(frames, &Op::Median, &mut [Out::F32(out)], None, &o)
}

/// `np.quantile(stack, q, axis=0)` with `q` a list of floats: interpolates in float64 and
/// writes float64, exactly as NumPy does.
pub fn quantile_frames(frames: &[&[f32]], q: &[f64], outs: &mut [&mut [f64]]) -> Result<()> {
    let op = Op::Quantile(QuantileSpec { form: QForm::F64, ..QuantileSpec::new(q.to_vec()) });
    let mut o: Vec<Out> = outs.iter_mut().map(|s| Out::F64(s)).collect();
    reduce_frames(frames, &op, &mut o, None, &Options::default())
}

/// `np.sort(stack, axis=0)[ranks]` in one pass, keeping only the comparators those ranks need.
pub fn select_ranks_frames<T: Sample>(frames: &[&[T]], ranks: &[usize], outs: &mut [&mut [T]]) -> Result<()>
where
    for<'a> Out<'a>: From<&'a mut [T]>,
{
    let mut o: Vec<Out> = outs.iter_mut().map(|s| Out::from(&mut **s)).collect();
    reduce_frames(frames, &Op::SelectRanks(ranks.to_vec()), &mut o, None, &Options::default())
}

/// Reject outliers with `clip` and combine the survivors into `out`. `low`/`high` receive
/// per-pixel reject counts when given.
pub fn clip_frames(
    frames: &[&[f32]],
    clip: &Clip,
    out: &mut [f32],
    low: Option<&mut [u16]>,
    high: Option<&mut [u16]>,
) -> Result<()> {
    let mut o = [Out::F32(out), low.map(Out::U16).unwrap_or(Out::None), high.map(Out::U16).unwrap_or(Out::None)];
    reduce_frames(frames, &Op::Clip(*clip), &mut o, None, &Options::default())
}

/// astropy-compatible sigma-clipped mean (median center, population std).
pub fn sigma_clip_mean_frames(
    frames: &[&[f32]],
    sigma_lower: f64,
    sigma_upper: f64,
    max_iters: Option<u32>,
    out: &mut [f32],
) -> Result<()> {
    clip_frames(frames, &Clip::sigma(sigma_lower, sigma_upper).max_iters(max_iters), out, None, None)
}
