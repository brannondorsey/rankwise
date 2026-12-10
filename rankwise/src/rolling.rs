//! Moving windows along the frame axis: every lane keeps its window sorted.
//!
//! A window of `w` frames is a sorted stack per lane, kept in an L1/L2-resident buffer. Moving
//! it by one frame deletes the value that leaves and inserts the one that enters in a single
//! branch-free pass over the window (a compare, a blend, a max and a min per rank), about `4w`
//! vector operations instead of a sort. Because the window stays fully sorted, every epilogue
//! of the static engine (median, quantiles, ranks, IQR, MAD, rejection) runs on it unchanged.
//!
//! Frames outside the stack and missing values (NaN, `nodata`) count as missing: they sit at
//! the top of the window as +inf and the per-lane count `m` skips them, as the `nan*`
//! reductions do; outputs with fewer than `min_count` valid values get the fill value.
//!
//! Pixels are processed in tiles. For each frame that enters, the tile's run of pixels is
//! copied into a small ring (one contiguous run per frame, so the frame axis streams
//! sequentially whatever the input layout), and every block of the tile advances its window.
//!
//! Like the static engine, this is safe code: frames are read only through
//! [`InRows::stage_frames`](crate::rows::InRows::stage_frames) and outputs written only through
//! each window's [`OutRow`] views ([`RowIo::window`]).

use crate::arch::{Arch, SortVec};
use crate::engine::{
    at, epilogue, fill_value, lane_bits, lanes_f64, lanes_usize, lowest, miss_mask, norm, tile_budget, Blk, Job, Kern,
    Missing, Scratch, Unit, MAXL,
};
use crate::rows::{OutRow, RowIo};
use crate::simd::{lanes_mut, Element, Mask, Vector};

/// Moving windows along the frame axis (xarray / pandas `rolling` semantics).
///
/// Output `t` (for `t` in `0..count`) reduces frames `start + t·step .. start + t·step +
/// window`; frames outside the stack are missing. Missing values (outside the stack, NaN, or
/// `nodata`) are skipped, and an output with fewer than `min_count` valid values is NaN (or
/// `nodata` for integer outputs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rolling {
    /// Frames per window (1..=[`crate::MAX_FRAMES`]).
    pub window: usize,
    /// First frame of output 0's window; negative starts before frame 0.
    pub start: isize,
    /// Frames between consecutive outputs' windows.
    pub step: usize,
    /// Number of outputs.
    pub count: usize,
    /// Fewest valid values that give a result (1..=`window`).
    pub min_count: usize,
}

impl Rolling {
    /// Trailing windows, one output per frame: output `t` covers frames `t - window + 1 ..= t`
    /// (`xarray.DataArray.rolling(dim=window)`, `pandas.DataFrame.rolling(window)`).
    pub fn trailing(window: usize, frames: usize) -> Rolling {
        Rolling { window, start: 1 - window as isize, step: 1, count: frames, min_count: window }
    }

    /// Centered windows, one output per frame: output `t` covers frames from
    /// `t - window / 2` (`rolling(..., center=True)`).
    pub fn centered(window: usize, frames: usize) -> Rolling {
        Rolling { window, start: -((window / 2) as isize), step: 1, count: frames, min_count: window }
    }

    /// Only the windows that fit inside the stack (`numpy.lib.stride_tricks.sliding_window_view`).
    pub fn valid(window: usize, frames: usize) -> Rolling {
        Rolling { window, start: 0, step: 1, count: (frames + 1).saturating_sub(window), min_count: window }
    }

    /// Fewest valid values that give a result (`min_periods`).
    pub fn min_count(mut self, c: usize) -> Rolling {
        self.min_count = c;
        self
    }

    /// Keep every `step`-th output (`rolling(..., step=step)`): the number of outputs shrinks
    /// to `ceil(count / step)` and windows move `step` frames at a time.
    pub fn step(mut self, step: usize) -> Rolling {
        if step > 0 {
            self.count = self.count.div_ceil(step);
        }
        self.step = step;
        self
    }
}

/// A planned moving-window job: [`Job::n`] is the window; this is the rest.
#[derive(Clone, Debug)]
pub(crate) struct Windows {
    pub roll: Rolling,
    /// Frames of the stack (the windows read the frames outside it as missing).
    pub frames: usize,
    /// Byte step between consecutive windows of each output.
    pub out_ts: Vec<isize>,
}

/// Process one unit of work (one row, pixels `p0..p1`) for every output window.
// On WebAssembly a call boundary loses nothing (see engine.rs).
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
pub(crate) fn run_unit<A: Arch, S: SortVec<Token = A::Token>>(job: &Job, io: RowIo<'_>, u: Unit, t: S::Token) {
    let wp = job.windows.as_ref().expect("a moving-window job");
    let roll = &wp.roll;
    let w = job.n;
    let nf = wp.frames as isize;
    let l = S::L;
    let esz = core::mem::size_of::<S::E>();
    // A window holds `net_len(w)` vectors so the network runs without bounds checks; only the
    // first `w` are data.
    let np = crate::net::net_len(w);

    // Tile: the windows (w vectors per block) and the ring (w + 1 frames) in about the
    // staging budget.
    let npx = u.p1 - u.p0;
    let tile_px = ((tile_budget() / ((2 * w + 1) * esz)).max(l) / l * l).min(npx.div_ceil(l) * l).max(l);
    let nb_max = tile_px / l;
    let ts = tile_px;
    let zero = S::splat(t, S::E::ZERO);
    let big = S::splat(t, S::E::MAX);
    // Frame f's run of the tile is ring slot f % (w + 1): `nb_max` vectors.
    let mut ring: Vec<S> = vec![zero; (w + 1) * nb_max];
    let mut win: Vec<S> = vec![big; nb_max * np];
    let mut cnt_v: Vec<S> = vec![zero; nb_max];
    // Values that count toward min_count: the non-NaN ones, as xarray counts them. Only
    // rejection (which also treats ±inf as missing) needs a count of its own.
    let nonfinite = job.missing == Missing::NonFinite;
    let mut gcnt_v: Vec<S> = vec![zero; if nonfinite { nb_max } else { 0 }];
    let mut scratch = Scratch::<A>::new();
    let mut outs: Vec<OutRow> = Vec::with_capacity(io.outs.len());
    let scale_off: Option<(Vec<S::E>, Vec<S::E>)> = job
        .norm
        .as_ref()
        .map(|(s, o)| (s.iter().map(|&x| S::E::from_f64(x)).collect(), o.iter().map(|&x| S::E::from_f64(x)).collect()));
    let one = S::splat(t, S::E::from_usize(1));
    let wv = S::splat(t, S::E::from_usize(w));
    let mcv = S::splat(t, S::E::from_usize(roll.min_count));
    let minmax = matches!(job.kern, Kern::MinMax { .. });
    // Re-sorting a window costs about 3 operations per comparator; moving it by one frame
    // about 6 per rank.
    let resort = roll.step * 6 * w > 3 * job.net_full.comparators() + 2 * w;
    // outputs that carry values (a clip's reject counts stay as computed)
    let value_outs = if matches!(job.kern, Kern::Clip(_)) { 1 } else { io.outs.len() };

    // Frame f's value for block b of the tile, missing values as +inf, and its validity.
    // (Macros, not closures, so they inline with the caller's target features.)
    macro_rules! value {
        ($f:expr, $b:expr) => {{
            let f: isize = $f;
            if f < 0 || f >= nf {
                (big, S::mask_none(t), S::mask_none(t))
            } else {
                let f = f as usize;
                let mut x = ring[(f % (w + 1)) * nb_max + $b];
                if let Some((s, o)) = &scale_off {
                    x = norm::<S>(x, s[f], o[f]);
                }
                let mm = miss_mask(x, job.missing);
                let counted = if nonfinite { x.nan_mask().not() } else { mm.not() };
                (S::select(mm, big, x), mm.not(), counted)
            }
        }};
    }

    let mut t0 = u.p0;
    while t0 < u.p1 {
        let t1 = (t0 + tile_px).min(u.p1);
        let cnt = t1 - t0;
        let nb = cnt.div_ceil(l);
        // Frames are needed in increasing order and each one stays in the ring until w + 1
        // later frames have been staged, so a window's frames are always there.
        let mut staged: isize = 0; // frames below this were staged (or skipped)
        macro_rules! need {
            ($f:expr) => {{
                let f: isize = $f;
                if f >= staged && f < nf {
                    let fu = f as usize;
                    let slot = fu % (w + 1);
                    let dst = lanes_mut(&mut ring[slot * nb_max..(slot + 1) * nb_max]);
                    io.frames.stage_frames(fu..fu + 1, t0, cnt, dst, ts);
                    if let Some(v) = job.stage_nodata {
                        // uint16 `nodata` widened to float (normalization): NaN before scaling
                        let (nd, nan) = (S::E::from_f64(v as f64), S::E::from_f64(f64::NAN));
                        for x in &mut dst[..cnt] {
                            if *x == nd {
                                *x = nan;
                            }
                        }
                    }
                    staged = f + 1;
                }
            }};
        }
        let mut lo = roll.start; // first frame of the current window
        for tw in 0..roll.count {
            let first = roll.start + (tw * roll.step) as isize;
            if tw == 0 || resort {
                // sort the window from scratch
                for f in first..first + w as isize {
                    need!(f);
                }
                for b in 0..nb {
                    let wb = &mut win[b * np..(b + 1) * np];
                    let (mut m, mut g) = (zero, zero);
                    for (k, x) in wb[..w].iter_mut().enumerate() {
                        let (v, ok, counted) = value!(first + k as isize, b);
                        *x = v;
                        m = S::select(ok, m.add(one), m);
                        g = S::select(counted, g.add(one), g);
                    }
                    S::apply_net(t, wb, &job.net_full);
                    cnt_v[b] = m;
                    if nonfinite {
                        gcnt_v[b] = g;
                    }
                }
            } else {
                // slide: delete the frame that leaves, insert the one that enters
                for d in 0..roll.step as isize {
                    let fin = lo + w as isize + d;
                    need!(fin);
                    let fout = lo + d;
                    for b in 0..nb {
                        let (xi, oki, gi) = value!(fin, b);
                        let (xo, oko, go) = value!(fout, b);
                        let wb = &mut win[b * np..][..w];
                        // e[j] = min(max(d[j-1], xi), d[j]) with d the window without xo:
                        // d[j] = s[j] if s[j] < xo else s[j + 1]
                        let mut prev_d = S::splat(t, lowest::<S::E>());
                        let mut s_j = wb[0];
                        for j in 0..w {
                            let s_next = if j + 1 < w { wb[j + 1] } else { big };
                            let d_j = S::select(s_j.lt(xo), s_j, s_next);
                            wb[j] = prev_d.max(xi).min(d_j);
                            prev_d = d_j;
                            s_j = s_next;
                        }
                        let m = cnt_v[b];
                        let m = S::select(oki, m.add(one), m);
                        cnt_v[b] = S::select(oko, m.sub(one), m);
                        if nonfinite {
                            let g = gcnt_v[b];
                            let g = S::select(gi, g.add(one), g);
                            gcnt_v[b] = S::select(go, g.sub(one), g);
                        }
                    }
                }
            }
            lo = first;
            io.window(tw, &mut outs);
            for b in 0..nb {
                let lanes = (cnt - b * l).min(l);
                let p = t0 + b * l;
                let m = cnt_v[b];
                let blk = Blk {
                    buf: &win[b * np..][..w],
                    raw: &[],
                    m,
                    any_missing: m.lt(wv).any(),
                    lanes,
                    p,
                    outs: &outs,
                    mask: &[],
                };
                if minmax {
                    window_minmax::<S>(job, &blk);
                } else {
                    epilogue::<A, S>(job, &blk, &mut scratch);
                }
                let g = if nonfinite { gcnt_v[b] } else { m };
                let gated = g.lt(mcv).bits() & lane_bits(lanes);
                if gated != 0 {
                    for o in outs.iter().take(value_outs) {
                        let v = if o.dtype().is_float() { f64::NAN } else { fill_value(job, o.dtype()) };
                        put_lanes(o, p, v, gated, lanes);
                    }
                }
            }
        }
        t0 = t1;
    }
}

/// Write `v` to the lanes of `bits` at pixel `p`.
#[inline(always)]
fn put_lanes(o: &OutRow, p: usize, v: f64, bits: u64, lanes: usize) {
    let cur = [v; MAXL];
    for i in 0..lanes {
        if (bits >> i) & 1 == 1 {
            o.put(p + i, &cur, 1);
        }
    }
}

/// min / max / range of a sorted window's valid values.
#[inline(always)]
fn window_minmax<S: Vector>(job: &Job, blk: &Blk<S>) {
    let Kern::MinMax { which, .. } = job.kern else { unreachable!() };
    let ms = lanes_usize(blk.m);
    let mut hi = [S::E::ZERO; MAXL];
    for (i, h) in hi.iter_mut().enumerate().take(S::L) {
        if ms[i] > 0 {
            *h = at(blk.buf, ms[i] - 1, i);
        }
    }
    let lo = blk.buf[0];
    let hi = S::load(lo.token(), &hi);
    let r = match which {
        0 => lo,
        1 => hi,
        _ => hi.sub(lo),
    };
    let mut vals = [0f64; MAXL];
    lanes_f64(r, &mut vals);
    let o = &blk.outs[0];
    let f = if o.dtype().is_float() { f64::NAN } else { fill_value(job, o.dtype()) };
    for (v, &m) in vals.iter_mut().zip(&ms).take(blk.lanes) {
        if m == 0 {
            *v = f;
        }
    }
    o.put(blk.p, &vals, blk.lanes);
}
