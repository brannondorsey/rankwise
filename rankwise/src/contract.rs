//! Debug builds check the part of [`crate::reduce_raw`]'s contract that can be checked: that no
//! element an output or rejection-map frame writes is read as input or written twice. (Whether
//! the addresses are valid cannot be seen from here.) Release builds compile none of this.

use crate::engine::Job;
use crate::layout::{RawMask, RawOut, RawStack};

/// Calls touching more elements than this skip the element-level check (it sorts every
/// element); the extent checks before it run at any size.
const MAX_CHECKED: usize = 1 << 20;

/// What touches a layout, for messages.
#[derive(Clone, Copy, PartialEq)]
enum Who {
    Frame(usize),
    Output(usize),
    Mask(usize),
    Weights(usize),
}

impl core::fmt::Display for Who {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Who::Frame(k) => write!(f, "input frame {k}"),
            Who::Output(j) => write!(f, "output {j}"),
            Who::Mask(k) => write!(f, "rejection-map frame {k}"),
            Who::Weights(k) => write!(f, "weight-map frame {k}"),
        }
    }
}

impl Who {
    fn writes(self) -> bool {
        !matches!(self, Who::Frame(_) | Who::Weights(_))
    }
}

/// One frame, output or map frame as the engine walks it.
struct Layout {
    who: Who,
    /// first and one-past-last byte
    lo: usize,
    hi: usize,
    /// no two elements share a byte (each dimension steps past all smaller ones)
    distinct: bool,
    /// distinct, and the elements cover every byte from `lo` to `hi` (any contiguous array)
    dense: bool,
}

/// Panics if a written element overlaps a read element or another written element, as
/// `job`'s collapsed layout walks them. `job` must be planned from these arguments (`wmap`, a
/// weight map, is read like the input).
pub(crate) fn check(job: &Job, stack: &RawStack, outs: &[RawOut], mask: Option<&RawMask>, wmap: Option<&RawStack>) {
    let sp = &job.space;
    let per_frame = sp.rows().saturating_mul(sp.npix);
    if per_frame == 0 {
        return;
    }
    // 1. Extents, at any size. Two dense layouts whose extents meet share a byte. If no written
    //    extent meets another extent and every written layout is distinct, nothing overlaps.
    let all = layouts(job, stack, outs, mask, wmap);
    let mut undecided = all.iter().any(|l| l.who.writes() && !l.distinct);
    let mut by_lo: Vec<&Layout> = all.iter().collect();
    by_lo.sort_unstable_by_key(|l| l.lo);
    for (i, a) in by_lo.iter().enumerate() {
        for b in by_lo[i + 1..].iter().take_while(|b| b.lo < a.hi) {
            if a.who.writes() || b.who.writes() {
                if a.dense && b.dense {
                    fail(a.who, b.who);
                }
                undecided = true;
            }
        }
    }
    if !undecided {
        return;
    }
    // 2. Element by element, for what extents cannot decide (layouts that interleave).
    if per_frame.saturating_mul(all.len()) > MAX_CHECKED {
        return;
    }
    let mut elems: Vec<(usize, usize, Who)> = Vec::with_capacity(per_frame * all.len());
    let isz = stack.dtype.size();
    let mut out_off = vec![0isize; outs.len()];
    for r in 0..sp.rows() {
        let (in_off, mask_off) = sp.row_offsets(r, &mut out_off);
        for p in 0..sp.npix as isize {
            for (k, &f) in stack.frames.iter().enumerate() {
                let a = at(f.addr(), in_off + p * sp.in_ps);
                elems.push((a, end(a, isz), Who::Frame(k)));
            }
            for (j, o) in outs.iter().enumerate().filter(|(_, o)| !o.ptr.is_null()) {
                let a = at(o.ptr.addr(), out_off[j] + p * sp.out_ps[j]);
                elems.push((a, end(a, o.dtype.size()), Who::Output(j)));
            }
            if let Some(m) = mask {
                for (k, &f) in m.frames.iter().enumerate() {
                    let a = at(f.addr(), mask_off + p * sp.mask_ps);
                    elems.push((a, end(a, m.dtype.size()), Who::Mask(k)));
                }
            }
            // the weight map walks the rejection map's slot of the layout
            if let Some(w) = wmap {
                for (k, &f) in w.frames.iter().enumerate() {
                    let a = at(f.addr(), mask_off + p * sp.mask_ps);
                    elems.push((a, end(a, w.dtype.size()), Who::Weights(k)));
                }
            }
        }
    }
    elems.sort_unstable_by_key(|e| e.0);
    // In start order, an element overlaps an earlier one exactly when it starts before the
    // furthest end among them; keep the furthest-reaching earlier write and read.
    let (mut last_write, mut last_read): (Option<(usize, Who)>, Option<(usize, Who)>) = (None, None);
    for &(lo, hi, who) in &elems {
        if let Some((h, w)) = last_write {
            if lo < h {
                fail(w, who);
            }
        }
        if who.writes() {
            if let Some((h, r)) = last_read {
                if lo < h {
                    fail(who, r);
                }
            }
        }
        let slot = if who.writes() { &mut last_write } else { &mut last_read };
        if slot.is_none_or(|(h, _)| hi > h) {
            *slot = Some((hi, who));
        }
    }
}

#[cold]
#[track_caller]
fn fail(a: Who, b: Who) -> ! {
    if a == b {
        panic!("reduce_raw: {a} overlaps itself (outputs must not)");
    }
    match (a.writes(), b.writes()) {
        (true, true) => panic!("reduce_raw: {a} and {b} write the same memory (outputs must not overlap each other)"),
        (true, false) => panic!("reduce_raw: {a} overlaps {b} (outputs must not overlap the input)"),
        _ => panic!("reduce_raw: {b} overlaps {a} (outputs must not overlap the input)"),
    }
}

/// Every frame, output, rejection-map and weight-map frame as `job.space` walks it.
fn layouts(
    job: &Job,
    stack: &RawStack,
    outs: &[RawOut],
    mask: Option<&RawMask>,
    wmap: Option<&RawStack>,
) -> Vec<Layout> {
    let sp = &job.space;
    // (count, byte stride) of every dimension, the row last
    let dims = |outer: &[isize], ps: isize| -> Vec<(usize, isize)> {
        sp.outer_shape.iter().copied().zip(outer.iter().copied()).chain([(sp.npix, ps)]).collect()
    };
    let layout = |who: Who, base: usize, d: &[(usize, isize)], size: usize| -> Layout {
        let (mut lo, mut hi) = (base as i128, base as i128 + size as i128);
        for &(n, s) in d {
            let reach = (n as i128 - 1) * s as i128;
            if reach < 0 {
                lo += reach;
            } else {
                hi += reach;
            }
        }
        let addr = |x: i128| usize::try_from(x).expect("reduce_raw: a layout reaches outside the address space");
        let mut v: Vec<(usize, usize)> = d.iter().filter(|x| x.0 > 1).map(|&(n, s)| (s.unsigned_abs(), n)).collect();
        v.sort_unstable();
        let mut reach = size;
        let distinct = v.iter().all(|&(s, n)| {
            let ok = s >= reach;
            reach = s.saturating_mul(n - 1).saturating_add(reach);
            ok
        });
        let count = d.iter().fold(1i128, |c, x| c * x.0 as i128);
        let dense = distinct && hi - lo == count * size as i128;
        Layout { who, lo: addr(lo), hi: addr(hi), distinct, dense }
    };
    let mut all = vec![];
    let din = dims(&sp.outer_in, sp.in_ps);
    for (k, f) in stack.frames.iter().enumerate() {
        all.push(layout(Who::Frame(k), f.addr(), &din, stack.dtype.size()));
    }
    for (j, o) in outs.iter().enumerate().filter(|(_, o)| !o.ptr.is_null()) {
        all.push(layout(Who::Output(j), o.ptr.addr(), &dims(&sp.outer_out[j], sp.out_ps[j]), o.dtype.size()));
    }
    if let Some(m) = mask {
        let d = dims(&sp.outer_mask, sp.mask_ps);
        for (k, f) in m.frames.iter().enumerate() {
            all.push(layout(Who::Mask(k), f.addr(), &d, m.dtype.size()));
        }
    }
    if let Some(w) = wmap {
        let d = dims(&sp.outer_mask, sp.mask_ps);
        for (k, f) in w.frames.iter().enumerate() {
            all.push(layout(Who::Weights(k), f.addr(), &d, w.dtype.size()));
        }
    }
    all
}

/// `base + off`, panicking where the address arithmetic would wrap (an invalid layout).
fn at(base: usize, off: isize) -> usize {
    base.checked_add_signed(off).expect("reduce_raw: a layout reaches outside the address space")
}

/// One past the last byte of an element at `a`.
fn end(a: usize, size: usize) -> usize {
    a.checked_add(size).expect("reduce_raw: a layout reaches outside the address space")
}
