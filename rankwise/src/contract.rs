//! Debug builds check the part of [`crate::reduce_raw`]'s contract that can be checked: that no
//! element an output or rejection-map frame writes is read as input or written twice. (Whether
//! the addresses are valid cannot be seen from here.) Release builds compile none of this.

use crate::engine::Job;
use crate::layout::{RawMask, RawOut, RawStack};

/// Calls touching more elements than this skip the check (it sorts every element's bytes).
const MAX_CHECKED: usize = 1 << 22;

/// Panics if a written element overlaps a read element or another written element, as
/// `job`'s collapsed layout walks them. `job` must be planned from these arguments.
pub(crate) fn check(job: &Job, stack: &RawStack, outs: &[RawOut], mask: Option<&RawMask>) {
    let sp = &job.space;
    let per_frame = sp.rows().saturating_mul(sp.npix);
    if per_frame == 0 || disjoint_extents(job, stack, outs, mask) {
        return;
    }
    let writers = outs.iter().filter(|o| !o.ptr.is_null()).count() + mask.map_or(0, |m| m.frames.len());
    if per_frame.saturating_mul(stack.frames.len() + writers) > MAX_CHECKED {
        return;
    }
    // [lo, hi) of every element, tagged with what touches it (for the message)
    let mut reads: Vec<(usize, usize)> = Vec::with_capacity(per_frame * stack.frames.len());
    let mut writes: Vec<(usize, usize, Who)> = Vec::with_capacity(per_frame * writers);
    let isz = stack.dtype.size();
    let mut out_off = vec![0isize; outs.len()];
    for r in 0..sp.rows() {
        let (in_off, mask_off) = sp.row_offsets(r, &mut out_off);
        for p in 0..sp.npix as isize {
            for &f in stack.frames {
                let a = at(f.addr(), in_off + p * sp.in_ps);
                reads.push((a, a + isz));
            }
            for (j, o) in outs.iter().enumerate() {
                if !o.ptr.is_null() {
                    let a = at(o.ptr.addr(), out_off[j] + p * sp.out_ps[j]);
                    writes.push((a, a + o.dtype.size(), Who::Output(j)));
                }
            }
            if let Some(m) = mask {
                for (k, &f) in m.frames.iter().enumerate() {
                    let a = at(f.addr(), mask_off + p * sp.mask_ps);
                    writes.push((a, a + m.dtype.size(), Who::Mask(k)));
                }
            }
        }
    }
    writes.sort_unstable_by_key(|w| w.0);
    for w in writes.windows(2) {
        assert!(
            w[0].1 <= w[1].0,
            "reduce_raw: {} and {} write the same memory (outputs must not overlap each other or themselves)",
            w[0].2,
            w[1].2
        );
    }
    reads.sort_unstable();
    // both sorted by start, and writes are disjoint: walk them together
    let mut i = 0;
    for &(lo, hi, who) in &writes {
        while i < reads.len() && reads[i].1 <= lo {
            i += 1;
        }
        // reads[i] is the first read ending after `lo`; any read starting before `hi` from here
        // on overlaps (reads may overlap each other, so check every one that starts in time)
        assert!(
            !reads[i..].iter().take_while(|r| r.0 < hi).any(|r| r.1 > lo),
            "reduce_raw: {who} overlaps an input frame (outputs must not overlap the input)"
        );
    }
}

/// The cheap, usual case: every written layout's extent (first to last byte) is apart from every
/// read extent and every other written extent, and each written layout's own strides cannot
/// overlap (each dimension steps past all the smaller ones). Then no element-level check is
/// needed.
fn disjoint_extents(job: &Job, stack: &RawStack, outs: &[RawOut], mask: Option<&RawMask>) -> bool {
    let sp = &job.space;
    // (count, byte stride) of every dimension of a layout, innermost (the row) last
    let dims = |outer: &[isize], ps: isize| -> Vec<(usize, isize)> {
        sp.outer_shape.iter().copied().zip(outer.iter().copied()).chain([(sp.npix, ps)]).collect()
    };
    let extent = |base: usize, d: &[(usize, isize)], size: usize| -> (usize, usize) {
        let (mut lo, mut hi) = (base as i128, (base + size) as i128);
        for &(n, s) in d {
            let reach = (n as i128 - 1) * s as i128;
            if reach < 0 {
                lo += reach;
            } else {
                hi += reach;
            }
        }
        let addr = |x: i128| usize::try_from(x).expect("reduce_raw: a layout reaches outside the address space");
        (addr(lo), addr(hi))
    };
    let distinct = |d: &[(usize, isize)], size: usize| {
        let mut v: Vec<(usize, usize)> = d.iter().filter(|x| x.0 > 1).map(|&(n, s)| (s.unsigned_abs(), n)).collect();
        v.sort_unstable();
        let mut reach = size;
        v.iter().all(|&(s, n)| {
            let ok = s >= reach;
            reach = s.saturating_mul(n - 1).saturating_add(reach);
            ok
        })
    };
    let din = dims(&sp.outer_in, sp.in_ps);
    let isz = stack.dtype.size();
    let mut reads: Vec<(usize, usize)> = stack.frames.iter().map(|f| extent(f.addr(), &din, isz)).collect();
    let mut writes = vec![];
    for (j, o) in outs.iter().enumerate().filter(|(_, o)| !o.ptr.is_null()) {
        let d = dims(&sp.outer_out[j], sp.out_ps[j]);
        if !distinct(&d, o.dtype.size()) {
            return false;
        }
        writes.push(extent(o.ptr.addr(), &d, o.dtype.size()));
    }
    if let Some(m) = mask {
        let d = dims(&sp.outer_mask, sp.mask_ps);
        if !distinct(&d, m.dtype.size()) {
            return false;
        }
        writes.extend(m.frames.iter().map(|f| extent(f.addr(), &d, m.dtype.size())));
    }
    writes.sort_unstable();
    reads.sort_unstable();
    if writes.windows(2).any(|w| w[0].1 > w[1].0) {
        return false;
    }
    // reads may overlap each other: merge them, then walk both sorted lists
    let mut merged: Vec<(usize, usize)> = vec![];
    for r in reads {
        match merged.last_mut() {
            Some(m) if r.0 < m.1 => m.1 = m.1.max(r.1),
            _ => merged.push(r),
        }
    }
    let mut i = 0;
    for &(lo, hi) in &writes {
        while i < merged.len() && merged[i].1 <= lo {
            i += 1;
        }
        if i < merged.len() && merged[i].0 < hi {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy)]
enum Who {
    Output(usize),
    Mask(usize),
}

impl core::fmt::Display for Who {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Who::Output(j) => write!(f, "output {j}"),
            Who::Mask(k) => write!(f, "rejection-map frame {k}"),
        }
    }
}

/// `base + off`, panicking where the address arithmetic would wrap (an invalid layout).
fn at(base: usize, off: isize) -> usize {
    base.checked_add_signed(off).expect("reduce_raw: a layout reaches outside the address space")
}
