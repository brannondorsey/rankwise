//! Caller memory. This module is the only place the engine reads inputs or writes outputs
//! through raw pointers: [`Trusted`] carries `reduce_raw`'s safety contract for one job (or,
//! for `reduce_frames`, what its borrows guarantee), and the row views made from it check
//! every index against the row length before touching memory.

use crate::engine::{Job, Unit, MAXL};
use crate::frames::{Out, Sample};
use crate::layout::{RawMask, RawOut, RawStack};
use crate::simd::{lanes, Element, Pod, Vector};
use crate::spec::DType;
use core::any::TypeId;
use core::marker::PhantomData;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicUsize, Ordering};

/// A job and the caller memory it may access: every frame, output and rejection-map address
/// is valid as [`crate::reduce_raw`] requires, for `'a`. The addresses stay pointers (with
/// their provenance) from the caller's [`RawStack`], [`RawOut`]s and [`RawMask`] (or borrowed
/// slices: [`Trusted::borrowed`]) to every read and write; no integer is ever turned back into
/// a pointer.
///
/// Neither `Copy`, `Send` nor `Sync`: views of its memory come only from [`Trusted::units`],
/// which hands each of a set of disjoint units to one thread, so no two threads write the same
/// element.
pub(crate) struct Trusted<'a> {
    job: &'a Job,
    frames: Vec<*const u8>,
    outs: Vec<(*mut u8, DType)>,
    mask: Vec<*mut u8>,
}

impl<'a> Trusted<'a> {
    /// Panics if the frame or output count differs from `job`'s, or a rejection map does not
    /// have one frame per input frame.
    ///
    /// # Safety
    /// `job` must be planned from these same `stack`, `outs` and `mask` (its collapsed layout,
    /// `job.space`, is what the views walk; a moving-window job's outputs add one more
    /// dimension, `job.windows`: window `t` of output `j` starts `t * out_ts[j]` bytes after
    /// window 0). For `'a`: every frame address in `stack` must be valid for reads of every
    /// element that layout reaches, initialized, and not written by anyone; every non-null
    /// output and every rejection-map frame must be valid for writes of every element its
    /// layout reaches, overlapping no input, no other output or rejection-map frame, and not
    /// itself (no two positions of its layout share an element), and not otherwise accessed
    /// (no other `Trusted` of it is in use).
    pub unsafe fn new(job: &'a Job, stack: &RawStack, outs: &[RawOut], mask: Option<&RawMask>) -> Self {
        let mask = mask.map_or(vec![], |m| m.frames.to_vec());
        assert!(
            stack.frames.len() == job.stack_frames()
                && outs.len() == job.space.out_ps.len()
                && (mask.is_empty() || mask.len() == job.n),
            "job planned from other arguments"
        );
        Trusted { job, frames: stack.frames.to_vec(), outs: outs.iter().map(|o| (o.ptr, o.dtype)).collect(), mask }
    }

    /// [`Trusted::new`] for borrowed buffers, without `unsafe`: the borrows keep every buffer
    /// valid for `'a`, the frames unwritten and the outputs and rejection map unaliased, and this
    /// checks that `job`'s layout reaches only their elements: one row (every row offset is 0) of
    /// `npix` pixels, one element apart, no more pixels than any buffer holds. Frames are read
    /// as `job.in_dtype`, which must be `T`'s (`Sample` is sealed to types that are exactly
    /// their dtype's bytes). Rejection-map rows are `bool` rows, written only with 0 or 1.
    /// A moving-window job's outputs hold its windows one after another: window `t` at
    /// elements `t * npix ..`. Panics if `job` was planned for another layout.
    pub fn borrowed<T: Sample>(
        job: &'a Job,
        frames: &[&'a [T]],
        outs: &'a mut [Out<'_>],
        mask: Option<&'a mut [&'_ mut [bool]]>,
    ) -> Self {
        let sp = &job.space;
        let reaches = |len: usize, ps: isize, size: usize| {
            sp.rows() == 1 && sp.npix <= len && (sp.npix <= 1 || ps == size as isize)
        };
        assert!(
            job.stack_frames() == frames.len()
                && job.in_dtype == T::DTYPE
                && size_of::<T>() == job.in_dtype.size()
                && frames.iter().all(|f| reaches(f.len(), sp.in_ps, job.in_dtype.size()))
                && outs.len() == sp.out_ps.len(),
            "job planned for other buffers"
        );
        // windows `npix` elements apart, all inside the buffer (no windows: nothing is written)
        let fits = |j: usize, len: usize, ps: isize, size: usize| match &job.windows {
            None => reaches(len, ps, size),
            Some(w) => {
                w.roll.count == 0
                    || (reaches(len, ps, size)
                        && w.out_ts[j] == (sp.npix * size) as isize
                        && sp.npix.checked_mul(w.roll.count).is_some_and(|x| x <= len))
            }
        };
        let outs = outs
            .iter_mut()
            .zip(&sp.out_ps)
            .enumerate()
            .map(|(j, (o, &ps))| {
                let (r, len) = o.raw();
                let size = r.dtype.size();
                assert!(len.is_none_or(|l| fits(j, l, ps, size)), "job planned for other buffers");
                (r.ptr, r.dtype)
            })
            .collect();
        let mask = match mask {
            None => vec![],
            Some(m) => {
                assert!(
                    m.len() == job.n && m.iter().all(|s| reaches(s.len(), sp.mask_ps, 1)),
                    "job planned for other buffers"
                );
                m.iter_mut().map(|s| s.as_mut_ptr() as *mut u8).collect()
            }
        };
        Trusted { job, frames: frames.iter().map(|f| f.as_ptr() as *const u8).collect(), outs, mask }
    }

    /// The work queue of units `us`, from which any number of threads take units and their
    /// views. Panics unless the units are disjoint (no pixel of a row in two of them).
    pub fn units(self, us: Vec<Unit>) -> Units<'a> {
        // Units come in row and pixel order, so one pass usually shows they are disjoint;
        // otherwise sort a copy. (Each unit's own p0 <= p1 is part of the pass: one with
        // p1 < p0 between two others would hide their overlap.)
        let in_order = us.iter().all(|u| u.p0 <= u.p1)
            && us.windows(2).all(|w| w[0].row < w[1].row || (w[0].row == w[1].row && w[0].p1 <= w[1].p0));
        if !in_order {
            let mut v: Vec<(usize, usize, usize)> = us.iter().map(|u| (u.row, u.p0, u.p1)).collect();
            v.sort_unstable();
            assert!(v.windows(2).all(|w| w[0].0 != w[1].0 || w[0].2 <= w[1].1), "overlapping units");
        }
        Units { mem: self, us, next: AtomicUsize::new(0) }
    }
}

/// Units of a [`Trusted`] job, each handed out once, on whichever thread asks. Units are
/// disjoint and each one's views write only its own pixels, in every window of a moving-window
/// job (outputs overlap nothing:
/// [`Trusted::new`]'s contract, or [`Trusted::borrowed`]'s borrows and one-element pixel step),
/// so threads sharing the queue never write the same element.
pub(crate) struct Units<'a> {
    mem: Trusted<'a>,
    us: Vec<Unit>,
    next: AtomicUsize,
}

// SAFETY: shared, a `Units` only reads its job, its addresses and its units, and hands each
// unit out once (an atomic counter). Views are made on the thread that takes the unit and stay
// there (raw pointers: not `Send`); they read frames nobody writes and write only their own
// unit's pixels, which no other unit's views touch (`Trusted::units` checks the units are
// disjoint; `Trusted::new`'s contract, or `Trusted::borrowed`'s exclusive borrows and
// one-element pixel step, that written memory overlaps nothing else). So threads
// sharing a `Units` never race. (Raw pointers make it `!Sync` by default; this is the one
// place that is undone.)
unsafe impl Sync for Units<'_> {}
// The impl above vouches for the pointers only: everything else a `Units` holds must be `Sync`
// on its own, which this checks at compile time (a `Cell` added to `Job` would fail here).
const _: () = {
    const fn sync<T: Sync>() {}
    sync::<Job>();
    sync::<Unit>();
    sync::<AtomicUsize>();
};

impl<'a> Units<'a> {
    pub fn job(&self) -> &'a Job {
        self.mem.job
    }

    pub fn len(&self) -> usize {
        self.us.len()
    }

    /// The next unit not yet handed out, with its views.
    pub fn take(&self) -> Option<(Unit, RowIo<'a>)> {
        let u = *self.us.get(self.next.fetch_add(1, Ordering::Relaxed))?;
        Some((u, unit_io(&self.mem, u)))
    }
}

/// Views of unit `u`: its row of every frame (all of it, for reading) and pixels `u.p0..u.p1`
/// of that row of every output and rejection-map frame (for writing).
fn unit_io<'a>(mem: &Trusted<'a>, u: Unit) -> RowIo<'a> {
    let job = mem.job;
    let len = job.space.npix;
    assert!(u.row < job.space.rows() && u.p0 <= u.p1 && u.p1 <= len, "unit out of range");
    let mut out_off = vec![0isize; mem.outs.len()];
    let (in_off, mask_off) = job.space.row_offsets(u.row, &mut out_off);
    let (lo, hi) = (u.p0, u.p1);
    RowIo {
        frames: InRows {
            ptrs: mem.frames.iter().map(|&f| f.wrapping_offset(in_off)).collect(),
            ps: job.space.in_ps,
            len,
            dtype: job.in_dtype,
            _job: PhantomData,
        },
        outs: mem
            .outs
            .iter()
            .enumerate()
            .map(|(j, &(ptr, dtype))| OutRow {
                // null stays null: "not requested"
                ptr: if ptr.is_null() { ptr } else { ptr.wrapping_offset(out_off[j]) },
                dtype,
                ps: job.space.out_ps[j],
                lo,
                span: hi - lo,
                _job: PhantomData,
            })
            .collect(),
        mask: mem
            .mask
            .iter()
            .map(|&a| OutRow {
                ptr: a.wrapping_offset(mask_off),
                // bool, not u8: `put` then writes 0 or 1 too, so the map stays valid `bool`s
                dtype: DType::Bool,
                ps: job.space.mask_ps,
                lo,
                span: hi - lo,
                _job: PhantomData,
            })
            .collect(),
        windows: job.windows.as_ref().map(|w| (w.roll.count, &w.out_ts[..])),
    }
}

impl core::ops::Deref for Trusted<'_> {
    type Target = Job;
    fn deref(&self) -> &Job {
        self.job
    }
}

/// One unit's views of every frame, output and rejection-map frame of a [`Trusted`] job
/// (from [`Units::take`]).
pub(crate) struct RowIo<'a> {
    pub frames: InRows<'a>,
    pub outs: Vec<OutRow<'a>>,
    /// One per frame (rejection map): `bool` rows (bytes 0 or 1, whatever the map's dtype).
    pub mask: Vec<OutRow<'a>>,
    /// Moving windows: their count and the byte step between windows of each output.
    windows: Option<(usize, &'a [isize])>,
}

impl<'a> RowIo<'a> {
    /// Views of window `t`'s outputs (`outs` are window 0's) in `dst`. Panics unless the job
    /// has moving windows and `t` is one of them.
    pub fn window(&self, t: usize, dst: &mut Vec<OutRow<'a>>) {
        let (count, ts) = self.windows.expect("not a moving-window job");
        assert!(t < count && ts.len() == self.outs.len(), "window out of range");
        dst.clear();
        dst.extend(self.outs.iter().zip(ts).map(|(o, &s)| OutRow {
            // the same unit's pixels of window t, which `Trusted` makes valid for writes
            ptr: if o.ptr.is_null() { o.ptr } else { o.ptr.wrapping_offset((t as isize).wrapping_mul(s)) },
            ..*o
        }));
    }
}

/// The same row of every input frame: `len` elements of `dtype`, `ps` bytes apart.
pub(crate) struct InRows<'a> {
    ptrs: Vec<*const u8>,
    ps: isize,
    len: usize,
    dtype: DType,
    _job: PhantomData<&'a Job>,
}

impl<'a> InRows<'a> {
    /// Pixels `[p0, p0 + cnt)` of every frame read in place, if the frames hold contiguous,
    /// aligned `E`s.
    pub fn direct<E: Element>(&self, p0: usize, cnt: usize) -> Option<Frames<'a, E>> {
        let esz = size_of::<E>();
        let fits = p0 <= self.len && cnt <= self.len - p0;
        if !fits
            || E::DTYPE != self.dtype
            || self.ps != esz as isize
            || self.ptrs.iter().any(|&p| !(p as *const E).is_aligned())
        {
            return None;
        }
        // Rows [p0, p0 + cnt) are inside rows [0, len), which `Trusted` makes valid,
        // initialized, unwritten `E`s (contiguous and aligned, checked above).
        Some(Frames {
            ptrs: self
                .ptrs
                .iter()
                .map(|&p| NonNull::new(p.wrapping_offset(p0 as isize * self.ps) as *mut E))
                .collect::<Option<_>>()?,
            len: cnt,
            _mem: PhantomData,
        })
    }

    /// Copy pixels `[t0, t0 + cnt)` of every frame into rows of `ts` elements of `tile`,
    /// converted to `D`.
    #[inline(always)]
    pub fn stage<D: Element>(&self, t0: usize, cnt: usize, tile: &mut [D], ts: usize) {
        self.stage_frames(0..self.ptrs.len(), t0, cnt, tile, ts)
    }

    /// [`InRows::stage`] for frames `ks` only: frame `ks.start + i` into row `i`.
    // Inlined so the copy compiles with the caller's target features (wasm: see engine.rs).
    #[cfg_attr(not(target_family = "wasm"), inline(always))]
    #[cfg_attr(target_family = "wasm", inline(never))]
    pub fn stage_frames<D: Element>(
        &self,
        ks: core::ops::Range<usize>,
        t0: usize,
        cnt: usize,
        tile: &mut [D],
        ts: usize,
    ) {
        let src = &self.ptrs[ks];
        let n = src.len();
        assert!(t0 <= self.len && cnt <= self.len - t0, "pixels out of range");
        assert!(cnt <= ts && n.checked_mul(ts).is_some_and(|x| x <= tile.len()), "tile too small");
        let ps = self.ps;
        macro_rules! go {
            ($t:ty) => {{
                let fstep = if n > 1 { (src[1].addr() as isize).wrapping_sub(src[0].addr() as isize) } else { 0 };
                let uniform = n > 1
                    && (0..n).all(|k| {
                        src[k].addr() as isize
                            == (src[0].addr() as isize).wrapping_add((k as isize).wrapping_mul(fstep))
                    });
                // Read pixel p of row `base` (`step` bytes apart) for every element of `dst`.
                macro_rules! convert {
                    ($dst:expr, $base:expr, $step:expr) => {
                        for (p, d) in $dst.iter_mut().enumerate() {
                            let src = $base.wrapping_offset(p as isize * $step) as *const $t;
                            // SAFETY: every caller passes a run of pixels in [t0, t0 + cnt) of one
                            // frame (`base` its first, `step` the pixel stride), all valid for
                            // reads (`Trusted`); unaligned reads need no alignment.
                            let v = unsafe { src.read_unaligned() };
                            *d = D::from_f64(v.to_f64());
                        }
                    };
                }
                const SZ: isize = size_of::<$t>() as isize;
                if uniform && fstep.unsigned_abs() < ps.unsigned_abs() {
                    // Frames interleaved (reduced axis innermost): a block of pixels of every
                    // frame is one contiguous run, so transpose block by block; each block stays
                    // in L1 while it is read frame by frame.
                    const PB: usize = 16;
                    let mut p0 = 0;
                    while p0 < cnt {
                        let pb = PB.min(cnt - p0);
                        for (k, row) in tile.chunks_exact_mut(ts).take(n).enumerate() {
                            // frame k's own pointer (`uniform` only decides the loop order), so
                            // every read keeps the provenance of the frame it reads
                            let base = src[k].wrapping_offset((t0 + p0) as isize * ps);
                            match <&mut [D; PB]>::try_from(&mut row[p0..p0 + pb]) {
                                // a whole block: a fixed count, so the loop unrolls
                                Ok(d) => convert!(d, base, ps),
                                Err(_) => convert!(row[p0..p0 + pb], base, ps),
                            }
                        }
                        p0 += pb;
                    }
                } else {
                    for (k, row) in tile.chunks_exact_mut(ts).take(n).enumerate() {
                        let base = src[k].wrapping_offset(t0 as isize * ps);
                        let dst = &mut row[..cnt];
                        if ps == SZ && <$t as Element>::DTYPE == D::DTYPE {
                            // SAFETY: pixels t0..t0 + cnt of frame k are contiguous and valid for
                            // reads (`Trusted`); `dst` is exactly `cnt` elements of the same type,
                            // and a byte copy needs no alignment.
                            unsafe {
                                core::ptr::copy_nonoverlapping(base, dst.as_mut_ptr() as *mut u8, cnt * size_of::<D>())
                            };
                        } else if ps == SZ {
                            // contiguous: a constant stride, so the conversion vectorizes
                            convert!(dst, base, SZ);
                        } else {
                            convert!(dst, base, ps);
                        }
                    }
                }
            }};
        }
        match self.dtype {
            DType::F32 => go!(f32),
            DType::F64 => go!(f64),
            DType::U16 => go!(u16),
            _ => unreachable!(),
        }
    }
}

/// `n` rows of `len` elements each, all valid for reads for `'a`: frames read in place
/// ([`InRows::direct`]) or the rows of a staging tile ([`Frames::tile`]).
pub(crate) struct Frames<'a, E> {
    ptrs: Vec<NonNull<E>>,
    len: usize,
    _mem: PhantomData<&'a [E]>,
}

impl<'a, E: Element> Frames<'a, E> {
    /// Rows `k * ts .. k * ts + len` of `tile`, for `k < n`.
    pub fn tile(tile: &'a [E], n: usize, ts: usize, len: usize) -> Self {
        assert!(len <= ts && n.checked_mul(ts).is_some_and(|x| x <= tile.len()), "tile too small");
        Frames { ptrs: (0..n).map(|k| NonNull::from(&tile[k * ts..]).cast()).collect(), len, _mem: PhantomData }
    }

    /// Elements `off .. off + width` of rows `ks`, in order. Panics if out of range: one check
    /// per block of frames, not one per frame.
    #[inline(always)]
    pub fn block(&self, ks: core::ops::Range<usize>, off: usize, width: usize) -> impl Iterator<Item = &'a [E]> + '_ {
        assert!(off <= self.len && width <= self.len - off, "block out of range");
        self.ptrs[ks].iter().map(move |&p| {
            // SAFETY: both constructors make every pointer the start of `len` valid, initialized
            // `E`s that nobody writes for `'a`, and off + width <= len, so `add` stays inside
            // the row. (Non-null pointers spare each step a null test.)
            unsafe { core::slice::from_raw_parts(p.add(off).as_ptr(), width) }
        })
    }

    /// Address of row 0 (for alignment decisions).
    pub fn addr0(&self) -> usize {
        self.ptrs.first().map_or(0, |p| p.as_ptr().addr())
    }
}

/// One unit's pixels `lo..hi` of a row of an output (or of one rejection-map frame): elements
/// of `dtype`, `ps` bytes apart from `ptr` (pixel 0 of the row). A null pointer means "not
/// requested": writes are skipped.
#[derive(Clone, Copy)]
pub(crate) struct OutRow<'a> {
    ptr: *mut u8,
    // private: `write` trusts it to be the row's element type
    dtype: DType,
    ps: isize,
    /// The unit's pixels: `lo .. lo + span`.
    lo: usize,
    span: usize,
    _job: PhantomData<&'a Job>,
}

impl OutRow<'_> {
    /// The row's element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Whether pixels `p .. p + n` are in this unit (two compares).
    #[inline(always)]
    fn holds(&self, p: usize, n: usize) -> bool {
        let off = p.wrapping_sub(self.lo); // huge when p < lo
        off <= self.span && n <= self.span - off
    }

    /// Write `val(i)` to pixel `p + i` for every `i < n`, as an element of the row's dtype (`T`
    /// must be its size). Panics if the pixels are outside the unit or `T` is the wrong size; a
    /// row that was not requested (null) takes no writes and checks nothing.
    /// The one write to caller memory: every output and rejection-map element goes through here.
    #[inline(always)]
    fn write<T: Pod>(&self, p: usize, n: usize, val: impl Fn(usize) -> T) {
        if self.ptr.is_null() {
            return;
        }
        assert!(
            size_of::<T>() == self.dtype.size() && self.holds(p, n),
            "pixels outside the unit, or the wrong element size"
        );
        let base = self.ptr.wrapping_offset(p as isize * self.ps);
        macro_rules! strided {
            ($step:expr) => {
                for i in 0..n {
                    let v = val(i);
                    // SAFETY: pixel p + i is in this unit (checked above), of a row `Trusted`
                    // makes valid for writes of `dtype`, whose size `T` has (checked above);
                    // only this unit's thread writes them (`Units`). Unaligned writes need no
                    // alignment.
                    unsafe { (base.wrapping_offset(i as isize * $step) as *mut T).write_unaligned(v) };
                }
            };
        }
        // A constant stride for contiguous rows, so the loop vectorizes.
        let sz = size_of::<T>() as isize;
        if self.ps == sz {
            strided!(sz)
        } else {
            strided!(self.ps)
        }
    }

    /// Write `vals[..lanes]` (exactly representable in the destination, or rounded once) to
    /// pixels `p .. p + lanes`. Panics if they are outside the unit.
    #[inline(always)]
    pub fn put(&self, p: usize, vals: &[f64; MAXL], lanes: usize) {
        let vals = &vals[..lanes];
        macro_rules! w {
            ($t:ty, $conv:expr) => {
                self.write::<$t>(p, vals.len(), |i| $conv(vals[i]))
            };
        }
        match self.dtype {
            DType::F32 => w!(f32, |x: f64| x as f32),
            DType::F64 => w!(f64, |x: f64| x),
            DType::U16 => w!(u16, |x: f64| x as u16),
            DType::I32 => w!(i32, |x: f64| x as i32),
            DType::I64 => w!(i64, |x: f64| x as i64),
            // uint8 holds values (a caller's `out`, reject counts); only bool is a truth value
            DType::U8 => w!(u8, |x: f64| x as u8),
            DType::Bool => w!(u8, |x: f64| (x != 0.0) as u8),
        }
    }

    /// Write a full vector to pixels `p .. p + L` as is when the row is contiguous and has the
    /// vector's own float dtype (the value is then exact). Returns false, writing nothing,
    /// when the caller must go through [`OutRow::put`] instead. Panics if the pixels are
    /// outside the unit.
    #[inline(always)]
    pub fn put_vec<V: Vector>(&self, p: usize, v: V, lanes_used: usize) -> bool {
        let same = (TypeId::of::<V::E>() == TypeId::of::<f32>() && self.dtype == DType::F32)
            || (TypeId::of::<V::E>() == TypeId::of::<f64>() && self.dtype == DType::F64);
        if !same || lanes_used != V::L || self.ps != size_of::<V::E>() as isize {
            return false;
        }
        let src = [v];
        let src = lanes(&src);
        self.write(p, src.len(), |i| src[i]);
        true
    }

    /// Write flags to pixels `p .. p + v.len()` of a rejection-map row, as bytes 0 or 1 (so a
    /// map of `bool`s stays valid). Panics if they are outside the unit, or if this is not a
    /// rejection-map (`bool`) row.
    #[inline(always)]
    pub fn put_mask(&self, p: usize, v: &[bool]) {
        assert!(self.dtype == DType::Bool, "not a rejection-map row");
        self.write(p, v.len(), |i| v[i] as u8)
    }
}
