//! Debug builds check `reduce_raw`'s non-overlap contract before touching memory
//! (`src/contract.rs`). Release builds skip the check, so these tests are debug-only.
#![cfg(debug_assertions)]
use rankwise::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

const N: usize = 3;
const NPIX: usize = 16;

/// Ranks 0, 1, ... of `N` frames of `store` (frame k at element `k * NPIX`) into `outs`, or a
/// clip writing a rejection map.
fn run(store: &mut [f32], outs: &[(usize, isize)], mask: Option<(usize, isize)>) {
    let base = store.as_mut_ptr();
    let frames: Vec<*const u8> = (0..N).map(|k| base.wrapping_add(k * NPIX) as *const u8).collect();
    let shape = [NPIX];
    let strides = [4isize];
    let stack = RawStack { dtype: DType::F32, frames: &frames, shape: &shape, strides: &strides };
    let ostrides: Vec<[isize; 1]> = outs.iter().map(|&(_, s)| [s]).collect();
    let raws: Vec<RawOut> = outs
        .iter()
        .zip(&ostrides)
        .map(|(&(at, _), st)| RawOut { ptr: base.wrapping_add(at) as *mut u8, dtype: DType::F32, strides: st })
        .collect();
    let (op, raws) = match mask {
        None => (Op::SelectRanks((0..raws.len()).collect()), raws),
        Some(_) => (Op::Clip(Clip::sigma(3.0, 3.0)), vec![raws[0], RawOut::none(), RawOut::none()]),
    };
    let mframes: Vec<*mut u8> = mask
        .map_or(vec![], |(at, _)| (0..N).map(|k| (base.wrapping_add(at) as *mut u8).wrapping_add(k * NPIX)).collect());
    let mstrides = [mask.map_or(1, |m| m.1)];
    let rm = mask.map(|_| RawMask { frames: &mframes, dtype: DType::U8, strides: &mstrides });
    let opts = Options { isa: Some(Isa::Scalar), ..Default::default() };
    // SAFETY: every layout is inside `store`; the overlapping cases panic in the debug check
    // before any access.
    unsafe { reduce_raw(&stack, &op, &raws, rm.as_ref(), &opts) }.unwrap();
}

fn store() -> Vec<f32> {
    (0..(N + 4) * NPIX).map(|i| i as f32).collect()
}

#[test]
fn disjoint_outputs_pass() {
    // right after the frames, then two outputs interleaved element by element
    run(&mut store(), &[(N * NPIX, 4)], None);
    run(&mut store(), &[(N * NPIX, 8), (N * NPIX + 1, 8)], None);
}

#[test]
#[should_panic(expected = "output 0 overlaps input frame 1")]
fn output_inside_a_frame() {
    run(&mut store(), &[(NPIX + 3, 4)], None);
}

#[test]
#[should_panic(expected = "write the same memory")]
fn outputs_overlap_each_other() {
    run(&mut store(), &[(N * NPIX, 4), (N * NPIX + 5, 4)], None);
}

#[test]
#[should_panic(expected = "output 0 overlaps itself")]
fn output_overlaps_itself() {
    run(&mut store(), &[(N * NPIX, 0)], None);
}

#[test]
#[should_panic(expected = "rejection-map frame 0 overlaps input frame 0")]
fn rejection_map_inside_the_input() {
    // u8 map frames at byte 0 of frame 0: over the input
    run(&mut store(), &[(N * NPIX, 4)], Some((0, 1)));
}

#[test]
fn rejection_map_beside_the_input() {
    run(&mut store(), &[(N * NPIX, 4)], Some(((N + 1) * NPIX, 1)));
}

/// Contiguous layouts are checked by extent at any size: an in-place output over 4 Mi pixels
/// (beyond the element-level cap) still panics.
#[test]
#[should_panic(expected = "output 0 overlaps input frame")]
fn in_place_output_of_a_large_call() {
    let (n, npix) = (4usize, 1usize << 20);
    let mut store = vec![0f32; n * npix];
    let base = store.as_mut_ptr();
    let frames: Vec<*const u8> = (0..n).map(|k| base.wrapping_add(k * npix) as *const u8).collect();
    let (shape, strides) = ([npix], [4isize]);
    let stack = RawStack { dtype: DType::F32, frames: &frames, shape: &shape, strides: &strides };
    let raws = [RawOut { ptr: base as *mut u8, dtype: DType::F32, strides: &strides }];
    let opts = Options { isa: Some(Isa::Scalar), ..Default::default() };
    // SAFETY: none needed: the debug check panics before any access.
    let _ = unsafe { reduce_raw(&stack, &Op::Median, &raws, None, &opts) };
}

/// A rejection map with the reduced axis innermost (NumPy `axis=-1`): its frames interleave
/// byte by byte, which is legal.
#[test]
fn interleaved_rejection_map_passes() {
    let (n, npix) = (5usize, 9usize);
    let data: Vec<f32> = (0..n * npix).map(|i| (i % 7) as f32).collect();
    let frames: Vec<*const u8> = (0..n).map(|k| data.as_ptr().wrapping_add(k * npix) as *const u8).collect();
    let (shape, strides) = ([npix], [4isize]);
    let stack = RawStack { dtype: DType::F32, frames: &frames, shape: &shape, strides: &strides };
    let mut out = vec![0f32; npix];
    let raws = [
        RawOut { ptr: out.as_mut_ptr() as *mut u8, dtype: DType::F32, strides: &strides },
        RawOut::none(),
        RawOut::none(),
    ];
    let mut map = vec![0u8; n * npix];
    let mframes: Vec<*mut u8> = (0..n).map(|k| map.as_mut_ptr().wrapping_add(k)).collect();
    let ms = [n as isize];
    let rm = RawMask { frames: &mframes, dtype: DType::U8, strides: &ms };
    let opts = Options { isa: Some(Isa::Scalar), ..Default::default() };
    // SAFETY: frames read `data`; `out` and the interleaved map frames are separate buffers.
    unsafe { reduce_raw(&stack, &Op::Clip(Clip::sigma(3.0, 3.0)), &raws, Some(&rm), &opts) }.unwrap();
}

/// Random layouts (0-4 dimensions of 0-4 elements, strides negative, zero and unaligned; 1-3
/// frames; 1-3 outputs of mixed sizes, some null; optional rejection maps) packed into a small
/// buffer, against a brute-force list of every element from the caller's own strides: legal
/// calls run, illegal ones panic with `reduce_raw:`.
#[test]
fn random_layouts_against_brute_force() {
    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            lo + self.below((hi - lo + 1) as u64) as i64
        }
    }
    fn extent(shape: &[usize], st: &[isize], sz: usize) -> Option<(i64, i64)> {
        if shape.contains(&0) {
            return None;
        }
        let r = shape.iter().zip(st).map(|(&n, &s)| (n as i64 - 1) * s as i64);
        Some((r.clone().filter(|&x| x < 0).sum(), sz as i64 + r.filter(|&x| x > 0).sum::<i64>()))
    }
    fn elements(base: i64, shape: &[usize], st: &[isize], sz: usize, out: &mut Vec<(i64, i64)>) {
        for mut i in 0..shape.iter().product::<usize>() {
            let mut off = base;
            for d in (0..shape.len()).rev() {
                off += (i % shape[d]) as i64 * st[d] as i64;
                i /= shape[d];
            }
            out.push((off, off + sz as i64));
        }
    }
    const LEN: usize = 1024;
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let (mut legal, mut illegal) = (0, 0);
    for case in 0..10_000 {
        let nd = rng.below(5) as usize;
        let shape: Vec<usize> =
            (0..nd).map(|_| if rng.below(20) == 0 { 0 } else { rng.range(1, 4) as usize }).collect();
        let stride = |rng: &mut Rng, sz: i64| -> isize {
            match rng.below(4) {
                0 => 0,
                1 => (rng.range(-4, 4) * sz) as isize,
                _ => rng.range(-40, 40) as isize,
            }
        };
        let in_st: Vec<isize> = (0..nd).map(|_| stride(&mut rng, 4)).collect();
        let n = rng.range(1, 3) as usize;
        let clip = rng.below(3) == 0;
        let nout = if clip { 3 } else { rng.range(1, 2) as usize };
        let dts: Vec<DType> = (0..nout).map(|_| [DType::F32, DType::F64, DType::U8][rng.below(3) as usize]).collect();
        let out_st: Vec<Vec<isize>> =
            dts.iter().map(|d| (0..nd).map(|_| stride(&mut rng, d.size() as i64)).collect()).collect();
        let null: Vec<bool> = (0..nout).map(|j| j > 0 && rng.below(2) == 0).collect();
        let has_mask = clip && rng.below(2) == 0;
        let m_st: Vec<isize> = (0..nd).map(|_| stride(&mut rng, 1)).collect();
        let win = [64i64, 256, 1000][rng.below(3) as usize];
        let place = |rng: &mut Rng, e: Option<(i64, i64)>| -> Option<i64> {
            let (lo, hi) = e.unwrap_or((0, 1));
            let (min, max) = (-lo, win.min(LEN as i64) - hi);
            (max >= min).then(|| rng.range(min, max))
        };
        let fe = extent(&shape, &in_st, 4);
        let Some(frames) = (0..n).map(|_| place(&mut rng, fe)).collect::<Option<Vec<i64>>>() else { continue };
        let Some(outs) =
            (0..nout).map(|j| place(&mut rng, extent(&shape, &out_st[j], dts[j].size()))).collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let me = extent(&shape, &m_st, 1);
        let Some(mframes) = (0..n).map(|_| place(&mut rng, me)).collect::<Option<Vec<i64>>>() else { continue };
        let (mut reads, mut writes) = (vec![], vec![]);
        for &f in &frames {
            elements(f, &shape, &in_st, 4, &mut reads);
        }
        for j in (0..nout).filter(|&j| !null[j]) {
            elements(outs[j], &shape, &out_st[j], dts[j].size(), &mut writes);
        }
        if has_mask {
            for &m in &mframes {
                elements(m, &shape, &m_st, 1, &mut writes);
            }
        }
        let meet = |a: &(i64, i64), b: &(i64, i64)| a.0 < b.1 && b.0 < a.1;
        let illegal_call = writes
            .iter()
            .enumerate()
            .any(|(i, w)| reads.iter().any(|r| meet(w, r)) || writes[i + 1..].iter().any(|v| meet(w, v)));

        let mut buf = vec![0u64; LEN / 8 + 8];
        let base = buf.as_mut_ptr() as *mut u8;
        let fp: Vec<*const u8> = frames.iter().map(|&o| base.wrapping_add(o as usize) as *const u8).collect();
        let stack = RawStack { dtype: DType::F32, frames: &fp, shape: &shape, strides: &in_st };
        let raws: Vec<RawOut> = (0..nout)
            .map(|j| match null[j] {
                true => RawOut::none(),
                false => RawOut { ptr: base.wrapping_add(outs[j] as usize), dtype: dts[j], strides: &out_st[j] },
            })
            .collect();
        let mp: Vec<*mut u8> = mframes.iter().map(|&o| base.wrapping_add(o as usize)).collect();
        let rm = RawMask { frames: &mp, dtype: DType::U8, strides: &m_st };
        let op =
            if clip { Op::Clip(Clip::sigma(3.0, 3.0)) } else { Op::SelectRanks((0..nout).map(|j| j % n).collect()) };
        let opts = Options { isa: Some(Isa::Scalar), ..Default::default() };
        // SAFETY: every layout lies inside `buf` (placed by its extent); the check must panic,
        // before any access, on exactly the calls whose writes overlap.
        let r = catch_unwind(AssertUnwindSafe(|| unsafe {
            reduce_raw(&stack, &op, &raws, has_mask.then_some(&rm), &opts)
        }));
        match r {
            Ok(Err(_)) => {} // refused by planning (op/output mismatch): not this test's concern
            Ok(Ok(())) => {
                assert!(!illegal_call, "case {case}: overlapping call ran");
                legal += 1;
            }
            Err(e) => {
                let msg = e.downcast_ref::<String>().cloned().unwrap_or_default();
                assert!(illegal_call && msg.starts_with("reduce_raw:"), "case {case}: unexpected panic {msg:?}");
                illegal += 1;
            }
        }
    }
    assert!(legal > 1000 && illegal > 1000, "legal {legal}, illegal {illegal}");
}

/// A rolling median of the `N` frames of `store` whose window-0 output starts at `at`, windows
/// `step` elements apart (pixels one element apart).
fn rolling(store: &mut [f32], at: usize, step: isize) {
    let base = store.as_mut_ptr();
    let frames: Vec<*const u8> = (0..N).map(|k| base.wrapping_add(k * NPIX) as *const u8).collect();
    let (shape, strides) = ([NPIX], [4isize]);
    let stack = RawStack { dtype: DType::F32, frames: &frames, shape: &shape, strides: &strides };
    let raws = [RawOut { ptr: base.wrapping_add(at) as *mut u8, dtype: DType::F32, strides: &strides }];
    let opts = Options { isa: Some(Isa::Scalar), ..Default::default() };
    // SAFETY: as in `run`.
    unsafe { reduce_rolling_raw(&stack, &Rolling::trailing(2, N), &Op::Median, &raws, &[step * 4], &opts) }.unwrap();
}

#[test]
fn rolling_windows_after_the_frames_pass() {
    // N windows of NPIX right after the frames
    let mut s: Vec<f32> = (0..2 * N * NPIX).map(|i| i as f32).collect();
    rolling(&mut s, N * NPIX, NPIX as isize);
}

#[test]
#[should_panic(expected = "output 0 overlaps input frame")]
fn rolling_window_reaches_a_frame() {
    // window 0 is past the frames, but windows step backwards into them
    let mut s: Vec<f32> = (0..2 * N * NPIX).map(|i| i as f32).collect();
    rolling(&mut s, N * NPIX, -(NPIX as isize));
}

#[test]
#[should_panic(expected = "output 0 overlaps itself")]
fn rolling_windows_overlap_each_other() {
    let mut s: Vec<f32> = (0..2 * N * NPIX).map(|i| i as f32).collect();
    rolling(&mut s, N * NPIX, 1);
}

#[test]
#[should_panic(expected = "output 0 overlaps itself")]
fn group_outputs_overlap_each_other() {
    let mut s = store();
    let base = s.as_mut_ptr();
    let frames: Vec<*const u8> = (0..N).map(|k| base.wrapping_add(k * NPIX) as *const u8).collect();
    let (shape, strides) = ([NPIX], [4isize]);
    let stack = RawStack { dtype: DType::F32, frames: &frames, shape: &shape, strides: &strides };
    let raws = [RawOut { ptr: base.wrapping_add(N * NPIX) as *mut u8, dtype: DType::F32, strides: &strides }];
    let opts = Options { isa: Some(Isa::Scalar), ..Default::default() };
    // two groups whose outputs are 2 pixels apart: they share NPIX - 2 elements
    // SAFETY: as in `run`.
    unsafe { reduce_groups_raw(&stack, &[vec![0, 2], vec![1]], &Op::Median, &raws, &[8], &opts) }.unwrap();
}
