//! Debug builds check `reduce_raw`'s non-overlap contract before touching memory
//! (`src/contract.rs`). Release builds skip the check, so these tests are debug-only.
#![cfg(debug_assertions)]
use rankwise::*;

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
#[should_panic(expected = "overlaps an input frame")]
fn output_inside_a_frame() {
    run(&mut store(), &[(NPIX + 3, 4)], None);
}

#[test]
#[should_panic(expected = "write the same memory")]
fn outputs_overlap_each_other() {
    run(&mut store(), &[(N * NPIX, 4), (N * NPIX + 5, 4)], None);
}

#[test]
#[should_panic(expected = "write the same memory")]
fn output_overlaps_itself() {
    run(&mut store(), &[(N * NPIX, 0)], None);
}

#[test]
#[should_panic(expected = "rejection-map frame 0 overlaps an input frame")]
fn rejection_map_inside_the_input() {
    // u8 map frames at byte 0 of frame 0: over the input
    run(&mut store(), &[(N * NPIX, 4)], Some((0, 1)));
}

#[test]
fn rejection_map_beside_the_input() {
    run(&mut store(), &[(N * NPIX, 4)], Some(((N + 1) * NPIX, 1)));
}
