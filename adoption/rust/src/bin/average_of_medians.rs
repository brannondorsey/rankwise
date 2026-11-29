//! PoC: the "average of medians" master-frame stacking in astra_lite (raw_stacker.rs): every
//! group of 5 raw u16 frames contributes its per-pixel median5 to a u32 accumulator. The
//! median5 network below is the same 6 min/max comparator network astra_lite uses; the
//! compiler vectorizes it. rankwise replaces the network with its own select_ranks call.
use rand::{rngs::StdRng, Rng, SeedableRng};
use rankwise::select_ranks_frames;
use rankwise_adoption_rust::best;

#[inline(always)]
fn median5(a: u16, b: u16, c: u16, d: u16, e: u16) -> u16 {
    let (lo1, hi1) = (a.min(b), a.max(b));
    let (lo2, hi2) = (c.min(d), c.max(d));
    let (s_lo, s_hi) = (lo1.max(lo2), hi1.min(hi2));
    let (e_lo, e_hi) = (e.min(s_lo), e.max(s_lo));
    e_lo.max(s_hi.min(e_hi))
}

fn main() {
    let npix = 6024 * 4024; // a 24 MP sensor
    let mut rng = StdRng::seed_from_u64(0);
    let frames: Vec<Vec<u16>> = (0..5).map(|_| (0..npix).map(|_| rng.random_range(500..4000)).collect()).collect();
    let (ta, acc_a) = best(5, || {
        let mut acc = vec![0u32; npix];
        let (f0, f1, f2, f3, f4) = (&frames[0], &frames[1], &frames[2], &frames[3], &frames[4]);
        for i in 0..npix {
            acc[i] += median5(f0[i], f1[i], f2[i], f3[i], f4[i]) as u32;
        }
        acc
    });
    let (tb, acc_b) = best(5, || {
        let mut acc = vec![0u32; npix];
        let refs: Vec<&[u16]> = frames.iter().map(|f| f.as_slice()).collect();
        let mut med = vec![0u16; npix];
        select_ranks_frames(&refs, &[2], &mut [&mut med[..]]).unwrap();
        for (a, m) in acc.iter_mut().zip(&med) {
            *a += *m as u32;
        }
        acc
    });
    println!("median of 5 x 24 MP u16 frames, one core: median5 network {:.3} s, rankwise {:.3} s ({:.2}x), identical: {}",
             ta, tb, ta / tb, acc_a == acc_b);
}
