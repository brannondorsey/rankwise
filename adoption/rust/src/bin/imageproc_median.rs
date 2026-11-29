//! PoC: imageproc::filter::median_filter (a sliding-histogram median, O(radius) per pixel)
//! against rankwise, which treats the (2r+1)^2 window offsets as frames: for each output row,
//! the frames are (2r+1)^2 shifted row slices of one edge-clamped, padded u16 copy.
use image::{GrayImage, Luma};
use imageproc::filter::median_filter;
use rand::{rngs::StdRng, Rng, SeedableRng};
use rankwise::select_ranks_frames;
use rankwise_adoption_rust::best;

fn rw_median_filter(img: &GrayImage, r: u32) -> GrayImage {
    let (w, h) = img.dimensions();
    let (w, h, r) = (w as usize, h as usize, r as usize);
    let pw = w + 2 * r;
    let src = img.as_raw();
    // edge-clamped padded copy, widened to u16 (rankwise's integer type)
    let mut pad = vec![0u16; pw * (h + 2 * r)];
    for py in 0..h + 2 * r {
        let sy = (py as isize - r as isize).clamp(0, h as isize - 1) as usize;
        let row = &src[sy * w..sy * w + w];
        let dst = &mut pad[py * pw..py * pw + pw];
        for px in 0..pw {
            let sx = (px as isize - r as isize).clamp(0, w as isize - 1) as usize;
            dst[px] = row[sx] as u16;
        }
    }
    let k = 2 * r + 1;
    let n = k * k;
    let mut out = vec![0u8; w * h];
    let mut med = vec![0u16; w];
    let mut frames: Vec<&[u16]> = Vec::with_capacity(n);
    for y in 0..h {
        frames.clear();
        for dy in 0..k {
            for dx in 0..k {
                let o = (y + dy) * pw + dx;
                frames.push(&pad[o..o + w]);
            }
        }
        select_ranks_frames(&frames, &[n / 2], &mut [&mut med[..]]).unwrap();
        for (o, &m) in out[y * w..y * w + w].iter_mut().zip(&med) {
            *o = m as u8;
        }
    }
    GrayImage::from_raw(w as u32, h as u32, out).unwrap()
}

fn main() {
    let (w, h) = (4000u32, 3000u32);
    let mut rng = StdRng::seed_from_u64(0);
    // a smooth scene plus noise and salt-and-pepper, as a photo to denoise
    let img = GrayImage::from_fn(w, h, |x, y| {
        let base = ((x * 255 / w + y * 255 / h) / 2) as i32;
        let v = if rng.random::<f32>() < 0.02 { if rng.random::<bool>() { 255 } else { 0 } }
                else { (base + rng.random_range(-20..=20)).clamp(0, 255) };
        Luma([v as u8])
    });
    println!("{w}x{h} u8, one core");
    println!("{:>6} {:>7} {:>12} {:>10} {:>9} {}", "radius", "window", "imageproc", "rankwise", "speedup", "identical");
    for r in [1u32, 2, 3, 5, 7, 10] {
        let reps = if r <= 3 { 3 } else { 1 };
        let (ta, a) = best(reps, || median_filter(&img, r, r));
        let (tb, b) = best(reps, || rw_median_filter(&img, r));
        let k = 2 * r + 1;
        println!("{:>6} {:>7} {:>11.3}s {:>9.3}s {:>8.1}x {}", r, format!("{k}x{k}"), ta, tb, ta / tb, a == b);
    }
}
