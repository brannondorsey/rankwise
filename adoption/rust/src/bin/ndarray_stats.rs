//! PoC: ndarray-stats `quantile_axis_skipnan_mut` (the float median/quantile along an axis)
//! against rankwise on the same Array3, for stacks of 9, 31 and 101 frames.
use ndarray::{Array2, Array3, Axis};
use ndarray_stats::{interpolate::{Linear, Midpoint}, QuantileExt};
use noisy_float::types::n64;
use rand::{rngs::StdRng, Rng, SeedableRng};
use rankwise::{NanPolicy, Op, Options, QForm, QuantileMethod, QuantileSpec, Reduce, Reduction};
use rankwise_adoption_rust::best;

fn main() {
    let mut rng = StdRng::seed_from_u64(0);
    println!("{:>6} {:>12} {:>14} {:>10} {:>9} {}", "frames", "op", "ndarray-stats", "rankwise", "speedup", "identical");
    for &(n, h, w) in &[(9usize, 2048usize, 2048usize), (31, 1024, 2048), (101, 512, 1024)] {
        let mut a = Array3::<f32>::from_shape_fn((n, h, w), |_| rng.random::<f32>());
        // ~1% NaN, as masked pixels
        for v in a.iter_mut() {
            if rng.random::<f32>() < 0.01 { *v = f32::NAN; }
        }
        for (name, q) in [("nanmedian", 0.5f64), ("nanq90", 0.9)] {
            // ndarray-stats reorders its input, so every run gets a fresh copy (copy not timed)
            let mut t_ref = f64::INFINITY;
            let mut r_ref = None;
            for _ in 0..3 {
                let mut c = a.clone();
                let t = std::time::Instant::now();
                let r = if q == 0.5 { c.quantile_axis_skipnan_mut(Axis(0), n64(q), &Midpoint).unwrap() }
                        else { c.quantile_axis_skipnan_mut(Axis(0), n64(q), &Linear).unwrap() };
                t_ref = t_ref.min(t.elapsed().as_secs_f64());
                r_ref = Some(r);
            }
            let r_ref = r_ref.unwrap();
            let op = if q == 0.5 { Op::Median } else {
                Op::Quantile(QuantileSpec { form: QForm::Weak, method: QuantileMethod::Linear, ..QuantileSpec::new(vec![q]) })
            };
            let red = Reduction::from(op).with(Options { nan: NanPolicy::Omit, ..Default::default() });
            let (t_rw, r_rw) = best(5, || {
                let mut out = Array2::<f32>::zeros((h, w));
                a.reduce_into(Axis(0), red.clone(), out.view_mut()).unwrap();
                out
            });
            let same = r_ref.iter().zip(r_rw.iter()).filter(|(x, y)| !(x == y || (x.is_nan() && y.is_nan()))).count();
            let max_ulps = r_ref.iter().zip(r_rw.iter()).filter(|(x, y)| x.is_finite() && y.is_finite())
                .map(|(x, y)| (x.to_bits() as i64 - y.to_bits() as i64).abs()).max().unwrap_or(0);
            println!("{:>6} {:>12} {:>13.3}s {:>9.3}s {:>8.1}x {}", n, name, t_ref, t_rw, t_ref / t_rw,
                     if same == 0 { "yes".to_string() } else { format!("{same} differ, by at most {max_ulps} ulp") });
        }
    }
}
