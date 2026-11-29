//! Sigma clipping whose kept range drifts off the median the anchored sums are built around:
//! a tight cluster below a median far above it, then a sparse geometric tail. Once a clip
//! rejects the median value, sums anchored there cancel; the kernel must fall back to
//! two-pass sums and keep matching astropy's algorithm.
use rankwise::*;

/// astropy's compute_sigma_clipped_bounds on one slice (two-pass, sums in sorted order).
fn astropy_clip(c: &[f64], lo_s: f64, hi_s: f64) -> (f64, f64) {
    let mut buf: Vec<f64> = c.iter().cloned().filter(|x| x.is_finite()).collect();
    buf.sort_by(|a, b| a.partial_cmp(b).unwrap());
    loop {
        let k = buf.len();
        let med = if k.is_multiple_of(2) { 0.5 * (buf[k / 2] + buf[k / 2 - 1]) } else { buf[(k - 1) / 2] };
        let mean = buf.iter().sum::<f64>() / k as f64;
        let std = (buf.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / k as f64).sqrt();
        let (lb, ub) = (med - lo_s * std, med + hi_s * std);
        let nb: Vec<f64> = buf.iter().cloned().filter(|&x| x >= lb && x <= ub).collect();
        if nb.len() == k || nb.is_empty() {
            return (lb, ub);
        }
        buf = nb;
    }
}

/// Rejected (low, high) counts astropy's algorithm gives each column.
fn want(cols: &[Vec<f64>]) -> Vec<(u16, u16)> {
    cols.iter()
        .map(|c| {
            let (lb, ub) = astropy_clip(c, 3.0, 3.0);
            (c.iter().filter(|&&x| x < lb).count() as u16, c.iter().filter(|&&x| x > ub).count() as u16)
        })
        .collect()
}

/// `n / 2` values from `base` in steps of `step`, the median at `base + gap`, a doubling tail
/// above it, and the lowest value moved `extra` below the cluster.
fn column(n: usize, base: f64, step: f64, gap: f64, extra: f64) -> Vec<f64> {
    let mut v: Vec<f64> = (0..n / 2).map(|i| base + i as f64 * step).collect();
    let mut t = gap;
    v.push(base + t);
    while v.len() < n {
        t *= 2.0;
        v.push(base + t);
    }
    v[0] = base - extra;
    v
}

/// Rejected (low, high) counts per column on `isa`; every column has the same length.
fn run<T: Sample + Copy>(cols: &[Vec<T>], clip: Clip, isa: Isa) -> Vec<(u16, u16)> {
    let frames: Vec<Vec<T>> = (0..cols[0].len()).map(|k| cols.iter().map(|c| c[k]).collect()).collect();
    let views: Vec<&[T]> = frames.iter().map(|f| f.as_slice()).collect();
    let mut out = vec![0f64; cols.len()];
    let mut lo = vec![0u16; cols.len()];
    let mut hi = vec![0u16; cols.len()];
    let opts = Options { isa: Some(isa), ..Default::default() };
    let mut outs = [Out::F64(&mut out), Out::U16(&mut lo), Out::U16(&mut hi)];
    reduce_frames(&views, &Op::Clip(clip), &mut outs, None, &opts).unwrap();
    lo.into_iter().zip(hi).collect()
}

#[test]
fn f64_data() {
    for n in [21usize, 41, 63] {
        let mut cols = vec![];
        for step in [1e-6, 1e-8, 1e-10, 1e-11] {
            for gap in [1.0, 10.0, 1000.0] {
                for ex in [0.0, 2.0, 3.0, 3.5, 4.0, 5.0] {
                    cols.push(column(n, 1000.0, step, gap, ex * step * (n as f64 / 2.0) / 3f64.sqrt()));
                }
            }
        }
        let w = want(&cols);
        for isa in Isa::available() {
            assert_eq!(run(&cols, Clip::sigma(3.0, 3.0).max_iters(None), isa), w, "{isa} n={n}");
        }
    }
}

#[test]
fn f32_data() {
    // an integer cluster 1000..1019 (sd about 5.8) under a median 50 to 1e6 above it
    let mut ints: Vec<Vec<f32>> = vec![];
    for gap in [50.0, 1000.0, 5000.0, 2e4, 1e5, 1e6] {
        for ex in [0.0, 2.0, 3.0, 3.5, 4.0, 5.0, 6.0] {
            ints.push(column(41, 1000.0, 1.0, gap, ex * 5.77).iter().map(|&x| x as f32).collect());
        }
    }
    // a cluster 4 ulps apart at 1000 under a median 1e3 to 1e6 above it: f64 statistics only,
    // since float32 ones are documented to differ within rounding of a bound
    let ulp = 1000f32.to_bits();
    let mut ulps: Vec<Vec<f32>> = vec![];
    for gap in [1e3f64, 1e4, 1e5, 1e6] {
        let mut c: Vec<f32> = (0..20).map(|i| f32::from_bits(ulp + 4 * i)).collect();
        let mut t = gap;
        c.push((1000.0 + t) as f32);
        while c.len() < 41 {
            t *= 2.0;
            c.push((1000.0 + t) as f32);
        }
        ulps.push(c);
    }
    let wide =
        |cols: &[Vec<f32>]| want(&cols.iter().map(|c| c.iter().map(|&x| x as f64).collect()).collect::<Vec<_>>());
    let (wi, wu) = (wide(&ints), wide(&ulps));
    let clip = || Clip::sigma(3.0, 3.0).max_iters(None);
    for isa in Isa::available() {
        assert_eq!(run(&ints, clip(), isa), wi, "{isa} f64 statistics");
        assert_eq!(run(&ints, clip().precision(Precision::F32), isa), wi, "{isa} f32 statistics");
        assert_eq!(run(&ulps, clip(), isa), wu, "{isa} f64 statistics, ulp cluster");
    }
}
