#![allow(clippy::needless_range_loop, clippy::unnecessary_unwrap)]
//! Every kernel on every ISA against a scalar sort-based oracle.

use rankwise::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn stack(n: usize, npix: usize, nan_frac: f64, ties: bool, seed: u64) -> Vec<Vec<f32>> {
    let mut r = Rng(seed | 1);
    (0..n)
        .map(|_| {
            (0..npix)
                .map(|_| {
                    if r.f() < nan_frac {
                        f32::NAN
                    } else if ties {
                        (r.next() % 4) as f32
                    } else {
                        ((r.f() - 0.5) * 1000.0) as f32
                    }
                })
                .collect()
        })
        .collect()
}

fn column(st: &[Vec<f32>], p: usize) -> Vec<f32> {
    st.iter().map(|f| f[p]).collect()
}

fn sort_nan_last(v: &mut [f32]) {
    v.sort_by(|a, b| match (a.is_nan(), b.is_nan()) {
        (true, true) => core::cmp::Ordering::Equal,
        (true, false) => core::cmp::Ordering::Greater,
        (false, true) => core::cmp::Ordering::Less,
        _ => a.partial_cmp(b).unwrap(),
    });
}

fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b
}

fn isas() -> Vec<Isa> {
    Isa::available()
}

fn run_f32(st: &[Vec<f32>], op: &Op, opts: &Options, nout: usize, dt: DType) -> Vec<Vec<f64>> {
    let views: Vec<&[f32]> = st.iter().map(|v| v.as_slice()).collect();
    let npix = st[0].len();
    match dt {
        DType::F32 => {
            let mut bufs = vec![vec![0f32; npix]; nout];
            let mut outs: Vec<Out> = bufs.iter_mut().map(|b| Out::F32(b.as_mut_slice())).collect();
            reduce_frames(&views, op, &mut outs, None, opts).unwrap();
            bufs.into_iter().map(|b| b.into_iter().map(|x| x as f64).collect()).collect()
        }
        DType::F64 => {
            let mut bufs = vec![vec![0f64; npix]; nout];
            let mut outs: Vec<Out> = bufs.iter_mut().map(|b| Out::F64(b.as_mut_slice())).collect();
            reduce_frames(&views, op, &mut outs, None, opts).unwrap();
            bufs
        }
        _ => {
            let mut bufs = vec![vec![0i64; npix]; nout];
            let mut outs: Vec<Out> = bufs.iter_mut().map(|b| Out::I64(b.as_mut_slice())).collect();
            reduce_frames(&views, op, &mut outs, None, opts).unwrap();
            bufs.into_iter().map(|b| b.into_iter().map(|x| x as f64).collect()).collect()
        }
    }
}

const NS: &[usize] = &[
    1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 63, 64, 65, 100, 127, 128, 129, 255, 256, 300, 511, 512,
    513, 1000, 1024, 1025, 2049, 4096,
];
const NPIX: usize = 77; // leaves a partial vector on every ISA

#[test]
fn median_and_nanmedian() {
    for &isa in &isas() {
        for &n in NS {
            for (nanf, ties) in [(0.0, false), (0.0, true), (0.2, false)] {
                let st = stack(n, NPIX, nanf, ties, n as u64 * 7 + 1);
                for omit in [false, true] {
                    let opts = Options {
                        isa: Some(isa),
                        nan: if omit { NanPolicy::Omit } else { NanPolicy::Propagate },
                        ..Default::default()
                    };
                    let got = run_f32(&st, &Op::Median, &opts, 1, DType::F32);
                    for p in 0..NPIX {
                        let mut c = column(&st, p);
                        let has_nan = c.iter().any(|x| x.is_nan());
                        sort_nan_last(&mut c);
                        let m = if omit { c.iter().filter(|x| !x.is_nan()).count() } else { n };
                        let want = if (!omit && has_nan) || m == 0 {
                            f64::NAN
                        } else if m % 2 == 1 {
                            c[m / 2] as f64
                        } else {
                            ((c[m / 2 - 1] + c[m / 2]) * 0.5) as f64
                        };
                        assert!(same(got[0][p], want), "{isa} n={n} omit={omit} p={p}: {} vs {want}", got[0][p]);
                    }
                }
            }
        }
    }
}

#[test]
fn select_ranks_matches_sort() {
    for &isa in &isas() {
        for &n in NS {
            let st = stack(n, NPIX, 0.1, false, n as u64 * 13 + 5);
            let ranks: Vec<usize> = vec![0, n / 3, n / 2, n - 1];
            let opts = Options { isa: Some(isa), ..Default::default() };
            let got = run_f32(&st, &Op::SelectRanks(ranks.clone()), &opts, ranks.len(), DType::F32);
            for p in 0..NPIX {
                let mut c = column(&st, p);
                sort_nan_last(&mut c);
                for (j, &r) in ranks.iter().enumerate() {
                    assert!(same(got[j][p], c[r] as f64), "{isa} n={n} r={r}");
                }
            }
        }
    }
}

#[test]
fn quantiles_all_methods_and_forms() {
    let lerp_ref = |form: QForm, method: QuantileMethod, c: &[f32], m: usize, q: f64| -> f64 {
        let l = rankwise::quantile::Lerp::new(DType::F32, form, None, OutRounding::NumpyQuantile);
        match rankwise::quantile::quantile_index(method, form, m, q) {
            rankwise::quantile::QIdx::Take(i) => c[i] as f64,
            rankwise::quantile::QIdx::Lerp { i0, i1, t } => l.eval(c[i0] as f64, c[i1] as f64, t),
            rankwise::quantile::QIdx::Empty => f64::NAN,
        }
    };
    for &isa in &isas() {
        for &n in &[1usize, 2, 5, 16, 31, 40, 129, 1025] {
            let st = stack(n, NPIX, 0.15, false, n as u64 + 99);
            for method in QuantileMethod::ALL {
                for form in [QForm::Weak, QForm::F64, QForm::F32] {
                    for omit in [false, true] {
                        let qs = vec![0.0, 0.1, 1.0 / 3.0, 0.5, 0.77, 1.0];
                        let spec = QuantileSpec { form, method, ..QuantileSpec::new(qs.clone()) };
                        let opts = Options {
                            isa: Some(isa),
                            nan: if omit { NanPolicy::Omit } else { NanPolicy::Propagate },
                            ..Default::default()
                        };
                        let got = run_f32(&st, &Op::Quantile(spec), &opts, qs.len(), DType::F64);
                        for p in 0..NPIX {
                            let mut c = column(&st, p);
                            let has_nan = c.iter().any(|x| x.is_nan());
                            sort_nan_last(&mut c);
                            let m = if omit { c.iter().filter(|x| !x.is_nan()).count() } else { n };
                            for (j, &q) in qs.iter().enumerate() {
                                let want = if !omit && has_nan { f64::NAN } else { lerp_ref(form, method, &c, m, q) };
                                assert!(
                                    same(got[j][p], want),
                                    "{isa} n={n} {method:?} {form:?} omit={omit} q={q}: {} vs {want}",
                                    got[j][p]
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn min_max_arg() {
    for &isa in &isas() {
        for &n in NS {
            let st = stack(n, NPIX, 0.1, true, n as u64 * 3 + 7);
            for omit in [false, true] {
                let opts = Options {
                    isa: Some(isa),
                    nan: if omit { NanPolicy::Omit } else { NanPolicy::Propagate },
                    ..Default::default()
                };
                let mn = run_f32(&st, &Op::Min, &opts, 1, DType::F32);
                let mx = run_f32(&st, &Op::Max, &opts, 1, DType::F32);
                let amn = run_f32(&st, &Op::ArgMin, &opts, 1, DType::I64);
                let amx = run_f32(&st, &Op::ArgMax, &opts, 1, DType::I64);
                let amed = run_f32(&st, &Op::ArgRank(ArgRank::Median), &opts, 1, DType::I64);
                for p in 0..NPIX {
                    let c = column(&st, p);
                    let first_nan = c.iter().position(|x| x.is_nan());
                    let valid: Vec<(usize, f32)> = c.iter().cloned().enumerate().filter(|(_, x)| !x.is_nan()).collect();
                    let (wmn, wmx, wamn, wamx) = if !omit && first_nan.is_some() {
                        (f64::NAN, f64::NAN, first_nan.unwrap() as f64, first_nan.unwrap() as f64)
                    } else if valid.is_empty() {
                        (f64::NAN, f64::NAN, -1.0, -1.0)
                    } else {
                        let mut bmn = valid[0];
                        let mut bmx = valid[0];
                        for &(i, x) in &valid {
                            if x < bmn.1 {
                                bmn = (i, x);
                            }
                            if x > bmx.1 {
                                bmx = (i, x);
                            }
                        }
                        (bmn.1 as f64, bmx.1 as f64, bmn.0 as f64, bmx.0 as f64)
                    };
                    assert!(same(mn[0][p], wmn), "{isa} min n={n} omit={omit}");
                    assert!(same(mx[0][p], wmx), "{isa} max n={n} omit={omit}");
                    assert_eq!(amn[0][p], wamn, "{isa} argmin n={n} omit={omit} p={p} col={c:?}");
                    assert_eq!(amx[0][p], wamx, "{isa} argmax n={n} omit={omit}");
                    // stable argsort, NaN last
                    let mut idx: Vec<usize> = (0..n).collect();
                    idx.sort_by(|&a, &b| {
                        let (x, y) = (c[a], c[b]);
                        match (x.is_nan(), y.is_nan()) {
                            (true, true) => core::cmp::Ordering::Equal,
                            (true, false) => core::cmp::Ordering::Greater,
                            (false, true) => core::cmp::Ordering::Less,
                            _ => x.partial_cmp(&y).unwrap(),
                        }
                    });
                    let m = valid.len();
                    let want = if omit {
                        if m == 0 {
                            -1.0
                        } else {
                            idx[(m - 1) / 2] as f64
                        }
                    } else {
                        idx[(n - 1) / 2] as f64
                    };
                    assert_eq!(amed[0][p], want, "{isa} argmedian n={n} omit={omit} p={p}");
                }
            }
        }
    }
}

/// astropy's compute_sigma_clipped_bounds on one slice (sums in sorted order).
fn astropy_clip(c: &[f64], lo_s: f64, hi_s: f64, maxiters: i32) -> (f64, f64) {
    let mut buf: Vec<f64> = c.iter().cloned().filter(|x| x.is_finite()).collect();
    buf.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if buf.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let (mut lb, mut ub);
    let mut it = 0;
    loop {
        let k = buf.len();
        let med = if k.is_multiple_of(2) { 0.5 * (buf[k / 2] + buf[k / 2 - 1]) } else { buf[(k - 1) / 2] };
        let mean = buf.iter().sum::<f64>() / k as f64;
        let std = (buf.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / k as f64).sqrt();
        lb = med - lo_s * std;
        ub = med + hi_s * std;
        let nb: Vec<f64> = buf.iter().cloned().filter(|&x| x >= lb && x <= ub).collect();
        if nb.len() == k || nb.is_empty() {
            break;
        }
        buf = nb;
        it += 1;
        if maxiters != -1 && it >= maxiters {
            break;
        }
    }
    (lb, ub)
}

#[test]
fn sigma_clip_matches_astropy_algorithm() {
    for &isa in &isas() {
        for &n in &[1usize, 2, 3, 4, 8, 15, 16, 31, 40, 64, 127, 255, 600, 2049] {
            let mut st = stack(n, NPIX, 0.03, false, n as u64 * 17 + 3);
            // outliers
            let mut r = Rng(n as u64 + 1);
            for f in st.iter_mut() {
                for x in f.iter_mut() {
                    if r.f() < 0.05 {
                        *x += 5000.0;
                    }
                }
            }
            let views: Vec<&[f32]> = st.iter().map(|v| v.as_slice()).collect();
            let mut out = vec![0f32; NPIX];
            let mut lo = vec![0u16; NPIX];
            let mut hi = vec![0u16; NPIX];
            let mut map: Vec<Vec<bool>> = vec![vec![false; NPIX]; n];
            let mut mrefs: Vec<&mut [bool]> = map.iter_mut().map(|v| v.as_mut_slice()).collect();
            let opts = Options { isa: Some(isa), ..Default::default() };
            let mut outs = [Out::F32(&mut out), Out::U16(&mut lo), Out::U16(&mut hi)];
            reduce_frames(&views, &Op::Clip(Clip::sigma(3.0, 3.0)), &mut outs, Some(&mut mrefs), &opts).unwrap();
            for p in 0..NPIX {
                let c: Vec<f64> = column(&st, p).iter().map(|&x| x as f64).collect();
                let (lb, ub) = astropy_clip(&c, 3.0, 3.0, 5);
                let kept: Vec<f64> = c.iter().cloned().filter(|&x| x.is_finite() && x >= lb && x <= ub).collect();
                let finite = c.iter().filter(|x| x.is_finite()).count();
                let wl = c.iter().filter(|&&x| x.is_finite() && x < lb).count();
                let wh = c.iter().filter(|&&x| x.is_finite() && x > ub).count();
                assert_eq!((lo[p] as usize, hi[p] as usize), (wl, wh), "{isa} n={n} p={p}");
                assert_eq!(finite - wl - wh, kept.len());
                let mut ks = kept.clone();
                ks.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let want =
                    if ks.is_empty() { f64::NAN } else { (ks.iter().sum::<f64>() / ks.len() as f64) as f32 as f64 };
                assert!(same(out[p] as f64, want), "{isa} n={n} p={p} {} vs {want}", out[p]);
                for k in 0..n {
                    let rej = !(c[k].is_finite() && c[k] >= lb && c[k] <= ub);
                    assert_eq!(map[k][p], rej, "{isa} n={n} p={p} k={k}");
                }
            }
        }
    }
}

#[test]
fn isas_agree_bit_for_bit() {
    let all = isas();
    for &n in &[7usize, 31, 64, 200, 1500] {
        let st = stack(n, 1001, 0.05, false, 42 + n as u64);
        let ops = [
            Op::Median,
            Op::Quantile(QuantileSpec { form: QForm::Weak, ..QuantileSpec::new(vec![0.1, 0.9]) }),
            Op::Mad { scale: 1.0 },
            Op::Iqr { lo: 25.0, hi: 75.0, scale: 1.0 },
            Op::TrimMean(0.1),
            Op::Clip(Clip::sigma(2.5, 2.5)),
            Op::Clip(Clip::mad(3.0, 3.0)),
            Op::Clip(presets::pixinsight_winsorized(3.0, 3.0)),
        ];
        for op in &ops {
            let nout = op.n_outputs();
            let mut base: Option<Vec<Vec<f64>>> = None;
            for &isa in &all {
                let opts = Options { isa: Some(isa), nan: NanPolicy::Omit, ..Default::default() };
                let got = run_f32(&st, op, &opts, nout, DType::F64);
                if let Some(b) = &base {
                    for j in 0..nout {
                        for p in 0..1001 {
                            assert!(
                                same(b[j][p], got[j][p]),
                                "{op:?} n={n} {isa} out {j} p={p}: {} vs {}",
                                b[j][p],
                                got[j][p]
                            );
                        }
                    }
                } else {
                    base = Some(got);
                }
            }
        }
    }
}

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_any_axis_matches_frames() {
    use ndarray::{Array2, Array3, Axis};
    let st = stack(17, 30 * 40, 0.05, false, 77);
    let flat: Vec<f32> = st.iter().flatten().cloned().collect();
    let a = Array3::from_shape_vec((17, 30, 40), flat).unwrap();
    let mut out = Array2::<f32>::zeros((30, 40));
    a.reduce_into(Axis(0), Op::Median, out.view_mut()).unwrap();
    let views: Vec<&[f32]> = st.iter().map(|v| v.as_slice()).collect();
    let mut want = vec![0f32; 1200];
    reduce_frames(&views, &Op::Median, &mut [Out::F32(&mut want)], None, &Options::default()).unwrap();
    for (g, w) in out.iter().zip(want.iter()) {
        assert!(same(*g as f64, *w as f64));
    }
    // reduce the middle axis of a permuted view
    let p = a.view().permuted_axes([1, 0, 2]);
    let mut o2 = Array2::<f32>::zeros((30, 40));
    p.reduce_into(Axis(1), Op::Median, o2.view_mut()).unwrap();
    assert!(o2.iter().zip(out.iter()).all(|(x, y)| same(*x as f64, *y as f64)));
    let mut o3 = Array2::<f32>::zeros((30, 40));
    a.reduce_into(Axis(0), Clip::sigma(3.0, 3.0).max_iters(5).mean(), o3.view_mut()).unwrap();
}

/// Direct, tiled and skewed reads give the same bits for every kernel, ISA, depth and tail.
#[test]
fn read_paths_agree() {
    for &n in &[1usize, 2, 7, 8, 9, 16, 17, 24, 31, 33, 47, 48, 64] {
        for &(npix, nan) in &[(1001usize, 0.0), (1001, 0.05), (7, 0.05), (33, 0.0), (16 * 9, 0.3)] {
            let st = stack(n, npix, nan, n % 3 == 0, 7 + n as u64);
            let mut ops = vec![
                Op::Median,
                Op::Quantile(QuantileSpec { form: QForm::Weak, ..QuantileSpec::new(vec![0.1, 0.5, 0.9]) }),
                Op::SelectRanks(vec![0, n / 2, n - 1]),
                Op::Mad { scale: 1.0 },
                Op::TrimMean(0.1),
                Op::ArgRank(ArgRank::Median),
                Op::Clip(Clip::sigma(2.5, 2.5)),
                Op::Clip(presets::siril_winsorized(3.0, 3.0)),
                Op::Min,
                Op::ArgMax,
            ];
            if n >= 2 {
                ops.push(Op::Iqr { lo: 25.0, hi: 75.0, scale: 1.0 });
            }
            for op in &ops {
                let nout = op.n_outputs();
                let dt = if matches!(op, Op::ArgRank(_) | Op::ArgMax) { DType::I64 } else { DType::F64 };
                for &isa in &isas() {
                    for nanp in [NanPolicy::Omit, NanPolicy::Propagate] {
                        let opts = |staging, threads| Options {
                            isa: Some(isa),
                            nan: nanp,
                            staging,
                            threads,
                            ..Default::default()
                        };
                        let base = run_f32(&st, op, &opts(Staging::Never, 1), nout, dt);
                        for (staging, threads) in [(Staging::Always, 1), (Staging::Skew, 1), (Staging::Skew, 3)] {
                            let got = run_f32(&st, op, &opts(staging, threads), nout, dt);
                            for j in 0..nout {
                                for p in 0..npix {
                                    assert!(
                                        same(base[j][p], got[j][p]),
                                        "{op:?} n={n} npix={npix} {isa} {nanp:?} {staging:?} t={threads} out {j} p={p}: {} vs {}",
                                        base[j][p],
                                        got[j][p]
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Skewed reads with normalization and uint16 `nodata`.
#[test]
fn skewed_reads_normalize_and_nodata() {
    let n = 21;
    let npix = 517;
    let st = stack(n, npix, 0.0, false, 99);
    let scale: Vec<f64> = (0..n).map(|k| 1.0 + k as f64 / 64.0).collect();
    let offset: Vec<f64> = (0..n).map(|k| k as f64 - 3.0).collect();
    let u: Vec<Vec<u16>> = st.iter().map(|f| f.iter().map(|&x| ((x + 500.0) as u16) % 9).collect()).collect();
    for &isa in &isas() {
        let o = |staging| Options {
            isa: Some(isa),
            staging,
            normalize: Some(Normalize { scale: Some(scale.clone()), offset: Some(offset.clone()) }),
            ..Default::default()
        };
        let op = Op::Clip(Clip::sigma(2.0, 2.0));
        let a = run_f32(&st, &op, &o(Staging::Never), 3, DType::F64);
        let b = run_f32(&st, &op, &o(Staging::Skew), 3, DType::F64);
        assert!(a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| same(*x, *y)), "{isa} normalized clip");
        let views: Vec<&[u16]> = u.iter().map(|v| v.as_slice()).collect();
        let med = |staging| {
            let mut out = vec![0f64; npix];
            let opts = Options { isa: Some(isa), staging, nodata: Some(0.0), ..Default::default() };
            reduce_frames(&views, &Op::Median, &mut [Out::F64(&mut out)], None, &opts).unwrap();
            out
        };
        let (a, b) = (med(Staging::Never), med(Staging::Skew));
        assert!(a.iter().zip(&b).all(|(x, y)| same(*x, *y)), "{isa} u16 nodata median");
    }
}

/// uint16 `nodata` still marks missing values when normalization widens the stack to float32
/// (it used to be dropped there, so the marker was averaged in as data), whatever `staging`
/// asks for (widened input always stages), with threads, and with the `nodata` value as the fill
/// of integer outputs.
#[test]
fn normalized_u16_keeps_nodata() {
    // more than 4096 pixels, so `threads` splits the row into units; pixel 0 is all nodata
    let (n, npix, nd) = (13, 9001, 7u16);
    let mut r = Rng(17);
    let u: Vec<Vec<u16>> = (0..n)
        .map(|_| (0..npix).map(|p| if p == 0 || r.f() < 0.3 { nd } else { 100 + (r.next() % 50) as u16 }).collect())
        .collect();
    let views: Vec<&[u16]> = u.iter().map(|v| v.as_slice()).collect();
    let scale: Vec<f64> = (0..n).map(|k| 1.0 + k as f64 / 8.0).collect();
    let offset: Vec<f64> = (0..n).map(|k| k as f64 - 6.0).collect();
    let mut want_mean = vec![f32::NAN; npix];
    let mut want_med = vec![f32::NAN; npix];
    let mut want_max = vec![f32::NAN; npix];
    for p in 0..npix {
        let mut v: Vec<f32> =
            (0..n).filter(|&k| u[k][p] != nd).map(|k| u[k][p] as f32 * scale[k] as f32 + offset[k] as f32).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = v.len();
        if m > 0 {
            // at most 13 float32 values: their float64 sum is exact in any order
            want_mean[p] = (v.iter().map(|&x| x as f64).sum::<f64>() / m as f64) as f32;
            want_med[p] = (v[(m - 1) / 2] + v[m / 2]) * 0.5;
            want_max[p] = v[m - 1];
        }
    }
    assert!(want_mean[0].is_nan());
    for &isa in &isas() {
        for staging in [Staging::Auto, Staging::Never, Staging::Always, Staging::Skew] {
            for threads in [1, 3] {
                let opts = Options {
                    isa: Some(isa),
                    staging,
                    threads,
                    nodata: Some(nd as f64),
                    normalize: Some(Normalize { scale: Some(scale.clone()), offset: Some(offset.clone()) }),
                    ..Default::default()
                };
                let mut mean = vec![0f32; npix];
                let mut med = vec![0f32; npix];
                let mut max = vec![0f32; npix];
                let mut max16 = vec![0u16; npix];
                let none = Clip::none();
                reduce_frames(&views, &Op::Clip(none), &mut [Out::F32(&mut mean), Out::None, Out::None], None, &opts)
                    .unwrap();
                reduce_frames(&views, &Op::Median, &mut [Out::F32(&mut med)], None, &opts).unwrap();
                reduce_frames(&views, &Op::Max, &mut [Out::F32(&mut max)], None, &opts).unwrap();
                reduce_frames(&views, &Op::Max, &mut [Out::U16(&mut max16)], None, &opts).unwrap();
                let at = format!("{isa} {staging:?} threads={threads}");
                for p in 0..npix {
                    assert!(
                        same(mean[p] as f64, want_mean[p] as f64),
                        "{at} clip mean at {p}: {} vs {}",
                        mean[p],
                        want_mean[p]
                    );
                    assert!(
                        same(med[p] as f64, want_med[p] as f64),
                        "{at} median at {p}: {} vs {}",
                        med[p],
                        want_med[p]
                    );
                    assert!(same(max[p] as f64, want_max[p] as f64), "{at} max at {p}: {} vs {}", max[p], want_max[p]);
                }
                // an integer output of a pixel with no valid values holds the nodata value
                assert_eq!(max16[0], nd, "{at} uint16 fill");
            }
        }
    }
}

/// Every alignment of the frames (head blocks of every length) and of the tile.
#[test]
fn misaligned_frames_agree() {
    let n = 19;
    let npix = 300;
    let st = stack(n, npix + 40, 0.03, false, 5);
    let ops = [Op::Median, Op::Clip(Clip::sigma(2.5, 2.5)), Op::Max, Op::ArgMin];
    for &isa in &isas() {
        for op in &ops {
            let dt = if matches!(op, Op::ArgMin) { DType::I64 } else { DType::F64 };
            let nout = op.n_outputs();
            let base: Vec<Vec<f32>> = st.iter().map(|f| f[..npix].to_vec()).collect();
            let opts = |staging| Options { isa: Some(isa), nan: NanPolicy::Omit, staging, ..Default::default() };
            let want = run_f32(&base, op, &opts(Staging::Always), nout, dt);
            for off in 0..33 {
                let shifted: Vec<Vec<f32>> = st.iter().map(|f| f[off..off + npix].to_vec()).collect();
                // Re-home each frame at `off` elements past a 64-byte boundary.
                let mut slab = vec![0f32; n * (npix + 64) + 64];
                let a = slab.as_ptr().align_offset(64);
                let views: Vec<&[f32]> = {
                    for k in 0..n {
                        let s0 = a + k * (npix + 64) + (off % 16);
                        slab[s0..s0 + npix].copy_from_slice(&shifted[k]);
                    }
                    (0..n).map(|k| a + k * (npix + 64) + (off % 16)).map(|s0| &slab[s0..s0 + npix]).collect()
                };
                let want_s = run_f32(&shifted, op, &opts(Staging::Always), nout, dt);
                for staging in [Staging::Never, Staging::Skew] {
                    let o = opts(staging);
                    let mut bufs = vec![vec![0f64; npix]; nout];
                    let mut ibufs = vec![vec![0i64; npix]; nout];
                    let mut outs: Vec<Out> = if dt == DType::I64 {
                        ibufs.iter_mut().map(|b| Out::I64(b.as_mut_slice())).collect()
                    } else {
                        bufs.iter_mut().map(|b| Out::F64(b.as_mut_slice())).collect()
                    };
                    reduce_frames(&views, op, &mut outs, None, &o).unwrap();
                    drop(outs);
                    let got: Vec<Vec<f64>> = if dt == DType::I64 {
                        ibufs.into_iter().map(|b| b.into_iter().map(|x| x as f64).collect()).collect()
                    } else {
                        bufs
                    };
                    for j in 0..nout {
                        for p in 0..npix {
                            assert!(same(want_s[j][p], got[j][p]), "{op:?} {isa} off={off} {staging:?} out {j} p={p}");
                        }
                    }
                }
            }
            assert_eq!(want.len(), nout);
        }
    }
}

#[test]
fn deepest_stack() {
    // MAX_FRAMES frames, every ISA: median, a rank pair and a clipped mean
    let n = MAX_FRAMES;
    let npix = 19;
    let st = stack(n, npix, 0.01, false, 5);
    for &isa in &isas() {
        let opts = Options { isa: Some(isa), nan: NanPolicy::Omit, ..Default::default() };
        let med = run_f32(&st, &Op::Median, &opts, 1, DType::F64);
        let sel = run_f32(&st, &Op::SelectRanks(vec![0, n / 3, n - 1]), &opts, 3, DType::F64);
        for p in 0..npix {
            let mut c = column(&st, p);
            sort_nan_last(&mut c);
            let m = c.iter().filter(|x| !x.is_nan()).count();
            let want = if m % 2 == 1 { c[m / 2] as f64 } else { ((c[m / 2 - 1] + c[m / 2]) * 0.5) as f64 };
            assert!(same(med[0][p], want), "{isa} p={p}");
            for (j, &r) in [0, n / 3, n - 1].iter().enumerate() {
                assert!(same(sel[j][p], c[r] as f64), "{isa} p={p} r={r}");
            }
        }
    }
    let views: Vec<&[f32]> = st.iter().map(|v| v.as_slice()).collect();
    assert!(median_frames(&views, &mut vec![0f32; npix]).is_ok());
    let more: Vec<&[f32]> = views.iter().copied().chain(std::iter::once(views[0])).collect();
    assert_eq!(median_frames(&more, &mut vec![0f32; npix]), Err(Error::BadDepth(n + 1)));
}

#[test]
fn deepest_stack_uint16_indices_and_counts() {
    // MAX_FRAMES uint16 frames: frame indices reach 65,534, next to the "no index" marker, and
    // counts of valid values reach 65,535, both carried in uint16 lanes
    let (n, npix, nd) = (MAX_FRAMES, 9, 7u16);
    let mut r = Rng(23);
    let mut u: Vec<Vec<u16>> = (0..n).map(|_| (0..npix).map(|_| 100 + (r.next() % 900) as u16).collect()).collect();
    for p in 0..npix {
        match p % 3 {
            0 => u[n - 1][p] = 5000, // the unique maximum in the last frame
            1 => u[n - 1][p] = 0,    // the unique minimum in the last frame
            _ => {}
        }
    }
    u[n - 1][2] = nd; // pixel 2: the last frame is missing
    u[0][5] = 65535; // the integer maximum, which missing values also sort as
    let views: Vec<&[u16]> = u.iter().map(|v| v.as_slice()).collect();
    let run = |op: &Op, opts: &Options| {
        let mut out = vec![0i64; npix];
        reduce_frames(&views, op, &mut [Out::I64(&mut out)], None, opts).unwrap();
        out
    };
    let ranks = [0, n / 2, n - 1];
    for &isa in &isas() {
        let all = Options { isa: Some(isa), ..Default::default() };
        let omit = Options { isa: Some(isa), nodata: Some(nd as f64), ..Default::default() };
        let amax = run(&Op::ArgMax, &all);
        let amin = run(&Op::ArgMin, &all);
        let arank: Vec<Vec<i64>> = ranks.iter().map(|&k| run(&Op::ArgRank(ArgRank::Fixed(k)), &all)).collect();
        let amed = run(&Op::ArgRank(ArgRank::Median), &omit);
        let mut med = vec![0f64; npix];
        reduce_frames(&views, &Op::Median, &mut [Out::F64(&mut med)], None, &omit).unwrap();
        for p in 0..npix {
            let c: Vec<u16> = u.iter().map(|f| f[p]).collect();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by_key(|&k| c[k]); // stable, as np.argsort(kind="stable")
            assert_eq!(amax[p] as usize, (0..n).rev().max_by_key(|&k| c[k]).unwrap(), "{isa} argmax p={p}");
            assert_eq!(amin[p] as usize, (0..n).min_by_key(|&k| c[k]).unwrap(), "{isa} argmin p={p}");
            for (j, &k) in ranks.iter().enumerate() {
                assert_eq!(arank[j][p] as usize, order[k], "{isa} argrank {k} p={p}");
            }
            // nodata: valid values in frame order, missing ones last
            let valid: Vec<usize> = order.iter().copied().filter(|&k| c[k] != nd).collect();
            let m = valid.len();
            assert_eq!(m, if p == 2 { n - 1 } else { n });
            assert_eq!(amed[p] as usize, valid[(m - 1) / 2], "{isa} nodata argmedian p={p}");
            let want = (c[valid[(m - 1) / 2]] as f64 + c[valid[m / 2]] as f64) * 0.5;
            assert_eq!(med[p], want, "{isa} nodata median p={p}");
        }
        assert_eq!((amax[0], amin[1]), ((n - 1) as i64, (n - 1) as i64), "{isa}");
    }
}

#[test]
fn deep_stack_memory_paths() {
    // Past 2^18 table entries, quantile indices are computed per lane: same results as tables.
    let n = 1000;
    let npix = 37;
    let st = stack(n, npix, 0.2, true, 77);
    let qs: Vec<f64> = (0..300).map(|i| i as f64 / 299.0).collect();
    for &isa in &isas() {
        let opts = Options { isa: Some(isa), nan: NanPolicy::Omit, ..Default::default() };
        let all = run_f32(&st, &Op::Quantile(QuantileSpec::new(qs.clone())), &opts, qs.len(), DType::F64);
        for (j, &q) in qs.iter().enumerate().step_by(13) {
            let one = run_f32(&st, &Op::Quantile(QuantileSpec::new(vec![q])), &opts, 1, DType::F64);
            assert!(all[j].iter().zip(&one[0]).all(|(a, b)| same(*a, *b)), "{isa} q={q}");
        }
        // the minimum and maximum alone keep the hybrid network
        let o2 = Options { isa: Some(isa), ..Default::default() };
        for ranks in [vec![0], vec![n - 1], vec![0, n - 1]] {
            let got = run_f32(&st, &Op::SelectRanks(ranks.clone()), &o2, ranks.len(), DType::F32);
            for p in 0..npix {
                let mut c = column(&st, p);
                sort_nan_last(&mut c);
                for (j, &r) in ranks.iter().enumerate() {
                    assert!(same(got[j][p], c[r] as f64), "{isa} r={r}");
                }
            }
        }
    }
    // Staging::Skew on a deep stack uses a tile (the skew ring grows as n²)
    let n = 2000;
    let st = stack(n, 41, 0.0, false, 78);
    for &isa in &isas() {
        let o = |staging| Options { isa: Some(isa), staging, ..Default::default() };
        let a = run_f32(&st, &Op::Median, &o(Staging::Never), 1, DType::F64);
        let b = run_f32(&st, &Op::Median, &o(Staging::Skew), 1, DType::F64);
        assert!(a[0].iter().zip(&b[0]).all(|(x, y)| same(*x, *y)), "{isa} skew");
    }
}

/// Frames, rows and outputs at addresses not aligned for their dtype: inputs are staged (never
/// borrowed in place) and outputs written unaligned, with the same results as aligned data.
#[test]
fn byte_misaligned_buffers_agree() {
    let (n, w, h) = (9, 37, 4);
    let npix = w * h;
    let st = stack(n, npix, 0.03, false, 11);
    // (bytes past a 4-byte boundary, row padding): misaligned frames; aligned frames whose
    // rows (odd row stride) are misaligned.
    for (shift, pad) in [(1, 4), (0, 3)] {
        let row = w * 4 + pad;
        let fbytes = h * row;
        let mut slab = vec![0u8; n * fbytes + 8];
        let s0 = slab.as_ptr().align_offset(4) + shift;
        for (k, f) in st.iter().enumerate() {
            for (p, x) in f.iter().enumerate() {
                let at = s0 + k * fbytes + (p / w) * row + (p % w) * 4;
                slab[at..at + 4].copy_from_slice(&x.to_ne_bytes());
            }
        }
        let frames: Vec<*const u8> = (0..n).map(|k| slab.as_ptr().wrapping_add(s0 + k * fbytes)).collect();
        let strides = [row as isize, 4];
        let stack = RawStack { dtype: DType::F32, frames: &frames, shape: &[h, w], strides: &strides };
        for &isa in &isas() {
            let opts = Options { isa: Some(isa), nan: NanPolicy::Omit, ..Default::default() };
            for op in [Op::Median, Op::Max, Op::Clip(Clip::sigma(2.5, 2.5))] {
                assert!(describe(&stack, &op, &opts).unwrap().contains("path=staged"));
                let nout = op.n_outputs();
                let want = run_f32(&st, &op, &opts, nout, DType::F64);
                // f64 outputs 3 bytes past the start of their buffers, odd row stride.
                let orow = w * 8 + 5;
                let ostr = [orow as isize, 8];
                let mut obufs = vec![vec![0u8; 3 + h * orow]; nout];
                let outs: Vec<RawOut> = obufs
                    .iter_mut()
                    .map(|b| RawOut { ptr: b.as_mut_ptr().wrapping_add(3), dtype: DType::F64, strides: &ostr })
                    .collect();
                // SAFETY: every frame is h rows of `row` bytes inside `slab`, every output h rows
                // of `orow` bytes inside its own buffer, and no output overlaps anything.
                unsafe { reduce_raw(&stack, &op, &outs, None, &opts) }.unwrap();
                for (j, b) in obufs.iter().enumerate() {
                    for p in 0..npix {
                        let at = 3 + (p / w) * orow + (p % w) * 8;
                        let got = f64::from_ne_bytes(b[at..at + 8].try_into().unwrap());
                        assert!(same(want[j][p], got), "{op:?} {isa} shift={shift} pad={pad} out {j} p={p}");
                    }
                }
            }
        }
    }
}
