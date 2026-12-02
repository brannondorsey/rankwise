//! Small calls through every way the engine touches caller memory, on the portable ISA, sized
//! for Miri: `cargo +nightly miri test -p rankwise --test miri` (CI's `miri` job). Miri checks
//! each read and write for bounds, alignment, provenance and data races; natively these run as
//! ordinary tests against a sort-based reference.
use rankwise::*;

fn opts(threads: usize, staging: Staging) -> Options {
    Options { isa: Some(Isa::Scalar), threads, staging, ..Default::default() }
}

/// Lower median of `k`'s values (`n` odd): `np.median` for odd stacks.
fn reference_median(n: usize, npix: usize, value: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    (0..npix)
        .map(|p| {
            let mut v: Vec<f64> = (0..n).map(|k| value(k, p)).collect();
            v.sort_by(f64::total_cmp);
            v[n / 2]
        })
        .collect()
}

fn value(k: usize, p: usize) -> f64 {
    ((k * 7919 + p * 104_729) % 251) as f64
}

/// Frames stored at an odd byte address (and odd byte stride) in a `u8` buffer, as NumPy can
/// hand over: read through every staging choice.
fn misaligned<T: Copy>(dtype: DType, to: fn(f64) -> T, to_bytes: fn(T, &mut [u8]), staging: Staging) {
    let (n, npix) = (5usize, 37usize);
    let sz = dtype.size();
    let fstride = npix * sz + 3; // odd, so no frame after the first is aligned either
    let mut bytes = vec![0u8; 1 + n * fstride];
    for k in 0..n {
        for p in 0..npix {
            let at = 1 + k * fstride + p * sz;
            to_bytes(to(value(k, p)), &mut bytes[at..at + sz]);
        }
    }
    let ptrs: Vec<*const u8> = (0..n).map(|k| bytes.as_ptr().wrapping_add(1 + k * fstride)).collect();
    let (shape, strides) = ([npix], [sz as isize]);
    let stack = RawStack { dtype, frames: &ptrs, shape: &shape, strides: &strides };
    let mut out = vec![0f64; npix];
    let os = [8isize];
    let raws = [RawOut { ptr: out.as_mut_ptr() as *mut u8, dtype: DType::F64, strides: &os }];
    // SAFETY: every frame is `npix` elements of `bytes` (read only); `out` is a separate buffer.
    unsafe { reduce_raw(&stack, &Op::Median, &raws, None, &opts(1, staging)) }.unwrap();
    assert_eq!(out, reference_median(n, npix, value), "{} {staging:?}", dtype.name());
}

#[test]
fn misaligned_frames() {
    for staging in [Staging::Never, Staging::Always, Staging::Skew] {
        misaligned(DType::F32, |x| x as f32, |x, b| b.copy_from_slice(&x.to_ne_bytes()), staging);
        misaligned(DType::F64, |x| x, |x, b| b.copy_from_slice(&x.to_ne_bytes()), staging);
        misaligned(DType::U16, |x| x as u16, |x, b| b.copy_from_slice(&x.to_ne_bytes()), staging);
    }
}

/// u16 frames widened to f32 by normalization: the converting copy into the staging tile.
#[test]
fn normalized_u16() {
    let (n, npix) = (5usize, 21usize);
    let data: Vec<Vec<u16>> = (0..n).map(|k| (0..npix).map(|p| value(k, p) as u16).collect()).collect();
    let views: Vec<&[u16]> = data.iter().map(|f| f.as_slice()).collect();
    let mut out = vec![0f32; npix];
    let norm = Normalize { scale: Some(vec![2.0; n]), offset: Some(vec![1.0; n]) };
    let o = Options { normalize: Some(norm), ..opts(1, Staging::Auto) };
    reduce_frames(&views, &Op::Median, &mut [Out::F32(&mut out)], None, &o).unwrap();
    let want: Vec<f32> = reference_median(n, npix, value).iter().map(|&m| (m * 2.0 + 1.0) as f32).collect();
    assert_eq!(out, want);
}

/// Frames interleaved in one buffer (reduced axis innermost): the blocked transpose while
/// staging. 37 pixels leave a partial block. Ranks 1 and 3 written to strided outputs.
#[test]
fn interleaved_frames_strided_outputs() {
    let (n, npix) = (5usize, 37usize);
    let data: Vec<f32> = (0..npix).flat_map(|p| (0..n).map(move |k| value(k, p) as f32)).collect();
    let ptrs: Vec<*const u8> = (0..n).map(|k| data.as_ptr().wrapping_add(k) as *const u8).collect();
    let (shape, strides) = ([npix], [(n * 4) as isize]);
    let stack = RawStack { dtype: DType::F32, frames: &ptrs, shape: &shape, strides: &strides };
    // both outputs interleaved in one buffer, with a gap element that must stay untouched
    let mut outs = vec![-1f32; 3 * npix];
    let os = [12isize];
    let base = outs.as_mut_ptr();
    let raws = [
        RawOut { ptr: base as *mut u8, dtype: DType::F32, strides: &os },
        RawOut { ptr: base.wrapping_add(1) as *mut u8, dtype: DType::F32, strides: &os },
    ];
    // SAFETY: frames read `data`; the outputs write disjoint elements of `outs`.
    unsafe { reduce_raw(&stack, &Op::SelectRanks(vec![1, 3]), &raws, None, &opts(1, Staging::Auto)) }.unwrap();
    for p in 0..npix {
        let mut v: Vec<f32> = (0..n).map(|k| value(k, p) as f32).collect();
        v.sort_by(f32::total_cmp);
        assert_eq!(outs[3 * p..3 * p + 3], [v[1], v[3], -1.0], "pixel {p}");
    }
}

/// NaN-omitting quantiles (per-lane rank gathers) and an `i64` argmax output.
#[test]
fn gathers_and_integer_outputs() {
    let (n, npix) = (6usize, 19usize);
    let data: Vec<Vec<f32>> = (0..n)
        .map(|k| (0..npix).map(|p| if (k + p) % 4 == 0 { f32::NAN } else { value(k, p) as f32 }).collect())
        .collect();
    let views: Vec<&[f32]> = data.iter().map(|f| f.as_slice()).collect();
    let (mut q0, mut q1) = (vec![0f64; npix], vec![0f64; npix]);
    let o = Options { nan: NanPolicy::Omit, ..opts(1, Staging::Auto) };
    let q = Op::Quantile(QuantileSpec::new(vec![0.25, 0.9]));
    reduce_frames(&views, &q, &mut [Out::F64(&mut q0), Out::F64(&mut q1)], None, &o).unwrap();
    assert!(q0.iter().zip(&q1).all(|(a, b)| a.is_finite() && a <= b));
    let mut arg = vec![0i64; npix];
    reduce_frames(&views, &Op::ArgMax, &mut [Out::I64(&mut arg)], None, &o).unwrap();
    for p in 0..npix {
        let best =
            (0..n).filter(|&k| !data[k][p].is_nan()).max_by(|&a, &b| data[a][p].total_cmp(&data[b][p]).then(b.cmp(&a)));
        assert_eq!(arg[p], best.unwrap() as i64, "pixel {p}");
    }
}

/// Sigma clipping with weights writing a rejection map.
#[test]
fn clip_writes_rejection_map() {
    let (n, npix) = (7usize, 11usize);
    let data: Vec<Vec<f32>> =
        (0..n).map(|k| (0..npix).map(|p| if k == 3 { 1e6 } else { (k + p % 3) as f32 }).collect()).collect();
    let views: Vec<&[f32]> = data.iter().map(|f| f.as_slice()).collect();
    let mut out = vec![0f32; npix];
    let mut map = vec![vec![false; npix]; n];
    let mut mrefs: Vec<&mut [bool]> = map.iter_mut().map(|m| m.as_mut_slice()).collect();
    let o = Options { weights: Some((1..=n).map(|k| k as f64).collect()), ..opts(1, Staging::Auto) };
    let mut outs = [Out::F32(&mut out), Out::None, Out::None];
    reduce_frames(&views, &Op::Clip(Clip::sigma(2.0, 2.0)), &mut outs, Some(&mut mrefs), &o).unwrap();
    for (k, m) in map.iter().enumerate() {
        assert!(m.iter().all(|&r| r == (k == 3)), "frame {k}: {m:?}");
    }
}

/// Two threads on disjoint units of one row (units are at least 4096 pixels): Miri's race
/// detector sees every read and write.
#[test]
fn two_threads() {
    let (n, npix) = (3usize, 8192 + 5);
    let data: Vec<Vec<f32>> = (0..n).map(|k| (0..npix).map(|p| value(k, p) as f32).collect()).collect();
    let views: Vec<&[f32]> = data.iter().map(|f| f.as_slice()).collect();
    let mut out = vec![0f32; npix];
    reduce_frames(&views, &Op::Median, &mut [Out::F32(&mut out)], None, &opts(2, Staging::Auto)).unwrap();
    let want: Vec<f32> = reference_median(n, npix, value).iter().map(|&m| m as f32).collect();
    assert_eq!(out, want);
}
