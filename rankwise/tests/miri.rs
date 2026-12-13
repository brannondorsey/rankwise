//! Small calls through each way the engine touches caller memory, sized for Miri:
//! `RANKWISE_ISA=scalar cargo +nightly miri test -p rankwise --test miri` (CI's `miri` job also
//! runs them on AVX2, where the rank gathers are `unsafe`). Miri checks every read and write for
//! bounds, alignment and provenance and detects data races; natively these are ordinary tests
//! against independent references, on whatever ISA `RANKWISE_ISA` (or the CPU) picks.
use rankwise::*;

/// The ISA comes from `RANKWISE_ISA` (or detection), so one file serves every ISA.
fn opts(threads: usize, staging: Staging) -> Options {
    Options { threads, staging, ..Default::default() }
}

fn value(k: usize, p: usize) -> f64 {
    ((k * 7919 + p * 104_729) % 251) as f64
}

/// `np.median` of frames `0..n` at pixel `p` of `value`.
fn median_at(n: usize, p: usize, value: impl Fn(usize, usize) -> f64) -> f64 {
    let mut v: Vec<f64> = (0..n).map(|k| value(k, p)).collect();
    v.sort_by(f64::total_cmp);
    if !n.is_multiple_of(2) {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// `np.quantile(v, q)` (linear) of sorted `v`, with NumPy's interpolation.
fn quantile_sorted(v: &[f64], q: f64) -> f64 {
    let h = (v.len() - 1) as f64 * q;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    let (a, b, t) = (v[lo], v[hi], h - lo as f64);
    if t < 0.5 {
        a + (b - a) * t
    } else {
        b - (b - a) * (1.0 - t)
    }
}

fn path_of(stack: &RawStack, op: &Op, o: &Options) -> String {
    describe(stack, op, o).unwrap()
}

/// Frames at odd byte addresses (and an odd byte pitch), as NumPy can hand over: always staged,
/// through the byte copy (same dtype) or `read_unaligned` (u16 widened by normalization).
#[test]
fn misaligned_frames() {
    fn run<T: Copy>(dtype: DType, to: fn(f64) -> T, put: fn(T, &mut [u8]), norm: bool) {
        let (n, npix) = (5usize, 37usize);
        let sz = dtype.size();
        let fstride = npix * sz + 3;
        let mut bytes = vec![0u8; 1 + n * fstride];
        for k in 0..n {
            for p in 0..npix {
                let at = 1 + k * fstride + p * sz;
                put(to(value(k, p)), &mut bytes[at..at + sz]);
            }
        }
        let ptrs: Vec<*const u8> = (0..n).map(|k| bytes.as_ptr().wrapping_add(1 + k * fstride)).collect();
        let (shape, strides) = ([npix], [sz as isize]);
        let stack = RawStack { dtype, frames: &ptrs, shape: &shape, strides: &strides };
        let normalize = norm.then(|| Normalize { scale: Some(vec![2.0; n]), offset: Some(vec![1.0; n]) });
        let o = Options { normalize, ..opts(1, Staging::Never) };
        assert!(path_of(&stack, &Op::Median, &o).contains("path=staged"), "{}", dtype.name());
        let mut out = vec![0f64; npix];
        let os = [8isize];
        let raws = [RawOut { ptr: out.as_mut_ptr() as *mut u8, dtype: DType::F64, strides: &os }];
        // SAFETY: every frame is `npix` elements of `bytes` (read only); `out` is separate.
        unsafe { reduce_raw(&stack, &Op::Median, &raws, None, &o) }.unwrap();
        for (p, &x) in out.iter().enumerate() {
            let m = median_at(n, p, value);
            let want = if norm { (m * 2.0 + 1.0) as f32 as f64 } else { m };
            assert_eq!(x, want, "{} norm={norm} pixel {p}", dtype.name());
        }
    }
    run(DType::F32, |x| x as f32, |x, b| b.copy_from_slice(&x.to_ne_bytes()), false);
    run(DType::F64, |x| x, |x, b| b.copy_from_slice(&x.to_ne_bytes()), false);
    run(DType::U16, |x| x as u16, |x, b| b.copy_from_slice(&x.to_ne_bytes()), false);
    run(DType::U16, |x| x as u16, |x, b| b.copy_from_slice(&x.to_ne_bytes()), true);
}

#[repr(C, align(64))]
struct Aligned([f32; 64 * 20]);

/// `n` frames of `npix` pixels, one element past 64-byte boundaries, 64 elements apart.
fn aligned_plus_one(n: usize, npix: usize) -> Box<Aligned> {
    let mut a = Box::new(Aligned([0.0; 64 * 20]));
    for k in 0..n {
        for p in 0..npix {
            a.0[k * 64 + 1 + p] = value(k, p) as f32;
        }
    }
    a
}

/// Direct reads (frames borrowed in place) with a head block, and skewed reads through the ring.
#[test]
fn direct_and_skewed_reads() {
    for (n, npix, staging, path) in
        [(5usize, 29usize, Staging::Never, "path=direct"), (17, 45, Staging::Skew, "path=skewed")]
    {
        let a = aligned_plus_one(n, npix);
        let ptrs: Vec<*const u8> = (0..n).map(|k| a.0.as_ptr().wrapping_add(k * 64 + 1) as *const u8).collect();
        let (shape, strides) = ([npix], [4isize]);
        let stack = RawStack { dtype: DType::F32, frames: &ptrs, shape: &shape, strides: &strides };
        let o = opts(1, staging);
        assert!(path_of(&stack, &Op::Median, &o).contains(path), "{path}");
        let mut out = vec![0f32; npix];
        let os = [4isize];
        let raws = [RawOut { ptr: out.as_mut_ptr() as *mut u8, dtype: DType::F32, strides: &os }];
        // SAFETY: frames read `a`; `out` is separate.
        unsafe { reduce_raw(&stack, &Op::Median, &raws, None, &o) }.unwrap();
        let want: Vec<f32> = (0..npix).map(|p| median_at(n, p, value) as f32).collect();
        assert_eq!(out, want, "{path}");
    }
}

/// Interleaved frames (reduced axis innermost): the blocked transpose while staging, with a
/// partial block. Ranks 1 and 3 go to two outputs interleaved in one buffer; the gap element
/// between them must stay untouched.
#[test]
fn interleaved_frames_strided_outputs() {
    let (n, npix) = (5usize, 37usize);
    let data: Vec<f32> = (0..npix).flat_map(|p| (0..n).map(move |k| value(k, p) as f32)).collect();
    let ptrs: Vec<*const u8> = (0..n).map(|k| data.as_ptr().wrapping_add(k) as *const u8).collect();
    let (shape, strides) = ([npix], [(n * 4) as isize]);
    let stack = RawStack { dtype: DType::F32, frames: &ptrs, shape: &shape, strides: &strides };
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

/// Interleaved f64 frames in reverse order (negative frame step) with a padded row pitch (three
/// rows, so two threads take separate units), weights, a reversed output, a count output and a
/// reversed rejection map; compared with the same frames as separate buffers on one thread.
#[test]
fn interleaved_reversed_clip_on_two_threads() {
    let (n, h, w) = (5usize, 3usize, 7usize);
    let row = w * n + 3; // elements per row, padded so rows do not merge
    let mut buf = vec![0f64; h * row];
    for y in 0..h {
        for x in 0..w {
            for k in 0..n {
                let outlier = if k == 2 && x == 3 { 100.0 } else { 0.0 };
                buf[y * row + x * n + k] = (k * 3 % 5) as f64 + (x + y) as f64 * 0.25 + outlier;
            }
        }
    }
    let frame = |k: usize| buf.as_ptr().wrapping_add(n - 1 - k) as *const u8; // frame k: element n-1-k
    let ptrs: Vec<*const u8> = (0..n).map(frame).collect();
    let shape = [h, w];
    let strides = [(row * 8) as isize, (n * 8) as isize];
    let stack = RawStack { dtype: DType::F64, frames: &ptrs, shape: &shape, strides: &strides };
    let op = Op::Clip(Clip::sigma(1.5, 1.5));
    let weights = Some(vec![1.0, 2.0, 1.0, 0.5, 1.0]);

    let mut out = vec![0f64; h * w];
    let mut low = vec![0f32; h * w];
    let (o0, o1) = ([-((w * 8) as isize), -8], [(w * 4) as isize, 4]);
    let raws = [
        RawOut { ptr: out.as_mut_ptr().wrapping_add(h * w - 1) as *mut u8, dtype: DType::F64, strides: &o0 },
        RawOut { ptr: low.as_mut_ptr() as *mut u8, dtype: DType::F32, strides: &o1 },
        RawOut::none(),
    ];
    let mut map = vec![vec![7u8; h * w]; n];
    let mptrs: Vec<*mut u8> = map.iter_mut().map(|m| m.as_mut_ptr().wrapping_add(h * w - 1)).collect();
    let ms = [-(w as isize), -1];
    let mask = RawMask { frames: &mptrs, dtype: DType::Bool, strides: &ms };
    let o = Options { weights: weights.clone(), ..opts(2, Staging::Auto) };
    // SAFETY: frames read `buf`; outputs and map frames are separate buffers, walked inside them.
    unsafe { reduce_raw(&stack, &op, &raws, Some(&mask), &o) }.unwrap();

    let sep: Vec<Vec<f64>> =
        (0..n).map(|k| (0..h * w).map(|i| buf[(i / w) * row + (i % w) * n + n - 1 - k]).collect()).collect();
    let views: Vec<&[f64]> = sep.iter().map(|f| f.as_slice()).collect();
    let (mut rout, mut rlow) = (vec![0f64; h * w], vec![0f32; h * w]);
    let mut rmap = vec![vec![false; h * w]; n];
    let mut rrefs: Vec<&mut [bool]> = rmap.iter_mut().map(|m| m.as_mut_slice()).collect();
    let mut routs = [Out::F64(&mut rout), Out::F32(&mut rlow), Out::None];
    let o1 = Options { weights, ..opts(1, Staging::Never) };
    reduce_frames(&views, &op, &mut routs, Some(&mut rrefs), &o1).unwrap();
    assert_eq!(out.iter().rev().copied().collect::<Vec<_>>(), rout);
    assert_eq!(low, rlow);
    for k in 0..n {
        let got: Vec<bool> = map[k].iter().rev().map(|&b| b == 1).collect();
        assert_eq!(got, rmap[k], "map frame {k}");
    }
    assert!(rmap[2].iter().any(|&r| r), "the outlier frame is rejected somewhere");
}

/// NaN-omitting quantiles (per-lane rank gathers: `unsafe` hardware gathers on AVX2/AVX-512)
/// and a first-occurrence argmax with ties (frame 5 duplicates frame 2) into `i64`.
#[test]
fn gathers_and_ties() {
    let (n, npix) = (6usize, 19usize);
    let raw = |k: usize, p: usize| {
        let k = if k == 5 { 2 } else { k };
        if (k + p).is_multiple_of(4) {
            f32::NAN
        } else {
            value(k, p) as f32
        }
    };
    let data: Vec<Vec<f32>> = (0..n).map(|k| (0..npix).map(|p| raw(k, p)).collect()).collect();
    let views: Vec<&[f32]> = data.iter().map(|f| f.as_slice()).collect();
    let (mut q0, mut q1) = (vec![0f64; npix], vec![0f64; npix]);
    let o = Options { nan: NanPolicy::Omit, ..opts(1, Staging::Auto) };
    let q = Op::Quantile(QuantileSpec::new(vec![0.25, 0.9]));
    reduce_frames(&views, &q, &mut [Out::F64(&mut q0), Out::F64(&mut q1)], None, &o).unwrap();
    let mut arg = vec![0i64; npix];
    reduce_frames(&views, &Op::ArgMax, &mut [Out::I64(&mut arg)], None, &o).unwrap();
    for p in 0..npix {
        let mut v: Vec<f64> = (0..n).map(|k| data[k][p] as f64).filter(|x| !x.is_nan()).collect();
        v.sort_by(f64::total_cmp);
        assert_eq!((q0[p], q1[p]), (quantile_sorted(&v, 0.25), quantile_sorted(&v, 0.9)), "pixel {p}");
        let best = (0..n)
            .filter(|&k| !data[k][p].is_nan())
            .reduce(|b, k| if data[k][p] > data[b][p] { k } else { b })
            .unwrap();
        assert_eq!(arg[p], best as i64, "pixel {p}");
    }
}

/// Outputs at odd byte addresses: whole vectors copied bytewise (f64), lane-by-lane `i64`, and a
/// strided `u16` output.
#[test]
fn misaligned_outputs() {
    let (n, npix) = (5usize, 13usize);
    let d64: Vec<Vec<f64>> = (0..n).map(|k| (0..npix).map(|p| value(k, p)).collect()).collect();
    let ptrs: Vec<*const u8> = d64.iter().map(|f| f.as_ptr() as *const u8).collect();
    let (shape, s8) = ([npix], [8isize]);
    let stack = RawStack { dtype: DType::F64, frames: &ptrs, shape: &shape, strides: &s8 };
    let read8 = |b: &[u8], p: usize| -> [u8; 8] { b[1 + 8 * p..9 + 8 * p].try_into().unwrap() };
    let mut bytes = vec![0u8; 1 + 8 * npix];
    let raws = [RawOut { ptr: bytes.as_mut_ptr().wrapping_add(1), dtype: DType::F64, strides: &s8 }];
    // SAFETY: frames read `d64`; the output is `npix` elements inside `bytes`, one byte in.
    unsafe { reduce_raw(&stack, &Op::Median, &raws, None, &opts(1, Staging::Auto)) }.unwrap();
    for p in 0..npix {
        assert_eq!(f64::from_ne_bytes(read8(&bytes, p)), median_at(n, p, value));
    }
    let raws = [RawOut { ptr: bytes.as_mut_ptr().wrapping_add(1), dtype: DType::I64, strides: &s8 }];
    // SAFETY: as above.
    unsafe { reduce_raw(&stack, &Op::ArgMax, &raws, None, &opts(1, Staging::Auto)) }.unwrap();
    for p in 0..npix {
        let best = (0..n).reduce(|b, k| if value(k, p) > value(b, p) { k } else { b }).unwrap();
        assert_eq!(i64::from_ne_bytes(read8(&bytes, p)), best as i64);
    }
    let d16: Vec<Vec<u16>> = (0..n).map(|k| (0..npix).map(|p| value(k, p) as u16).collect()).collect();
    let ptrs: Vec<*const u8> = d16.iter().map(|f| f.as_ptr() as *const u8).collect();
    let s2 = [2isize];
    let stack = RawStack { dtype: DType::U16, frames: &ptrs, shape: &shape, strides: &s2 };
    let mut bytes = vec![0u8; 1 + 6 * npix];
    let s6 = [6isize];
    let raws = [RawOut { ptr: bytes.as_mut_ptr().wrapping_add(1), dtype: DType::U16, strides: &s6 }];
    // SAFETY: frames read `d16`; the output is `npix` elements 6 bytes apart inside `bytes`.
    unsafe { reduce_raw(&stack, &Op::SelectRanks(vec![2]), &raws, None, &opts(1, Staging::Auto)) }.unwrap();
    for p in 0..npix {
        let v = u16::from_ne_bytes(bytes[1 + 6 * p..3 + 6 * p].try_into().unwrap());
        assert_eq!(v as f64, median_at(n, p, value));
    }
}

/// Sigma clipping with weights: the combined value, and a strided `u8` rejection map whose gap
/// bytes must stay untouched.
#[test]
fn clip_writes_strided_rejection_map() {
    let (n, npix) = (7usize, 11usize);
    let x = |k: usize, p: usize| if k == 3 { 1e6 } else { (k + p % 3) as f32 };
    let data: Vec<Vec<f32>> = (0..n).map(|k| (0..npix).map(|p| x(k, p)).collect()).collect();
    let ptrs: Vec<*const u8> = data.iter().map(|f| f.as_ptr() as *const u8).collect();
    let (shape, s4) = ([npix], [4isize]);
    let stack = RawStack { dtype: DType::F32, frames: &ptrs, shape: &shape, strides: &s4 };
    let mut maps = vec![vec![9u8; 2 * npix]; n];
    let mptrs: Vec<*mut u8> = maps.iter_mut().map(|m| m.as_mut_ptr()).collect();
    let s2 = [2isize];
    let mask = RawMask { frames: &mptrs, dtype: DType::U8, strides: &s2 };
    let mut out = vec![0f32; npix];
    let raws =
        [RawOut { ptr: out.as_mut_ptr() as *mut u8, dtype: DType::F32, strides: &s4 }, RawOut::none(), RawOut::none()];
    let w: Vec<f64> = (1..=n).map(|k| k as f64).collect();
    let o = Options { weights: Some(w.clone()), ..opts(1, Staging::Auto) };
    // SAFETY: frames read `data`; `out` and the map frames are separate buffers.
    unsafe { reduce_raw(&stack, &Op::Clip(Clip::sigma(2.0, 2.0)), &raws, Some(&mask), &o) }.unwrap();
    for (k, m) in maps.iter().enumerate() {
        for p in 0..npix {
            assert_eq!((m[2 * p], m[2 * p + 1]), ((k == 3) as u8, 9), "frame {k} pixel {p}");
        }
    }
    for (p, &v) in out.iter().enumerate() {
        let (num, den) = (0..n).filter(|&k| k != 3).fold((0.0, 0.0), |(a, b), k| (a + w[k] * x(k, p) as f64, b + w[k]));
        assert_eq!(v, (num / den) as f32, "pixel {p}");
    }
}

/// The safe frame-list API, whose caller-memory view comes from the borrows themselves
/// (`Trusted::borrowed`): a clip writing all three outputs and a `bool` rejection map, read
/// directly and staged; the same past 4096 pixels, where the row splits into two units for two
/// workers (each takes units from a shared queue, so normally one each, concurrently); and
/// `u16` frames into a float64 median.
#[test]
fn frame_list_api() {
    let (n, npix) = (7usize, 45usize);
    let x = |k: usize, p: usize| if k == 3 { 1e6 } else { (k + p % 3) as f32 };
    let data: Vec<Vec<f32>> = (0..n).map(|k| (0..npix).map(|p| x(k, p)).collect()).collect();
    let frames: Vec<&[f32]> = data.iter().map(|f| f.as_slice()).collect();
    for staging in [Staging::Auto, Staging::Always] {
        let (mut val, mut lo, mut hi) = (vec![0f32; npix], vec![-1i64; npix], vec![-1i64; npix]);
        let mut maps = vec![vec![true; npix]; n];
        let mut mrefs: Vec<&mut [bool]> = maps.iter_mut().map(|m| m.as_mut_slice()).collect();
        let mut outs = [Out::F32(&mut val), Out::I64(&mut lo), Out::I64(&mut hi)];
        let op = Op::Clip(Clip::sigma(2.0, 2.0));
        reduce_frames(&frames, &op, &mut outs, Some(&mut mrefs), &opts(2, staging)).unwrap();
        for p in 0..npix {
            let kept: f64 = (0..n).filter(|&k| k != 3).map(|k| x(k, p) as f64).sum();
            assert_eq!(val[p], (kept / (n - 1) as f64) as f32, "{staging:?} pixel {p}");
            assert_eq!((lo[p], hi[p]), (0, 1), "{staging:?} pixel {p}");
            for (k, m) in maps.iter().enumerate() {
                assert_eq!(m[p], k == 3, "{staging:?} frame {k} pixel {p}");
            }
        }
    }
    // Two units: the planner splits a row only past 4096 pixels. Three frames, none rejected.
    let npix2 = 4096 + 64;
    let data: Vec<Vec<f32>> = (0..3).map(|k| (0..npix2).map(|p| x(k, p)).collect()).collect();
    let frames: Vec<&[f32]> = data.iter().map(|f| f.as_slice()).collect();
    let (mut val, mut lo, mut hi) = (vec![0f32; npix2], vec![-1i64; npix2], vec![-1i64; npix2]);
    let mut maps = vec![vec![true; npix2]; 3];
    let mut mrefs: Vec<&mut [bool]> = maps.iter_mut().map(|m| m.as_mut_slice()).collect();
    let mut outs = [Out::F32(&mut val), Out::I64(&mut lo), Out::I64(&mut hi)];
    reduce_frames(&frames, &Op::Clip(Clip::sigma(2.0, 2.0)), &mut outs, Some(&mut mrefs), &opts(2, Staging::Auto))
        .unwrap();
    for p in 0..npix2 {
        assert_eq!(val[p], (p % 3 + 1) as f32, "two units, pixel {p}");
        assert_eq!((lo[p], hi[p]), (0, 0), "two units, pixel {p}");
        assert!(maps.iter().all(|m| !m[p]), "two units, pixel {p}");
    }
    let data: Vec<Vec<u16>> = (0..n).map(|k| (0..npix).map(|p| value(k, p) as u16).collect()).collect();
    let frames: Vec<&[u16]> = data.iter().map(|f| f.as_slice()).collect();
    let mut med = vec![0f64; npix];
    reduce_frames(&frames, &Op::Median, &mut [Out::F64(&mut med)], None, &opts(2, Staging::Auto)).unwrap();
    for (p, &v) in med.iter().enumerate() {
        assert_eq!(v, median_at(n, p, value), "u16 pixel {p}");
    }
}

/// A 2-D stack read backwards on both axes into a Fortran-order output, so its three rows stay
/// separate units, shared by two threads (Miri's race detector sees every access).
#[test]
fn rows_on_two_threads() {
    let (n, r, c) = (5usize, 3usize, 7usize);
    let fs = r * c;
    let data: Vec<f32> = (0..n * fs).map(|i| value(i / fs, i % fs) as f32).collect();
    let ptrs: Vec<*const u8> = (0..n).map(|k| data.as_ptr().wrapping_add(k * fs + fs - 1) as *const u8).collect();
    let (shape, strides) = ([r, c], [-(c as isize) * 4, -4]);
    let stack = RawStack { dtype: DType::F32, frames: &ptrs, shape: &shape, strides: &strides };
    let mut out = vec![-1f32; fs];
    let os = [4isize, (r * 4) as isize];
    let raws = [RawOut { ptr: out.as_mut_ptr() as *mut u8, dtype: DType::F32, strides: &os }];
    // SAFETY: frames read `data` backwards from their last element; `out` is separate.
    unsafe { reduce_raw(&stack, &Op::Median, &raws, None, &opts(2, Staging::Auto)) }.unwrap();
    for i in 0..r {
        for j in 0..c {
            let src = (r - 1 - i) * c + (c - 1 - j);
            assert_eq!(out[i + j * r] as f64, median_at(n, src, value), "({i}, {j})");
        }
    }
}

/// The ISA these tests run on is the one `RANKWISE_ISA` asks for (under Miri it must be
/// forwarded: `-Zmiri-env-forward=RANKWISE_ISA`).
#[test]
fn runs_on_the_requested_isa() {
    if let Ok(want) = std::env::var("RANKWISE_ISA") {
        assert_eq!(resolve_isa(None).unwrap().name(), want);
    }
}

/// NumPy's NaN-skipping median of `v` (NaN when fewer than `min_count` values remain).
fn nanmedian_min(v: &[f64], min_count: usize) -> f64 {
    let mut v: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.len() < min_count || v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Moving windows (centered, every second one, min_count 2) over frames interleaved with the
/// pixels (time innermost) with NaN, into an output that is time-innermost too (windows one
/// element apart, interleaved with the pixels), two rows on two threads.
#[test]
fn rolling_windows_interleaved_on_two_threads() {
    let (nf, h, w) = (7usize, 2usize, 5usize);
    let val = |k: usize, r: usize, p: usize| {
        let v = value(k, r * w + p);
        if (k + r * w + p) % 9 == 4 {
            f64::NAN
        } else {
            v
        }
    };
    let data: Vec<f32> = (0..h * w).flat_map(|rp| (0..nf).map(move |k| val(k, rp / w, rp % w) as f32)).collect();
    let ptrs: Vec<*const u8> = (0..nf).map(|k| data.as_ptr().wrapping_add(k) as *const u8).collect();
    let (shape, strides) = ([h, w], [(w * nf * 4) as isize, (nf * 4) as isize]);
    let stack = RawStack { dtype: DType::F32, frames: &ptrs, shape: &shape, strides: &strides };
    let roll = Rolling::centered(3, nf).min_count(2).step(2);
    let count = roll.count;
    let mut out = vec![-1f32; h * w * count];
    let os = [(w * count * 4) as isize, (count * 4) as isize];
    let raws = [RawOut { ptr: out.as_mut_ptr() as *mut u8, dtype: DType::F32, strides: &os }];
    // SAFETY: frames read `data`; window t of pixel (r, p) writes element (r * w + p) * count + t
    // of `out`, each once.
    unsafe { reduce_rolling_raw(&stack, &roll, &Op::Median, &raws, &[4], &opts(2, Staging::Auto)) }.unwrap();
    for r in 0..h {
        for p in 0..w {
            for t in 0..count {
                let first = roll.start + (t * roll.step) as isize;
                let v: Vec<f64> = (first..first + 3)
                    .filter(|&f| (0..nf as isize).contains(&f))
                    .map(|f| val(f as usize, r, p))
                    .collect();
                let want = nanmedian_min(&v, 2) as f32;
                let got = out[(r * w + p) * count + t];
                assert!(got == want || (got.is_nan() && want.is_nan()), "pixel ({r}, {p}) window {t}: {got} vs {want}");
            }
        }
    }
}

/// Groups through the raw API, their outputs interleaved (group innermost), on two threads:
/// each group equals a call over its own frames.
#[test]
fn groups_interleaved_on_two_threads() {
    let (nf, npix) = (6usize, 7usize);
    let frames: Vec<Vec<f64>> = (0..nf).map(|k| (0..npix).map(|p| value(k, p)).collect()).collect();
    let ptrs: Vec<*const u8> = frames.iter().map(|f| f.as_ptr() as *const u8).collect();
    let (shape, strides) = ([npix], [8isize]);
    let stack = RawStack { dtype: DType::F64, frames: &ptrs, shape: &shape, strides: &strides };
    let groups = vec![vec![0, 2, 5], vec![1, 4], vec![3]];
    let ng = groups.len();
    let mut out = vec![-1f64; ng * npix];
    let os = [(ng * 8) as isize];
    let raws = [RawOut { ptr: out.as_mut_ptr() as *mut u8, dtype: DType::F64, strides: &os }];
    // SAFETY: frames read `frames`; group g's pixel p writes element p * ng + g of `out`, once.
    unsafe { reduce_groups_raw(&stack, &groups, &Op::Median, &raws, &[8], &opts(2, Staging::Auto)) }.unwrap();
    for (g, idx) in groups.iter().enumerate() {
        for p in 0..npix {
            let v: Vec<f64> = idx.iter().map(|&k| value(k, p)).collect();
            assert_eq!(out[p * ng + g], nanmedian_min(&v, 1), "group {g} pixel {p}");
        }
    }
}

/// The safe frame-list forms: windows (range, through the window min/max path) and groups
/// (max, through the streaming path), each output one buffer of windows or groups.
#[test]
fn rolling_and_group_frame_lists() {
    let (nf, npix) = (6usize, 5usize);
    let frames: Vec<Vec<f32>> = (0..nf).map(|k| (0..npix).map(|p| value(k, p) as f32).collect()).collect();
    let views: Vec<&[f32]> = frames.iter().map(|f| f.as_slice()).collect();
    let roll = Rolling::valid(3, nf);
    let mut out = vec![0f32; roll.count * npix];
    rolling_frames(&views, &roll, &Op::Range, &mut [Out::F32(&mut out)], &opts(1, Staging::Auto)).unwrap();
    for t in 0..roll.count {
        for p in 0..npix {
            let v: Vec<f32> = (t..t + 3).map(|k| frames[k][p]).collect();
            let want = v.iter().copied().fold(f32::MIN, f32::max) - v.iter().copied().fold(f32::MAX, f32::min);
            assert_eq!(out[t * npix + p], want, "window {t} pixel {p}");
        }
    }
    let labels = [1usize, 0, 1, 0, 0, 1];
    let mut g = vec![0f32; 2 * npix];
    let ng = group_frames(&views, &labels, &Op::Max, &mut [Out::F32(&mut g)], &opts(2, Staging::Auto)).unwrap();
    assert_eq!(ng, 2);
    for p in 0..npix {
        for (grp, ks) in [[1usize, 3, 4], [0, 2, 5]].iter().enumerate() {
            let want = ks.iter().map(|&k| frames[k][p]).fold(f32::MIN, f32::max);
            assert_eq!(g[grp * npix + p], want, "group {grp} pixel {p}");
        }
    }
}
