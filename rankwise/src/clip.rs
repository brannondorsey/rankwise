//! Outlier rejection on sorted stacks.
//!
//! After the network, every lane holds one pixel's sorted stack. Rejection keeps a pair of
//! per-lane rank bounds `[lo, hi)` and moves them inward with masked passes over the
//! registers, so all lanes iterate together and nothing branches on pixel values. Center,
//! spread and bounds run in the compute dtype `C` (f64 by default, as astropy does).

use crate::arch::SortVec;
use crate::engine::{at, lanes_f64, load_group, miss_mask, put, Blk, Job, MAXL};
use crate::simd::{Element, FVector, Mask, Vector};
use crate::spec::{Center, Combine, Convention, Rejection, Spread, WinsorInit};

/// `sum_k f(k)` with four accumulators keyed by `k % 4`, combined `(a0 + a1) + (a2 + a3)`.
/// A macro so the body always inlines with the caller's target features: as a function taking
/// a closure, the AVX-512 float32 instance left the closure out of line.
macro_rules! acc4 {
    ($C:ty, $n:expr, |$k:ident| $body:expr) => {{
        let n = $n;
        let z = sp::<$C>(0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        let mut k = 0;
        while k + 4 <= n {
            a0 = a0.add({
                let $k = k;
                $body
            });
            a1 = a1.add({
                let $k = k + 1;
                $body
            });
            a2 = a2.add({
                let $k = k + 2;
                $body
            });
            a3 = a3.add({
                let $k = k + 3;
                $body
            });
            k += 4;
        }
        if k < n {
            a0 = a0.add({
                let $k = k;
                $body
            });
        }
        if k + 1 < n {
            a1 = a1.add({
                let $k = k + 1;
                $body
            });
        }
        if k + 2 < n {
            a2 = a2.add({
                let $k = k + 2;
                $body
            });
        }
        a0.add(a1).add(a2.add(a3))
    }};
}

#[derive(Debug, Clone)]
pub(crate) struct ClipPlan {
    pub rej: Rejection,
    pub combine: Combine,
    /// Center/spread/bounds in f32 (fast mode) instead of f64.
    pub f32: bool,
    pub weights: Option<Vec<f64>>,
    pub has_mask: bool,
}

impl ClipPlan {
    pub fn needs_raw(&self) -> bool {
        self.weights.is_some() || self.has_mask
    }
}

#[inline(always)]
unsafe fn sp<C: Vector>(x: f64) -> C {
    C::splat(C::E::from_f64(x))
}

/// Lane `i` of sorted rank `idx[i]` (clamped into `[0, n)`), for every lane at once.
#[inline(always)]
unsafe fn rank<C: FVector>(cb: *const C, n: usize, idx: C) -> C {
    C::gather_rank(cb, idx.max(sp::<C>(0.0)).min(sp::<C>((n - 1) as f64)))
}

/// Median of sorted ranks `[lo, hi)` per lane, astropy's way: `0.5 * (upper + lower)`
/// (0 for empty ranges). Gathers the two middle values of every lane at once.
#[inline(always)]
unsafe fn median_range<C: FVector>(cb: *const C, n: usize, lo: C, hi: C) -> C {
    let s = lo.add(hi);
    let half = sp::<C>(0.5);
    let iu = s.mul(half).trunc_rank();
    let il = s.sub(sp::<C>(1.0)).max(sp::<C>(0.0)).mul(half).trunc_rank();
    let (ma, mb) = (rank(cb, n, il), rank(cb, n, iu));
    // an odd count has one middle rank: floor((s - 1) / 2) == floor(s / 2)
    let odd = il.eq(iu);
    let r = C::select(odd, mb, half.mul(mb.add(ma)));
    C::select(hi.gt(lo), r, sp::<C>(0.0))
}

/// Per lane: how many of the sorted values in `[lo, hi)` satisfy `$low` scanning up from
/// `lo`, and how many satisfy `$high` scanning down from `hi`, every lane at once (one gather
/// per step). Rejections are few, so the scans stop after a step or two. A macro so the tests
/// inline with the caller's target features.
macro_rules! end_scan {
    ($C:ty, $cb:expr, $n:expr, $lo:expr, $hi:expr, |$v:ident| $low:expr, |$w:ident| $high:expr) => {{
        let (cb, n, lo, hi): (*const $C, usize, $C, $C) = ($cb, $n, $lo, $hi);
        let one = sp::<$C>(1.0);
        let mut x = lo;
        loop {
            let $v = rank(cb, n, x);
            let step = x.lt(hi).and($low);
            if !step.any() {
                break;
            }
            x = <$C>::select(step, x.add(one), x);
        }
        let mut y = hi;
        loop {
            let $w = rank(cb, n, y.sub(one));
            let step = y.gt(x).and($high);
            if !step.any() {
                break;
            }
            y = <$C>::select(step, y.sub(one), y);
        }
        (x.sub(lo), hi.sub(y))
    }};
}

/// First and last+1 ranks of the values within `[lb, ub]` over the whole valid range
/// `[0, m)`, found by walking from the last iteration's `[lo, hi)` (usually zero steps).
/// Lanes without bounds (NaN) keep nothing.
#[inline(always)]
unsafe fn final_range<C: FVector>(cb: *const C, n: usize, m: C, lo: C, hi: C, lb: C, ub: C) -> (C, C) {
    let zero = sp::<C>(0.0);
    let one = sp::<C>(1.0);
    let valid = lb.eq(lb).and(ub.eq(ub));
    // lower_bound(lb): first rank with x >= lb
    let mut a = lo.min(m);
    loop {
        let v = rank(cb, n, a.sub(one));
        let step = valid.and(a.gt(zero)).andnot(v.lt(lb));
        if !step.any() {
            break;
        }
        a = C::select(step, a.sub(one), a);
    }
    loop {
        let v = rank(cb, n, a);
        let step = valid.and(a.lt(m)).and(v.lt(lb));
        if !step.any() {
            break;
        }
        a = C::select(step, a.add(one), a);
    }
    // upper_bound(ub): first rank with x > ub
    let mut b = hi.min(m).max(a);
    loop {
        let v = rank(cb, n, b);
        let step = valid.and(b.lt(m)).andnot(v.gt(ub));
        if !step.any() {
            break;
        }
        b = C::select(step, b.add(one), b);
    }
    loop {
        let v = rank(cb, n, b.sub(one));
        let step = valid.and(b.gt(a)).and(v.gt(ub));
        if !step.any() {
            break;
        }
        b = C::select(step, b.sub(one), b);
    }
    (C::select(valid, a, zero), C::select(valid, b, zero))
}

#[inline(always)]
unsafe fn in_range<C: Vector>(k: usize, lo: C, hi: C) -> C::M {
    let kk = sp::<C>(k as f64);
    kk.lt(hi).andnot(kk.lt(lo))
}

/// Whether every lane's range is the whole stack `[0, n)` (no masks needed).
#[inline(always)]
unsafe fn is_full<C: Vector>(n: usize, lo: C, hi: C) -> bool {
    !lo.eq(sp::<C>(0.0)).and(hi.eq(sp::<C>(n as f64))).not().any()
}

/// `sum_k f(k)` over the ranks `[lo, hi)` of each lane, in [`acc4!`]'s order: lanes outside
/// the range skip the add (a masked add, bit-identical to adding +0.0 to an accumulator that
/// starts at +0.0 and so is never -0.0).
macro_rules! acc4_range {
    ($C:ty, $n:expr, $lo:expr, $hi:expr, |$k:ident| $body:expr) => {{
        let (n, lo, hi): (usize, $C, $C) = ($n, $lo, $hi);
        let z = sp::<$C>(0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        let (o1, o2, o3, four) = (sp::<$C>(1.0), sp::<$C>(2.0), sp::<$C>(3.0), sp::<$C>(4.0));
        let mut kb = z;
        let mut k = 0;
        macro_rules! step {
            ($a:ident, $off:expr, $kk:expr) => {{
                let kk = $kk;
                let $k = k + $off;
                $a = $a.add_masked(kk.lt(hi).andnot(kk.lt(lo)), $body);
            }};
        }
        while k + 4 <= n {
            step!(a0, 0, kb);
            step!(a1, 1, kb.add(o1));
            step!(a2, 2, kb.add(o2));
            step!(a3, 3, kb.add(o3));
            kb = kb.add(four);
            k += 4;
        }
        if k < n {
            step!(a0, 0, kb);
        }
        if k + 1 < n {
            step!(a1, 1, kb.add(o1));
        }
        if k + 2 < n {
            step!(a2, 2, kb.add(o2));
        }
        a0.add(a1).add(a2.add(a3))
    }};
}

/// Sum over ranks `[lo, hi)`. Four accumulators keyed by `k % 4`, combined as
/// `(a0 + a1) + (a2 + a3)`: the order is fixed per lane, so every ISA gets the same bits,
/// and the add chains are short enough to keep the FP ports busy.
#[inline(always)]
pub(crate) unsafe fn sum_range<C: FVector>(cb: *const C, n: usize, lo: C, hi: C) -> C {
    if is_full(n, lo, hi) {
        acc4!(C, n, |k| *cb.add(k))
    } else {
        acc4_range!(C, n, lo, hi, |k| *cb.add(k))
    }
}

/// Standard deviation over ranks `[lo, hi)` (two-pass), dividing by `cnt - ddof`.
#[inline(always)]
unsafe fn std_range<C: FVector>(cb: *const C, n: usize, lo: C, hi: C, mean: C, cnt: C, ddof: f64) -> C {
    let ss = if is_full(n, lo, hi) {
        acc4!(C, n, |k| {
            let d = (*cb.add(k)).sub(mean);
            d.mul(d)
        })
    } else {
        acc4_range!(C, n, lo, hi, |k| {
            let d = (*cb.add(k)).sub(mean);
            d.mul(d)
        })
    };
    ss.div(cnt.sub(sp::<C>(ddof))).sqrt()
}

/// Anchored partial sums of `y = x - r` and `y²` over each lane's valid ranks `[0, m)`, around
/// the anchor rank `a = floor(m / 2)`: `p[k] = -sum(y[k..a])` for `k < a` and `sum(y[a..k])`
/// for `k >= a`, so `p[hi] - p[lo]` is the sum over `[lo, hi)`. While the range keeps the
/// ranks `r` comes from (`a`, and `a - 1` for even `m`), both terms add only values inside
/// it, so nothing cancels against rejected outliers, and `r` is a kept value, so
/// `(r - mean)² <= cnt·var`: the cancellation in `sum(y²) - sum(y)²/cnt` costs at most a
/// factor of `cnt` in relative precision. Once a lane rejects one of those values, `sigma`
/// gives it two-pass sums. `uniform` (every lane has `m = n`) skips the masks and gives
/// the same bits.
#[inline(always)]
unsafe fn anchored<C: FVector>(cb: *const C, n: usize, m: C, r: C, uniform: bool, p1: *mut C, p2: *mut C) {
    let zero = sp::<C>(0.0);
    if uniform {
        let a = n / 2;
        *p1.add(a) = zero;
        *p2.add(a) = zero;
        let (mut d1, mut d2, mut u1, mut u2) = (zero, zero, zero, zero);
        for i in 0..n - a {
            if i < a {
                let k = a - 1 - i;
                let y = (*cb.add(k)).sub(r);
                d1 = d1.add(y);
                d2 = d2.add(y.mul(y));
                *p1.add(k) = zero.sub(d1);
                *p2.add(k) = zero.sub(d2);
            }
            let k = a + i;
            let y = (*cb.add(k)).sub(r);
            u1 = u1.add(y);
            u2 = u2.add(y.mul(y));
            *p1.add(k + 1) = u1;
            *p2.add(k + 1) = u2;
        }
    } else {
        let a = m.mul(sp::<C>(0.5)).trunc_rank();
        let (mut u1, mut u2) = (zero, zero);
        *p1 = zero;
        *p2 = zero;
        for k in 0..n {
            let kk = sp::<C>(k as f64);
            let y = C::select(kk.lt(m).andnot(kk.lt(a)), (*cb.add(k)).sub(r), zero);
            u1 = u1.add(y);
            u2 = u2.add(y.mul(y));
            *p1.add(k + 1) = u1;
            *p2.add(k + 1) = u2;
        }
        let (mut d1, mut d2) = (zero, zero);
        for k in (0..n).rev() {
            let below = sp::<C>(k as f64).lt(a);
            let y = C::select(below, (*cb.add(k)).sub(r), zero);
            d1 = d1.add(y);
            d2 = d2.add(y.mul(y));
            *p1.add(k) = C::select(below, zero.sub(d1), *p1.add(k));
            *p2.add(k) = C::select(below, zero.sub(d2), *p2.add(k));
        }
    }
}

/// Median of |x - med| over ranks `[lo, hi)`: the deviations of a sorted range form a valley,
/// which the bitonic merger sorts.
#[inline(always)]
unsafe fn mad_range<C: FVector + SortVec>(
    cb: *const C,
    d: *mut C,
    n: usize,
    lo: C,
    hi: C,
    med: C,
    bitonic: &crate::net::NetPlan,
) -> C {
    let inf = C::splat(C::E::MAX);
    for k in 0..n {
        let dev = (*cb.add(k)).sub(med).abs();
        *d.add(k) = C::select(in_range(k, lo, hi), dev, inf);
    }
    C::apply_net(d, bitonic);
    let cnt = hi.sub(lo);
    median_range(d as *const C, n, sp::<C>(0.0), cnt)
}

/// astropy `sigma_clip` (fast path) on sorted lanes. Returns the final kept rank range.
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
#[allow(clippy::too_many_arguments)]
unsafe fn sigma<C: FVector + SortVec>(
    cb: *const C,
    d: *mut C,
    p: *mut C,
    n: usize,
    m: C,
    uniform: bool,
    low: f64,
    high: f64,
    max_iters: Option<u32>,
    center: Center,
    spread: Spread,
    conv: Convention,
    bitonic: &crate::net::NetPlan,
) -> (C, C) {
    let siril = conv != Convention::Astropy;
    let ddof = if siril { 1.0 } else { 0.0 };
    let zero = sp::<C>(0.0);
    let nan = sp::<C>(f64::NAN);
    let (vlow, vhigh) = (sp::<C>(low), sp::<C>(high));
    let mut lo = zero;
    let mut hi = m;
    let mut lb = nan;
    let mut ub = nan;
    let mut active = m.gt(zero);
    let need_med = center == Center::Median || spread == Spread::MadStd;
    let need_mean = center == Center::Mean || spread == Spread::Std;
    // astropy's standard deviation comes from anchored partial sums built once per block, so
    // each iteration costs a few gathers instead of two passes over the stack. Siril's keeps
    // the two-pass sums, whose float32 rounding is what reproduces siril-cli exactly.
    let sums = spread == Spread::Std && !siril;
    let (p1, p2) = (p, p.add(n + 1));
    let r = if sums { median_range(cb, n, zero, m) } else { zero };
    // The ranks `r` comes from: the anchored sums are only accurate while the range keeps both.
    let half = sp::<C>(0.5);
    let (alo, ahi) = (m.sub(sp::<C>(1.0)).max(zero).mul(half).trunc_rank(), m.mul(half).trunc_rank());
    if sums {
        anchored(cb, n, m, r, uniform, p1, p2);
    }
    let mut it = 0u32;
    while active.any() {
        let cnt = hi.sub(lo);
        let med = if need_med { median_range(cb, n, lo, hi) } else { zero };
        let (cen, s) = if sums {
            let t1 = rank(p1, n + 1, hi).sub(rank(p1, n + 1, lo));
            let t2 = rank(p2, n + 1, hi).sub(rank(p2, n + 1, lo));
            // sum((x - mean)^2) = sum(y^2) - sum(y)^2 / cnt, clamped at 0 (NaN passes through).
            // One division per iteration: a 512-bit f64 divide holds the divider for about as
            // long as the rest of the iteration's arithmetic.
            let rc = sp::<C>(1.0).div(cnt);
            let ss = t2.sub(t1.mul(t1).mul(rc));
            let ss = C::select(ss.lt(zero), zero, ss);
            let var = if ddof == 0.0 { ss.mul(rc) } else { ss.div(cnt.sub(sp::<C>(ddof))) };
            let mut s = var.sqrt();
            // The mean as one division of the range's sum, like astropy's (and exact where the
            // sum is, as on integer data); `r + sum(y) / cnt` would round three times.
            let mean = if center == Center::Mean { sum_range(cb, n, lo, hi).div(cnt) } else { zero };
            // Two-pass standard deviation instead for two kinds of lane. One that has rejected a
            // value `r` came from has `r` outside its range, and the subtraction above cancels
            // (down to s = 0, which rejects everything). One with two values left has its
            // bounds exactly on them at sigma = 1, so astropy's decision depends on how σ
            // rounds, and only the two-pass form rounds like astropy's.
            let anchored_ok = lo.lt(alo.add(sp::<C>(1.0))).and(ahi.lt(hi)).and(cnt.gt(sp::<C>(2.0)));
            let off = active.andnot(anchored_ok);
            if off.any() {
                let mean = if center == Center::Mean { mean } else { sum_range(cb, n, lo, hi).div(cnt) };
                s = C::select(off, std_range(cb, n, lo, hi, mean, cnt, ddof), s);
            }
            (if center == Center::Median { med } else { mean }, s)
        } else {
            let mean = if need_mean { sum_range(cb, n, lo, hi).div(cnt) } else { zero };
            let s = match spread {
                Spread::Std => std_range(cb, n, lo, hi, mean, cnt, ddof),
                Spread::MadStd => mad_range(cb, d, n, lo, hi, med, bitonic).mul(sp::<C>(1.482602218505602)),
            };
            (if center == Center::Median { med } else { mean }, s)
        };
        let nlb = cen.sub(vlow.mul(s));
        let nub = cen.add(vhigh.mul(s));
        let (nl, nh) = if siril {
            // Siril: reject c - x > low*s, x - c > high*s
            let (kl, kh) = (vlow.mul(s), vhigh.mul(s));
            end_scan!(C, cb, n, lo, hi, |v| cen.sub(v).gt(kl), |w| w.sub(cen).gt(kh))
        } else {
            end_scan!(C, cb, n, lo, hi, |v| v.lt(nlb), |w| w.gt(nub))
        };
        lb = C::select(active, nlb, lb);
        ub = C::select(active, nub, ub);
        let nlo = lo.add(nl);
        let nhi = hi.sub(nh);
        let changed = nl.gt(zero).or(nh.gt(zero));
        lo = C::select(active, nlo, lo);
        hi = C::select(active, nhi, hi);
        active = active.and(changed).and(hi.gt(lo));
        it += 1;
        if let Some(mx) = max_iters {
            if it >= mx {
                break;
            }
        }
    }
    if siril {
        return (lo, hi);
    }
    // astropy re-applies the last bounds to every finite value.
    final_range(cb, n, m, lo, hi, lb, ub)
}

/// Rousseeuw–Croux Sn (without the consistency constant) of a sorted slice.
fn sn(x: &[f64]) -> f64 {
    let c = x.len();
    if c < 2 {
        return 0.0;
    }
    let mut meds = Vec::with_capacity(c);
    let k = c / 2; // high median of c distances (0-based)
    for i in 0..c {
        // merge distances to the left and right, ascending; self-distance 0 first
        let (mut l, mut r) = (i as isize - 1, i + 1);
        let mut v = 0.0;
        for _ in 0..k {
            let dl = if l >= 0 { x[i] - x[l as usize] } else { f64::INFINITY };
            let dr = if r < c { x[r] - x[i] } else { f64::INFINITY };
            if dl <= dr {
                v = dl;
                l -= 1;
            } else {
                v = dr;
                r += 1;
            }
        }
        meds.push(v);
    }
    meds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    meds[c.div_ceil(2) - 1]
}

/// Winsorized sigma clipping (Huber).
///
/// Siril convention (verified black-box): center = median of the range, spread starts as
/// the sample std; the Huber loop clamps to c ± 1.5 s and sets s = 1.134 × std(clamped)
/// until |Δs| <= 5e-4 s; reject `c - x > low·s` / `x - c > high·s`; repeat while more than
/// three values remain. PixInsight convention (PCL documentation): Sn-based start, first-pass
/// cutoff, center updated to the winsorized mean, ratio tests `(c - x)/s > low`.
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
#[allow(clippy::too_many_arguments)]
unsafe fn winsorized<C: FVector>(
    cb: *const C,
    n: usize,
    m: C,
    low: f64,
    high: f64,
    max_iters: Option<u32>,
    cutoff: f64,
    init: WinsorInit,
    conv: Convention,
) -> (C, C) {
    let pi = conv == Convention::PixInsight;
    let zero = sp::<C>(0.0);
    let one = sp::<C>(1.0);
    let mut lo = zero;
    let mut hi = m;
    let mut active = m.gt(sp::<C>(3.0 - if pi { 1.0 } else { 0.0 }));
    let mut it = 0u32;
    while active.any() {
        let cnt = hi.sub(lo);
        let mut c = median_range(cb, n, lo, hi);
        let mut s = match init {
            WinsorInit::Std => {
                let mean = sum_range(cb, n, lo, hi).div(cnt);
                std_range(cb, n, lo, hi, mean, cnt, 1.0)
            }
            WinsorInit::Sn => {
                let mut los = [C::E::ZERO; MAXL];
                let mut his = [C::E::ZERO; MAXL];
                lo.store(los.as_mut_ptr());
                hi.store(his.as_mut_ptr());
                let mut out = [C::E::ZERO; MAXL];
                let mut tmp = Vec::with_capacity(n);
                for i in 0..C::L {
                    tmp.clear();
                    for k in los[i].to_usize()..his[i].to_usize() {
                        tmp.push(at(cb, k, i).to_f64());
                    }
                    out[i] = C::E::from_f64(1.1926 * sn(&tmp));
                }
                C::load(out.as_ptr())
            }
        };
        let tiny = one.add(s).eq(one);
        let mut hact = active.andnot(tiny);
        let mut hit = 0;
        while hact.any() && hit < 100 {
            let t0 = c.sub(sp::<C>(1.5).mul(s));
            let t1 = c.add(sp::<C>(1.5).mul(s));
            let (c0, c1) = (c.sub(sp::<C>(cutoff).mul(s)), c.add(sp::<C>(cutoff).mul(s)));
            let use_cut = pi && it == 0 && cutoff > 0.0;
            let mut ys = zero;
            for k in 0..n {
                let y = wins(*cb.add(k), t0, t1, c, c0, c1, use_cut);
                ys = ys.add(C::select(in_range(k, lo, hi), y, zero));
            }
            let wm = ys.div(cnt);
            let mut ss = zero;
            for k in 0..n {
                let y = wins(*cb.add(k), t0, t1, c, c0, c1, use_cut).sub(wm);
                ss = ss.add(C::select(in_range(k, lo, hi), y.mul(y), zero));
            }
            let snew = sp::<C>(1.134).mul(ss.div(cnt.sub(one)).sqrt());
            let delta = s.sub(snew).abs();
            let done = if pi {
                if hit >= 1 {
                    delta.div(s).lt(sp::<C>(5e-4))
                } else {
                    C::mask_none()
                }
            } else {
                // |s_new - s| <= 5e-4 * s
                delta.gt(sp::<C>(5e-4).mul(s)).not()
            };
            if pi {
                c = C::select(hact, wm, c);
            }
            s = C::select(hact, snew, s);
            hact = hact.andnot(done).andnot(one.add(s).eq(one));
            hit += 1;
        }
        let ok = active.andnot(one.add(s).eq(one));
        let (vl, vh) = (sp::<C>(low), sp::<C>(high));
        let (nl, nh) = if pi {
            // (c - x) / s > low, (x - c) / s > high
            end_scan!(C, cb, n, lo, hi, |v| c.sub(v).div(s).gt(vl), |w| w.sub(c).div(s).gt(vh))
        } else {
            let (kl, kh) = (vl.mul(s), vh.mul(s));
            end_scan!(C, cb, n, lo, hi, |v| c.sub(v).gt(kl), |w| w.sub(c).gt(kh))
        };
        let nlo = lo.add(nl);
        let nhi = hi.sub(nh);
        let changed = nl.gt(zero).or(nh.gt(zero));
        lo = C::select(ok, nlo, lo);
        hi = C::select(ok, nhi, hi);
        let floor = if pi { 2.0 } else { 3.0 };
        active = ok.and(changed).and(hi.sub(lo).gt(sp::<C>(floor)));
        it += 1;
        if let Some(mx) = max_iters {
            if it >= mx {
                break;
            }
        }
    }
    (lo, hi)
}

/// Siril's median sigma clipping on one lane's sorted valid values: every pass computes the
/// median and sample std of the whole stack, and replaces each value beyond the bounds by
/// that median (the stack keeps its size), until a pass rejects nothing. Returns the kept rank
/// range of the original sorted stack and the mean of the final stack.
/// Scalar arithmetic for one lane of median-sigma clipping, in the clip's precision.
trait Fl:
    Copy
    + PartialOrd
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Div<Output = Self>
{
    const ZERO: Self;
    fn of(x: f64) -> Self;
    fn f64(self) -> f64;
    fn sqrt(self) -> Self;
}
impl Fl for f32 {
    const ZERO: Self = 0.0;
    fn of(x: f64) -> Self {
        x as f32
    }
    fn f64(self) -> f64 {
        self as f64
    }
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
}
impl Fl for f64 {
    const ZERO: Self = 0.0;
    fn of(x: f64) -> Self {
        x
    }
    fn f64(self) -> f64 {
        self
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
}

/// `sum f(k)` in the order the vector kernels use: four accumulators keyed by `k % 4`,
/// combined `(a0 + a1) + (a2 + a3)`.
fn sum4<T: Fl>(n: usize, f: &dyn Fn(usize) -> T) -> T {
    let mut a = [T::ZERO; 4];
    for k in 0..n {
        a[k % 4] = a[k % 4] + f(k);
    }
    (a[0] + a[1]) + (a[2] + a[3])
}

/// Siril's median sigma clipping for one lane: values beyond `k` sample standard deviations
/// of the median are replaced by the median, until nothing changes. The statistics run in
/// `T` (float32 statistics reproduce Siril's decisions on float32 data, exact ties included);
/// the final mean in f64.
fn median_sigma_lane<T: Fl>(v: &[T], low: f64, high: f64) -> (usize, usize, f64) {
    let m = v.len();
    if m == 0 {
        return (0, 0, f64::NAN);
    }
    let mut w: Vec<T> = v.to_vec();
    let mut flag = vec![false; m];
    let mut s = Vec::with_capacity(m);
    let half = T::of(0.5);
    // Summation order that reproduces Siril on real frames: in order for f64, the vector
    // kernels' four accumulators for f32 (checked on 3 × 16.8 M pixels, bench/ccd_real.py).
    let sum = |n: usize, f: &dyn Fn(usize) -> T| -> T {
        if core::mem::size_of::<T>() == 8 {
            (0..n).fold(T::ZERO, |a, k| a + f(k))
        } else {
            sum4(n, f)
        }
    };
    for _ in 0..4 * m + 8 {
        s.clear();
        s.extend_from_slice(&w);
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
        let c = if m % 2 == 1 { s[m / 2] } else { (s[m / 2 - 1] + s[m / 2]) * half };
        let mean = sum(m, &|k| s[k]) / T::of(m as f64);
        let sd = if m > 1 {
            (sum(m, &|k| (s[k] - mean) * (s[k] - mean)) / T::of((m - 1) as f64)).sqrt()
        } else {
            T::of(f64::NAN)
        };
        let (kl, kh) = (T::of(low) * sd, T::of(high) * sd);
        let mut any = false;
        for k in 0..m {
            if c - w[k] > kl || w[k] - c > kh {
                w[k] = c;
                flag[k] = true;
                any = true;
            }
        }
        if !any {
            break;
        }
    }
    let lo = flag.iter().take_while(|&&f| f).count();
    let hi = m - flag.iter().rev().take_while(|&&f| f).count();
    let mean = w.iter().map(|x| x.f64()).sum::<f64>() / m as f64;
    (lo, hi.max(lo), mean)
}

#[inline(always)]
unsafe fn wins<C: FVector>(x: C, t0: C, t1: C, c: C, c0: C, c1: C, cut: bool) -> C {
    if cut {
        let below = C::select(x.gt(c0), t0, c);
        let above = C::select(x.lt(c1), t1, c);
        C::select(x.lt(t0), below, C::select(x.gt(t1), above, x))
    } else {
        x.max(t0).min(t1)
    }
}

/// Percentile clipping: one pass around the median.
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
unsafe fn percentile<C: FVector>(cb: *const C, n: usize, m: C, low: f64, high: f64) -> (C, C) {
    let zero = sp::<C>(0.0);
    let c = median_range(cb, n, zero, m);
    let (vl, vh) = (sp::<C>(low), sp::<C>(high));
    // (c - x) / c > low, (x - c) / c > high
    let (nl, nh) = end_scan!(C, cb, n, zero, m, |v| c.sub(v).div(c).gt(vl), |w| w.sub(c).div(c).gt(vh));
    (nl, m.sub(nh))
}

/// Store a vector's lanes as f64 at the start of `out`.
#[inline(always)]
unsafe fn store_lanes<C: Vector>(v: C, out: &mut [f64]) {
    // Plain indexed loops: iterator adapters here were left out of line, and every call
    // from AVX-512 code costs a vzeroupper and a spill of the live registers.
    let mut a = [C::E::ZERO; MAXL];
    v.store(a.as_mut_ptr());
    let o = out.as_mut_ptr();
    for i in 0..C::L {
        *o.add(i) = a[i].to_f64();
    }
}

/// Lanes of an unsorted frame as compute lanes, with missing values turned into NaN.
#[inline(always)]
unsafe fn load_raw_group<S: Vector, C: FVector>(raw: *const S, k: usize, g: usize, job: &Job) -> C {
    let v = *raw.add(k);
    let miss = miss_mask(v, job.missing).bits() >> (g * C::L);
    let p = (raw.add(k) as *const S::E).add(g * C::L);
    let mut t = [C::E::ZERO; MAXL];
    for i in 0..C::L {
        t[i] = if (miss >> i) & 1 == 1 { C::E::from_f64(f64::NAN) } else { C::E::from_f64((*p.add(i)).to_f64()) };
    }
    C::load(t.as_ptr())
}

/// Reject, combine and write one block, in compute vectors `C`, one per group of `C::L`
/// lanes. `C` is a [`crate::simd::pair::Pair`] when the statistics are wider than the data
/// (see `arch::ClipCompute`), so the two halves' iteration chains overlap.
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
pub(crate) unsafe fn clip_block<S: SortVec, C: FVector + SortVec>(
    job: &Job,
    plan: &ClipPlan,
    blk: &Blk<S>,
    ms: &[usize; MAXL],
) {
    debug_assert!(S::L % C::L == 0 && core::mem::size_of::<C>() <= crate::engine::SCRATCH_VEC);
    let n = job.n;
    let groups = S::L / C::L;
    let cb = blk.scratch as *mut C;
    let d = cb.add(n);
    let mut val = [0f64; MAXL];
    let mut nlow = [0f64; MAXL];
    let mut nhigh = [0f64; MAXL];
    let mut vlo = [0f64; MAXL];
    let mut vhi = [0f64; MAXL];
    for g in 0..groups {
        for k in 0..n {
            *cb.add(k) = load_group::<S, C>(blk.buf, k, g);
        }
        let mut ms_vals: Option<[f64; MAXL]> = None;
        let m: C = load_group::<S, C>(&blk.m as *const S, 0, g);
        let uniform = !m.lt(sp::<C>(n as f64)).any();
        let (lo, hi) = match plan.rej {
            Rejection::None => (sp::<C>(0.0), m),
            Rejection::Sigma { low, high, max_iters, center, spread, convention } => sigma(
                cb,
                d,
                d.add(n),
                n,
                m,
                uniform,
                low,
                high,
                max_iters,
                center,
                spread,
                convention,
                &job.net_bitonic,
            ),
            Rejection::Winsorized { low, high, max_iters, cutoff, init, convention } => {
                winsorized(cb, n, m, low, high, max_iters, cutoff, init, convention)
            }
            Rejection::MedianSigma { low, high } => {
                let (mut la, mut ha, mut va) = ([C::E::ZERO; MAXL], [C::E::ZERO; MAXL], [0f64; MAXL]);
                let (mut c32, mut c64) = (Vec::with_capacity(n), Vec::with_capacity(n));
                for i in 0..C::L {
                    let mi = ms[g * C::L + i];
                    c32.clear();
                    c64.clear();
                    for k in 0..mi {
                        let x = at(cb, k, i).to_f64();
                        c32.push(x as f32);
                        c64.push(x);
                    }
                    let (l, h, v) =
                        if plan.f32 { median_sigma_lane(&c32, low, high) } else { median_sigma_lane(&c64, low, high) };
                    la[i] = C::E::from_usize(l);
                    ha[i] = C::E::from_usize(h);
                    va[i] = v;
                }
                ms_vals = Some(va);
                (C::load(la.as_ptr()), C::load(ha.as_ptr()))
            }
            Rejection::Percentile { low, high } => percentile(cb, n, m, low, high),
        };
        // ---- combine
        let zero = sp::<C>(0.0);
        let cnt = hi.sub(lo);
        let mut res = [0f64; MAXL];
        match plan.combine {
            Combine::Mean | Combine::Sum if plan.weights.is_none() => {
                let s = sum_range(cb, n, lo, hi);
                let r = if plan.combine == Combine::Mean { s.div(cnt) } else { s };
                lanes_f64(r, &mut res);
            }
            Combine::Median => {
                let r = median_range(cb, n, lo, hi);
                lanes_f64(r, &mut res);
                // np.median would use (a + b) * 0.5 too; empty ranges are NaN below.
            }
            _ => {}
        }
        if let Some(v) = ms_vals {
            // median sigma clipping averages the stack with rejected values replaced
            res[..C::L].copy_from_slice(&v[..C::L]);
        }
        // kept value thresholds, for weights and the rejection map
        let nonempty = hi.gt(lo);
        let tl = C::select(nonempty, rank(cb, n, lo), sp::<C>(f64::INFINITY));
        let th = C::select(nonempty, rank(cb, n, hi.sub(sp::<C>(1.0))), sp::<C>(f64::NEG_INFINITY));
        let empty = nonempty.bits() ^ ((1u64 << C::L) - 1);
        if empty != 0 && ms_vals.is_none() {
            for i in 0..C::L {
                if (empty >> i) & 1 == 1 {
                    res[i] = f64::NAN;
                }
            }
        }
        let o = g * C::L;
        store_lanes(tl, &mut vlo[o..]);
        store_lanes(th, &mut vhi[o..]);
        store_lanes(lo, &mut nlow[o..]);
        store_lanes(m.sub(hi.min(m)), &mut nhigh[o..]);
        core::ptr::copy_nonoverlapping(res.as_ptr(), val.as_mut_ptr().add(o), C::L);
        if let Some(w) = &plan.weights {
            // weighted mean of the kept values, rescanning the unsorted stack
            let mut sw = zero;
            let mut swx = zero;
            for k in 0..n {
                let x: C = load_raw_group::<S, C>(blk.raw, k, g, job);
                let keep = x.lt(tl).or(x.gt(th)).or(x.nan_mask()).not();
                let wk = sp::<C>(w[k]);
                sw = sw.add(C::select(keep, wk, zero));
                swx = swx.add(C::select(keep, wk.mul(x), zero));
            }
            let r = if plan.combine == Combine::Sum { swx } else { swx.div(sw) };
            let mut wr = [0f64; MAXL];
            lanes_f64(r, &mut wr);
            for i in 0..C::L {
                let lane = g * C::L + i;
                val[lane] = if vlo[lane] <= vhi[lane] { wr[i] } else { f64::NAN };
            }
        }
    }
    let lanes = blk.lanes;
    put(&blk.outs[0], blk.p, &val, lanes);
    if blk.outs.len() > 1 {
        put(&blk.outs[1], blk.p, &nlow, lanes);
    }
    if blk.outs.len() > 2 {
        put(&blk.outs[2], blk.p, &nhigh, lanes);
    }
    if plan.has_mask {
        let mut xs = [0f64; MAXL];
        for k in 0..n {
            let x = *blk.raw.add(k);
            let miss = miss_mask(x, job.missing).bits();
            lanes_f64(x, &mut xs);
            let dst = blk.mask[k].offset(blk.p as isize * blk.mask_ps);
            for i in 0..lanes {
                let rej = (miss >> i) & 1 == 1 || !(xs[i] >= vlo[i] && xs[i] <= vhi[i]);
                *dst.offset(i as isize * blk.mask_ps) = rej as u8;
            }
        }
    }
}
