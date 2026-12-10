//! Outlier rejection on sorted stacks.
//!
//! After the network, every lane holds one pixel's sorted stack. Rejection keeps a pair of
//! per-lane rank bounds `[lo, hi)` and moves them inward with masked passes over the
//! registers, so all lanes iterate together and nothing branches on pixel values. Center,
//! spread and bounds run in the compute dtype `C` (f64 by default, as astropy does).

use crate::arch::SortVec;
use crate::engine::{at, lanes_f64, lanes_usize, load_group, miss_mask, Blk, Job, MAXL};
use crate::simd::{lanes, Element, FVector, Mask, Rows, Vector};
use crate::spec::{Center, Combine, Convention, Rejection, Spread, WinsorInit};

/// `sum_k f(k)` with four accumulators keyed by `k % 4`, combined `(a0 + a1) + (a2 + a3)`.
/// A macro so the body always inlines with the caller's target features: as a function taking
/// a closure, the AVX-512 float32 instance left the closure out of line.
macro_rules! acc4 {
    ($C:ty, $t:expr, $cb:expr, |$k:ident, $x:ident| $body:expr) => {{
        let cb: &[$C] = $cb;
        let z = sp::<$C>($t, 0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        // Exact chunks of four: no bounds checks in the loop.
        let (chunks, r) = cb.as_chunks::<4>();
        let mut k = 0;
        for c in chunks {
            a0 = a0.add({
                let ($k, $x) = (k, c[0]);
                $body
            });
            a1 = a1.add({
                let ($k, $x) = (k + 1, c[1]);
                $body
            });
            a2 = a2.add({
                let ($k, $x) = (k + 2, c[2]);
                $body
            });
            a3 = a3.add({
                let ($k, $x) = (k + 3, c[3]);
                $body
            });
            k += 4;
        }
        if let Some(&x) = r.first() {
            a0 = a0.add({
                let ($k, $x) = (k, x);
                $body
            });
        }
        if let Some(&x) = r.get(1) {
            a1 = a1.add({
                let ($k, $x) = (k + 1, x);
                $body
            });
        }
        if let Some(&x) = r.get(2) {
            a2 = a2.add({
                let ($k, $x) = (k + 2, x);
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
    #[inline(always)]
    pub fn needs_raw(&self) -> bool {
        self.weights.is_some() || self.has_mask
    }
}

#[inline(always)]
fn sp<C: Vector>(t: C::Token, x: f64) -> C {
    C::splat(t, C::E::from_f64(x))
}

/// Lane `i` of sorted rank `idx[i]` (clamped into the stack), for every lane at once.
#[inline(always)]
fn rank<C: FVector>(cb: Rows<'_, C::E>, idx: C) -> C {
    C::gather_rows(cb, idx)
}

/// Median of sorted ranks `[lo, hi)` per lane, astropy's way: `0.5 * (upper + lower)`
/// (0 for empty ranges). Gathers the two middle values of every lane at once.
#[inline(always)]
fn median_range<C: FVector>(cb: Rows<'_, C::E>, lo: C, hi: C) -> C {
    let t = lo.token();
    let s = lo.add(hi);
    let half = sp::<C>(t, 0.5);
    let iu = s.mul(half).trunc_rank();
    let il = s.sub(sp::<C>(t, 1.0)).max(sp::<C>(t, 0.0)).mul(half).trunc_rank();
    let (ma, mb) = (rank(cb, il), rank(cb, iu));
    // an odd count has one middle rank: floor((s - 1) / 2) == floor(s / 2)
    let odd = il.eq(iu);
    let r = C::select(odd, mb, half.mul(mb.add(ma)));
    C::select(hi.gt(lo), r, sp::<C>(t, 0.0))
}

/// Per lane: how many of the sorted values in `[lo, hi)` satisfy `$low` scanning up from
/// `lo`, and how many satisfy `$high` scanning down from `hi`, every lane at once (one gather
/// per step). Rejections are few, so the scans stop after a step or two. A macro so the tests
/// inline with the caller's target features.
macro_rules! end_scan {
    ($C:ty, $cb:expr, $lo:expr, $hi:expr, |$v:ident| $low:expr, |$w:ident| $high:expr) => {{
        let (cb, lo, hi): (Rows<'_, <$C as crate::simd::Lanes>::E>, $C, $C) = ($cb, $lo, $hi);
        let one = sp::<$C>(lo.token(), 1.0);
        let mut x = lo;
        loop {
            let $v = rank(cb, x);
            let step = x.lt(hi).and($low);
            if !step.any() {
                break;
            }
            x = <$C>::select(step, x.add(one), x);
        }
        let mut y = hi;
        loop {
            let $w = rank(cb, y.sub(one));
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
fn final_range<C: FVector>(cb: Rows<'_, C::E>, m: C, lo: C, hi: C, lb: C, ub: C) -> (C, C) {
    let t = m.token();
    let zero = sp::<C>(t, 0.0);
    let one = sp::<C>(t, 1.0);
    let valid = lb.eq(lb).and(ub.eq(ub));
    // lower_bound(lb): first rank with x >= lb
    let mut a = lo.min(m);
    loop {
        let v = rank(cb, a.sub(one));
        let step = valid.and(a.gt(zero)).andnot(v.lt(lb));
        if !step.any() {
            break;
        }
        a = C::select(step, a.sub(one), a);
    }
    loop {
        let v = rank(cb, a);
        let step = valid.and(a.lt(m)).and(v.lt(lb));
        if !step.any() {
            break;
        }
        a = C::select(step, a.add(one), a);
    }
    // upper_bound(ub): first rank with x > ub
    let mut b = hi.min(m).max(a);
    loop {
        let v = rank(cb, b);
        let step = valid.and(b.lt(m)).andnot(v.gt(ub));
        if !step.any() {
            break;
        }
        b = C::select(step, b.add(one), b);
    }
    loop {
        let v = rank(cb, b.sub(one));
        let step = valid.and(b.gt(a)).and(v.gt(ub));
        if !step.any() {
            break;
        }
        b = C::select(step, b.sub(one), b);
    }
    (C::select(valid, a, zero), C::select(valid, b, zero))
}

#[inline(always)]
fn in_range<C: Vector>(k: usize, lo: C, hi: C) -> C::M {
    // (ranks are far below 2^32; through u32 the conversion is a single signed instruction)
    let kk = sp::<C>(lo.token(), k as u32 as f64);
    kk.lt(hi).andnot(kk.lt(lo))
}

/// Whether every lane's range is the whole stack `[0, n)` (no masks needed).
#[inline(always)]
fn is_full<C: Vector>(n: usize, lo: C, hi: C) -> bool {
    let t = lo.token();
    !lo.eq(sp::<C>(t, 0.0)).and(hi.eq(sp::<C>(t, n as f64))).not().any()
}

/// `sum_k f(x_k)` over the ranks `[lo, hi)` of each lane, in [`acc4!`]'s order: lanes outside
/// the range skip the add (a masked add, bit-identical to adding +0.0 to an accumulator that
/// starts at +0.0 and so is never -0.0).
macro_rules! acc4_range {
    ($C:ty, $t:expr, $cb:expr, $lo:expr, $hi:expr, |$x:ident| $body:expr) => {{
        let (cb, lo, hi): (&[$C], $C, $C) = ($cb, $lo, $hi);
        let t = $t;
        let z = sp::<$C>(t, 0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        let (o1, o2, o3, four) = (sp::<$C>(t, 1.0), sp::<$C>(t, 2.0), sp::<$C>(t, 3.0), sp::<$C>(t, 4.0));
        let mut kb = z;
        macro_rules! step {
            ($a:ident, $kk:expr, $xx:expr) => {{
                let kk = $kk;
                let $x = $xx;
                $a = $a.add_masked(kk.lt(hi).andnot(kk.lt(lo)), $body);
            }};
        }
        // Exact chunks of four: no bounds checks in the loop.
        let (chunks, r) = cb.as_chunks::<4>();
        for c in chunks {
            step!(a0, kb, c[0]);
            step!(a1, kb.add(o1), c[1]);
            step!(a2, kb.add(o2), c[2]);
            step!(a3, kb.add(o3), c[3]);
            kb = kb.add(four);
        }
        if let Some(&x) = r.first() {
            step!(a0, kb, x);
        }
        if let Some(&x) = r.get(1) {
            step!(a1, kb.add(o1), x);
        }
        if let Some(&x) = r.get(2) {
            step!(a2, kb.add(o2), x);
        }
        a0.add(a1).add(a2.add(a3))
    }};
}

/// Sum over ranks `[lo, hi)`. Four accumulators keyed by `k % 4`, combined as
/// `(a0 + a1) + (a2 + a3)`: the order is fixed per lane, so every ISA gets the same bits,
/// and the add chains are short enough to keep the FP ports busy.
#[inline(always)]
pub(crate) fn sum_range<C: FVector>(cb: &[C], lo: C, hi: C) -> C {
    let t = lo.token();
    if is_full(cb.len(), lo, hi) {
        acc4!(C, t, cb, |_k, x| x)
    } else {
        acc4_range!(C, t, cb, lo, hi, |x| x)
    }
}

/// Standard deviation over ranks `[lo, hi)` (two-pass), dividing by `cnt - ddof`.
#[inline(always)]
fn std_range<C: FVector>(cb: &[C], lo: C, hi: C, mean: C, cnt: C, ddof: f64) -> C {
    let t = lo.token();
    let ss = if is_full(cb.len(), lo, hi) {
        acc4!(C, t, cb, |_k, x| {
            let d = x.sub(mean);
            d.mul(d)
        })
    } else {
        acc4_range!(C, t, cb, lo, hi, |x| {
            let d = x.sub(mean);
            d.mul(d)
        })
    };
    ss.div(cnt.sub(sp::<C>(t, ddof))).sqrt()
}

/// Anchored partial sums of `y = x - r` and `y²` over each lane's valid ranks `[0, m)`, around
/// the anchor rank `a = floor(m / 2)`: `p[k] = -sum(y[k..a])` for `k < a` and `sum(y[a..k])`
/// for `k >= a`, so `p[hi] - p[lo]` is the sum over `[lo, hi)`. While the range keeps the
/// ranks `r` comes from (`a`, and `a - 1` for even `m`), both terms add only values inside
/// it, so nothing cancels against rejected outliers, and `r` is a kept value, so
/// `(r - mean)² <= cnt·var`: the cancellation in `sum(y²) - sum(y)²/cnt` costs at most a
/// factor of `cnt` in relative precision. Once a lane rejects one of those values, `sigma`
/// gives it two-pass sums. `uniform` (every lane has `m = n`) skips the masks and gives
/// the same bits. `p1` and `p2` hold `n + 1` vectors.
#[inline(always)]
fn anchored<C: FVector>(cb: &[C], m: C, r: C, uniform: bool, p1: &mut [C], p2: &mut [C]) {
    let t = m.token();
    let n = cb.len();
    let (p1, p2) = (&mut p1[..n + 1], &mut p2[..n + 1]);
    let zero = sp::<C>(t, 0.0);
    if uniform {
        let a = n / 2;
        // Ranks below the anchor run downward from a - 1, the rest upward from a; the two
        // chains are interleaved (a <= n - a) so their additions overlap.
        let (cl, cu) = cb.split_at(a);
        let (p1l, p1u) = p1.split_at_mut(a);
        let (p2l, p2u) = p2.split_at_mut(a);
        p1u[0] = zero;
        p2u[0] = zero;
        let mut below = cl.iter().rev().zip(p1l.iter_mut().rev().zip(p2l.iter_mut().rev()));
        let (mut d1, mut d2, mut u1, mut u2) = (zero, zero, zero, zero);
        for ((&x, q1), q2) in cu.iter().zip(&mut p1u[1..]).zip(&mut p2u[1..]) {
            if let Some((&x, (r1, r2))) = below.next() {
                let y = x.sub(r);
                d1 = d1.add(y);
                d2 = d2.add(y.mul(y));
                *r1 = zero.sub(d1);
                *r2 = zero.sub(d2);
            }
            let y = x.sub(r);
            u1 = u1.add(y);
            u2 = u2.add(y.mul(y));
            *q1 = u1;
            *q2 = u2;
        }
    } else {
        let a = m.mul(sp::<C>(t, 0.5)).trunc_rank();
        let (mut u1, mut u2) = (zero, zero);
        p1[0] = zero;
        p2[0] = zero;
        for (k, &x) in cb.iter().enumerate() {
            let kk = sp::<C>(t, k as u32 as f64);
            let y = C::select(kk.lt(m).andnot(kk.lt(a)), x.sub(r), zero);
            u1 = u1.add(y);
            u2 = u2.add(y.mul(y));
            p1[k + 1] = u1;
            p2[k + 1] = u2;
        }
        let (mut d1, mut d2) = (zero, zero);
        for (k, &x) in cb.iter().enumerate().rev() {
            let below = sp::<C>(t, k as u32 as f64).lt(a);
            let y = C::select(below, x.sub(r), zero);
            d1 = d1.add(y);
            d2 = d2.add(y.mul(y));
            p1[k] = C::select(below, zero.sub(d1), p1[k]);
            p2[k] = C::select(below, zero.sub(d2), p2[k]);
        }
    }
}

/// Median of |x - med| over ranks `[lo, hi)`: the deviations of a sorted range form a valley,
/// which the bitonic merger sorts.
#[inline(always)]
fn mad_range<C: FVector + SortVec>(cb: &[C], d: &mut [C], lo: C, hi: C, med: C, bitonic: &crate::net::NetPlan) -> C {
    let t = lo.token();
    let inf = C::splat(t, C::E::MAX);
    for (k, (dk, &x)) in d.iter_mut().zip(cb).enumerate() {
        *dk = C::select(in_range(k, lo, hi), x.sub(med).abs(), inf);
    }
    // all of `d` (`net_len` long): the merger then runs without bounds checks
    C::apply_net(t, d, bitonic);
    let cnt = hi.sub(lo);
    median_range(Rows::of(&d[..cb.len()]), sp::<C>(t, 0.0), cnt)
}

/// astropy `sigma_clip` (fast path) on sorted lanes. Returns the final kept rank range.
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
#[allow(clippy::too_many_arguments)]
fn sigma<C: FVector + SortVec>(
    cb: &[C],
    d: &mut [C],
    p: &mut [C],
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
    let t = m.token();
    let siril = conv != Convention::Astropy;
    let ddof = if siril { 1.0 } else { 0.0 };
    let zero = sp::<C>(t, 0.0);
    let nan = sp::<C>(t, f64::NAN);
    let (vlow, vhigh) = (sp::<C>(t, low), sp::<C>(t, high));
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
    let n = cb.len();
    let (p1, p2) = p[..2 * (n + 1)].split_at_mut(n + 1);
    let r = if sums { median_range(Rows::of(cb), zero, m) } else { zero };
    // The ranks `r` comes from: the anchored sums are only accurate while the range keeps both.
    let half = sp::<C>(t, 0.5);
    let (alo, ahi) = (m.sub(sp::<C>(t, 1.0)).max(zero).mul(half).trunc_rank(), m.mul(half).trunc_rank());
    if sums {
        anchored(cb, m, r, uniform, p1, p2);
    }
    // gather sources, checked once
    let (cr, p1, p2) = (Rows::of(cb), Rows::of(&*p1), Rows::of(&*p2));
    let mut it = 0u32;
    while active.any() {
        let cnt = hi.sub(lo);
        let med = if need_med { median_range(cr, lo, hi) } else { zero };
        let (cen, s) = if sums {
            let t1 = rank(p1, hi).sub(rank(p1, lo));
            let t2 = rank(p2, hi).sub(rank(p2, lo));
            // sum((x - mean)^2) = sum(y^2) - sum(y)^2 / cnt, clamped at 0 (NaN passes through).
            // One division per iteration: a 512-bit f64 divide holds the divider for about as
            // long as the rest of the iteration's arithmetic.
            let rc = sp::<C>(t, 1.0).div(cnt);
            let ss = t2.sub(t1.mul(t1).mul(rc));
            let ss = C::select(ss.lt(zero), zero, ss);
            let var = if ddof == 0.0 { ss.mul(rc) } else { ss.div(cnt.sub(sp::<C>(t, ddof))) };
            let mut s = var.sqrt();
            // The mean as one division of the range's sum, like astropy's (and exact where the
            // sum is, as on integer data); `r + sum(y) / cnt` would round three times.
            let mean = if center == Center::Mean { sum_range(cb, lo, hi).div(cnt) } else { zero };
            // Two-pass standard deviation instead for two kinds of lane. One that has rejected a
            // value `r` came from has `r` outside its range, and the subtraction above cancels
            // (down to s = 0, which rejects everything). One with two values left has its
            // bounds exactly on them at sigma = 1, so astropy's decision depends on how σ
            // rounds, and only the two-pass form rounds like astropy's.
            let anchored_ok = lo.lt(alo.add(sp::<C>(t, 1.0))).and(ahi.lt(hi)).and(cnt.gt(sp::<C>(t, 2.0)));
            let off = active.andnot(anchored_ok);
            if off.any() {
                let mean = if center == Center::Mean { mean } else { sum_range(cb, lo, hi).div(cnt) };
                s = C::select(off, std_range(cb, lo, hi, mean, cnt, ddof), s);
            }
            (if center == Center::Median { med } else { mean }, s)
        } else {
            let mean = if need_mean { sum_range(cb, lo, hi).div(cnt) } else { zero };
            let s = match spread {
                Spread::Std => std_range(cb, lo, hi, mean, cnt, ddof),
                Spread::MadStd => mad_range(cb, d, lo, hi, med, bitonic).mul(sp::<C>(t, 1.482602218505602)),
            };
            (if center == Center::Median { med } else { mean }, s)
        };
        let nlb = cen.sub(vlow.mul(s));
        let nub = cen.add(vhigh.mul(s));
        let (nl, nh) = if siril {
            // Siril: reject c - x > low*s, x - c > high*s
            let (kl, kh) = (vlow.mul(s), vhigh.mul(s));
            end_scan!(C, cr, lo, hi, |v| cen.sub(v).gt(kl), |w| w.sub(cen).gt(kh))
        } else {
            end_scan!(C, cr, lo, hi, |v| v.lt(nlb), |w| w.gt(nub))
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
    final_range(cr, m, lo, hi, lb, ub)
}

/// Rousseeuw–Croux Sn (without the consistency constant) of a sorted slice: the low median
/// over `i` of the high median over `j` of `|x[i] - x[j]|`.
///
/// For each `i` the distances to the left and to the right are two sorted lists, so their
/// `k`-th smallest (with the self-distance 0 first) is a binary search: O(c log c) in all,
/// where merging the lists step by step took O(c²) (seconds per pixel on deep stacks).
fn sn(x: &[f64]) -> f64 {
    let c = x.len();
    if c < 2 {
        return 0.0;
    }
    let k = c / 2; // high median of c distances (0-based), the self-distance 0 at index 0
    let mut meds: Vec<f64> = (0..c).map(|i| kth_distance(x, i, k)).collect();
    meds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    meds[c.div_ceil(2) - 1]
}

/// The `k`-th smallest (0-based) of `{0} ∪ {x[i] - x[i-t]} ∪ {x[i+t] - x[i]}` for sorted `x`.
/// The distance between equal infinities (`inf - inf`, NaN) counts as `+inf`: both lists
/// stay sorted, and Sn stays robust to infinite values as long as they are a minority.
fn kth_distance(x: &[f64], i: usize, k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    // the k smallest non-self distances take a from the left and k - a from the right
    let (nl, nr) = (i, x.len() - 1 - i);
    let dist = |d: f64| if d.is_nan() { f64::INFINITY } else { d };
    let left = |t: usize| dist(x[i] - x[i - t]); // t-th nearest on the left, t >= 1
    let right = |t: usize| dist(x[i + t] - x[i]);
    // largest a in [lo, hi] with left(a) <= right(k - a + 1) (left list may give a values)
    let (mut lo, mut hi) = (k.saturating_sub(nr), k.min(nl));
    while lo < hi {
        let a = lo + (hi - lo).div_ceil(2);
        // taking a from the left is consistent iff the a-th left is <= the (k-a+1)-th right
        if k - a + 1 > nr || left(a) <= right(k - a + 1) {
            lo = a;
        } else {
            hi = a - 1;
        }
    }
    let a = lo;
    let l = if a > 0 { left(a) } else { f64::NEG_INFINITY };
    let r = if k - a > 0 { right(k - a) } else { f64::NEG_INFINITY };
    l.max(r)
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
fn winsorized<C: FVector>(
    cb: &[C],
    m: C,
    low: f64,
    high: f64,
    max_iters: Option<u32>,
    cutoff: f64,
    init: WinsorInit,
    conv: Convention,
) -> (C, C) {
    let t = m.token();
    let n = cb.len();
    let cr = Rows::of(cb);
    let pi = conv == Convention::PixInsight;
    let zero = sp::<C>(t, 0.0);
    let one = sp::<C>(t, 1.0);
    let mut lo = zero;
    let mut hi = m;
    let mut active = m.gt(sp::<C>(t, 3.0 - if pi { 1.0 } else { 0.0 }));
    let mut it = 0u32;
    while active.any() {
        let cnt = hi.sub(lo);
        let mut c = median_range(cr, lo, hi);
        let mut s = match init {
            WinsorInit::Std => {
                let mean = sum_range(cb, lo, hi).div(cnt);
                std_range(cb, lo, hi, mean, cnt, 1.0)
            }
            WinsorInit::Sn => {
                let (los, his) = (lanes_usize(lo), lanes_usize(hi));
                let mut out = [C::E::ZERO; MAXL];
                let mut tmp = Vec::with_capacity(n);
                for i in 0..C::L {
                    tmp.clear();
                    for k in los[i]..his[i] {
                        tmp.push(at(cb, k, i).to_f64());
                    }
                    out[i] = C::E::from_f64(1.1926 * sn(&tmp));
                }
                C::load(t, &out)
            }
        };
        let tiny = one.add(s).eq(one);
        let mut hact = active.andnot(tiny);
        let mut hit = 0;
        while hact.any() && hit < 100 {
            let t0 = c.sub(sp::<C>(t, 1.5).mul(s));
            let t1 = c.add(sp::<C>(t, 1.5).mul(s));
            let (c0, c1) = (c.sub(sp::<C>(t, cutoff).mul(s)), c.add(sp::<C>(t, cutoff).mul(s)));
            let use_cut = pi && it == 0 && cutoff > 0.0;
            let mut ys = zero;
            for (k, &x) in cb.iter().enumerate() {
                let y = wins(x, t0, t1, c, c0, c1, use_cut);
                ys = ys.add(C::select(in_range(k, lo, hi), y, zero));
            }
            let wm = ys.div(cnt);
            let mut ss = zero;
            for (k, &x) in cb.iter().enumerate() {
                let y = wins(x, t0, t1, c, c0, c1, use_cut).sub(wm);
                ss = ss.add(C::select(in_range(k, lo, hi), y.mul(y), zero));
            }
            let snew = sp::<C>(t, 1.134).mul(ss.div(cnt.sub(one)).sqrt());
            let delta = s.sub(snew).abs();
            let done = if pi {
                if hit >= 1 {
                    delta.div(s).lt(sp::<C>(t, 5e-4))
                } else {
                    C::mask_none(t)
                }
            } else {
                // |s_new - s| <= 5e-4 * s
                delta.gt(sp::<C>(t, 5e-4).mul(s)).not()
            };
            if pi {
                c = C::select(hact, wm, c);
            }
            s = C::select(hact, snew, s);
            hact = hact.andnot(done).andnot(one.add(s).eq(one));
            hit += 1;
        }
        let ok = active.andnot(one.add(s).eq(one));
        let (vl, vh) = (sp::<C>(t, low), sp::<C>(t, high));
        let (nl, nh) = if pi {
            // (c - x) / s > low, (x - c) / s > high
            end_scan!(C, cr, lo, hi, |v| c.sub(v).div(s).gt(vl), |w| w.sub(c).div(s).gt(vh))
        } else {
            let (kl, kh) = (vl.mul(s), vh.mul(s));
            end_scan!(C, cr, lo, hi, |v| c.sub(v).gt(kl), |w| w.sub(c).gt(kh))
        };
        let nlo = lo.add(nl);
        let nhi = hi.sub(nh);
        let changed = nl.gt(zero).or(nh.gt(zero));
        lo = C::select(ok, nlo, lo);
        hi = C::select(ok, nhi, hi);
        let floor = if pi { 2.0 } else { 3.0 };
        active = ok.and(changed).and(hi.sub(lo).gt(sp::<C>(t, floor)));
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
fn wins<C: FVector>(x: C, t0: C, t1: C, c: C, c0: C, c1: C, cut: bool) -> C {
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
fn percentile<C: FVector>(cb: &[C], m: C, low: f64, high: f64) -> (C, C) {
    let t = m.token();
    let zero = sp::<C>(t, 0.0);
    let cr = Rows::of(cb);
    let c = median_range(cr, zero, m);
    let (vl, vh) = (sp::<C>(t, low), sp::<C>(t, high));
    // (c - x) / c > low, (x - c) / c > high
    let (nl, nh) = end_scan!(C, cr, zero, m, |v| c.sub(v).div(c).gt(vl), |w| w.sub(c).div(c).gt(vh));
    (nl, m.sub(nh))
}

/// Store a vector's lanes as f64 at the start of `out`.
#[inline(always)]
fn store_lanes<C: Vector>(v: C, out: &mut [f64]) {
    let va = [v];
    let a = lanes(&va);
    let out = &mut out[..C::L];
    for i in 0..C::L {
        out[i] = a[i].to_f64();
    }
}

/// Lanes of an unsorted frame as compute lanes, with missing values turned into NaN.
#[inline(always)]
fn load_raw_group<S: Vector, C: FVector<Token = S::Token>>(v: S, g: usize, job: &Job) -> C {
    let miss = miss_mask(v, job.missing).bits() >> (g * C::L);
    let va = [v];
    let p = &lanes(&va)[g * C::L..][..C::L];
    let mut t = [C::E::ZERO; MAXL];
    for i in 0..C::L {
        t[i] = if (miss >> i) & 1 == 1 { C::E::from_f64(f64::NAN) } else { C::E::from_f64(p[i].to_f64()) };
    }
    C::load(v.token(), &t)
}

/// Reject, combine and write one block, in compute vectors `C`, one per group of `C::L`
/// lanes. `C` is a [`crate::simd::pair::Pair`] when the statistics are wider than the data
/// (see `arch::ClipCompute`), so the two halves' iteration chains overlap. `scratch` holds
/// `3 * n + 2 + net_len(n)` vectors.
#[cfg_attr(not(target_family = "wasm"), inline(always))]
#[cfg_attr(target_family = "wasm", inline(never))]
pub(crate) fn clip_block<S: SortVec, C: FVector + SortVec<Token = S::Token>>(
    job: &Job,
    plan: &ClipPlan,
    blk: &Blk<S>,
    scratch: &mut [C],
) {
    debug_assert!(S::L % C::L == 0);
    let n = job.n;
    let t = blk.m.token();
    let groups = S::L / C::L;
    let (cb, rest) = scratch[..3 * n + 2 + crate::net::net_len(n)].split_at_mut(n);
    let (d, p) = rest.split_at_mut(crate::net::net_len(n));
    let mut val = [0f64; MAXL];
    let mut nlow = [0f64; MAXL];
    let mut nhigh = [0f64; MAXL];
    let mut vlo = [0f64; MAXL];
    let mut vhi = [0f64; MAXL];
    for g in 0..groups {
        for (x, v) in cb.iter_mut().zip(blk.buf) {
            *x = load_group::<S, C>(v, g);
        }
        let cb: &[C] = cb;
        let cr = Rows::of(cb);
        let mut ms_vals: Option<[f64; MAXL]> = None;
        let m: C = load_group::<S, C>(&blk.m, g);
        let uniform = !m.lt(sp::<C>(t, n as f64)).any();
        let (lo, hi) = match plan.rej {
            Rejection::None => (sp::<C>(t, 0.0), m),
            Rejection::Sigma { low, high, max_iters, center, spread, convention } => {
                sigma(cb, d, p, m, uniform, low, high, max_iters, center, spread, convention, &job.net_bitonic)
            }
            Rejection::Winsorized { low, high, max_iters, cutoff, init, convention } => {
                winsorized(cb, m, low, high, max_iters, cutoff, init, convention)
            }
            Rejection::MedianSigma { low, high } => {
                let ms = lanes_usize(blk.m);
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
                (C::load(t, &la), C::load(t, &ha))
            }
            Rejection::Percentile { low, high } => percentile(cb, m, low, high),
        };
        // ---- combine
        let zero = sp::<C>(t, 0.0);
        let cnt = hi.sub(lo);
        let mut res = [0f64; MAXL];
        match plan.combine {
            Combine::Mean | Combine::Sum if plan.weights.is_none() => {
                let s = sum_range(cb, lo, hi);
                let r = if plan.combine == Combine::Mean { s.div(cnt) } else { s };
                lanes_f64(r, &mut res);
            }
            Combine::Median => {
                let r = median_range(cr, lo, hi);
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
        let tl = C::select(nonempty, rank(cr, lo), sp::<C>(t, f64::INFINITY));
        let th = C::select(nonempty, rank(cr, hi.sub(sp::<C>(t, 1.0))), sp::<C>(t, f64::NEG_INFINITY));
        let empty = nonempty.bits() ^ ((1u64 << C::L) - 1);
        if empty != 0 && ms_vals.is_none() {
            for (i, r) in res.iter_mut().enumerate().take(C::L) {
                if (empty >> i) & 1 == 1 {
                    *r = f64::NAN;
                }
            }
        }
        let o = g * C::L;
        store_lanes(tl, &mut vlo[o..]);
        store_lanes(th, &mut vhi[o..]);
        store_lanes(lo, &mut nlow[o..]);
        store_lanes(m.sub(hi.min(m)), &mut nhigh[o..]);
        val[o..o + C::L].copy_from_slice(&res[..C::L]);
        if let Some(w) = &plan.weights {
            // weighted mean of the kept values, rescanning the unsorted stack
            let mut sw = zero;
            let mut swx = zero;
            for (k, &v) in blk.raw[..n].iter().enumerate() {
                let x: C = load_raw_group::<S, C>(v, g, job);
                let keep = x.lt(tl).or(x.gt(th)).or(x.nan_mask()).not();
                let wk = sp::<C>(t, w[k]);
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
    blk.outs[0].put(blk.p, &val, lanes);
    if blk.outs.len() > 1 {
        blk.outs[1].put(blk.p, &nlow, lanes);
    }
    if blk.outs.len() > 2 {
        blk.outs[2].put(blk.p, &nhigh, lanes);
    }
    if plan.has_mask {
        let mut xs = [0f64; MAXL];
        let mut rej = [false; MAXL];
        for (&x, row) in blk.raw[..n].iter().zip(blk.mask) {
            let miss = miss_mask(x, job.missing).bits();
            lanes_f64(x, &mut xs);
            for i in 0..lanes {
                rej[i] = (miss >> i) & 1 == 1 || !(xs[i] >= vlo[i] && xs[i] <= vhi[i]);
            }
            row.put_mask(blk.p, &rej[..lanes]);
        }
    }
}

#[cfg(test)]
mod sn_tests {
    use super::*;

    /// The direct merge the binary search replaces.
    fn sn_merge(x: &[f64]) -> f64 {
        let c = x.len();
        if c < 2 {
            return 0.0;
        }
        let mut meds = Vec::with_capacity(c);
        let k = c / 2;
        for i in 0..c {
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
        meds.sort_by(|a, b| a.partial_cmp(b).unwrap());
        meds[c.div_ceil(2) - 1]
    }

    #[test]
    #[cfg_attr(miri, ignore = "exhaustive safe-code checks: hours under Miri")]
    fn binary_search_sn_matches_merge() {
        let mut s = 99u64;
        for c in 0..300usize {
            for ties in [false, true] {
                let mut x: Vec<f64> = (0..c)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        if ties {
                            (s % 5) as f64
                        } else {
                            (s % 100_000) as f64 * 0.37 - 1000.0
                        }
                    })
                    .collect();
                x.sort_by(|a, b| a.partial_cmp(b).unwrap());
                assert_eq!(sn(&x), sn_merge(&x), "c={c} ties={ties}");
                if c <= 40 {
                    for i in 0..c {
                        let mut d: Vec<f64> = x.iter().map(|&y| (y - x[i]).abs()).collect();
                        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        for k in 0..c {
                            assert_eq!(kth_distance(&x, i, k), d[k], "c={c} i={i} k={k}");
                        }
                    }
                }
            }
        }
    }

    /// Brute-force Sn under the same rule: `inf - inf` counts as `+inf`, the self-distance 0.
    fn sn_brute(x: &[f64]) -> f64 {
        let c = x.len();
        if c < 2 {
            return 0.0;
        }
        let k = c / 2;
        let mut meds: Vec<f64> = (0..c)
            .map(|i| {
                let mut d: Vec<f64> = (0..c)
                    .map(|j| {
                        let v = (x[j] - x[i]).abs();
                        if j == i {
                            0.0
                        } else if v.is_nan() {
                            f64::INFINITY
                        } else {
                            v
                        }
                    })
                    .collect();
                d.sort_by(|a, b| a.partial_cmp(b).unwrap());
                d[k]
            })
            .collect();
        meds.sort_by(|a, b| a.partial_cmp(b).unwrap());
        meds[c.div_ceil(2) - 1]
    }

    #[test]
    #[cfg_attr(miri, ignore = "exhaustive safe-code checks: hours under Miri")]
    fn sn_with_infinities_is_never_negative_or_nan() {
        let (inf, ninf) = (f64::INFINITY, f64::NEG_INFINITY);
        // the cases that gave -inf: equal infinities
        assert_eq!(sn(&[1.0, inf, inf]), inf);
        assert_eq!(sn(&[ninf, ninf]), inf);
        assert_eq!(sn(&[0.3, 1.0, 2.0, inf, inf, inf, inf]), inf);
        // a minority of infinities leaves the finite scale
        assert_eq!(sn(&[1.0, 2.0, 3.0, 4.0, 5.0, inf, inf]), sn_brute(&[1.0, 2.0, 3.0, 4.0, 5.0, inf, inf]));
        assert!(sn(&[1.0, 2.0, 3.0, 4.0, 5.0, inf, inf]).is_finite());
        let mut s = 7u64;
        for c in 0..60usize {
            for _ in 0..20 {
                let mut x: Vec<f64> = (0..c)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        match s % 7 {
                            0 => inf,
                            1 => ninf,
                            v => (v % 3) as f64,
                        }
                    })
                    .collect();
                x.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let v = sn(&x);
                assert!(v >= 0.0, "{x:?}: {v}");
                assert_eq!(v, sn_brute(&x), "{x:?}");
            }
        }
    }
}
