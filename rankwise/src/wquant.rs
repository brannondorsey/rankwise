//! Weighted quantiles: NumPy's `method="inverted_cdf"` with `weights=`.
//!
//! Weights belong to frames, so frame identity has to ride through the network: every value
//! carries its frame index, and compare-exchanges order `(value, index)` pairs, which is a
//! stable sort (ties in frame order) whatever network runs, so every ISA sums the weights in
//! the same order. NumPy then needs, per pixel, the cumulative weights in sorted order (summed
//! one by one in float64), divided by their total and cast to the dtype of `q`; the quantile
//! is the first value whose normalized cumulative weight reaches `q`. Missing values (NaN or
//! `nodata`, omitted) carry index `k + n`, so they sort after every valid value (a real +inf
//! included) and weigh nothing: their cumulative weights repeat the last valid one.
//!
//! Safe code throughout: the block, its index payload and the cumulative sums are slices, and
//! weights come from the job (one per frame) or from the staging tile (a weight map).

use crate::engine::{at, fill_value, lanes_usize, miss_mask, Job, Kern, MAXL};
use crate::rows::OutRow;
use crate::simd::{Element, FVector, Vector};
use std::sync::atomic::Ordering;

/// Where a block's weights come from.
pub(crate) enum Weights<'a> {
    /// One weight per frame.
    Frames(&'a [f64]),
    /// A weight map staged as float64: frame `k`'s weight for lane `i` of the block is
    /// `tile[k * ts + off + i]`.
    Map { tile: &'a [f64], ts: usize, off: usize },
}

/// One weighted block: the block after missing values became +inf (`net_len(n)` vectors, sorted
/// here in place), the values as loaded, each lane's count of valid values and where to write.
pub(crate) struct WBlk<'a, S: Vector> {
    pub buf: &'a mut [S],
    pub raw: &'a [S],
    pub m: S,
    pub any_missing: bool,
    pub lanes: usize,
    pub p: usize,
    pub outs: &'a [OutRow<'a>],
    pub w: Weights<'a>,
}

/// Scratch a weighted block needs: the index payload (`net_len(n)` vectors) and every lane's
/// cumulative weights (`n * L`, rank-major).
pub(crate) struct Scratch<S: Vector> {
    ix: Vec<S>,
    cs: Vec<f64>,
    /// Per quantile: search thresholds, their counts, and the values written.
    thr: Vec<[f64; MAXL]>,
    cnt: Vec<[f64; MAXL]>,
    vals: Vec<[f64; MAXL]>,
}

impl<S: Vector> Scratch<S> {
    pub fn new(t: S::Token, n: usize, nq: usize) -> Self {
        Scratch {
            ix: vec![S::splat(t, S::E::ZERO); crate::net::net_len(n)],
            cs: vec![0.0; n * S::L],
            thr: vec![[0.0; MAXL]; nq],
            cnt: vec![[0.0; MAXL]; nq],
            vals: vec![[0.0; MAXL]; nq],
        }
    }
}

/// Sort one block with frame indices, then find every lane's weighted quantiles and write them.
#[inline(always)]
pub(crate) fn block<S: Vector, C: FVector<E = f64, Token = S::Token>>(
    t: S::Token,
    job: &Job,
    wb: WBlk<'_, S>,
    sc: &mut Scratch<S>,
) {
    let Kern::WQuantile { qs, f32cmp, omit } = &job.kern else { unreachable!() };
    let (omit, f32cmp) = (*omit, *f32cmp);
    let n = job.n;
    let l = S::L;
    let WBlk { buf, raw, m, any_missing, lanes: nl, p, outs, w } = wb;
    let ms = lanes_usize(m);
    let net = job.net_pairs.as_ref().expect("weighted jobs plan a pair network");

    // Missing values of an omitted slice sort after everything (index k + n).
    for (k, ix) in sc.ix[..n].iter_mut().enumerate() {
        let kv = S::splat(t, S::E::from_usize(k));
        *ix = if omit && any_missing {
            S::select(miss_mask(raw[k], job.missing), S::splat(t, S::E::from_usize(k + n)), kv)
        } else {
            kv
        };
    }
    crate::net::apply_pairs(buf, &mut sc.ix, net);

    // Cumulative weights in sorted order, one by one in float64 (np.cumsum). Rank-major with
    // the lanes innermost, so the lanes' add chains run side by side. Frame `id`'s weight in
    // lane `i` is `$weight`; a missing value (`id >= n`) weighs nothing. One loop per kind of
    // weights, so the per-value work is a load and an add.
    let mut run = [0f64; MAXL];
    let mut ids = [S::E::ZERO; MAXL];
    macro_rules! cumsum {
        (|$id:ident, $i:ident| $weight:expr) => {
            for (row, ixv) in sc.cs.chunks_exact_mut(l).zip(&sc.ix[..n]) {
                // Whole-vector load, then lanes from a plain store: the network's last
                // (masked) stores to `ix` cannot forward to lane-sized loads.
                ixv.store(&mut ids);
                // Each sum goes to its row as it is made (no copy of `run` afterwards), so the
                // sums stay in registers: through memory, 8 lanes (AVX2) were latency-bound.
                let lanes = run[..l].iter_mut().zip(row.iter_mut()).enumerate().zip(&ids[..l]);
                for (($i, (r, out)), x) in lanes {
                    let $id = x.whole_to_usize();
                    *r += if $id < n { $weight } else { 0.0 };
                    *out = *r;
                }
            }
        };
    }
    match w {
        Weights::Frames(f) => {
            // n long, so `f[id]` with id < n needs no check
            let f = &f[..n];
            cumsum!(|id, _i| f[id])
        }
        Weights::Map { tile, ts, off } => {
            // `get`: no panic path in the loop; every index is in range (tile rows are `ts`
            // long and hold the block)
            let rows = &tile[off..];
            cumsum!(|id, i| rows.get(id * ts + i).copied().unwrap_or(0.0))
        }
    }
    // Per lane: what to write when there is no answer, else the search thresholds. No
    // cumulative weight below q·total·(1 - 2^-20) can reach q once divided by the total and
    // cast (each rounds by at most 2^-24 relative), so the first one at or above it is where
    // the exact search starts. Subnormals round by more: when q is below the comparison
    // dtype's smallest normal (the quotient near q may be subnormal) or the product is
    // subnormal, start from 0.
    let min_normal = if f32cmp { f32::MIN_POSITIVE as f64 } else { f64::MIN_POSITIVE };
    sc.thr.iter_mut().for_each(|t| *t = [0f64; MAXL]);
    let mut status = [0u8; MAXL]; // 0 search, 1 fill, 2 NaN
    for lane in 0..nl {
        let total = run[lane];
        status[lane] = if omit && ms[lane] == 0 {
            // np.nanquantile: an all-NaN slice gives NaN before any weight is looked at.
            1
        } else if !(total.is_finite() && total > 0.0) {
            // NumPy raises "Weights included NaN, inf or were all zero." when
            // cdf[-1] / cdf[-1] is NaN, before it looks at NaN data.
            job.bad_weights.store(true, Ordering::Relaxed);
            2
        } else if !omit && ms[lane] < n {
            2
        } else {
            0
        };
        if status[lane] == 0 {
            for (thr, &q) in sc.thr.iter_mut().zip(qs) {
                let x = q * total * (1.0 - 1.0 / 1048576.0);
                thr[lane] = if q < min_normal || x < f64::MIN_POSITIVE { 0.0 } else { x };
            }
        }
    }
    // First rank at or above each threshold: cumulative weights never decrease, so it is the
    // count of those below, counted for C::L lanes at a time.
    let (one, zero) = (C::splat(t, 1.0), C::splat(t, 0.0));
    let groups = l / C::L;
    for (thr, cnt) in sc.thr.iter().zip(sc.cnt.iter_mut()) {
        let parts = thr[..l].chunks_exact(C::L).zip(cnt[..l].chunks_exact_mut(C::L));
        for (g, (th, cn)) in parts.enumerate() {
            let th = C::load(t, th);
            let mut c = zero;
            // lanes g·C::L.. of every rank: every `groups`-th chunk of C::L from chunk g
            for x in sc.cs.chunks_exact(C::L).skip(g).step_by(groups) {
                c = c.add(C::select(C::load(t, x).lt(th), one, zero));
            }
            c.store(cn);
        }
    }
    let cs = &sc.cs;
    let at_cs = |k: usize, lane: usize| cs.get(k * l + lane).copied().unwrap_or(f64::INFINITY);
    for lane in 0..nl {
        match status[lane] {
            1 => {
                for (v, o) in sc.vals.iter_mut().zip(outs) {
                    v[lane] = fill_value(job, o.dtype());
                }
            }
            2 => sc.vals.iter_mut().for_each(|v| v[lane] = f64::NAN),
            _ => {
                let total = run[lane];
                let count = if omit { ms[lane] } else { n };
                // cdf[k] = cs[k] / total cast to q's dtype, zeros replaced by -1: it never
                // decreases, so np.searchsorted(cdf, q, side="left") is the first k reaching q.
                let reached = |x: f64, q: f64| -> bool {
                    let r = x / total;
                    let r = if f32cmp { (r as f32) as f64 } else { r };
                    let r = if r == 0.0 { -1.0 } else { r };
                    r >= q
                };
                for ((v, cnt), &q) in sc.vals.iter_mut().zip(&sc.cnt).zip(qs) {
                    let mut k = cnt[lane] as usize;
                    while k < n {
                        let x = at_cs(k, lane);
                        if reached(x, q) {
                            break;
                        }
                        k += 1;
                        while k < n && at_cs(k, lane) == x {
                            k += 1; // equal sums (zero weights) reach q together
                        }
                    }
                    v[lane] = at(buf, k.min(count - 1), lane).to_f64();
                }
            }
        }
    }
    for (v, o) in sc.vals.iter().zip(outs) {
        o.put(p, v, nl);
    }
}
