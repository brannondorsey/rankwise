//! Two vectors run as one, lane by lane.
//!
//! Clipping computes its statistics in a dtype wider than the sort dtype (f32 data, f64
//! statistics), so a block's lanes split into halves. Each rejection iteration is a chain of
//! dependent gathers, divisions and compares; running both halves through one instruction
//! stream gives the core two independent chains instead of one after the other.

use super::{FVector, Mask, Vector};

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Pair<V>(pub V, pub V);

pub struct PairM<V: Vector>(pub V::M, pub V::M);
impl<V: Vector> Clone for PairM<V> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<V: Vector> Copy for PairM<V> {}

impl<V: Vector> Mask for PairM<V> {
    #[inline(always)]
    fn and(self, o: Self) -> Self {
        PairM(self.0.and(o.0), self.1.and(o.1))
    }
    #[inline(always)]
    fn or(self, o: Self) -> Self {
        PairM(self.0.or(o.0), self.1.or(o.1))
    }
    #[inline(always)]
    fn andnot(self, o: Self) -> Self {
        PairM(self.0.andnot(o.0), self.1.andnot(o.1))
    }
    #[inline(always)]
    fn not(self) -> Self {
        PairM(self.0.not(), self.1.not())
    }
    #[inline(always)]
    fn any(self) -> bool {
        self.0.or(self.1).any()
    }
    #[inline(always)]
    fn bits(self) -> u64 {
        self.0.bits() | (self.1.bits() << V::L)
    }
}

macro_rules! both {
    ($a:expr, $b:expr, $f:ident) => {
        Pair($a.0.$f($b.0), $a.1.$f($b.1))
    };
}
macro_rules! both_m {
    ($a:expr, $b:expr, $f:ident) => {
        PairM($a.0.$f($b.0), $a.1.$f($b.1))
    };
}

impl<V: Vector> Vector for Pair<V> {
    type E = V::E;
    type M = PairM<V>;
    const L: usize = 2 * V::L;
    const UNROLL: usize = 0;
    #[inline(always)]
    unsafe fn splat(x: V::E) -> Self {
        Pair(V::splat(x), V::splat(x))
    }
    #[inline(always)]
    unsafe fn load(p: *const V::E) -> Self {
        Pair(V::load(p), V::load(p.add(V::L)))
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut V::E) {
        self.0.store(p);
        self.1.store(p.add(V::L));
    }
    #[inline(always)]
    unsafe fn min(self, o: Self) -> Self {
        both!(self, o, min)
    }
    #[inline(always)]
    unsafe fn max(self, o: Self) -> Self {
        both!(self, o, max)
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        both!(self, o, add)
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        both!(self, o, sub)
    }
    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self {
        both!(self, o, mul)
    }
    #[inline(always)]
    unsafe fn eq(self, o: Self) -> PairM<V> {
        both_m!(self, o, eq)
    }
    #[inline(always)]
    unsafe fn lt(self, o: Self) -> PairM<V> {
        both_m!(self, o, lt)
    }
    #[inline(always)]
    unsafe fn gt(self, o: Self) -> PairM<V> {
        both_m!(self, o, gt)
    }
    #[inline(always)]
    unsafe fn select(m: PairM<V>, a: Self, b: Self) -> Self {
        Pair(V::select(m.0, a.0, b.0), V::select(m.1, a.1, b.1))
    }
    #[inline(always)]
    unsafe fn nan_mask(self) -> PairM<V> {
        PairM(self.0.nan_mask(), self.1.nan_mask())
    }
    #[inline(always)]
    unsafe fn nonfinite_mask(self) -> PairM<V> {
        PairM(self.0.nonfinite_mask(), self.1.nonfinite_mask())
    }
    #[inline(always)]
    unsafe fn mask_none() -> PairM<V> {
        PairM(V::mask_none(), V::mask_none())
    }
    #[inline(always)]
    unsafe fn gather_rank_in(base: *const V::E, idx: Self, stride: usize) -> Self {
        Pair(V::gather_rank_in(base, idx.0, stride), V::gather_rank_in(base.add(V::L), idx.1, stride))
    }
}

impl<V: FVector> FVector for Pair<V> {
    #[inline(always)]
    unsafe fn div(self, o: Self) -> Self {
        both!(self, o, div)
    }
    #[inline(always)]
    unsafe fn sqrt(self) -> Self {
        Pair(self.0.sqrt(), self.1.sqrt())
    }
    #[inline(always)]
    unsafe fn abs(self) -> Self {
        Pair(self.0.abs(), self.1.abs())
    }
    #[inline(always)]
    unsafe fn add_masked(self, m: PairM<V>, x: Self) -> Self {
        Pair(self.0.add_masked(m.0, x.0), self.1.add_masked(m.1, x.1))
    }
    #[inline(always)]
    unsafe fn trunc_rank(self) -> Self {
        Pair(self.0.trunc_rank(), self.1.trunc_rank())
    }
}
