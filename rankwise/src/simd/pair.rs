//! Two vectors run as one, lane by lane.
//!
//! Clipping computes its statistics in a dtype wider than the sort dtype (f32 data, f64
//! statistics), so a block's lanes split into halves. Each rejection iteration is a chain of
//! dependent gathers, divisions and compares; running both halves through one instruction
//! stream gives the core two independent chains instead of one after the other.

use super::{FVector, Lanes, Mask, Rows, Vector};

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Pair<V>(pub V, pub V);

// SAFETY: `repr(C)` lays the two `V`s out back to back with no padding between or after them
// (a type's size is a multiple of its alignment), so a `Pair` is `2 * V::L` consecutive `E`s,
// lane 0 first, and every bit pattern of them is valid because it is for each `V`.
unsafe impl<V: Lanes> Lanes for Pair<V> {
    type E = V::E;
    const L: usize = 2 * V::L;
}

pub(crate) struct PairM<V: Vector>(pub V::M, pub V::M);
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
    type M = PairM<V>;
    type Token = V::Token;
    const UNROLL: usize = 0;
    #[inline(always)]
    fn token(self) -> V::Token {
        self.0.token()
    }
    #[inline(always)]
    fn splat(t: V::Token, x: V::E) -> Self {
        Pair(V::splat(t, x), V::splat(t, x))
    }
    #[inline(always)]
    fn load(t: V::Token, s: &[V::E]) -> Self {
        Pair(V::load(t, s), V::load(t, &s[V::L..]))
    }
    #[inline(always)]
    fn store(self, s: &mut [V::E]) {
        self.0.store(s);
        self.1.store(&mut s[V::L..]);
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        both!(self, o, min)
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        both!(self, o, max)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        both!(self, o, add)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        both!(self, o, sub)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        both!(self, o, mul)
    }
    #[inline(always)]
    fn eq(self, o: Self) -> PairM<V> {
        both_m!(self, o, eq)
    }
    #[inline(always)]
    fn lt(self, o: Self) -> PairM<V> {
        both_m!(self, o, lt)
    }
    #[inline(always)]
    fn gt(self, o: Self) -> PairM<V> {
        both_m!(self, o, gt)
    }
    #[inline(always)]
    fn select(m: PairM<V>, a: Self, b: Self) -> Self {
        Pair(V::select(m.0, a.0, b.0), V::select(m.1, a.1, b.1))
    }
    #[inline(always)]
    fn nan_mask(self) -> PairM<V> {
        PairM(self.0.nan_mask(), self.1.nan_mask())
    }
    #[inline(always)]
    fn nonfinite_mask(self) -> PairM<V> {
        PairM(self.0.nonfinite_mask(), self.1.nonfinite_mask())
    }
    #[inline(always)]
    fn mask_none(t: V::Token) -> PairM<V> {
        PairM(V::mask_none(t), V::mask_none(t))
    }
    #[inline(always)]
    fn gather_rows(rows: Rows<'_, V::E>, idx: Self) -> Self {
        // The second half's lanes start `V::L` elements into each row.
        let (a, b) = rows.split_lanes(V::L);
        Pair(V::gather_rows(a, idx.0), V::gather_rows(b, idx.1))
    }
}

impl<V: FVector> FVector for Pair<V> {
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        both!(self, o, div)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Pair(self.0.sqrt(), self.1.sqrt())
    }
    #[inline(always)]
    fn abs(self) -> Self {
        Pair(self.0.abs(), self.1.abs())
    }
    #[inline(always)]
    fn add_masked(self, m: PairM<V>, x: Self) -> Self {
        Pair(self.0.add_masked(m.0, x.0), self.1.add_masked(m.1, x.1))
    }
    #[inline(always)]
    fn trunc_rank(self) -> Self {
        Pair(self.0.trunc_rank(), self.1.trunc_rank())
    }
}
