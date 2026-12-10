//! x86-64 AVX2: 8 f32, 4 f64 or 16 u16 lanes per 256-bit register.

use super::{value_intrinsics, vector_type, FVector, Mask, Rows, Vector};
use core::arch::x86_64::*;

/// Proof that this CPU supports AVX2: [`Avx2::detect`] checks at run time, and
/// [`Avx2::enabled`] is callable without `unsafe` only from code compiled with AVX2.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Avx2(());

impl Avx2 {
    pub fn detect() -> Option<Self> {
        std::arch::is_x86_feature_detected!("avx2").then_some(Avx2(()))
    }
    #[target_feature(enable = "avx2")]
    #[allow(dead_code)]
    pub fn enabled() -> Self {
        Avx2(())
    }
}

// SAFETY: every intrinsic below is part of AVX2 or of a feature it implies (AVX, SSE4.1 and
// earlier).
value_intrinsics! { unsafe Avx2;
    fn and_ps(a: __m256, b: __m256) -> __m256 = _mm256_and_ps;
    fn or_ps(a: __m256, b: __m256) -> __m256 = _mm256_or_ps;
    fn andnot_ps(a: __m256, b: __m256) -> __m256 = _mm256_andnot_ps;
    fn xor_ps(a: __m256, b: __m256) -> __m256 = _mm256_xor_ps;
    fn movemask_ps(a: __m256) -> i32 = _mm256_movemask_ps;
    fn set1_ps(x: f32) -> __m256 = _mm256_set1_ps;
    fn setzero_ps() -> __m256 = _mm256_setzero_ps;
    fn min_ps(a: __m256, b: __m256) -> __m256 = _mm256_min_ps;
    fn max_ps(a: __m256, b: __m256) -> __m256 = _mm256_max_ps;
    fn add_ps(a: __m256, b: __m256) -> __m256 = _mm256_add_ps;
    fn sub_ps(a: __m256, b: __m256) -> __m256 = _mm256_sub_ps;
    fn mul_ps(a: __m256, b: __m256) -> __m256 = _mm256_mul_ps;
    fn div_ps(a: __m256, b: __m256) -> __m256 = _mm256_div_ps;
    fn sqrt_ps(a: __m256) -> __m256 = _mm256_sqrt_ps;
    fn cmp_eq_ps(a: __m256, b: __m256) -> __m256 = _mm256_cmp_ps::<_CMP_EQ_OQ>;
    fn cmp_lt_ps(a: __m256, b: __m256) -> __m256 = _mm256_cmp_ps::<_CMP_LT_OQ>;
    fn cmp_gt_ps(a: __m256, b: __m256) -> __m256 = _mm256_cmp_ps::<_CMP_GT_OQ>;
    fn cmp_unord_ps(a: __m256, b: __m256) -> __m256 = _mm256_cmp_ps::<_CMP_UNORD_Q>;
    fn cmp_nlt_ps(a: __m256, b: __m256) -> __m256 = _mm256_cmp_ps::<_CMP_NLT_UQ>;
    fn blendv_ps(a: __m256, b: __m256, m: __m256) -> __m256 = _mm256_blendv_ps;
    fn round_zero_ps(a: __m256) -> __m256 = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>;
    fn cvttps_epi32(a: __m256) -> __m256i = _mm256_cvttps_epi32;

    fn and_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_and_pd;
    fn or_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_or_pd;
    fn andnot_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_andnot_pd;
    fn xor_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_xor_pd;
    fn movemask_pd(a: __m256d) -> i32 = _mm256_movemask_pd;
    fn set1_pd(x: f64) -> __m256d = _mm256_set1_pd;
    fn setzero_pd() -> __m256d = _mm256_setzero_pd;
    fn min_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_min_pd;
    fn max_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_max_pd;
    fn add_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_add_pd;
    fn sub_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_sub_pd;
    fn mul_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_mul_pd;
    fn div_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_div_pd;
    fn sqrt_pd(a: __m256d) -> __m256d = _mm256_sqrt_pd;
    fn cmp_eq_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_cmp_pd::<_CMP_EQ_OQ>;
    fn cmp_lt_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_cmp_pd::<_CMP_LT_OQ>;
    fn cmp_gt_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_cmp_pd::<_CMP_GT_OQ>;
    fn cmp_unord_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_cmp_pd::<_CMP_UNORD_Q>;
    fn cmp_nlt_pd(a: __m256d, b: __m256d) -> __m256d = _mm256_cmp_pd::<_CMP_NLT_UQ>;
    fn blendv_pd(a: __m256d, b: __m256d, m: __m256d) -> __m256d = _mm256_blendv_pd;
    fn round_zero_pd(a: __m256d) -> __m256d = _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>;
    fn cvttpd_epi32(a: __m256d) -> __m128i = _mm256_cvttpd_epi32;
    fn set1_epi32_128(x: i32) -> __m128i = _mm_set1_epi32;
    fn setr_epi32_128(a: i32, b: i32, c: i32, d: i32) -> __m128i = _mm_setr_epi32;
    fn mullo_epi32_128(a: __m128i, b: __m128i) -> __m128i = _mm_mullo_epi32;
    fn add_epi32_128(a: __m128i, b: __m128i) -> __m128i = _mm_add_epi32;
    fn castsi256_ps(a: __m256i) -> __m256 = _mm256_castsi256_ps;
    fn castsi256_pd(a: __m256i) -> __m256d = _mm256_castsi256_pd;

    fn and_si256(a: __m256i, b: __m256i) -> __m256i = _mm256_and_si256;
    fn or_si256(a: __m256i, b: __m256i) -> __m256i = _mm256_or_si256;
    fn andnot_si256(a: __m256i, b: __m256i) -> __m256i = _mm256_andnot_si256;
    fn xor_si256(a: __m256i, b: __m256i) -> __m256i = _mm256_xor_si256;
    fn movemask_epi8(a: __m256i) -> i32 = _mm256_movemask_epi8;
    fn set1_epi16(x: i16) -> __m256i = _mm256_set1_epi16;
    fn set1_epi32(x: i32) -> __m256i = _mm256_set1_epi32;
    fn mullo_epi32(a: __m256i, b: __m256i) -> __m256i = _mm256_mullo_epi32;
    fn setr_epi32(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32) -> __m256i = _mm256_setr_epi32;
    fn add_epi32(a: __m256i, b: __m256i) -> __m256i = _mm256_add_epi32;
    fn setzero_si256() -> __m256i = _mm256_setzero_si256;
    fn min_epu16(a: __m256i, b: __m256i) -> __m256i = _mm256_min_epu16;
    fn max_epu16(a: __m256i, b: __m256i) -> __m256i = _mm256_max_epu16;
    fn add_epi16(a: __m256i, b: __m256i) -> __m256i = _mm256_add_epi16;
    fn sub_epi16(a: __m256i, b: __m256i) -> __m256i = _mm256_sub_epi16;
    fn mullo_epi16(a: __m256i, b: __m256i) -> __m256i = _mm256_mullo_epi16;
    fn cmpeq_epi16(a: __m256i, b: __m256i) -> __m256i = _mm256_cmpeq_epi16;
    fn blendv_epi8(a: __m256i, b: __m256i, m: __m256i) -> __m256i = _mm256_blendv_epi8;
}

#[derive(Clone, Copy)]
pub(crate) struct M32(__m256, Avx2);
#[derive(Clone, Copy)]
pub(crate) struct M64(__m256d, Avx2);
#[derive(Clone, Copy)]
pub(crate) struct M16(__m256i, Avx2);

impl Mask for M32 {
    #[inline(always)]
    fn and(self, o: Self) -> Self {
        M32(and_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn or(self, o: Self) -> Self {
        M32(or_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn andnot(self, o: Self) -> Self {
        M32(andnot_ps(self.1, o.0, self.0), self.1)
    }
    #[inline(always)]
    fn not(self) -> Self {
        let t = self.1;
        M32(xor_ps(t, self.0, castsi256_ps(t, set1_epi32(t, -1))), t)
    }
    #[inline(always)]
    fn any(self) -> bool {
        movemask_ps(self.1, self.0) != 0
    }
    #[inline(always)]
    fn bits(self) -> u64 {
        movemask_ps(self.1, self.0) as u32 as u64
    }
}
impl Mask for M64 {
    #[inline(always)]
    fn and(self, o: Self) -> Self {
        M64(and_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn or(self, o: Self) -> Self {
        M64(or_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn andnot(self, o: Self) -> Self {
        M64(andnot_pd(self.1, o.0, self.0), self.1)
    }
    #[inline(always)]
    fn not(self) -> Self {
        let t = self.1;
        M64(xor_pd(t, self.0, castsi256_pd(t, set1_epi32(t, -1))), t)
    }
    #[inline(always)]
    fn any(self) -> bool {
        movemask_pd(self.1, self.0) != 0
    }
    #[inline(always)]
    fn bits(self) -> u64 {
        movemask_pd(self.1, self.0) as u32 as u64
    }
}
impl Mask for M16 {
    #[inline(always)]
    fn and(self, o: Self) -> Self {
        M16(and_si256(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn or(self, o: Self) -> Self {
        M16(or_si256(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn andnot(self, o: Self) -> Self {
        M16(andnot_si256(self.1, o.0, self.0), self.1)
    }
    #[inline(always)]
    fn not(self) -> Self {
        let t = self.1;
        M16(xor_si256(t, self.0, set1_epi32(t, -1)), t)
    }
    #[inline(always)]
    fn any(self) -> bool {
        movemask_epi8(self.1, self.0) != 0
    }
    #[inline(always)]
    fn bits(self) -> u64 {
        let m = movemask_epi8(self.1, self.0) as u32;
        let mut b = 0u64;
        for i in 0..16 {
            b |= (((m >> (2 * i)) & 1) as u64) << i;
        }
        b
    }
}

vector_type!(F32x8(__m256, Avx2): [f32; 8]);
vector_type!(F64x4(__m256d, Avx2): [f64; 4]);
vector_type!(U16x16(__m256i, Avx2): [u16; 16]);

impl Vector for F32x8 {
    type M = M32;
    type Token = Avx2;
    const UNROLL: usize = 16;
    #[inline(always)]
    fn token(self) -> Avx2 {
        self.1
    }
    #[inline(always)]
    fn splat(t: Avx2, x: f32) -> Self {
        F32x8(set1_ps(t, x), t)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        F32x8(min_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        F32x8(max_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        F32x8(add_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        F32x8(sub_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        F32x8(mul_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn eq(self, o: Self) -> M32 {
        M32(cmp_eq_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn lt(self, o: Self) -> M32 {
        M32(cmp_lt_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn gt(self, o: Self) -> M32 {
        M32(cmp_gt_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn select(m: M32, a: Self, b: Self) -> Self {
        F32x8(blendv_ps(a.1, b.0, a.0, m.0), a.1)
    }
    #[inline(always)]
    fn nan_mask(self) -> M32 {
        M32(cmp_unord_ps(self.1, self.0, self.0), self.1)
    }
    #[inline(always)]
    fn nonfinite_mask(self) -> M32 {
        let a = self.abs();
        M32(cmp_nlt_ps(self.1, a.0, set1_ps(self.1, f32::INFINITY)), self.1)
    }
    #[inline(always)]
    fn mask_none(t: Avx2) -> M32 {
        M32(setzero_ps(t), t)
    }
    #[inline(always)]
    fn gather_rows(rows: Rows<'_, f32>, idx: Self) -> Self {
        let t = idx.1;
        assert!(rows.lanes() >= 8, "rows narrower than the vector");
        let (e, last, stride) = (rows.elems(), rows.last(), rows.stride());
        let base = e.as_ptr().wrapping_add(rows.offset());
        // Clamp into [0, last] (max_ps returns its second operand for a NaN rank), truncate.
        let r = min_ps(t, max_ps(t, idx.0, setzero_ps(t)), set1_ps(t, last as f32));
        let row = mullo_epi32(t, cvttps_epi32(t, r), set1_epi32(t, stride as i32));
        let ix = add_epi32(t, row, setr_epi32(t, 0, 1, 2, 3, 4, 5, 6, 7));
        // SAFETY: lane i reads e[offset + r * stride + i] with 0 <= r <= last and i < 8 <= lanes,
        // which `Rows` keeps below e.len() <= 2^24 (so the i32 arithmetic is exact): in
        // bounds. The token proves AVX2.
        F32x8(unsafe { _mm256_i32gather_ps::<4>(base, ix) }, t)
    }
}
impl FVector for F32x8 {
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        F32x8(div_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        F32x8(sqrt_ps(self.1, self.0), self.1)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        F32x8(andnot_ps(self.1, set1_ps(self.1, -0.0), self.0), self.1)
    }
    #[inline(always)]
    fn trunc_rank(self) -> Self {
        F32x8(round_zero_ps(self.1, self.0), self.1)
    }
}

impl Vector for F64x4 {
    type M = M64;
    type Token = Avx2;
    const UNROLL: usize = 16;
    #[inline(always)]
    fn token(self) -> Avx2 {
        self.1
    }
    #[inline(always)]
    fn splat(t: Avx2, x: f64) -> Self {
        F64x4(set1_pd(t, x), t)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        F64x4(min_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        F64x4(max_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        F64x4(add_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        F64x4(sub_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        F64x4(mul_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn eq(self, o: Self) -> M64 {
        M64(cmp_eq_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn lt(self, o: Self) -> M64 {
        M64(cmp_lt_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn gt(self, o: Self) -> M64 {
        M64(cmp_gt_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn select(m: M64, a: Self, b: Self) -> Self {
        F64x4(blendv_pd(a.1, b.0, a.0, m.0), a.1)
    }
    #[inline(always)]
    fn nan_mask(self) -> M64 {
        M64(cmp_unord_pd(self.1, self.0, self.0), self.1)
    }
    #[inline(always)]
    fn nonfinite_mask(self) -> M64 {
        let a = self.abs();
        M64(cmp_nlt_pd(self.1, a.0, set1_pd(self.1, f64::INFINITY)), self.1)
    }
    #[inline(always)]
    fn mask_none(t: Avx2) -> M64 {
        M64(setzero_pd(t), t)
    }
    #[inline(always)]
    fn gather_rows(rows: Rows<'_, f64>, idx: Self) -> Self {
        let t = idx.1;
        assert!(rows.lanes() >= 4, "rows narrower than the vector");
        let (e, last, stride) = (rows.elems(), rows.last(), rows.stride());
        let base = e.as_ptr().wrapping_add(rows.offset());
        // Clamp into [0, last] (max_pd returns its second operand for a NaN rank), truncate.
        let r = min_pd(t, max_pd(t, idx.0, setzero_pd(t)), set1_pd(t, last as f64));
        let row = mullo_epi32_128(t, cvttpd_epi32(t, r), set1_epi32_128(t, stride as i32));
        let ix = add_epi32_128(t, row, setr_epi32_128(t, 0, 1, 2, 3));
        // SAFETY: lane i reads e[offset + r * stride + i] with 0 <= r <= last and i < 4 <= lanes,
        // which `Rows` keeps below e.len() <= 2^24 (so the i32 arithmetic is exact): in
        // bounds. The token proves AVX2.
        F64x4(unsafe { _mm256_i32gather_pd::<8>(base, ix) }, t)
    }
}
impl FVector for F64x4 {
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        F64x4(div_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        F64x4(sqrt_pd(self.1, self.0), self.1)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        F64x4(andnot_pd(self.1, set1_pd(self.1, -0.0), self.0), self.1)
    }
    #[inline(always)]
    fn trunc_rank(self) -> Self {
        F64x4(round_zero_pd(self.1, self.0), self.1)
    }
}

impl Vector for U16x16 {
    type M = M16;
    type Token = Avx2;
    const UNROLL: usize = 16;
    #[inline(always)]
    fn token(self) -> Avx2 {
        self.1
    }
    #[inline(always)]
    fn splat(t: Avx2, x: u16) -> Self {
        U16x16(set1_epi16(t, x as i16), t)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        U16x16(min_epu16(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        U16x16(max_epu16(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        U16x16(add_epi16(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        U16x16(sub_epi16(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        U16x16(mullo_epi16(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn eq(self, o: Self) -> M16 {
        M16(cmpeq_epi16(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn lt(self, o: Self) -> M16 {
        // a < b  <=>  max(a, b) != a
        let t = self.1;
        let m = cmpeq_epi16(t, max_epu16(t, self.0, o.0), self.0);
        M16(xor_si256(t, m, set1_epi16(t, -1)), t)
    }
    #[inline(always)]
    fn gt(self, o: Self) -> M16 {
        o.lt(self)
    }
    #[inline(always)]
    fn select(m: M16, a: Self, b: Self) -> Self {
        U16x16(blendv_epi8(a.1, b.0, a.0, m.0), a.1)
    }
    #[inline(always)]
    fn nan_mask(self) -> M16 {
        M16(setzero_si256(self.1), self.1)
    }
    #[inline(always)]
    fn nonfinite_mask(self) -> M16 {
        M16(setzero_si256(self.1), self.1)
    }
    #[inline(always)]
    fn mask_none(t: Avx2) -> M16 {
        M16(setzero_si256(t), t)
    }
}
