//! x86-64 AVX-512 (F, BW, DQ, VL): 16 f32, 8 f64 or 32 u16 lanes per 512-bit register.
//! Comparisons write opmask registers, so masked passes cost one instruction.

use super::{value_intrinsics, vector_type, FVector, Mask, Rows, Vector};
use core::arch::x86_64::*;

/// Proof that this CPU supports AVX-512 F, BW, DQ and VL: [`Avx512::detect`] checks at run
/// time, and [`Avx512::enabled`] is callable without `unsafe` only from code compiled with them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Avx512(());

impl Avx512 {
    pub fn detect() -> Option<Self> {
        (std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl"))
        .then_some(Avx512(()))
    }
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    #[allow(dead_code)]
    pub fn enabled() -> Self {
        Avx512(())
    }
}

// SAFETY: every intrinsic below is part of AVX-512 F, BW, DQ or VL, or of a feature they imply
// (AVX2 and earlier).
value_intrinsics! { unsafe Avx512;
    fn set1_ps(x: f32) -> __m512 = _mm512_set1_ps;
    fn min_ps(a: __m512, b: __m512) -> __m512 = _mm512_min_ps;
    fn max_ps(a: __m512, b: __m512) -> __m512 = _mm512_max_ps;
    fn add_ps(a: __m512, b: __m512) -> __m512 = _mm512_add_ps;
    fn sub_ps(a: __m512, b: __m512) -> __m512 = _mm512_sub_ps;
    fn mul_ps(a: __m512, b: __m512) -> __m512 = _mm512_mul_ps;
    fn div_ps(a: __m512, b: __m512) -> __m512 = _mm512_div_ps;
    fn sqrt_ps(a: __m512) -> __m512 = _mm512_sqrt_ps;
    fn abs_ps(a: __m512) -> __m512 = _mm512_abs_ps;
    fn cmp_eq_ps(a: __m512, b: __m512) -> u16 = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>;
    fn cmp_lt_ps(a: __m512, b: __m512) -> u16 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>;
    fn cmp_gt_ps(a: __m512, b: __m512) -> u16 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>;
    fn cmp_unord_ps(a: __m512, b: __m512) -> u16 = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>;
    fn cmp_nlt_ps(a: __m512, b: __m512) -> u16 = _mm512_cmp_ps_mask::<_CMP_NLT_UQ>;
    fn blend_ps(m: u16, a: __m512, b: __m512) -> __m512 = _mm512_mask_blend_ps;
    fn mask_add_ps(src: __m512, m: u16, a: __m512, b: __m512) -> __m512 = _mm512_mask_add_ps;
    fn round_zero_ps(a: __m512) -> __m512 = _mm512_roundscale_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>;
    fn setzero_ps() -> __m512 = _mm512_setzero_ps;
    fn cvttps_epi32(a: __m512) -> __m512i = _mm512_cvttps_epi32;
    fn set1_epi32(x: i32) -> __m512i = _mm512_set1_epi32;
    fn mullo_epi32(a: __m512i, b: __m512i) -> __m512i = _mm512_mullo_epi32;
    fn add_epi32(a: __m512i, b: __m512i) -> __m512i = _mm512_add_epi32;
    fn setr_epi32(
        a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32,
        i: i32, j: i32, k: i32, l: i32, m: i32, n: i32, o: i32, p: i32
    ) -> __m512i = _mm512_setr_epi32;

    fn set1_pd(x: f64) -> __m512d = _mm512_set1_pd;
    fn min_pd(a: __m512d, b: __m512d) -> __m512d = _mm512_min_pd;
    fn max_pd(a: __m512d, b: __m512d) -> __m512d = _mm512_max_pd;
    fn add_pd(a: __m512d, b: __m512d) -> __m512d = _mm512_add_pd;
    fn sub_pd(a: __m512d, b: __m512d) -> __m512d = _mm512_sub_pd;
    fn mul_pd(a: __m512d, b: __m512d) -> __m512d = _mm512_mul_pd;
    fn div_pd(a: __m512d, b: __m512d) -> __m512d = _mm512_div_pd;
    fn sqrt_pd(a: __m512d) -> __m512d = _mm512_sqrt_pd;
    fn abs_pd(a: __m512d) -> __m512d = _mm512_abs_pd;
    fn cmp_eq_pd(a: __m512d, b: __m512d) -> u8 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>;
    fn cmp_lt_pd(a: __m512d, b: __m512d) -> u8 = _mm512_cmp_pd_mask::<_CMP_LT_OQ>;
    fn cmp_gt_pd(a: __m512d, b: __m512d) -> u8 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>;
    fn cmp_unord_pd(a: __m512d, b: __m512d) -> u8 = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>;
    fn cmp_nlt_pd(a: __m512d, b: __m512d) -> u8 = _mm512_cmp_pd_mask::<_CMP_NLT_UQ>;
    fn blend_pd(m: u8, a: __m512d, b: __m512d) -> __m512d = _mm512_mask_blend_pd;
    fn mask_add_pd(src: __m512d, m: u8, a: __m512d, b: __m512d) -> __m512d = _mm512_mask_add_pd;
    fn round_zero_pd(a: __m512d) -> __m512d = _mm512_roundscale_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>;
    fn setzero_pd() -> __m512d = _mm512_setzero_pd;
    fn cvttpd_epi32(a: __m512d) -> __m256i = _mm512_cvttpd_epi32;
    fn set1_epi32_256(x: i32) -> __m256i = _mm256_set1_epi32;
    fn mullo_epi32_256(a: __m256i, b: __m256i) -> __m256i = _mm256_mullo_epi32;
    fn add_epi32_256(a: __m256i, b: __m256i) -> __m256i = _mm256_add_epi32;
    fn setr_epi32_256(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32) -> __m256i = _mm256_setr_epi32;

    fn set1_epi16(x: i16) -> __m512i = _mm512_set1_epi16;
    fn min_epu16(a: __m512i, b: __m512i) -> __m512i = _mm512_min_epu16;
    fn max_epu16(a: __m512i, b: __m512i) -> __m512i = _mm512_max_epu16;
    fn add_epi16(a: __m512i, b: __m512i) -> __m512i = _mm512_add_epi16;
    fn sub_epi16(a: __m512i, b: __m512i) -> __m512i = _mm512_sub_epi16;
    fn mullo_epi16(a: __m512i, b: __m512i) -> __m512i = _mm512_mullo_epi16;
    fn cmpeq_epu16(a: __m512i, b: __m512i) -> u32 = _mm512_cmpeq_epu16_mask;
    fn cmplt_epu16(a: __m512i, b: __m512i) -> u32 = _mm512_cmplt_epu16_mask;
    fn cmpgt_epu16(a: __m512i, b: __m512i) -> u32 = _mm512_cmpgt_epu16_mask;
    fn blend_epi16(m: u32, a: __m512i, b: __m512i) -> __m512i = _mm512_mask_blend_epi16;
}

macro_rules! kmask {
    ($name:ident, $t:ty) => {
        #[derive(Clone, Copy)]
        pub(crate) struct $name($t);
        impl Mask for $name {
            #[inline(always)]
            fn and(self, o: Self) -> Self {
                $name(self.0 & o.0)
            }
            #[inline(always)]
            fn or(self, o: Self) -> Self {
                $name(self.0 | o.0)
            }
            #[inline(always)]
            fn andnot(self, o: Self) -> Self {
                $name(self.0 & !o.0)
            }
            #[inline(always)]
            fn not(self) -> Self {
                $name(!self.0)
            }
            #[inline(always)]
            fn any(self) -> bool {
                self.0 != 0
            }
            #[inline(always)]
            fn bits(self) -> u64 {
                self.0 as u64
            }
        }
    };
}
kmask!(K8, u8);
kmask!(K16, u16);
kmask!(K32, u32);

vector_type!(F32x16(__m512, Avx512): [f32; 16]);

impl Vector for F32x16 {
    type M = K16;
    type Token = Avx512;
    const UNROLL: usize = 32;
    #[inline(always)]
    fn token(self) -> Avx512 {
        self.1
    }
    #[inline(always)]
    fn splat(t: Avx512, x: f32) -> Self {
        F32x16(set1_ps(t, x), t)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        F32x16(min_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        F32x16(max_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        F32x16(add_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        F32x16(sub_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        F32x16(mul_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn eq(self, o: Self) -> K16 {
        K16(cmp_eq_ps(self.1, self.0, o.0))
    }
    #[inline(always)]
    fn lt(self, o: Self) -> K16 {
        K16(cmp_lt_ps(self.1, self.0, o.0))
    }
    #[inline(always)]
    fn gt(self, o: Self) -> K16 {
        K16(cmp_gt_ps(self.1, self.0, o.0))
    }
    #[inline(always)]
    fn select(m: K16, a: Self, b: Self) -> Self {
        F32x16(blend_ps(a.1, m.0, b.0, a.0), a.1)
    }
    #[inline(always)]
    fn nan_mask(self) -> K16 {
        K16(cmp_unord_ps(self.1, self.0, self.0))
    }
    #[inline(always)]
    fn nonfinite_mask(self) -> K16 {
        K16(cmp_nlt_ps(self.1, abs_ps(self.1, self.0), set1_ps(self.1, f32::INFINITY)))
    }
    #[inline(always)]
    fn mask_none(_: Avx512) -> K16 {
        K16(0)
    }
    #[inline(always)]
    fn gather_rows(rows: Rows<'_, f32>, idx: Self) -> Self {
        let t = idx.1;
        assert!(rows.lanes() >= 16, "rows narrower than the vector");
        let (e, last, stride) = (rows.elems(), rows.last(), rows.stride());
        let base = e.as_ptr().wrapping_add(rows.offset());
        // Clamp into [0, last] (max_ps returns its second operand for a NaN rank), truncate.
        let r = min_ps(t, max_ps(t, idx.0, setzero_ps(t)), set1_ps(t, last as f32));
        let row = mullo_epi32(t, cvttps_epi32(t, r), set1_epi32(t, stride as i32));
        let ix = add_epi32(t, row, setr_epi32(t, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        // SAFETY: lane i reads e[offset + r * stride + i] with 0 <= r <= last and i < 16 <= lanes,
        // which `Rows` keeps below e.len() <= 2^24 (so the i32 arithmetic is exact): in
        // bounds. The token proves AVX-512F.
        F32x16(unsafe { _mm512_i32gather_ps::<4>(ix, base) }, t)
    }
}
impl FVector for F32x16 {
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        F32x16(div_ps(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        F32x16(sqrt_ps(self.1, self.0), self.1)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        F32x16(abs_ps(self.1, self.0), self.1)
    }
    #[inline(always)]
    fn add_masked(self, m: K16, x: Self) -> Self {
        F32x16(mask_add_ps(self.1, self.0, m.0, self.0, x.0), self.1)
    }
    #[inline(always)]
    fn trunc_rank(self) -> Self {
        F32x16(round_zero_ps(self.1, self.0), self.1)
    }
}

vector_type!(F64x8(__m512d, Avx512): [f64; 8]);

impl Vector for F64x8 {
    type M = K8;
    type Token = Avx512;
    const UNROLL: usize = 32;
    #[inline(always)]
    fn token(self) -> Avx512 {
        self.1
    }
    #[inline(always)]
    fn splat(t: Avx512, x: f64) -> Self {
        F64x8(set1_pd(t, x), t)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        F64x8(min_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        F64x8(max_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        F64x8(add_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        F64x8(sub_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        F64x8(mul_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn eq(self, o: Self) -> K8 {
        K8(cmp_eq_pd(self.1, self.0, o.0))
    }
    #[inline(always)]
    fn lt(self, o: Self) -> K8 {
        K8(cmp_lt_pd(self.1, self.0, o.0))
    }
    #[inline(always)]
    fn gt(self, o: Self) -> K8 {
        K8(cmp_gt_pd(self.1, self.0, o.0))
    }
    #[inline(always)]
    fn select(m: K8, a: Self, b: Self) -> Self {
        F64x8(blend_pd(a.1, m.0, b.0, a.0), a.1)
    }
    #[inline(always)]
    fn nan_mask(self) -> K8 {
        K8(cmp_unord_pd(self.1, self.0, self.0))
    }
    #[inline(always)]
    fn nonfinite_mask(self) -> K8 {
        K8(cmp_nlt_pd(self.1, abs_pd(self.1, self.0), set1_pd(self.1, f64::INFINITY)))
    }
    #[inline(always)]
    fn mask_none(_: Avx512) -> K8 {
        K8(0)
    }
    #[inline(always)]
    fn gather_rows(rows: Rows<'_, f64>, idx: Self) -> Self {
        let t = idx.1;
        assert!(rows.lanes() >= 8, "rows narrower than the vector");
        let (e, last, stride) = (rows.elems(), rows.last(), rows.stride());
        let base = e.as_ptr().wrapping_add(rows.offset());
        // Clamp into [0, last] (max_pd returns its second operand for a NaN rank), truncate.
        let r = min_pd(t, max_pd(t, idx.0, setzero_pd(t)), set1_pd(t, last as f64));
        let row = mullo_epi32_256(t, cvttpd_epi32(t, r), set1_epi32_256(t, stride as i32));
        let ix = add_epi32_256(t, row, setr_epi32_256(t, 0, 1, 2, 3, 4, 5, 6, 7));
        // SAFETY: lane i reads e[offset + r * stride + i] with 0 <= r <= last and i < 8 <= lanes,
        // which `Rows` keeps below e.len() <= 2^24 (so the i32 arithmetic is exact): in
        // bounds. The token proves AVX-512F.
        F64x8(unsafe { _mm512_i32gather_pd::<8>(ix, base) }, t)
    }
}
impl FVector for F64x8 {
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        F64x8(div_pd(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        F64x8(sqrt_pd(self.1, self.0), self.1)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        F64x8(abs_pd(self.1, self.0), self.1)
    }
    #[inline(always)]
    fn add_masked(self, m: K8, x: Self) -> Self {
        F64x8(mask_add_pd(self.1, self.0, m.0, self.0, x.0), self.1)
    }
    #[inline(always)]
    fn trunc_rank(self) -> Self {
        F64x8(round_zero_pd(self.1, self.0), self.1)
    }
}

vector_type!(U16x32(__m512i, Avx512): [u16; 32]);

impl Vector for U16x32 {
    type M = K32;
    type Token = Avx512;
    const UNROLL: usize = 32;
    #[inline(always)]
    fn token(self) -> Avx512 {
        self.1
    }
    #[inline(always)]
    fn splat(t: Avx512, x: u16) -> Self {
        U16x32(set1_epi16(t, x as i16), t)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        U16x32(min_epu16(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        U16x32(max_epu16(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        U16x32(add_epi16(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        U16x32(sub_epi16(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        U16x32(mullo_epi16(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn eq(self, o: Self) -> K32 {
        K32(cmpeq_epu16(self.1, self.0, o.0))
    }
    #[inline(always)]
    fn lt(self, o: Self) -> K32 {
        K32(cmplt_epu16(self.1, self.0, o.0))
    }
    #[inline(always)]
    fn gt(self, o: Self) -> K32 {
        K32(cmpgt_epu16(self.1, self.0, o.0))
    }
    #[inline(always)]
    fn select(m: K32, a: Self, b: Self) -> Self {
        U16x32(blend_epi16(a.1, m.0, b.0, a.0), a.1)
    }
    #[inline(always)]
    fn nan_mask(self) -> K32 {
        K32(0)
    }
    #[inline(always)]
    fn nonfinite_mask(self) -> K32 {
        K32(0)
    }
    #[inline(always)]
    fn mask_none(_: Avx512) -> K32 {
        K32(0)
    }
}
