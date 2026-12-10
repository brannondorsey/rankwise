//! aarch64 Advanced SIMD (NEON): 4 f32, 2 f64 or 8 u16 lanes per 128-bit register.
//! NEON is part of the aarch64 baseline, so no runtime detection is needed.

use super::{value_intrinsics, vector_type, FVector, Mask, Vector};
use core::arch::aarch64::*;

/// Proof that this CPU supports NEON. This module is compiled only with the `neon` target
/// feature enabled (every aarch64 target with `std` has it), so any CPU running the code has it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Neon(());

impl Neon {
    pub fn new() -> Self {
        Neon(())
    }
}

// SAFETY: every intrinsic below is part of Advanced SIMD (NEON).
value_intrinsics! { unsafe Neon;
    fn vandq_u32_(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t = vandq_u32;
    fn vorrq_u32_(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t = vorrq_u32;
    fn vbicq_u32_(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t = vbicq_u32;
    fn vmvnq_u32_(a: uint32x4_t) -> uint32x4_t = vmvnq_u32;
    fn vmaxvq_u32_(a: uint32x4_t) -> u32 = vmaxvq_u32;
    fn vdupq_n_u32_(x: u32) -> uint32x4_t = vdupq_n_u32;
    fn vgetq_lane_u32_0(a: uint32x4_t) -> u32 = vgetq_lane_u32::<0>;
    fn vgetq_lane_u32_1(a: uint32x4_t) -> u32 = vgetq_lane_u32::<1>;
    fn vgetq_lane_u32_2(a: uint32x4_t) -> u32 = vgetq_lane_u32::<2>;
    fn vgetq_lane_u32_3(a: uint32x4_t) -> u32 = vgetq_lane_u32::<3>;

    fn vandq_u64_(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t = vandq_u64;
    fn vorrq_u64_(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t = vorrq_u64;
    fn vbicq_u64_(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t = vbicq_u64;
    fn vreinterpretq_u64_u32_(a: uint32x4_t) -> uint64x2_t = vreinterpretq_u64_u32;
    fn vreinterpretq_u32_u64_(a: uint64x2_t) -> uint32x4_t = vreinterpretq_u32_u64;
    fn vdupq_n_u64_(x: u64) -> uint64x2_t = vdupq_n_u64;
    fn vgetq_lane_u64_0(a: uint64x2_t) -> u64 = vgetq_lane_u64::<0>;
    fn vgetq_lane_u64_1(a: uint64x2_t) -> u64 = vgetq_lane_u64::<1>;

    fn vandq_u16_(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vandq_u16;
    fn vorrq_u16_(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vorrq_u16;
    fn vbicq_u16_(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vbicq_u16;
    fn vmvnq_u16_(a: uint16x8_t) -> uint16x8_t = vmvnq_u16;
    fn vmaxvq_u16_(a: uint16x8_t) -> u16 = vmaxvq_u16;

    fn vdupq_n_f32_(x: f32) -> float32x4_t = vdupq_n_f32;
    fn vminq_f32_(a: float32x4_t, b: float32x4_t) -> float32x4_t = vminq_f32;
    fn vmaxq_f32_(a: float32x4_t, b: float32x4_t) -> float32x4_t = vmaxq_f32;
    fn vaddq_f32_(a: float32x4_t, b: float32x4_t) -> float32x4_t = vaddq_f32;
    fn vsubq_f32_(a: float32x4_t, b: float32x4_t) -> float32x4_t = vsubq_f32;
    fn vmulq_f32_(a: float32x4_t, b: float32x4_t) -> float32x4_t = vmulq_f32;
    fn vdivq_f32_(a: float32x4_t, b: float32x4_t) -> float32x4_t = vdivq_f32;
    fn vsqrtq_f32_(a: float32x4_t) -> float32x4_t = vsqrtq_f32;
    fn vabsq_f32_(a: float32x4_t) -> float32x4_t = vabsq_f32;
    fn vceqq_f32_(a: float32x4_t, b: float32x4_t) -> uint32x4_t = vceqq_f32;
    fn vcltq_f32_(a: float32x4_t, b: float32x4_t) -> uint32x4_t = vcltq_f32;
    fn vcgtq_f32_(a: float32x4_t, b: float32x4_t) -> uint32x4_t = vcgtq_f32;
    fn vbslq_f32_(m: uint32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t = vbslq_f32;

    fn vdupq_n_f64_(x: f64) -> float64x2_t = vdupq_n_f64;
    fn vminq_f64_(a: float64x2_t, b: float64x2_t) -> float64x2_t = vminq_f64;
    fn vmaxq_f64_(a: float64x2_t, b: float64x2_t) -> float64x2_t = vmaxq_f64;
    fn vaddq_f64_(a: float64x2_t, b: float64x2_t) -> float64x2_t = vaddq_f64;
    fn vsubq_f64_(a: float64x2_t, b: float64x2_t) -> float64x2_t = vsubq_f64;
    fn vmulq_f64_(a: float64x2_t, b: float64x2_t) -> float64x2_t = vmulq_f64;
    fn vdivq_f64_(a: float64x2_t, b: float64x2_t) -> float64x2_t = vdivq_f64;
    fn vsqrtq_f64_(a: float64x2_t) -> float64x2_t = vsqrtq_f64;
    fn vabsq_f64_(a: float64x2_t) -> float64x2_t = vabsq_f64;
    fn vceqq_f64_(a: float64x2_t, b: float64x2_t) -> uint64x2_t = vceqq_f64;
    fn vcltq_f64_(a: float64x2_t, b: float64x2_t) -> uint64x2_t = vcltq_f64;
    fn vcgtq_f64_(a: float64x2_t, b: float64x2_t) -> uint64x2_t = vcgtq_f64;
    fn vbslq_f64_(m: uint64x2_t, a: float64x2_t, b: float64x2_t) -> float64x2_t = vbslq_f64;

    fn vdupq_n_u16_(x: u16) -> uint16x8_t = vdupq_n_u16;
    fn vminq_u16_(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vminq_u16;
    fn vmaxq_u16_(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vmaxq_u16;
    fn vaddq_u16_(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vaddq_u16;
    fn vsubq_u16_(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vsubq_u16;
    fn vmulq_u16_(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vmulq_u16;
    fn vceqq_u16_(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vceqq_u16;
    fn vcltq_u16_(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vcltq_u16;
    fn vcgtq_u16_(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vcgtq_u16;
    fn vbslq_u16_(m: uint16x8_t, a: uint16x8_t, b: uint16x8_t) -> uint16x8_t = vbslq_u16;
}

#[derive(Clone, Copy)]
pub(crate) struct M32(uint32x4_t, Neon);
#[derive(Clone, Copy)]
pub(crate) struct M64(uint64x2_t, Neon);
#[derive(Clone, Copy)]
pub(crate) struct M16(uint16x8_t, Neon);

impl Mask for M32 {
    #[inline(always)]
    fn and(self, o: Self) -> Self {
        M32(vandq_u32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn or(self, o: Self) -> Self {
        M32(vorrq_u32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn andnot(self, o: Self) -> Self {
        M32(vbicq_u32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn not(self) -> Self {
        M32(vmvnq_u32_(self.1, self.0), self.1)
    }
    #[inline(always)]
    fn any(self) -> bool {
        vmaxvq_u32_(self.1, self.0) != 0
    }
    #[inline(always)]
    fn bits(self) -> u64 {
        let (t, m) = (self.1, self.0);
        let a = [vgetq_lane_u32_0(t, m), vgetq_lane_u32_1(t, m), vgetq_lane_u32_2(t, m), vgetq_lane_u32_3(t, m)];
        (0..4).fold(0u64, |b, i| b | (((a[i] != 0) as u64) << i))
    }
}
impl Mask for M64 {
    #[inline(always)]
    fn and(self, o: Self) -> Self {
        M64(vandq_u64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn or(self, o: Self) -> Self {
        M64(vorrq_u64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn andnot(self, o: Self) -> Self {
        M64(vbicq_u64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn not(self) -> Self {
        let t = self.1;
        M64(vreinterpretq_u64_u32_(t, vmvnq_u32_(t, vreinterpretq_u32_u64_(t, self.0))), t)
    }
    #[inline(always)]
    fn any(self) -> bool {
        vmaxvq_u32_(self.1, vreinterpretq_u32_u64_(self.1, self.0)) != 0
    }
    #[inline(always)]
    fn bits(self) -> u64 {
        let (t, m) = (self.1, self.0);
        ((vgetq_lane_u64_0(t, m) != 0) as u64) | (((vgetq_lane_u64_1(t, m) != 0) as u64) << 1)
    }
}
impl Mask for M16 {
    #[inline(always)]
    fn and(self, o: Self) -> Self {
        M16(vandq_u16_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn or(self, o: Self) -> Self {
        M16(vorrq_u16_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn andnot(self, o: Self) -> Self {
        M16(vbicq_u16_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn not(self) -> Self {
        M16(vmvnq_u16_(self.1, self.0), self.1)
    }
    #[inline(always)]
    fn any(self) -> bool {
        vmaxvq_u16_(self.1, self.0) != 0
    }
    #[inline(always)]
    fn bits(self) -> u64 {
        let v = [U16x8(self.0, self.1)];
        let a = super::lanes(&v);
        (0..8).fold(0u64, |b, i| b | (((a[i] != 0) as u64) << i))
    }
}

vector_type!(F32x4(float32x4_t, Neon): [f32; 4]);

impl Vector for F32x4 {
    type M = M32;
    type Token = Neon;
    const UNROLL: usize = 24;
    #[inline(always)]
    fn token(self) -> Neon {
        self.1
    }
    #[inline(always)]
    fn splat(t: Neon, x: f32) -> Self {
        F32x4(vdupq_n_f32_(t, x), t)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        F32x4(vminq_f32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        F32x4(vmaxq_f32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        F32x4(vaddq_f32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        F32x4(vsubq_f32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        F32x4(vmulq_f32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn eq(self, o: Self) -> M32 {
        M32(vceqq_f32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn lt(self, o: Self) -> M32 {
        M32(vcltq_f32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn gt(self, o: Self) -> M32 {
        M32(vcgtq_f32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn select(m: M32, a: Self, b: Self) -> Self {
        F32x4(vbslq_f32_(a.1, m.0, a.0, b.0), a.1)
    }
    #[inline(always)]
    fn nan_mask(self) -> M32 {
        let t = self.1;
        M32(vmvnq_u32_(t, vceqq_f32_(t, self.0, self.0)), t)
    }
    #[inline(always)]
    fn nonfinite_mask(self) -> M32 {
        let t = self.1;
        M32(vmvnq_u32_(t, vcltq_f32_(t, vabsq_f32_(t, self.0), vdupq_n_f32_(t, f32::INFINITY))), t)
    }
    #[inline(always)]
    fn mask_none(t: Neon) -> M32 {
        M32(vdupq_n_u32_(t, 0), t)
    }
}
impl FVector for F32x4 {
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        F32x4(vdivq_f32_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        F32x4(vsqrtq_f32_(self.1, self.0), self.1)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        F32x4(vabsq_f32_(self.1, self.0), self.1)
    }
}

vector_type!(F64x2(float64x2_t, Neon): [f64; 2]);

impl Vector for F64x2 {
    type M = M64;
    type Token = Neon;
    const UNROLL: usize = 24;
    #[inline(always)]
    fn token(self) -> Neon {
        self.1
    }
    #[inline(always)]
    fn splat(t: Neon, x: f64) -> Self {
        F64x2(vdupq_n_f64_(t, x), t)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        F64x2(vminq_f64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        F64x2(vmaxq_f64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        F64x2(vaddq_f64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        F64x2(vsubq_f64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        F64x2(vmulq_f64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn eq(self, o: Self) -> M64 {
        M64(vceqq_f64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn lt(self, o: Self) -> M64 {
        M64(vcltq_f64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn gt(self, o: Self) -> M64 {
        M64(vcgtq_f64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn select(m: M64, a: Self, b: Self) -> Self {
        F64x2(vbslq_f64_(a.1, m.0, a.0, b.0), a.1)
    }
    #[inline(always)]
    fn nan_mask(self) -> M64 {
        let t = self.1;
        let eq = vreinterpretq_u32_u64_(t, vceqq_f64_(t, self.0, self.0));
        M64(vreinterpretq_u64_u32_(t, vmvnq_u32_(t, eq)), t)
    }
    #[inline(always)]
    fn nonfinite_mask(self) -> M64 {
        let t = self.1;
        let fin = vreinterpretq_u32_u64_(t, vcltq_f64_(t, vabsq_f64_(t, self.0), vdupq_n_f64_(t, f64::INFINITY)));
        M64(vreinterpretq_u64_u32_(t, vmvnq_u32_(t, fin)), t)
    }
    #[inline(always)]
    fn mask_none(t: Neon) -> M64 {
        M64(vdupq_n_u64_(t, 0), t)
    }
}
impl FVector for F64x2 {
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        F64x2(vdivq_f64_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        F64x2(vsqrtq_f64_(self.1, self.0), self.1)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        F64x2(vabsq_f64_(self.1, self.0), self.1)
    }
}

vector_type!(U16x8(uint16x8_t, Neon): [u16; 8]);

impl Vector for U16x8 {
    type M = M16;
    type Token = Neon;
    const UNROLL: usize = 24;
    #[inline(always)]
    fn token(self) -> Neon {
        self.1
    }
    #[inline(always)]
    fn splat(t: Neon, x: u16) -> Self {
        U16x8(vdupq_n_u16_(t, x), t)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        U16x8(vminq_u16_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        U16x8(vmaxq_u16_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        U16x8(vaddq_u16_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        U16x8(vsubq_u16_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        U16x8(vmulq_u16_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn eq(self, o: Self) -> M16 {
        M16(vceqq_u16_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn lt(self, o: Self) -> M16 {
        M16(vcltq_u16_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn gt(self, o: Self) -> M16 {
        M16(vcgtq_u16_(self.1, self.0, o.0), self.1)
    }
    #[inline(always)]
    fn select(m: M16, a: Self, b: Self) -> Self {
        U16x8(vbslq_u16_(a.1, m.0, a.0, b.0), a.1)
    }
    #[inline(always)]
    fn nan_mask(self) -> M16 {
        M16(vdupq_n_u16_(self.1, 0), self.1)
    }
    #[inline(always)]
    fn nonfinite_mask(self) -> M16 {
        M16(vdupq_n_u16_(self.1, 0), self.1)
    }
    #[inline(always)]
    fn mask_none(t: Neon) -> M16 {
        M16(vdupq_n_u16_(t, 0), t)
    }
}
