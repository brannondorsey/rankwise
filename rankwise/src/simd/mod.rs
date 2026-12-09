//! The small vector abstraction every kernel is written against.
//!
//! One generic kernel is compiled once per instruction set: the per-ISA modules implement
//! [`Vector`] for f32, f64 and u16 lanes, and `#[target_feature]` entry points instantiate the
//! generic code with those types. All methods are `#[inline(always)]`, so the intrinsics end up
//! inside the entry point that enables their target feature.
//!
//! **Safety model.** Every vector and mask value carries a zero-sized token of its ISA, and a
//! token can only be obtained on a CPU that supports the ISA (runtime detection, or from code
//! already compiled with the feature enabled). Holding a vector therefore proves its
//! instructions can run, so every operation is a safe method; the per-ISA modules call
//! intrinsics only through [`value_intrinsics!`] wrappers that take the token, and memory is
//! read and written through slices ([`lanes`], [`Vector::load`], [`Vector::store`]).

pub(crate) mod pair;
pub(crate) mod scalar;

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2;
#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon;
#[cfg(all(target_family = "wasm", target_feature = "simd128"))]
pub(crate) mod wasm;

/// Safe wrappers for value-only intrinsics of one ISA:
/// `value_intrinsics! { unsafe Token; fn name(a: Reg, b: Reg) -> Reg = intrinsic; ... }`.
///
/// Each wrapper takes the ISA's token plus plain values ([`Pod`]: registers and scalars, never
/// pointers, checked here) and returns one, so the intrinsic touches no memory and its only
/// precondition is that the CPU supports it, which the token proves. What the macro cannot
/// check is that every intrinsic listed belongs to the token's ISA: the `unsafe` in each
/// invocation marks that obligation, and a `// SAFETY:` comment above it discharges it.
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_macros))]
macro_rules! value_intrinsics {
    (unsafe $tok:ty; $( fn $name:ident($($a:ident: $t:ty),* $(,)?) -> $r:ty = $f:path; )*) => {$(
        #[inline(always)]
        fn $name(_: $tok, $($a: $t),*) -> $r
        where
            $($t: $crate::simd::Pod,)*
            $r: $crate::simd::Pod,
        {
            // SAFETY: the token proves the CPU supports this ISA, which the invocation vouches
            // the intrinsic belongs to, and the intrinsic only reads its by-value arguments.
            unsafe { $f($($a),*) }
        }
    )*};
}
#[allow(unused_imports)]
pub(crate) use value_intrinsics;

/// Defines a vector type: `$reg` holding `$l` lanes of `$e`, plus the ISA token `$tok`.
/// `$reg` must be [`Pod`] (checked), and [`lanes`] checks the size and alignment.
macro_rules! vector_type {
    ($(#[$meta:meta])* $name:ident($reg:ty, $tok:ty): [$e:ty; $l:expr]) => {
        $(#[$meta])*
        #[derive(Clone, Copy)]
        #[repr(transparent)]
        pub(crate) struct $name($reg, $tok);
        // SAFETY: `$reg` is plain data (the `Pod` bound) and the token is zero-sized (or
        // `repr(transparent)` would not compile), so every bit pattern of a `$name` is valid;
        // `$e` is an `Element`, also `Pod`. The assertion below checks at compile time that
        // `$name` is exactly `$l` `$e`s in size and at least as aligned.
        unsafe impl $crate::simd::Lanes for $name
        where
            $reg: $crate::simd::Pod,
        {
            type E = $e;
            const L: usize = $l;
        }
        const _: () = assert!(
            size_of::<$name>() == $l * size_of::<$e>() && align_of::<$name>() >= align_of::<$e>()
        );
    };
}
pub(crate) use vector_type;

/// Plain data: no padding, and every bit pattern of its bytes is a valid value.
///
/// # Safety
/// Implemented only below, for integers, floats, SIMD registers and arrays of them.
pub(crate) unsafe trait Pod: Copy + 'static {}
macro_rules! pod {
    ($($t:ty),* $(,)?) => {
        // SAFETY: integers, floats, SIMD register types and arrays of them have no padding and
        // accept every bit pattern.
        $(unsafe impl Pod for $t {})*
    };
}
// Arrays of plain data have no padding between or after their elements: these are the
// portable ISA's registers.
pod!(u8, u16, i16, u32, i32, u64, i64, f32, f64, [f32; 8], [f64; 4], [u16; 16]);
#[cfg(target_arch = "x86_64")]
pod!(
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m256,
    core::arch::x86_64::__m256d,
    core::arch::x86_64::__m256i,
    core::arch::x86_64::__m512,
    core::arch::x86_64::__m512d,
    core::arch::x86_64::__m512i,
);
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pod!(
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float64x2_t,
    core::arch::aarch64::uint16x8_t,
    core::arch::aarch64::uint32x4_t,
    core::arch::aarch64::uint64x2_t,
);
#[cfg(all(target_family = "wasm", target_feature = "simd128"))]
pod!(core::arch::wasm32::v128);

/// A per-lane boolean.
pub(crate) trait Mask: Copy {
    fn and(self, o: Self) -> Self;
    fn or(self, o: Self) -> Self;
    /// `self & !o`
    fn andnot(self, o: Self) -> Self;
    fn not(self) -> Self;
    fn any(self) -> bool;
    /// Lane `i` is bit `i`.
    fn bits(self) -> u64;
}

/// Element types the kernels sort.
pub(crate) trait Element: Pod + PartialOrd + Send + Sync + core::fmt::Debug {
    const DTYPE: crate::spec::DType;
    const MAX: Self;
    const ZERO: Self;
    fn to_f64(self) -> f64;
    fn from_f64(x: f64) -> Self;
    /// `x` (below 2^32: counts, ranks and frame indices) in this type.
    fn from_usize(x: usize) -> Self;
    /// `self` truncated toward zero, for small non-negative values (counts and ranks, whole or
    /// halved). Other inputs give an unspecified value.
    fn to_usize(self) -> usize;
    /// [`Element::to_usize`] for whole numbers (counts, frame indices), a little cheaper.
    #[inline(always)]
    fn whole_to_usize(self) -> usize {
        self.to_usize()
    }
    fn is_nan(self) -> bool;
}

impl Element for f32 {
    const DTYPE: crate::spec::DType = crate::spec::DType::F32;
    const MAX: Self = f32::INFINITY;
    const ZERO: Self = 0.0;
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    #[inline(always)]
    fn from_usize(x: usize) -> Self {
        // Counts, ranks and frame indices are far below 2^32; through u32 the conversion is
        // one signed instruction instead of the unsigned 64-bit sequence.
        debug_assert!(x <= u32::MAX as usize);
        x as u32 as f32
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        // Only ever called on small non-negative values (counts, ranks, halved ranks).
        debug_assert!(self >= 0.0 && self <= 65535.0);
        // Adding 2^23 rounds a value in [0, 2^23) to an integer in the low mantissa bits;
        // stepping back where that rounded up truncates toward zero. Exact, branchless and
        // vectorizable, unlike a saturating `as` cast. Outside [0, 2^23 - 0.5) the result is
        // arbitrary (up to usize::MAX), never UB: callers index with it through checks.
        let t = self + 8388608.0;
        let r = (t.to_bits() & 0x7f_ffff) as usize;
        r.wrapping_sub((t - 8388608.0 > self) as usize)
    }
    #[inline(always)]
    fn whole_to_usize(self) -> usize {
        // a whole number in [0, 2^23) needs no rounding fix-up
        debug_assert!(self >= 0.0 && self <= 65535.0 && self == (self as u32) as f32);
        ((self + 8388608.0).to_bits() & 0x7f_ffff) as usize
    }
    #[inline(always)]
    fn is_nan(self) -> bool {
        self.is_nan()
    }
}
impl Element for f64 {
    const DTYPE: crate::spec::DType = crate::spec::DType::F64;
    const MAX: Self = f64::INFINITY;
    const ZERO: Self = 0.0;
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        x
    }
    #[inline(always)]
    fn from_usize(x: usize) -> Self {
        debug_assert!(x <= u32::MAX as usize);
        x as u32 as f64
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        debug_assert!(self >= 0.0 && self <= 65535.0);
        // As for f32, with 2^52 (arbitrary outside [0, 2^52 - 0.5)).
        let t = self + 4503599627370496.0;
        let r = (t.to_bits() & 0xf_ffff_ffff_ffff) as usize;
        r.wrapping_sub((t - 4503599627370496.0 > self) as usize)
    }
    #[inline(always)]
    fn whole_to_usize(self) -> usize {
        debug_assert!(self >= 0.0 && self <= 65535.0 && self == (self as u32) as f64);
        ((self + 4503599627370496.0).to_bits() & 0xf_ffff_ffff_ffff) as usize
    }
    #[inline(always)]
    fn is_nan(self) -> bool {
        self.is_nan()
    }
}
impl Element for u16 {
    const DTYPE: crate::spec::DType = crate::spec::DType::U16;
    const MAX: Self = u16::MAX;
    const ZERO: Self = 0;
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        x as u16
    }
    #[inline(always)]
    fn from_usize(x: usize) -> Self {
        x as u16
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
    #[inline(always)]
    fn is_nan(self) -> bool {
        false
    }
}

/// A type that is `L` values of `E` in memory, lane 0 first.
///
/// # Safety
/// `Self` must be exactly `L` consecutive `E`s with no padding, and every bit pattern of those
/// bytes must be a valid `Self`. Implemented only through [`vector_type!`].
pub(crate) unsafe trait Lanes: Copy + 'static {
    type E: Element;
    const L: usize;
}

/// The lanes of a slice of vectors, in memory order.
#[inline(always)]
pub(crate) fn lanes<V: Lanes>(v: &[V]) -> &[V::E] {
    const { assert!(size_of::<V>() == V::L * size_of::<V::E>() && align_of::<V>() >= align_of::<V::E>()) };
    // SAFETY: `Lanes` makes `V` exactly `L` initialized `E`s (size and alignment checked above),
    // so `v` is `v.len() * L` consecutive `E`s, borrowed for the same lifetime.
    unsafe { core::slice::from_raw_parts(v.as_ptr() as *const V::E, v.len() * V::L) }
}

/// [`lanes`], mutably.
#[inline(always)]
pub(crate) fn lanes_mut<V: Lanes>(v: &mut [V]) -> &mut [V::E] {
    const { assert!(size_of::<V>() == V::L * size_of::<V::E>() && align_of::<V>() >= align_of::<V::E>()) };
    // SAFETY: as in `lanes`; in addition every bit pattern of the lanes is a valid `V`
    // (`Lanes`), so any `E`s written through the slice leave valid vectors behind.
    unsafe { core::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut V::E, v.len() * V::L) }
}

/// A SIMD register of `L` lanes.
///
/// `min`/`max` only need to be exact for non-NaN inputs: NaNs are replaced before any
/// network runs. Comparisons are ordered (false when either side is NaN).
pub(crate) trait Vector: Lanes {
    type M: Mask;
    /// Zero-sized proof that the CPU supports this type's instructions. Every vector is built
    /// from one, so a vector in hand is that proof too.
    type Token: Copy;
    /// Largest stack depth to run as an unrolled, register-resident network.
    const UNROLL: usize;
    /// The token this vector was built with.
    fn token(self) -> Self::Token;
    fn splat(t: Self::Token, x: Self::E) -> Self;
    fn min(self, o: Self) -> Self;
    fn max(self, o: Self) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    /// Lane-wise product (wrapping for integers).
    fn mul(self, o: Self) -> Self;
    fn eq(self, o: Self) -> Self::M;
    fn lt(self, o: Self) -> Self::M;
    fn gt(self, o: Self) -> Self::M;
    /// `m ? a : b`, lane by lane.
    fn select(m: Self::M, a: Self, b: Self) -> Self;
    /// Lanes holding NaN (always false for integers).
    fn nan_mask(self) -> Self::M;
    /// Lanes holding NaN or ±inf (always false for integers).
    fn nonfinite_mask(self) -> Self::M;
    fn mask_none(t: Self::Token) -> Self::M;

    /// A vector of `s[..L]`. Panics if `s` is shorter.
    #[inline(always)]
    fn load(t: Self::Token, s: &[Self::E]) -> Self {
        let mut v = [Self::splat(t, Self::E::ZERO)];
        lanes_mut(&mut v).copy_from_slice(&s[..Self::L]);
        v[0]
    }
    /// Store the lanes to `s[..L]`. Panics if `s` is shorter.
    #[inline(always)]
    fn store(self, s: &mut [Self::E]) {
        s[..Self::L].copy_from_slice(lanes(&[self]));
    }

    /// `e[r[i] * stride + i]` for every lane `i` of `rows`, where `r[i]` is `idx[i]` truncated
    /// toward zero and clamped into `[0, rows.last()]`; NaN reads row 0. Panics if the rows
    /// hold fewer than `L` lanes.
    #[inline(always)]
    fn gather_rows(rows: Rows<'_, Self::E>, idx: Self) -> Self {
        assert!(rows.lanes() >= Self::L, "rows narrower than the vector");
        let (e, off, last, stride) = (rows.elems(), rows.offset(), rows.last(), rows.stride());
        let mut a = [Self::E::ZERO; MAXL];
        idx.store(&mut a);
        let mut r = [Self::E::ZERO; MAXL];
        for i in 0..Self::L {
            // In f64, where every element type and every row count (below 2^24) is exact: the
            // same clamp and truncation as the AVX gathers.
            let x = a[i].to_f64();
            let k = if !(x >= 0.0) {
                0
            } else if x >= last as f64 {
                last
            } else {
                x as u32 as usize
            };
            // k <= last keeps this in bounds; `get` only spares the loop a panic path, so it
            // vectorizes.
            r[i] = e.get(off + k * stride + i).copied().unwrap_or(Self::E::ZERO);
        }
        Self::load(idx.token(), &r)
    }
}

/// Its own module, so that only `Rows::new` and `Rows::split_lanes` can make a `Rows`: the
/// gathers' safety rests on its invariant, and field privacy would otherwise reach every
/// module under `simd`.
mod gather_rows {
    use super::{lanes, Lanes};

    /// Rows of a buffer to gather from: lane `i < lanes()` of row `r <= last()` is
    /// `elems()[offset() + r * stride() + i]`. Checked once when made (the fields are private and
    /// splitting keeps the bound), so gathers in a loop only clamp:
    /// `offset + last * stride + lanes <= elems.len() <= 2^24`.
    #[derive(Clone, Copy)]
    pub(crate) struct Rows<'a, E> {
        e: &'a [E],
        off: usize,
        stride: usize,
        l: usize,
        last: usize,
    }

    impl<'a, E> Rows<'a, E> {
        /// Rows of `l` lanes, `stride` elements apart. Panics if `e` holds no such row, or is too
        /// large for 32-bit gather indices and ranks exact in f32.
        #[inline(always)]
        pub fn new(e: &'a [E], l: usize, stride: usize) -> Self {
            assert!(l <= e.len() && e.len() <= 1 << 24, "gather buffer size");
            Rows { e, off: 0, stride, l, last: (e.len() - l) / stride }
        }

        /// The vectors of `buf` as rows.
        #[inline(always)]
        pub fn of<V: Lanes<E = E>>(buf: &'a [V]) -> Self {
            Rows::new(lanes(buf), V::L, V::L)
        }

        /// The first `at` lanes of every row, and the rest. Panics if `at > lanes()`.
        #[inline(always)]
        pub fn split_lanes(self, at: usize) -> (Self, Self) {
            assert!(at <= self.l, "split past the lanes");
            // the second part starts `at` elements later and is `at` lanes narrower: same bound
            (Rows { l: at, ..self }, Rows { off: self.off + at, l: self.l - at, ..self })
        }

        #[inline(always)]
        pub fn elems(&self) -> &'a [E] {
            self.e
        }
        #[inline(always)]
        pub fn offset(&self) -> usize {
            self.off
        }
        #[inline(always)]
        pub fn stride(&self) -> usize {
            self.stride
        }
        #[inline(always)]
        pub fn lanes(&self) -> usize {
            self.l
        }
        #[inline(always)]
        pub fn last(&self) -> usize {
            self.last
        }
    }
}
pub(crate) use gather_rows::Rows;

/// Most lanes any vector type has (u16 on AVX-512).
pub(crate) const MAXL: usize = 32;

/// Floating-point lanes.
pub(crate) trait FVector: Vector {
    fn div(self, o: Self) -> Self;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;

    /// `m ? self + x : self`, lane by lane (one masked add on AVX-512).
    #[inline(always)]
    fn add_masked(self, m: Self::M, x: Self) -> Self {
        Self::select(m, self.add(x), self)
    }

    /// Lanes truncated toward zero. Only called on small non-negative values (ranks).
    #[inline(always)]
    fn trunc_rank(self) -> Self {
        let mut a = [Self::E::ZERO; MAXL];
        self.store(&mut a);
        for x in a.iter_mut().take(Self::L) {
            *x = Self::E::from_usize(x.to_usize());
        }
        Self::load(self.token(), &a)
    }
}

/// The instruction sets rankwise can dispatch to. More may be added in minor releases, so
/// a `match` outside this crate needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum Isa {
    /// Portable Rust: fixed-size arrays the compiler vectorizes for the baseline target.
    Scalar = 0,
    /// x86-64 AVX2: 8 f32 lanes.
    Avx2 = 1,
    /// x86-64 AVX-512 F/BW/DQ/VL: 16 f32 lanes.
    Avx512 = 2,
    /// aarch64 Advanced SIMD: 4 f32 lanes.
    Neon = 3,
    /// WebAssembly `simd128`: 4 f32 lanes. Compiled in, not detected: a wasm module built
    /// with `+simd128` always has it (and does not load on engines without it).
    Simd128 = 4,
}

impl Isa {
    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Avx2 => "avx2",
            Isa::Avx512 => "avx512",
            Isa::Neon => "neon",
            Isa::Simd128 => "simd128",
        }
    }

    pub fn from_name(s: &str) -> Option<Isa> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scalar" => Some(Isa::Scalar),
            "avx2" => Some(Isa::Avx2),
            "avx512" | "avx-512" => Some(Isa::Avx512),
            "neon" => Some(Isa::Neon),
            "simd128" | "wasm" => Some(Isa::Simd128),
            _ => None,
        }
    }

    /// f32 lanes per register.
    pub fn f32_lanes(self) -> usize {
        match self {
            Isa::Scalar => 8,
            Isa::Avx2 => 8,
            Isa::Avx512 => 16,
            Isa::Neon => 4,
            Isa::Simd128 => 4,
        }
    }

    /// Whether this CPU can run `self`.
    pub fn is_supported(self) -> bool {
        match self {
            Isa::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => avx2::Avx2::detect().is_some(),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => avx512::Avx512::detect().is_some(),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Isa::Neon => true,
            #[cfg(all(target_family = "wasm", target_feature = "simd128"))]
            Isa::Simd128 => true,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// Every ISA this CPU supports, fastest first.
    pub fn available() -> Vec<Isa> {
        [Isa::Avx512, Isa::Neon, Isa::Simd128, Isa::Avx2, Isa::Scalar]
            .into_iter()
            .filter(|i| i.is_supported())
            .collect()
    }

    /// The fastest ISA this CPU supports, ignoring overrides.
    pub fn best() -> Isa {
        Isa::available()[0]
    }
}

impl core::fmt::Display for Isa {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

use std::sync::atomic::{AtomicU8, Ordering};

/// 255 = no programmatic override.
static OVERRIDE: AtomicU8 = AtomicU8::new(255);

/// Force an ISA for subsequent calls in this process (`None` restores detection).
///
/// Errors if the CPU cannot run the requested ISA.
pub fn set_isa_override(isa: Option<Isa>) -> crate::Result<()> {
    match isa {
        None => OVERRIDE.store(255, Ordering::Relaxed),
        Some(i) => {
            if !i.is_supported() {
                return Err(crate::Error::UnsupportedIsa(i.name()));
            }
            OVERRIDE.store(i as u8, Ordering::Relaxed)
        }
    }
    Ok(())
}

/// The ISA forced with [`set_isa_override`], if any (not `RANKWISE_ISA`).
pub fn isa_override() -> Option<Isa> {
    match OVERRIDE.load(Ordering::Relaxed) {
        255 => None,
        0 => Some(Isa::Scalar),
        1 => Some(Isa::Avx2),
        2 => Some(Isa::Avx512),
        3 => Some(Isa::Neon),
        _ => Some(Isa::Simd128),
    }
}

/// The ISA a call will use: an explicit request, else [`set_isa_override`], else the
/// `RANKWISE_ISA` environment variable, else the fastest supported ISA.
pub fn resolve_isa(requested: Option<Isa>) -> crate::Result<Isa> {
    let pick = |i: Isa| -> crate::Result<Isa> {
        if i.is_supported() {
            Ok(i)
        } else {
            Err(crate::Error::UnsupportedIsa(i.name()))
        }
    };
    if let Some(i) = requested {
        return pick(i);
    }
    if let Some(i) = isa_override() {
        return pick(i);
    }
    if let Ok(s) = std::env::var("RANKWISE_ISA") {
        if !s.is_empty() && s != "auto" {
            let i = Isa::from_name(&s).ok_or(crate::Error::UnknownIsa(s))?;
            return pick(i);
        }
    }
    Ok(Isa::best())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_usize_truncates() {
        for (x, want) in
            [(0.0, 0), (0.5, 0), (1.0, 1), (1.5, 1), (2.5, 2), (3.5, 3), (7.5, 7), (65534.5, 65534), (65535.0, 65535)]
        {
            assert_eq!((x as f32).to_usize(), want, "f32 {x}");
            assert_eq!(x.to_usize(), want, "f64 {x}");
        }
    }

    /// Ranks: whole, fractional (truncate), negative and NaN (row 0), past the end (last row).
    fn gather_case<V: FVector>(t: V::Token) {
        let rows = 5;
        let buf: Vec<V::E> = (0..rows * V::L).map(V::E::from_usize).collect();
        let pick = [0.0, 1.5, 2.9, -1.0, f64::NAN, 100.0, 4.0, 3.0];
        let mut idx = [V::E::ZERO; MAXL];
        for (i, x) in idx.iter_mut().enumerate().take(V::L) {
            *x = V::E::from_f64(pick[i % pick.len()]);
        }
        let got = V::gather_rows(Rows::new(&buf, V::L, V::L), V::load(t, &idx));
        let mut out = [V::E::ZERO; MAXL];
        got.store(&mut out);
        for i in 0..V::L {
            let r = [0, 1, 2, 0, 0, rows - 1, 4, 3][i % pick.len()];
            assert_eq!(out[i].to_usize(), r * V::L + i, "lane {i} of {}", core::any::type_name::<V>());
        }
        // A pair gathers each half from its own lanes of every (two-vector) row.
        let prows = 3;
        let buf: Vec<V::E> = (0..prows * 2 * V::L).map(V::E::from_usize).collect();
        let rows = Rows::new(&buf, 2 * V::L, 2 * V::L);
        let p = pair::Pair::<V>::gather_rows(rows, pair::Pair(V::load(t, &idx), V::load(t, &idx)));
        let mut out = [V::E::ZERO; 2 * MAXL];
        p.store(&mut out);
        for i in 0..2 * V::L {
            let r = [0, 1, 2, 0, 0, prows - 1, prows - 1, prows - 1][(i % V::L) % pick.len()];
            assert_eq!(out[i].to_usize(), r * 2 * V::L + i, "pair lane {i} of {}", core::any::type_name::<V>());
        }
    }

    #[test]
    fn gather_rank_clamps_and_truncates_alike() {
        gather_case::<scalar::F32s>(());
        gather_case::<scalar::F64s>(());
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = avx2::Avx2::detect() {
            gather_case::<avx2::F32x8>(t);
            gather_case::<avx2::F64x4>(t);
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = avx512::Avx512::detect() {
            gather_case::<avx512::F32x16>(t);
            gather_case::<avx512::F64x8>(t);
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            let t = neon::Neon::new();
            gather_case::<neon::F32x4>(t);
            gather_case::<neon::F64x2>(t);
        }
        #[cfg(all(target_family = "wasm", target_feature = "simd128"))]
        {
            gather_case::<wasm::F32x4>(());
            gather_case::<wasm::F64x2>(());
        }
    }
}
