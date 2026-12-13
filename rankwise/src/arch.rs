//! Per-ISA instantiation of the generic engine.
//!
//! Every `run_*` and `net_*` function below is the one place where a target feature is
//! enabled; the generic kernels and the vector methods they call are `#[inline(always)]`,
//! so they compile into these functions with the right instructions.

use crate::clip::ClipPlan;
use crate::engine::{self, scratch, Blk, Job, Scratch, Unit};
use crate::net::{self, NetPlan};
use crate::rolling;
use crate::rows::RowIo;
use crate::simd::pair::Pair;
use crate::simd::{FVector, Isa, Vector};
use crate::spec::DType;

/// A vector type that can run comparator networks.
pub(crate) trait SortVec: Vector {
    fn apply_net(t: Self::Token, b: &mut [Self], plan: &NetPlan);
    /// Reject, combine and write one sorted block. Like the networks, this is its own
    /// function per vector type rather than inlined into the per-ISA block loop, which keeps
    /// that function (and its compile time) from growing with every rejection algorithm.
    fn clip<A: Arch<Token = Self::Token>>(
        t: Self::Token,
        job: &Job,
        plan: &ClipPlan,
        blk: &Blk<Self>,
        scratch: &mut Scratch<A>,
    );
}

impl<V: SortVec> SortVec for Pair<V> {
    #[inline(always)]
    fn apply_net(_: V::Token, b: &mut [Self], plan: &NetPlan) {
        net::apply_interp::<Self>(b, plan)
    }
    fn clip<A: Arch<Token = V::Token>>(_: V::Token, _: &Job, _: &ClipPlan, _: &Blk<Self>, _: &mut Scratch<A>) {
        unreachable!("paired vectors only run inside a clip")
    }
}

/// The clip instances a sort dtype can reach, so no other (sort, compute) pair is compiled.
/// Statistics narrower than the sort vector run in pairs (f64 statistics on f32 or u16
/// data), so two independent dependency chains share the instruction stream.
pub(crate) trait ClipCompute: crate::simd::Element {
    fn clip<S: SortVec<E = Self>, A: Arch<Token = S::Token>>(
        t: S::Token,
        job: &Job,
        plan: &ClipPlan,
        blk: &Blk<S>,
        sc: &mut Scratch<A>,
    );
}

/// Compute vectors a clip needs: the stack, the deviations (padded to `net_len` for the
/// bitonic merger), and two prefix-sum rows of n + 1.
#[inline(always)]
fn clip_len(job: &Job) -> usize {
    3 * job.n + 2 + crate::net::net_len(job.n)
}

impl ClipCompute for f32 {
    #[inline(always)]
    fn clip<S: SortVec<E = f32>, A: Arch<Token = S::Token>>(
        t: S::Token,
        job: &Job,
        plan: &ClipPlan,
        blk: &Blk<S>,
        sc: &mut Scratch<A>,
    ) {
        let len = clip_len(job);
        if plan.f32 {
            crate::clip::clip_block::<S, A::F32>(job, plan, blk, scratch(&mut sc.f32, len, t))
        } else {
            crate::clip::clip_block::<S, Pair<A::F64>>(job, plan, blk, scratch(&mut sc.pair, len, t))
        }
    }
}
impl ClipCompute for f64 {
    #[inline(always)]
    fn clip<S: SortVec<E = f64>, A: Arch<Token = S::Token>>(
        t: S::Token,
        job: &Job,
        plan: &ClipPlan,
        blk: &Blk<S>,
        sc: &mut Scratch<A>,
    ) {
        // f32 precision needs f32 data (plan.rs), so this is the only instance
        crate::clip::clip_block::<S, A::F64>(job, plan, blk, scratch(&mut sc.f64, clip_len(job), t))
    }
}
impl ClipCompute for u16 {
    #[inline(always)]
    fn clip<S: SortVec<E = u16>, A: Arch<Token = S::Token>>(
        t: S::Token,
        job: &Job,
        plan: &ClipPlan,
        blk: &Blk<S>,
        sc: &mut Scratch<A>,
    ) {
        crate::clip::clip_block::<S, Pair<A::F64>>(job, plan, blk, scratch(&mut sc.pair, clip_len(job), t))
    }
}

/// `clip_block` for sort vector `S` in the precision the plan asks for.
#[inline(always)]
fn clip_in<S: SortVec, A: Arch<Token = S::Token>>(
    t: S::Token,
    job: &Job,
    plan: &ClipPlan,
    blk: &Blk<S>,
    sc: &mut Scratch<A>,
) where
    S::E: ClipCompute,
{
    <S::E as ClipCompute>::clip::<S, A>(t, job, plan, blk, sc)
}

/// The three vector types of one ISA, which share its token.
pub(crate) trait Arch: 'static {
    type Token: Copy;
    type F32: SortVec<Token = Self::Token> + FVector<E = f32>;
    type F64: SortVec<Token = Self::Token> + FVector<E = f64>;
    type U16: SortVec<E = u16, Token = Self::Token>;
}

/// The ISA a job runs on, with the token that proves this CPU supports it.
#[derive(Clone, Copy)]
pub(crate) enum Dispatch {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2(crate::simd::avx2::Avx2),
    #[cfg(target_arch = "x86_64")]
    Avx512(crate::simd::avx512::Avx512),
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon(crate::simd::neon::Neon),
    #[cfg(all(target_family = "wasm", target_feature = "simd128"))]
    Simd128,
}

impl Dispatch {
    /// `None` if this CPU cannot run `isa`.
    pub fn new(isa: Isa) -> Option<Dispatch> {
        match isa {
            Isa::Scalar => Some(Dispatch::Scalar),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => crate::simd::avx2::Avx2::detect().map(Dispatch::Avx2),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => crate::simd::avx512::Avx512::detect().map(Dispatch::Avx512),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Isa::Neon => Some(Dispatch::Neon(crate::simd::neon::Neon::new())),
            #[cfg(all(target_family = "wasm", target_feature = "simd128"))]
            Isa::Simd128 => Some(Dispatch::Simd128),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }
}

pub(crate) struct ScalarArch;
mod scalar_impl {
    use super::*;
    use crate::simd::scalar::{F32s, F64s, U16s};
    impl Arch for ScalarArch {
        type Token = ();
        type F32 = F32s;
        type F64 = F64s;
        type U16 = U16s;
    }
    macro_rules! sv {
        ($t:ty) => {
            impl SortVec for $t {
                #[inline(never)]
                fn apply_net(_: (), b: &mut [Self], plan: &NetPlan) {
                    net::apply::<Self>(b, plan)
                }
                #[inline(never)]
                fn clip<A: Arch<Token = ()>>(t: (), job: &Job, plan: &ClipPlan, blk: &Blk<Self>, sc: &mut Scratch<A>) {
                    clip_in::<Self, A>(t, job, plan, blk, sc)
                }
            }
        };
    }
    sv!(F32s);
    sv!(F64s);
    sv!(U16s);
    pub(crate) fn run(job: &Job, io: RowIo<'_>, u: Unit) {
        if job.windows.is_some() {
            return roll(job, io, u);
        }
        match job.sdt {
            DType::F32 => engine::run_unit::<ScalarArch, F32s>(job, io, u, ()),
            DType::F64 => engine::run_unit::<ScalarArch, F64s>(job, io, u, ()),
            _ => engine::run_unit::<ScalarArch, U16s>(job, io, u, ()),
        }
    }
    #[inline(never)]
    fn roll(job: &Job, io: RowIo<'_>, u: Unit) {
        match job.sdt {
            DType::F32 => rolling::run_unit::<ScalarArch, F32s>(job, io, u, ()),
            DType::F64 => rolling::run_unit::<ScalarArch, F64s>(job, io, u, ()),
            _ => rolling::run_unit::<ScalarArch, U16s>(job, io, u, ()),
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use crate::simd::avx2::{Avx2, F32x8, F64x4, U16x16};
    use crate::simd::avx512::{Avx512, F32x16, F64x8, U16x32};

    pub(crate) struct Avx2Arch;
    pub(crate) struct Avx512Arch;
    impl Arch for Avx2Arch {
        type Token = Avx2;
        type F32 = F32x8;
        type F64 = F64x4;
        type U16 = U16x16;
    }
    impl Arch for Avx512Arch {
        type Token = Avx512;
        type F32 = F32x16;
        type F64 = F64x8;
        type U16 = U16x32;
    }

    macro_rules! entries {
        ($feat:literal, $tok:ty, $arch:ty, $net:ident, $clip:ident, $run:ident, $run_tf:ident, $roll_tf:ident,
         $( $v:ty => $dt:path ),* ) => {
            $(
                impl SortVec for $v {
                    #[inline(always)]
                    fn apply_net(_: $tok, b: &mut [Self], plan: &NetPlan) {
                        // SAFETY: the token proves this CPU supports the target features.
                        unsafe { $net::<$v>(b, plan) }
                    }
                    #[inline(always)]
                    fn clip<A: Arch<Token = $tok>>(
                        t: $tok,
                        job: &Job,
                        plan: &ClipPlan,
                        blk: &Blk<Self>,
                        sc: &mut Scratch<A>,
                    ) {
                        // SAFETY: the token proves this CPU supports the target features.
                        unsafe { $clip::<$v, A>(t, job, plan, blk, sc) }
                    }
                }
            )*
            #[target_feature(enable = $feat)]
            fn $net<V: Vector>(b: &mut [V], plan: &NetPlan) {
                net::apply::<V>(b, plan)
            }
            #[target_feature(enable = $feat)]
            fn $clip<V: SortVec, A: Arch<Token = V::Token>>(
                t: V::Token,
                job: &Job,
                plan: &ClipPlan,
                blk: &Blk<V>,
                sc: &mut Scratch<A>,
            ) where
                V::E: ClipCompute,
            {
                clip_in::<V, A>(t, job, plan, blk, sc)
            }
            pub(crate) fn $run(t: $tok, job: &Job, io: RowIo<'_>, u: Unit) {
                // SAFETY: the token proves this CPU supports the target features.
                unsafe { $run_tf(t, job, io, u) }
            }
            #[target_feature(enable = $feat)]
            fn $run_tf(t: $tok, job: &Job, io: RowIo<'_>, u: Unit) {
                if job.windows.is_some() {
                    return $roll_tf(t, job, io, u);
                }
                match job.sdt {
                    $( $dt => engine::run_unit::<$arch, $v>(job, io, u, t), )*
                    _ => unreachable!(),
                }
            }
            // A frame of its own: inlined, the moving-window kernel's locals would add to
            // every static call's stack (unoptimized builds keep a slot per temporary).
            #[target_feature(enable = $feat)]
            #[inline(never)]
            fn $roll_tf(t: $tok, job: &Job, io: RowIo<'_>, u: Unit) {
                match job.sdt {
                    $( $dt => rolling::run_unit::<$arch, $v>(job, io, u, t), )*
                    _ => unreachable!(),
                }
            }
        };
    }
    entries!("avx2", Avx2, Avx2Arch, net_avx2, clip_avx2, run_avx2, run_avx2_tf, roll_avx2_tf,
        F32x8 => DType::F32, F64x4 => DType::F64, U16x16 => DType::U16);
    entries!("avx512f,avx512bw,avx512dq,avx512vl", Avx512, Avx512Arch, net_avx512, clip_avx512, run_avx512,
        run_avx512_tf, roll_avx512_tf,
        F32x16 => DType::F32, F64x8 => DType::F64, U16x32 => DType::U16);
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod arm {
    use super::*;
    use crate::simd::neon::{F32x4, F64x2, Neon, U16x8};
    pub(crate) struct NeonArch;
    impl Arch for NeonArch {
        type Token = Neon;
        type F32 = F32x4;
        type F64 = F64x2;
        type U16 = U16x8;
    }
    macro_rules! sv {
        ($t:ty) => {
            impl SortVec for $t {
                #[inline(never)]
                fn apply_net(_: Neon, b: &mut [Self], plan: &NetPlan) {
                    net::apply::<Self>(b, plan)
                }
                #[inline(never)]
                fn clip<A: Arch<Token = Neon>>(
                    t: Neon,
                    job: &Job,
                    plan: &ClipPlan,
                    blk: &Blk<Self>,
                    sc: &mut Scratch<A>,
                ) {
                    clip_in::<Self, A>(t, job, plan, blk, sc)
                }
            }
        };
    }
    sv!(F32x4);
    sv!(F64x2);
    sv!(U16x8);
    pub(crate) fn run(t: Neon, job: &Job, io: RowIo<'_>, u: Unit) {
        if job.windows.is_some() {
            return roll(t, job, io, u);
        }
        match job.sdt {
            DType::F32 => engine::run_unit::<NeonArch, F32x4>(job, io, u, t),
            DType::F64 => engine::run_unit::<NeonArch, F64x2>(job, io, u, t),
            _ => engine::run_unit::<NeonArch, U16x8>(job, io, u, t),
        }
    }
    #[inline(never)]
    fn roll(t: Neon, job: &Job, io: RowIo<'_>, u: Unit) {
        match job.sdt {
            DType::F32 => rolling::run_unit::<NeonArch, F32x4>(job, io, u, t),
            DType::F64 => rolling::run_unit::<NeonArch, F64x2>(job, io, u, t),
            _ => rolling::run_unit::<NeonArch, U16x8>(job, io, u, t),
        }
    }
}

#[cfg(all(target_family = "wasm", target_feature = "simd128"))]
mod wasm {
    use super::*;
    use crate::simd::wasm::{F32x4, F64x2, U16x8};
    pub(crate) struct Simd128Arch;
    impl Arch for Simd128Arch {
        type Token = ();
        type F32 = F32x4;
        type F64 = F64x2;
        type U16 = U16x8;
    }
    macro_rules! sv {
        ($t:ty) => {
            impl SortVec for $t {
                #[inline(never)]
                fn apply_net(_: (), b: &mut [Self], plan: &NetPlan) {
                    net::apply::<Self>(b, plan)
                }
                #[inline(never)]
                fn clip<A: Arch<Token = ()>>(t: (), job: &Job, plan: &ClipPlan, blk: &Blk<Self>, sc: &mut Scratch<A>) {
                    clip_in::<Self, A>(t, job, plan, blk, sc)
                }
            }
        };
    }
    sv!(F32x4);
    sv!(F64x2);
    sv!(U16x8);
    pub(crate) fn run(job: &Job, io: RowIo<'_>, u: Unit) {
        if job.windows.is_some() {
            return roll(job, io, u);
        }
        match job.sdt {
            DType::F32 => engine::run_unit::<Simd128Arch, F32x4>(job, io, u, ()),
            DType::F64 => engine::run_unit::<Simd128Arch, F64x2>(job, io, u, ()),
            _ => engine::run_unit::<Simd128Arch, U16x8>(job, io, u, ()),
        }
    }
    #[inline(never)]
    fn roll(job: &Job, io: RowIo<'_>, u: Unit) {
        match job.sdt {
            DType::F32 => rolling::run_unit::<Simd128Arch, F32x4>(job, io, u, ()),
            DType::F64 => rolling::run_unit::<Simd128Arch, F64x2>(job, io, u, ()),
            _ => rolling::run_unit::<Simd128Arch, U16x8>(job, io, u, ()),
        }
    }
}

/// Run one unit of work on the dispatched ISA.
pub(crate) fn run(d: Dispatch, job: &Job, io: RowIo<'_>, u: Unit) {
    match d {
        #[cfg(target_arch = "x86_64")]
        Dispatch::Avx512(t) => x86::run_avx512(t, job, io, u),
        #[cfg(target_arch = "x86_64")]
        Dispatch::Avx2(t) => x86::run_avx2(t, job, io, u),
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Dispatch::Neon(t) => arm::run(t, job, io, u),
        #[cfg(all(target_family = "wasm", target_feature = "simd128"))]
        Dispatch::Simd128 => wasm::run(job, io, u),
        Dispatch::Scalar => scalar_impl::run(job, io, u),
    }
}

/// Widest stack the unrolled networks handle for this ISA and sort dtype.
pub(crate) fn unroll_for(isa: Isa, dt: DType) -> usize {
    use crate::simd::scalar::{F32s, F64s, U16s};
    let s = match dt {
        DType::F32 => F32s::UNROLL,
        DType::F64 => F64s::UNROLL,
        _ => U16s::UNROLL,
    };
    match isa {
        Isa::Scalar => s,
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => {
            use crate::simd::avx2::*;
            match dt {
                DType::F32 => F32x8::UNROLL,
                DType::F64 => F64x4::UNROLL,
                _ => U16x16::UNROLL,
            }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => {
            use crate::simd::avx512::*;
            match dt {
                DType::F32 => F32x16::UNROLL,
                DType::F64 => F64x8::UNROLL,
                _ => U16x32::UNROLL,
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Isa::Neon => {
            use crate::simd::neon::*;
            match dt {
                DType::F32 => F32x4::UNROLL,
                DType::F64 => F64x2::UNROLL,
                _ => U16x8::UNROLL,
            }
        }
        #[cfg(all(target_family = "wasm", target_feature = "simd128"))]
        Isa::Simd128 => {
            use crate::simd::wasm::*;
            match dt {
                DType::F32 => F32x4::UNROLL,
                DType::F64 => F64x2::UNROLL,
                _ => U16x8::UNROLL,
            }
        }
        #[allow(unreachable_patterns)]
        _ => s,
    }
}

/// Lanes per vector for this ISA and sort dtype.
pub(crate) fn lanes_for(isa: Isa, dt: DType) -> usize {
    let f = isa.f32_lanes();
    match dt {
        DType::F64 => f / 2,
        DType::U16 => f * 2,
        _ => f,
    }
}
