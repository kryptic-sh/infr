//! The SIMD tiers the CPU backend's code is compiled for, and the process-wide ceiling on them:
//! `kernels.cpu.max_tier` (`INFR_CPU_MAX_TIER`).
//!
//! The CPU backend's quantized dot kernels and [`crate::math`]'s slice functions each exist in
//! several versions, one per instruction set, and pick one at run time from the CPU's features.
//! [`active`] is the tier they all ask: the widest one the CPU has, or a narrower one when
//! [`set_max`] lowered the ceiling. One ceiling covers both, so a capped run executes the code an
//! older CPU (or one without the instructions, at [`SimdTier::Scalar`]) would.
//!
//! Each architecture has its own tiers above the shared [`SimdTier::Scalar`]: AVX2, AVX-512 and
//! AVX-512 VNNI on x86-64, the dot-product extension on aarch64 ([`SimdTier::ALL`] lists this
//! build's). Every tier's name parses on every architecture, so one configuration file serves
//! both; another architecture's tier ranks above every tier of this one, so as a ceiling it is a
//! tier this CPU lacks and is clamped like one: it runs the CPU's widest.
//!
//! Every tier computes the same value for every input, with two non-reference exceptions: integer
//! accumulations are exact in any order, and each floating-point expression is written once and
//! evaluated in the same order at every tier (`infr-cpu`'s `kernels/tier_tests.rs` and
//! `tests/math.rs` hold every kernel family and every slice function to that). The exceptions are
//! the CPU backend's F16 and BF16 dots outside reference mode (which from the AVX-512 tier up sum
//! 16 lanes wide, in another order than the narrower tiers) and the five x86-64 cross-block
//! vector-accumulated Bonsai `Q8x32` kernels (`Q2_0`, `PQ2_0`, `PTQ1_0`, `Q1_0`, `PQ1_0`, which
//! accumulate `f32` lanes across blocks instead of horizontal-adding each 32-element group;
//! `reference = true` stays bit-identical across every tier and architecture). Elsewhere the
//! ceiling changes only speed. It exists to run and test the narrow paths on a machine that has
//! wide ones.
//!
//! The tiers are cumulative: each one's [`SimdTier::supported`] requires every narrower tier's
//! features too, so a code path gated on "the active tier is at least X" may use the features of
//! X and of every tier below it.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::thread::ThreadId;

use crate::math;

/// Where the x86-64 tiers' discriminants start: right after [`SimdTier::Scalar`] on x86-64, and
/// above every native tier elsewhere, so there a foreign tier compares above the CPU's widest.
const X86_BASE: u8 = if cfg!(target_arch = "x86_64") { 1 } else { 16 };
/// Where the aarch64 tiers' discriminants start: [`X86_BASE`]'s rule for aarch64, and clear of
/// the x86-64 range on a third architecture, where both are foreign.
const ARM_BASE: u8 = if cfg!(target_arch = "aarch64") { 1 } else { 32 };

/// A SIMD tier. The order is the ceiling's order: this architecture's tiers run narrowest first
/// from [`SimdTier::Scalar`], and every other architecture's tiers rank above all of them (the
/// discriminants are chosen per target for that), so `min` against the CPU's widest tier clamps
/// a foreign ceiling to it and [`allows`] never allows a foreign tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum SimdTier {
    /// The portable code: the kernels' `*_scalar` functions and the math slices' baseline
    /// loops, compiled for the build's own target (SSE2 on a baseline x86-64 build, NEON on
    /// aarch64, whatever `-C target-cpu` enables otherwise). The only tier on any other
    /// architecture.
    Scalar = 0,
    /// AVX2 (x86-64).
    Avx2 = X86_BASE,
    /// AVX-512 F, DQ, VL and BW (x86-64), with AVX2.
    Avx512 = X86_BASE + 1,
    /// AVX-512 VNNI on top of [`SimdTier::Avx512`] (x86-64): the int8 GEMM and batch kernels
    /// that have a VNNI form. The math slices have none and run their AVX-512 loops here.
    Avx512Vnni = X86_BASE + 2,
    /// NEON with the dot-product extension (aarch64 `dotprod`, Armv8.2's `sdot`): the int8
    /// kernels that have a NEON form. Every Apple M-series core has it, as do recent Arm server
    /// cores. The math slices have no form of their own and run their baseline loops here.
    Dotprod = ARM_BASE,
}

impl SimdTier {
    /// This architecture's tiers, narrowest first: the tiers a CPU running this build can have,
    /// which every "each tier the host has" loop walks.
    #[cfg(target_arch = "x86_64")]
    pub const ALL: [Self; 4] = [Self::Scalar, Self::Avx2, Self::Avx512, Self::Avx512Vnni];
    /// This architecture's tiers, narrowest first: the tiers a CPU running this build can have,
    /// which every "each tier the host has" loop walks.
    #[cfg(target_arch = "aarch64")]
    pub const ALL: [Self; 2] = [Self::Scalar, Self::Dotprod];
    /// This architecture's tiers, narrowest first: the tiers a CPU running this build can have,
    /// which every "each tier the host has" loop walks.
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub const ALL: [Self; 1] = [Self::Scalar];

    /// Every tier of every architecture: the names `kernels.cpu.max_tier` accepts.
    pub const NAMED: [Self; 5] = [
        Self::Scalar,
        Self::Avx2,
        Self::Avx512,
        Self::Avx512Vnni,
        Self::Dotprod,
    ];

    /// The tier's name as `kernels.cpu.max_tier` spells it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
            Self::Avx512Vnni => "avx512vnni",
            Self::Dotprod => "dotprod",
        }
    }

    /// The tier named `s` (as [`SimdTier::name`] spells it, ASCII case ignored), of any
    /// architecture.
    pub fn parse(s: &str) -> Option<Self> {
        Self::NAMED
            .into_iter()
            .find(|t| t.name().eq_ignore_ascii_case(s.trim()))
    }

    /// Whether the tier is one of this architecture's ([`SimdTier::ALL`]).
    pub fn native(self) -> bool {
        Self::ALL.contains(&self)
    }

    /// Whether this CPU can run the tier, and with it every narrower one.
    pub fn supported(self) -> bool {
        match self {
            Self::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => {
                Self::Avx2.supported()
                    && is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512dq")
                    && is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("avx512bw")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vnni => Self::Avx512.supported() && is_x86_feature_detected!("avx512vnni"),
            #[cfg(not(target_arch = "x86_64"))]
            Self::Avx2 | Self::Avx512 | Self::Avx512Vnni => false,
            // NEON is part of every aarch64 target; `dotprod` is part of macOS's
            // (`aarch64-apple-darwin`: a constant there) and a run-time feature on the others,
            // iOS's and Linux's included.
            #[cfg(target_arch = "aarch64")]
            Self::Dotprod => {
                cfg!(target_feature = "dotprod")
                    || std::arch::is_aarch64_feature_detected!("dotprod")
            }
            #[cfg(not(target_arch = "aarch64"))]
            Self::Dotprod => false,
        }
    }

    /// The widest tier this CPU supports.
    pub fn best() -> Self {
        Self::ALL
            .into_iter()
            .rev()
            .find(|t| t.supported())
            .unwrap_or(Self::Scalar)
    }

    /// The math slices' tier this one runs ([`math::Tier`]: they have no VNNI form, and no
    /// aarch64 form beyond the baseline loops).
    pub fn math(self) -> math::Tier {
        match self {
            Self::Scalar | Self::Dotprod => math::Tier::Baseline,
            Self::Avx2 => math::Tier::Avx2,
            Self::Avx512 | Self::Avx512Vnni => math::Tier::Avx512,
        }
    }
}

/// Packed active tier + capped bit:
/// - `0` until the first call resolves [`SimdTier::best`];
/// - otherwise `(tier as u8 + 1) | (CAPPED_BIT if tier < best else 0)`.
///
/// Packing both into one `AtomicU8` guarantees `active()`, `allows()`, and `capped()` cannot
/// observe a torn pair across a concurrent [`set_max`].
static STATE: AtomicU8 = AtomicU8::new(0);
const TIER_MASK: u8 = 0x7f;
const CAPPED_BIT: u8 = 0x80;

fn encode(t: SimdTier) -> u8 {
    debug_assert!(t.native(), "{t:?} is not one of this architecture's tiers");
    t as u8 + 1
}

fn decode(s: u8) -> SimdTier {
    SimdTier::ALL[(s & TIER_MASK) as usize - 1]
}

/// The tier code runs at: the one [`set_max`] last chose, else [`SimdTier::best`], installed on
/// first use.
#[inline]
pub fn active() -> SimdTier {
    match STATE.load(Ordering::Acquire) {
        0 => install_first(SimdTier::best()),
        s => decode(s),
    }
}

/// Whether code of tier `t` may run: `active() >= t`, as one acquire load, bit-mask, and integer
/// comparison. Every SIMD dispatch in the CPU backend asks this per call (per weight row, for the
/// batch kernels), so it is kept to that. False for every other architecture's tier.
#[inline(always)]
pub fn allows(t: SimdTier) -> bool {
    match STATE.load(Ordering::Acquire) {
        0 => allows_first(t),
        // `encode(a) = a + 1`, so `a >= t` is `encode(a) > t`.
        s => (s & TIER_MASK) > t as u8,
    }
}

#[cold]
#[inline(never)]
fn allows_first(t: SimdTier) -> bool {
    active() >= t
}

/// Install `auto` as the active tier only if nothing is active yet, and return the active tier:
/// a first use racing a [`set_max`] must not overwrite the tier that call chose.
#[cold]
fn install_first(auto: SimdTier) -> SimdTier {
    // `auto` is `SimdTier::best()`, so `CAPPED_BIT` is unset.
    match STATE.compare_exchange(0, encode(auto), Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => auto,
        Err(s) => decode(s),
    }
}

/// Whether [`set_max`] put a ceiling below [`SimdTier::best`] in force. The CPU backend reads it
/// once per graph to choose between its two compilations of the interpreter: with no ceiling, the
/// dispatch it compiles from the CPU feature checks alone, which a build that already has the
/// features (`target-cpu=native`, or `dotprod` on `aarch64-apple-darwin`) folds to a constant; under
/// one, the dispatch that asks [`allows`] at every call.
#[inline]
pub fn capped() -> bool {
    (STATE.load(Ordering::Acquire) & CAPPED_BIT) != 0
}

struct GuardState {
    owner: Option<ThreadId>,
    depth: usize,
}

static GUARD: Mutex<GuardState> = Mutex::new(GuardState {
    owner: None,
    depth: 0,
});
static GUARD_CV: Condvar = Condvar::new();

/// Scoped exclusive guard over the process-wide SIMD tier ceiling.
///
/// Tests that change or assert on the process-wide ceiling (`set_max`, `CpuBackend::new_with`
/// with `max_tier`, `active`, `capped`) hold this guard so concurrent tests in the same test
/// binary cannot overwrite or observe each other's temporary ceiling.
///
/// Re-entrant on the thread holding the guard: [`set_max`] calls from the owning thread succeed
/// immediately, while [`set_max`] calls from any other thread block until the guard is dropped.
/// Acquiring the outermost guard resets the ceiling to uncapped (`None`), and dropping the
/// outermost guard restores it to uncapped (`None`).
pub struct SimdTierGuard {
    _not_send: PhantomData<*const ()>,
}

impl SimdTierGuard {
    /// Acquire exclusive control over the process-wide SIMD tier ceiling, waiting if another
    /// thread currently holds a [`SimdTierGuard`].
    pub fn new() -> Self {
        let me = std::thread::current().id();
        let mut st = GUARD.lock().unwrap_or_else(PoisonError::into_inner);
        while st.depth > 0 && st.owner != Some(me) {
            st = GUARD_CV.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
        if st.depth == 0 {
            store_max(None);
        }
        st.owner = Some(me);
        st.depth += 1;
        Self {
            _not_send: PhantomData,
        }
    }
}

impl Default for SimdTierGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SimdTierGuard {
    fn drop(&mut self) {
        let mut st = GUARD.lock().unwrap_or_else(PoisonError::into_inner);
        st.depth -= 1;
        if st.depth == 0 {
            store_max(None);
            st.owner = None;
            GUARD_CV.notify_all();
        }
    }
}

fn store_max(max: Option<SimdTier>) -> SimdTier {
    let best = SimdTier::best();
    let tier = max.map_or(best, |m| m.min(best));
    let packed = encode(tier) | if tier < best { CAPPED_BIT } else { 0 };
    STATE.store(packed, Ordering::Release);
    tier
}

/// Run at most `max` from now on (`None`: no ceiling, the widest tier the CPU has), and return
/// the tier that is now active. A ceiling above what the CPU supports is clamped to
/// [`SimdTier::best`]: it is a ceiling, not a demand. Another architecture's tier ranks above
/// every tier of this one, so it is clamped the same way. This is the `kernels.cpu.max_tier`
/// debug setting, and it is process-wide: the last call wins for every thread and every backend.
///
/// If another thread currently holds a [`SimdTierGuard`], this blocks until that guard is
/// dropped so concurrent ceiling tests cannot overwrite one another.
pub fn set_max(max: Option<SimdTier>) -> SimdTier {
    let me = std::thread::current().id();
    let mut st = GUARD.lock().unwrap_or_else(PoisonError::into_inner);
    while st.depth > 0 && st.owner != Some(me) {
        st = GUARD_CV.wait(st).unwrap_or_else(PoisonError::into_inner);
    }
    store_max(max)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Names round-trip for every architecture's tiers, `ALL` is in the order the ceiling
    /// compares (the `Ord` derive and `encode` both rest on it), and every other architecture's
    /// tier ranks above this one's and is never supported.
    #[test]
    fn names_and_order() {
        for (i, t) in SimdTier::ALL.into_iter().enumerate() {
            assert!(t.native());
            assert_eq!(decode(encode(t)), t);
            assert_eq!(t as usize, i);
        }
        for t in SimdTier::NAMED {
            assert_eq!(SimdTier::parse(t.name()), Some(t));
            assert_eq!(SimdTier::parse(&t.name().to_uppercase()), Some(t));
        }
        assert!(SimdTier::ALL.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(SimdTier::parse("baseline"), None);
        assert_eq!(SimdTier::parse("neon"), None);
        let widest = SimdTier::ALL[SimdTier::ALL.len() - 1];
        let foreign: Vec<SimdTier> = SimdTier::NAMED
            .into_iter()
            .filter(|t| !t.native())
            .collect();
        assert_eq!(foreign.len() + SimdTier::ALL.len(), SimdTier::NAMED.len());
        for t in foreign {
            assert!(t > widest && !t.supported(), "{t:?}");
        }
        // Supported tiers are a prefix of `ALL`, the tiers being cumulative.
        let n = SimdTier::ALL.iter().filter(|t| t.supported()).count();
        assert!(SimdTier::ALL[..n].iter().all(|t| t.supported()));
        assert_eq!(SimdTier::best(), SimdTier::ALL[n - 1]);
    }

    /// The ceiling clamps to what the CPU has (another architecture's tier included), `None`
    /// restores the widest, and a first use that lost the race to [`set_max`] keeps the tier
    /// `set_max` chose. Turns red if `set_max` stores a tier the CPU lacks or `install_first`
    /// stores unconditionally.
    #[test]
    fn ceiling_clamps_and_first_use_never_overwrites() {
        let _guard = SimdTierGuard::new();
        for t in SimdTier::NAMED.into_iter().filter(|t| !t.supported()) {
            assert_eq!(set_max(Some(t)), SimdTier::best(), "{t:?}");
            assert_eq!(active(), SimdTier::best());
            assert!(!capped());
            assert!(!allows(t), "{t:?}");
        }
        assert_eq!(set_max(Some(SimdTier::Scalar)), SimdTier::Scalar);
        for t in SimdTier::NAMED {
            assert_eq!(allows(t), t == SimdTier::Scalar, "{t:?}");
        }
        assert_eq!(capped(), SimdTier::best() > SimdTier::Scalar);
        assert_eq!(install_first(SimdTier::best()), SimdTier::Scalar);
        assert_eq!(active(), SimdTier::Scalar);
        assert_eq!(math::tier(), math::Tier::Baseline);
        assert_eq!(set_max(None), SimdTier::best());
        assert_eq!(active(), SimdTier::best());
        assert!(!capped());
        for t in SimdTier::NAMED {
            assert_eq!(allows(t), t.supported(), "{t:?}");
        }
        assert_eq!(math::tier(), SimdTier::best().math());
    }

    /// The packed `STATE` atomic never tears `capped` from `active`, and `SimdTierGuard`
    /// serializes concurrent threads that alter the ceiling and restores `None` on drop.
    #[test]
    fn tier_guard_serializes_concurrent_ceilings_and_never_tears() {
        use std::sync::atomic::AtomicUsize;

        let _outer = SimdTierGuard::new();
        // Re-entrancy on the same thread works and preserves the outer guard.
        {
            let _inner = SimdTierGuard::new();
            assert_eq!(set_max(Some(SimdTier::Scalar)), SimdTier::Scalar);
            assert_eq!(active(), SimdTier::Scalar);
            assert_eq!(capped(), SimdTier::best() > SimdTier::Scalar);
        }
        // Dropping the inner guard does not reset while the outer guard is still held.
        assert_eq!(active(), SimdTier::Scalar);
        drop(_outer);
        assert_eq!(active(), SimdTier::best());
        assert!(!capped());

        let active_holders = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for i in 0..4 {
                let active_holders = &active_holders;
                s.spawn(move || {
                    let _g = SimdTierGuard::new();
                    assert_eq!(active_holders.fetch_add(1, Ordering::SeqCst), 0);
                    let want = if i % 2 == 0 {
                        Some(SimdTier::Scalar)
                    } else {
                        None
                    };
                    let got = set_max(want);
                    assert_eq!(active(), got);
                    assert_eq!(capped(), got < SimdTier::best());
                    // Single packed load always holds the invariant between tier and capped bit.
                    let raw = STATE.load(Ordering::Acquire);
                    assert_eq!((raw & CAPPED_BIT) != 0, decode(raw) < SimdTier::best());
                    assert_eq!(active_holders.fetch_sub(1, Ordering::SeqCst), 1);
                });
            }
        });
        assert_eq!(active(), SimdTier::best());
        assert!(!capped());
    }
}
