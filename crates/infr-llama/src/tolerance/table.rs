//! How far a GPU may be from the CPU reference, per path class.

use super::metrics::RunScore;

pub use super::check::{Check, Limit};

/// The kind of arithmetic a GPU configuration runs, which decides how far from the CPU reference
/// it can legitimately land.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathClass {
    /// Float activations end to end: f32 or f16 weights, or quantized weights with every
    /// int8-activation kernel off (`kernels.vulkan` `i8_dot`, `mmq`, `mrow` off, and the tuning
    /// parameters `mmv_mw.decode_int8` and `gemm_i8cm_kq.enabled` pinned off), and
    /// the f16 KV cache. What is left is the GPU's own float
    /// rounding: f16 activations into the coopmat GEMMs, f16 attention, reduction order.
    Float,
    /// Quantized weights through the int8-activation kernels (the production default): the int8
    /// cooperative-matrix and dp4a prefill GEMMs, the `mmq` GEMMs, the int8 multi-row and decode
    /// GEMVs. Each quantizes its activations per 32-element block, which the CPU reference does
    /// not, so the distance is dominated by that quantization.
    Int8,
    /// [`PathClass::Float`] with the whole cooperative-matrix tier off as well
    /// (`kernels.vulkan.coopmat`), so the batched prefill's GEMMs take f32 operands on every
    /// device. A model has a row here when its Float row is dominated by the f16 operands of the
    /// cooperative-matrix prefill GEMMs and so cannot be tight; this class is then its fine check
    /// of what still runs. With the tier off and `gemm.kq_fma` at its default (`false`), the
    /// kernels that serve those GEMMs are not built either (`splitk_reduce` and `store_f16`, on
    /// the RX 7900 XTX under RADV), so on a device with the tier they, like the GEMMs, are scored
    /// only under the model's Float row; with `gemm.kq_fma` enabled, its split-K path builds
    /// `splitk_reduce` as well.
    FloatNoCoopmat,
    /// [`PathClass::Float`] with an 8-bit KV cache (`q8_0` K and V), scored against the CPU
    /// reference running the same cache format.
    KvQ8,
}

/// The largest distance a configuration of one [`PathClass`] may show against the CPU reference,
/// per metric, over one run's positions of one phase (prefill or decode).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    /// Largest KL(reference ‖ test) at any position.
    pub kl_max: f64,
    /// Largest mean KL over the run's positions.
    pub kl_mean: f64,
    /// Smallest top-k probability cosine at any position.
    pub topk_cos_min: f64,
    /// Largest centred logit deviation, relative to the reference row's range.
    pub logit_dev_max: f64,
    /// The reference top-2 margin (nats) above which top-1 must agree.
    pub near_tie: f64,
    /// Largest number of tokens the test may rank above the reference's top-1.
    pub rank_max: usize,
}

/// How many leading positions of a sequence are scored as their own phase with their own bound
/// ([`Entry::first`]). Position 0's hidden state carries a model's largest activations, the
/// quantized paths miss it by far the most (Qwen3's, gemma-3's and LFM3's worst int8 KL is at
/// position 0 or 1), and a bound set over every position together would be that row's bound.
pub const FIRST_ROWS: usize = 2;

/// Fewest positions per phase (prefill or decode, every prompt of a case together) whose
/// reference margin clears [`Tolerance::near_tie`]: a phase where (almost) every position is a
/// near tie would leave its top-1 check vacuous. The first-rows phase has too few rows to be held
/// to it.
pub const MIN_TOP1_SCORED: usize = 16;

/// One row of the tolerance table: a model (its GGUF file name, or a synthetic model's name in
/// the GPU tolerance tests) and a path class, with the bound for the first [`FIRST_ROWS`]
/// positions and the bound for every other position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    pub model: &'static str,
    pub class: PathClass,
    /// Every position from [`FIRST_ROWS`] on, prefill and decode.
    pub steady: Tolerance,
    /// The first [`FIRST_ROWS`] positions.
    pub first: Tolerance,
    /// A routed-expert (MoE) model's row: the reference margin, in selection score
    /// (`seam::Routing::scores`), above which the backend's own router must select the experts
    /// the reference's did, at every position and layer (`metrics::RouteScore`). `None` for a
    /// model with no router-selected layer.
    pub route_near_tie: Option<f64>,
}

/// A [`Tolerance`], positionally: KL max, KL mean, top-k cosine min, logit deviation max, near-tie
/// margin, rank max.
const fn t(
    kl_max: f64,
    kl_mean: f64,
    topk_cos_min: f64,
    logit_dev_max: f64,
    near_tie: f64,
    rank_max: usize,
) -> Tolerance {
    Tolerance {
        kl_max,
        kl_mean,
        topk_cos_min,
        logit_dev_max,
        near_tie,
        rank_max,
    }
}

/// One [`TABLE`] row.
const fn row(model: &'static str, class: PathClass, steady: Tolerance, first: Tolerance) -> Entry {
    Entry {
        model,
        class,
        steady,
        first,
        route_near_tie: None,
    }
}

/// One [`TABLE`] row of a routed-expert model, with its routing near tie.
const fn moe_row(
    model: &'static str,
    class: PathClass,
    steady: Tolerance,
    first: Tolerance,
    route_near_tie: f64,
) -> Entry {
    Entry {
        model,
        class,
        steady,
        first,
        route_near_tie: Some(route_near_tie),
    }
}

use PathClass::{Float, FloatNoCoopmat, Int8, KvQ8};

/// The tolerance table. Rows are per model as well as per class because the same arithmetic
/// lands at very different distances on different models (gemma-3-1b is about a hundred times more
/// sensitive than Qwen3-0.6B in both classes), so one value per class would have to admit the most
/// sensitive model's noise everywhere.
///
/// **Provenance.** Measured by `measure_gpu_tolerance` (`tests/gpu_tolerance.rs`, its `PROMPTS`,
/// `N_DECODE` forced decode steps, prefill at the default chunk and at `SMALL_UBATCH` rows) on
/// branch `feat/gpu-tolerance`, Windows 11, AMD proprietary driver (`driver_version=0x800161` in
/// `infr tune show`): `Vulkan0` RX 7900 XTX (RDNA3), native and forced wave64, tuning rows on and
/// off; `Vulkan1` the Ryzen 9950X3D's integrated GPU (RDNA2), only what `docs/testing/gpu-tolerance.md`
/// lists. Re-derived 2026-11-18 with the first rows split out.
///
/// **gemma-3's rows, 2026-11-23.** Its Float row was split in two and its Int8 row's steady
/// near-tie margin raised, from `measure_gpu_tolerance` on Linux 7.3.5-arch1-1, Mesa RADV
/// 26.3.1, headless: `Vulkan0` RX 7900 XTX (RADV NAVI31) and `Vulkan1` the integrated GPU (RADV
/// RAPHAEL_MENDOCINO). At the prompts' own ends: every gemma configuration of `GPU_CONFIGS`
/// with a class here, native lanes and forced wave64, tuning rows on and off (no row matches
/// RADV, so the two agree). At the `INFR_TOL_SPLIT` prompt ends `docs/testing/gpu-tolerance.md` lists:
/// native lanes only, and `gpu`, `gpu-float`, `gpu-float-static`, `gpu-float-nocoopmat` and
/// `gpu-float-nocoopmat-static` only (no `-ub32` configuration). The moved ends count toward
/// the two Float rows and not toward the Int8 row. The comment above each gemma row says which
/// figures it was set from.
///
/// **Llama-3.2-1B's and Qwen3-1.7B's rows, 2026-11-29**, from `measure_gpu_tolerance` at the
/// prompts' own ends, native lanes, tuning rows on, reference cache `on`, every configuration of
/// the three classes: on Windows, AMD proprietary driver 2.0.353, `main` at `d12f8835`, `Vulkan0`
/// RX 7900 XTX at its defaults and with `INFR_NO_COOPMAT=1`, and `Vulkan1` the Ryzen 9950X3D's
/// integrated GPU (RDNA2); and on Linux, Mesa ANV 26.3.1, at `5fe54a84`'s kernels (measured at
/// `08465124`, the same tree but for `docs/backlog.md`), the Intel Raptor Lake-U integrated GPU
/// (Xe-LP). The comment above each row says which device and configuration set each worst
/// value.
///
/// **Ternary-Bonsai-2-2B's rows, 2026-12-06**, from `measure_gpu_tolerance` at the prompts' own
/// ends, native lanes, tuning rows on, every configuration of the three classes, on Windows, AMD
/// proprietary driver 2.0.353, `main` at `9dd0e102` with `Op::Hadamard`
/// (`docs/models/bonsai.md`): `Vulkan0` RX 7900 XTX at its defaults and with
/// `INFR_NO_COOPMAT=1`, and `Vulkan1` the integrated GPU (RDNA2). The comment above each row says
/// which device and configuration set each worst value.
///
/// **How each value was set**, separately for the first rows and for the rest, from the worst
/// legitimate value over every device, configuration, prompt and phase: KL max and mean times 2;
/// the top-k cosine's distance from 1 times 2 (floored at 0.01 where a row has no usable cosine);
/// the logit deviation times 1.5; the rank at twice the worst plus one; the near-tie margin at 1.5
/// times the widest legitimate top-1 miss, and at least 0.25 nats (float) or 1 nat (int8, q8 KV).
/// `docs/testing/gpu-tolerance.md` gives both sides of each gap, and the rows where there is none.
///
/// **Switched cards.** On a device [`super::switch_over`] lists, no limit of a row fails a run:
/// the shadow gate replaces them. The greedy check still takes its margin from the row.
///
/// **Routed-expert (MoE) rows.** Such a model is forced along the reference's expert selections
/// as well as its tokens, so its limits above are set from runs that route as the reference does
/// and measure arithmetic alone. Its `route_near_tie` holds the routers themselves: 1.5 times the
/// widest reference margin (`metrics::RouteFlip::margin`) at which a legitimate run's own router
/// selected other experts. A model whose legitimate runs never select differently has no such
/// margin to scale: `synthetic-mla`'s near tie is the smallest that is still a set one, below every
/// margin of its reference on the gate's prompts, so any selection that differs there fails it. No
/// rule covers other such models (docs/backlog/tolerance-gate-blind-spots.md).
///
/// **No ratchet.** A row may be loosened only by its owner, with the measurement that needs it
/// (device, driver, configuration, the run's printed values) and with the planted bugs of
/// `docs/testing/gpu-tolerance.md` re-run against the new value, keeping the gap stated there; never to make
/// a failing run pass without that evidence. A device that lands outside a row is a finding first.
pub const TABLE: &[Entry] = &[
    row(
        "ERNIE-4.5-0.3B-PT-F16.gguf",
        Float,
        t(1.2e-4, 7.5e-6, 0.9999, 1.4e-3, 0.25, 1),
        t(1.9e-4, 9.5e-5, 0.9999, 3.7e-3, 0.25, 1),
    ),
    row(
        "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        Float,
        t(1.1e-4, 8.4e-6, 0.9999, 1.7e-3, 0.25, 1),
        t(1.2e-4, 6.5e-5, 0.9999, 3.7e-3, 0.25, 1),
    ),
    row(
        "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        Int8,
        t(4.9e-2, 6.7e-3, 0.9455, 5.7e-2, 1.00, 5),
        t(4.9e-2, 8.9e-3, 0.9455, 5.7e-2, 1.00, 5),
    ),
    // A SMOKE CHECK of the cooperative-matrix f16 prefill path, not a fine one: where a device
    // runs those GEMMs (`native_gemm_warp_*`) gemma-3's distance is the accuracy cost of their f16
    // operands and moves with the summation order and with where the prompt ends
    // (docs/backlog/tolerance-gate-blind-spots.md), so this row admits a fine planted bug its
    // FloatNoCoopmat row catches ((d) of `docs/testing/gpu-tolerance.md`). Set from the RX 7900
    // XTX under RADV, native lanes, configurations `gpu-float*`: worst KL 1.03e-2 (prompt 1 ended
    // after 6 tokens, position 13), mean 8.1e-4 and logit deviation 2.8e-2 (ended after 16),
    // cosine 0.98952, against 1.02e-2, 4.9e-4, 2.7e-2 and 0.98979 at the prompt's own end. The
    // Windows figure for the same path, a worst KL of 3.2e-3 at position 40, which set the row's
    // earlier bound, is below them. The first rows there measure less than the rest and take the
    // steady bound.
    row(
        "gemma-3-1b-it-Q4_K_M.gguf",
        Float,
        t(2.1e-2, 1.7e-3, 0.9790, 4.2e-2, 0.25, 3),
        t(2.1e-2, 1.7e-3, 0.9790, 4.2e-2, 0.25, 3),
    ),
    // A SMOKE CHECK, not a fine one: gemma-3's legitimate int8 distance is as large as a gross
    // bug's on Qwen3-0.6B, so this row admits bugs its FloatNoCoopmat row is there to catch.
    // Every limit but the steady near tie was set on Windows, from a worst KL of 0.26 from
    // position 2 on and 0.87 in the first two (both on the integrated GPU, native lanes, config
    // `gpu`, prompt 2, positions 115 and 1), where the RX 7900 XTX measured 2.6e-2 and 0.33
    // natively: ten times apart, explained 2026-11-27 (`docs/testing/gpu-tolerance.md`, "gemma-3 on
    // the non-coopmat dp4a tier"). Under RADV the integrated GPU, and the RX
    // 7900 XTX with wave64 forced, measure 0.310 from position 2 on (prompt 1, position 13) and
    // 0.81 in the first two: inside the bounds, with less than the rule's margin left
    // (docs/backlog/tolerance-gate-blind-spots.md). The steady near tie is from RADV, 2026-11-23:
    // the widest top-1 miss at the prompts' own ends is at 1.185 nats (the same two paths, prompt
    // 2, position 179). With a prompt ended early this row's KL, mean and deviation limits do not
    // hold (docs/backlog/tolerance-gate-blind-spots.md), so those runs set nothing here.
    row(
        "gemma-3-1b-it-Q4_K_M.gguf",
        Int8,
        t(5.2e-1, 2.7e-2, 0.7106, 1.5e-1, 1.78, 5),
        t(1.8e0, 1.2e0, 0.0100, 1.9e-1, 2.00, 9),
    ),
    // gemma-3's fine check. Worst legitimate values, the same on both RADV GPUs to the digits
    // given (`gpu-float-nocoopmat*`, and `gpu-float*` wherever the tier does not run): KL 8.81e-4
    // (prompt 1 ended after 12 tokens, position 13), mean 5.7e-5 (ended after 16), cosine
    // 0.998998, logit deviation 7.4e-3, no top-1 miss; 7.14e-4, 3.5e-5, 0.999184 and 6.6e-3 at
    // the prompt's own end. The row is from RADV alone: no Windows run of these configurations
    // exists. The one older Windows figure that may be of this path, the integrated GPU's Float
    // worst of 1.6e-3 as docs/backlog/tolerance-gate-blind-spots.md quotes it (no printed run
    // behind it, earlier code, its path inferred), would sit inside the KL bound. A Windows run
    // outside this row is a finding to investigate, not a reason to widen it. The first rows
    // measure far less (KL 2.1e-6) and take the steady bound.
    row(
        "gemma-3-1b-it-Q4_K_M.gguf",
        FloatNoCoopmat,
        t(1.8e-3, 1.2e-4, 0.9979, 1.2e-2, 0.25, 1),
        t(1.8e-3, 1.2e-4, 0.9979, 1.2e-2, 0.25, 1),
    ),
    row(
        "LFM3-1.7B-F16.gguf",
        Float,
        t(1.3e-4, 1.3e-5, 0.9999, 2.7e-3, 0.25, 1),
        t(4.2e-4, 2.3e-4, 0.9997, 5.1e-3, 0.25, 1),
    ),
    row(
        "LFM3-1.7B-Q4_K_M.gguf",
        Float,
        t(5.7e-5, 1.1e-5, 0.9999, 2.9e-3, 0.25, 1),
        t(6.9e-4, 3.7e-4, 0.9999, 7.2e-3, 0.25, 1),
    ),
    row(
        "LFM3-1.7B-Q4_K_M.gguf",
        Int8,
        t(4.9e-2, 3.8e-3, 0.9591, 6.5e-2, 1.00, 3),
        t(5.8e-2, 3.3e-2, 0.9591, 1.4e-1, 1.00, 3),
    ),
    // Every worst value from the RX 7900 XTX at its defaults, `gpu-float-ub32`, prefill: KL
    // 2.675e-5, mean 2.48e-6, cosine 0.999983, logit deviation 1.615e-3, no top-1 miss and
    // nothing ranked above the reference's choice. The first rows measure less (KL 1.6e-6) and
    // take the steady bound. What `gpu_planted_llama32` catches against this row is recorded in
    // docs/testing/gpu-tolerance.md, "Mutations".
    row(
        "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        Float,
        t(5.4e-5, 5.0e-6, 0.9999, 2.5e-3, 0.25, 1),
        t(5.4e-5, 5.0e-6, 0.9999, 2.5e-3, 0.25, 1),
    ),
    // From position 2 on: KL 5.767e-3 (RX 7900 XTX at its defaults, `gpu` and `gpu-ub32`,
    // prefill), mean 9.72e-4 (the same, `gpu`), cosine 0.995762 (the same, `gpu-ub32`, decode),
    // logit deviation 3.322e-2 (the integrated RDNA2 GPU, `gpu` and `gpu-ub32`, prefill), one
    // token at most ranked above the reference's choice (decode, on every device), and the widest
    // top-1 miss at a 0.042-nat margin (Intel, `gpu`, decode), under the 1-nat floor. The first
    // rows: mean 1.693e-3 (the integrated RDNA2 GPU, both configurations), which sets their mean
    // bound; every other value is under the steady bound, which they take.
    row(
        "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        Int8,
        t(1.2e-2, 2.0e-3, 0.9915, 5.0e-2, 1.00, 3),
        t(1.2e-2, 3.4e-3, 0.9915, 5.0e-2, 1.00, 3),
    ),
    // From position 2 on: KL 5.863e-3, cosine 0.995769 and logit deviation 1.533e-2 (RX 7900 XTX
    // at its defaults, prefill), mean 6.65e-4 (RX 7900 XTX with `INFR_NO_COOPMAT=1`, decode), one
    // token at most ranked above the reference's choice, and the widest top-1 miss at a
    // 0.117-nat margin (that device, and the integrated RDNA2 GPU, decode). The first rows measure
    // less (KL 2.79e-4, RX 7900 XTX with `INFR_NO_COOPMAT=1`) and take the steady bound. The
    // model's heads are 64 wide, so `gpu-kv-turbo3v`, which is no gated class, runs on an f16 V
    // cache by design (`kv_turbo_align_ok` wants whole 128-element groups) and measures what `gpu`
    // does.
    row(
        "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        KvQ8,
        t(1.2e-2, 1.4e-3, 0.9915, 2.3e-2, 1.00, 3),
        t(1.2e-2, 1.4e-3, 0.9915, 2.3e-2, 1.00, 3),
    ),
    row(
        "Qwen3-0.6B-Q4_K_M.gguf",
        Float,
        t(8.5e-5, 7.3e-6, 0.9999, 1.9e-3, 0.25, 1),
        t(8.5e-5, 8.7e-6, 0.9999, 1.9e-3, 0.25, 1),
    ),
    row(
        "Qwen3-0.6B-Q4_K_M.gguf",
        Int8,
        t(4.5e-2, 4.1e-3, 0.9687, 4.9e-2, 1.00, 5),
        t(7.0e-2, 3.9e-2, 0.9687, 5.2e-2, 1.00, 5),
    ),
    row(
        "Qwen3-0.6B-Q4_K_M.gguf",
        KvQ8,
        t(3.9e-2, 2.5e-3, 0.9479, 3.1e-2, 1.00, 3),
        t(3.9e-2, 2.5e-3, 0.9479, 3.1e-2, 1.00, 3),
    ),
    // Qwen3-1.7B's rows have no planted bug of their own: the architecture is Qwen3-0.6B's,
    // whose rows `gpu_planted_qwen3` holds to its bugs. Every steady worst value here is from the
    // RX 7900 XTX at its defaults, `gpu-float-ub32`, prefill: KL 5.357e-5, mean 3.20e-6, cosine
    // 0.999942, logit deviation 8.511e-4, no top-1 miss and nothing ranked above the reference's
    // choice. The first rows: mean 3.452e-6 (the same configuration), which sets their mean
    // bound; every other value is under the steady bound, which they take.
    row(
        "Qwen3-1.7B-Q4_K_M.gguf",
        Float,
        t(1.1e-4, 6.5e-6, 0.9998, 1.3e-3, 0.25, 1),
        t(1.1e-4, 7.0e-6, 0.9998, 1.3e-3, 0.25, 1),
    ),
    // From position 2 on: KL 7.993e-2, mean 2.04e-3 and logit deviation 4.233e-2 (RX 7900 XTX
    // with `INFR_NO_COOPMAT=1`, `gpu`, prefill), cosine 0.97009 (RX 7900 XTX at its defaults,
    // `gpu-ub32`, prefill), one token at most ranked above the reference's choice, and the widest
    // top-1 miss at a 0.252-nat margin (the `INFR_NO_COOPMAT=1` run's `gpu` prefill), under the
    // 1-nat floor. The KL bound is set by that run alone: one int8 code per activation on the
    // non-coopmat tier, whose worst is 7.993e-2 where the integrated RDNA2 GPU measures 6.33e-2,
    // the RX 7900 XTX at its defaults 4.29e-2 and the Intel GPU 8.55e-3, so the bound is loose for
    // them. The first rows: mean 4.138e-3 (the integrated RDNA2 GPU, `gpu-ub32`), which sets their
    // mean bound; every other value is under the steady bound, which they take.
    row(
        "Qwen3-1.7B-Q4_K_M.gguf",
        Int8,
        t(1.6e-1, 4.1e-3, 0.9401, 6.4e-2, 1.00, 3),
        t(1.6e-1, 8.3e-3, 0.9401, 6.4e-2, 1.00, 3),
    ),
    // From position 2 on: KL 3.098e-2 and mean 1.18e-3 (the integrated RDNA2 GPU, prefill),
    // cosine 0.98140 (Intel, prefill), logit deviation 2.369e-2 (the integrated RDNA2 GPU,
    // decode), two tokens at most ranked above the reference's choice (prefill, that GPU and the
    // RX 7900 XTX with `INFR_NO_COOPMAT=1`), and the widest top-1 miss at a 0.066-nat margin (the
    // integrated RDNA2 GPU, prefill), under the 1-nat floor. The first rows measure less (KL
    // 1.60e-4, Intel) and take the steady bound.
    row(
        "Qwen3-1.7B-Q4_K_M.gguf",
        KvQ8,
        t(6.2e-2, 2.4e-3, 0.9628, 3.6e-2, 1.00, 5),
        t(6.2e-2, 2.4e-3, 0.9628, 3.6e-2, 1.00, 5),
    ),
    row(
        "Qwen3.5-0.8B-Q4_K_M.gguf",
        Float,
        t(1.8e-5, 2.5e-6, 0.9999, 1.1e-3, 0.25, 1),
        t(2.2e-5, 1.2e-5, 0.9999, 2.1e-3, 0.25, 1),
    ),
    row(
        "Qwen3.5-0.8B-Q4_K_M.gguf",
        Int8,
        t(2.0e-2, 1.9e-3, 0.9836, 2.7e-2, 1.00, 3),
        t(2.0e-2, 9.1e-3, 0.9836, 5.4e-2, 1.00, 3),
    ),
    // Ternary-Bonsai-2-2B, Prism's `prism.hadamard` contract on `qwen35` (`crate::hadamard`).
    // From position 2 on: KL 9.154e-6, mean 7.16e-7, cosine 0.999991 and logit deviation
    // 6.056e-4 (RX 7900 XTX at its defaults, `gpu-float`, prompt 2, prefill), no top-1 miss and
    // nothing ranked above the reference's choice. The first rows measure less (KL 5.5e-7) and
    // take the steady bound.
    row(
        "Ternary-Bonsai-2-2B-Q2_0.gguf",
        Float,
        t(1.9e-5, 1.5e-6, 0.9999, 9.1e-4, 0.25, 1),
        t(1.9e-5, 1.5e-6, 0.9999, 9.1e-4, 0.25, 1),
    ),
    // From position 2 on: KL 2.943e-3 (RX 7900 XTX at its defaults, `gpu`, prompt 1, prefill),
    // mean 1.68e-4 and cosine 0.998246 (the same device, `gpu-ub32`, prompts 1 and 2, prefill),
    // logit deviation 8.383e-3 (the integrated RDNA2 GPU, `gpu`, prompt 2, decode), one token at
    // most ranked above the reference's choice, and the widest top-1 miss at a 0.042-nat margin
    // (RX 7900 XTX at its defaults, `gpu-ub32`, prompt 2, prefill), under the 1-nat floor. The
    // first rows measure less (KL 3.2e-4, mean 1.95e-4, RX 7900 XTX at its defaults) and take
    // the steady bound.
    row(
        "Ternary-Bonsai-2-2B-Q2_0.gguf",
        Int8,
        t(5.9e-3, 3.4e-4, 0.9964, 1.3e-2, 1.00, 3),
        t(5.9e-3, 3.4e-4, 0.9964, 1.3e-2, 1.00, 3),
    ),
    // From position 2 on: KL 7.295e-5 (RX 7900 XTX with `INFR_NO_COOPMAT=1`, prompt 2, prefill),
    // mean 5.93e-6 and cosine 0.999958 (the same device at its defaults, prompt 2, prefill),
    // logit deviation 1.791e-3 (the same device with `INFR_NO_COOPMAT=1`, prompt 2, decode), no
    // top-1 miss and nothing ranked above the reference's choice. The first rows measure less
    // (KL 3.0e-6) and take the steady bound.
    row(
        "Ternary-Bonsai-2-2B-Q2_0.gguf",
        KvQ8,
        t(1.5e-4, 1.2e-5, 0.9999, 2.7e-3, 1.00, 1),
        t(1.5e-4, 1.2e-5, 0.9999, 2.7e-3, 1.00, 1),
    ),
    // Ternary-Bonsai-2-2B's group-128 `PQ2_0` file (`prism.hadamard` v2 on `qwen35`).
    // Float row from `measure_gpu_tolerance` on 2026-12-06, Windows 11, the AMD proprietary
    // driver, native lanes, tuning rows on: the RX 7900 XTX at its defaults set every worst
    // value, KL 7.731e-6, mean 7.64e-7, cosine 0.999994 and logit deviation 6.38e-4 (`gpu`,
    // prompt 2, prefill), with no top-1 miss on any run; the integrated RDNA2 GPU measured at
    // most KL 2.6e-7 there. The first rows measure less and take the steady bound.
    row(
        "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        Float,
        t(1.6e-5, 1.6e-6, 0.99998, 9.6e-4, 0.25, 1),
        t(1.6e-5, 1.6e-6, 0.99998, 9.6e-4, 0.25, 1),
    ),
    // Int8 row from `measure_gpu_tolerance` on 2026-12-10, Linux, Mesa ANV 26.3.1 (Intel Xe1
    // `Vulkan0`) and NVIDIA proprietary driver 620.85.02 (GeForce MX550 `Vulkan1`), native
    // lanes, tuning rows on, `INFR_TOL_REFCACHE=on`. From position 2 on: KL 9.2740e-3 (at
    // position 183, the same isolated Int8 quantization cliff as `Q2_0` where `cpuprod` hits
    // 1.0371e-2), mean 3.6126e-4, cosine 0.996907 and logit deviation 7.7553e-3 (MX550,
    // `gpu-ub32`, prompt 2, decode; MX550 unchunked `gpu` 4.1289e-3, Xe1 `gpu-ub32` 4.6388e-3,
    // Xe1 `gpu` 4.2353e-4), one token at most ranked above the reference's choice (Xe1 `gpu-ub32`
    // prompt 1 decode; MX550 `gpu`/`gpu-ub32` prompt 2 prefill), and the widest top-1 miss at a
    // 0.042-nat margin (MX550 `gpu-ub32`, prompt 2, prefill), under the 1-nat floor. The first
    // rows measure less (KL 1.68e-4, mean 1.41e-4, MX550) and take the steady bound.
    row(
        "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        Int8,
        t(1.9e-2, 7.3e-4, 0.9938, 1.2e-2, 1.00, 3),
        t(1.9e-2, 7.3e-4, 0.9938, 1.2e-2, 1.00, 3),
    ),
    // KvQ8 row from the same 2026-12-10 `measure_gpu_tolerance` runs on Xe1 (`Vulkan0`) and MX550
    // (`Vulkan1`). From position 2 on: KL 5.8430e-5 (Xe1, prompt 2, prefill), mean 3.7337e-6 and
    // logit deviation 2.0087e-3 (MX550, prompt 2, decode), cosine 0.999982 (Xe1, prompt 2,
    // decode), no top-1 miss and nothing ranked above the reference's choice. The first rows
    // measure less (KL 2.0e-6) and take the steady bound. The cosine bound is the `Q2_0` file's
    // row's, not the rule's, for the RX 9060 XT (RDNA4) under RADV, which measures 0.999948. The
    // owner approved the value; no planted bug was run against this row. The run and what changed
    // there: `docs/testing/gpu-tolerance.md`, "The table".
    row(
        "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        KvQ8,
        t(1.2e-4, 7.5e-6, 0.9999, 3.1e-3, 1.00, 1),
        t(1.2e-4, 7.5e-6, 0.9999, 3.1e-3, 1.00, 1),
    ),
    // The same model's `PTQ1_0` file. Its Float row was set when no int8 tier took `PTQ1_0` (the
    // Int8 row below was measured since). Its weights are the `PQ2_0` file's: every
    // quantized tensor of the two files decodes (the fork's `to_float`) to the same f32 bits and
    // every f32 tensor is byte-identical (checked 2026-12-06), the checkpoint being ternary at
    // group 128, which both formats hold exactly. The float kernels accumulate the decoded values
    // alike, so `measure_gpu_tolerance` on
    // 2026-12-06 (same setup as the row above) gave the RX 7900 XTX the `PQ2_0` file's worst values
    // to the last digit, and the row is that one.
    row(
        "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
        Float,
        t(1.6e-5, 1.6e-6, 0.99998, 9.6e-4, 0.25, 1),
        t(1.6e-5, 1.6e-6, 0.99998, 9.6e-4, 0.25, 1),
    ),
    // Int8 row from `measure_gpu_tolerance` on the production code of `dbc3dd9a1`, `gpu` and
    // `gpu-ub32`, on eight card and driver pairs: the RX 7900 XTX and the Ryzen 9950X3D's
    // integrated GPU (RADV Mesa 26.3.3), the RX 9060 XT and a Raphael iGPU (RADV Mesa 26.3.1), the
    // RX 9060 XT and a Ryzen 5 7600 iGPU (AMD Windows 26.12.1), the MX550 (NVIDIA 620.85.02) and
    // Intel Xe1 (ANV 26.3.1). An Arc A750 (ANV 26.3.3) measured both files too, at a contributor's
    // fork commit based on `2da866610` (pull request #202), all within the worst values here and in
    // the `Q1_0` row. From position 2 on: KL 1.1644e-2, mean 4.6488e-4 and cosine 0.995990 (Ryzen 5
    // 7600 iGPU under AMD Windows, prompt 2, the KL at `gpu-ub32` decode position 183), logit
    // deviation 9.8812e-3 (MX550, `gpu-ub32`, prompt 2, prefill), one token at most ranked above
    // the reference's choice, and the widest top-1 miss at a 0.072-nat margin (RX 9060 XT under
    // RADV, `gpu-ub32`, prompt 2, decode), under the 1-nat floor. The first rows measure less (KL
    // 3.5232e-4, mean 1.9635e-4, cosine 0.999696 and logit deviation 4.3728e-3, nothing ranked
    // above the reference's choice and no top-1 miss) and take the steady bound. Position 183 of
    // prompt 2 is the decode step at which the `Q2_0` file of the same model lands outside its own
    // tighter row on some cards (docs/backlog/mx550-bonsai2-decode-bound.md); this row does not
    // change that one. Each bound is the rule's product cut to two figures, toward the tight side.
    row(
        "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
        Int8,
        t(2.3e-2, 9.2e-4, 0.992, 1.4e-2, 1.00, 3),
        t(2.3e-2, 9.2e-4, 0.992, 1.4e-2, 1.00, 3),
    ),
    // Prism ML's 1-bit Bonsai-1.7B (`qwen3`, `Q1_0`). Its Float row was set when no Vulkan int8
    // tier took `Q1_0` (the Int8 row below was measured since). The file declares YaRN rope
    // scaling, which infr applies (`Config::yarn_rope_divisors`, `Config::yarn_score_gain`). The
    // bounds below were measured BEFORE it was, with YaRN unapplied on both sides, infr's GPU
    // against infr's CPU, and a re-measure with it applied left them standing
    // (`docs/testing/gpu-tolerance.md`, "Bonsai-1.7B's `Q1_0` row").
    // From `measure_gpu_tolerance` on 2026-12-06 (same setup as the rows above): the RX 7900 XTX
    // at its defaults set every worst value, KL 3.543e-6, mean 2.79e-7, cosine 0.999996 and
    // logit deviation 4.54e-4 (`gpu`, prompt 2, prefill), with no top-1 miss on any run; the
    // integrated RDNA2 GPU measured at most KL 3.2e-7. The first rows measure less and take the
    // steady bound.
    row(
        "Bonsai-1.7B-Q1_0.gguf",
        Float,
        t(7.1e-6, 5.6e-7, 0.99999, 6.9e-4, 0.25, 1),
        t(7.1e-6, 5.6e-7, 0.99999, 6.9e-4, 0.25, 1),
    ),
    // Int8 row from the same `measure_gpu_tolerance` runs as `PTQ1_0`'s, the Arc A750's (ANV
    // 26.3.3) among them. From position 2 on: KL 2.6233e-3 (Ryzen 5 7600 iGPU under AMD Windows,
    // `gpu`, prompt 2, prefill, position 30), mean 2.3107e-4 (the same iGPU, `gpu-ub32`, prompt 2,
    // decode), cosine 0.997719 (the same iGPU, `gpu`, prompt 2, prefill), logit deviation 1.0146e-2
    // (the 9950X3D's integrated GPU under RADV, `gpu-ub32`, prompt 2, prefill, position 157), one
    // token at most ranked above the reference's choice, and the widest top-1 miss at a 0.057-nat
    // margin (Ryzen 5 7600 iGPU under AMD Windows, `gpu-ub32`, prompt 2, prefill), under the 1-nat
    // floor. The first rows measure less (KL 3.7220e-4, mean 2.1277e-4, cosine 0.999817 and logit
    // deviation 4.5496e-3, nothing ranked above the reference's choice and no top-1 miss) and take
    // the steady bound. Each bound is cut as `PTQ1_0`'s are.
    row(
        "Bonsai-1.7B-Q1_0.gguf",
        Int8,
        t(5.2e-3, 4.6e-4, 0.9955, 1.5e-2, 1.00, 3),
        t(5.2e-3, 4.6e-4, 0.9955, 1.5e-2, 1.00, 3),
    ),
    row(
        "synthetic-f16",
        Float,
        t(3.5e-3, 2.1e-4, 0.9963, 1.6e-2, 0.25, 3),
        t(3.5e-3, 2.1e-4, 0.9963, 1.6e-2, 0.25, 3),
    ),
    row(
        "synthetic-f32",
        Float,
        t(6.7e-4, 5.9e-5, 0.9992, 3.9e-3, 0.25, 1),
        t(6.7e-4, 5.9e-5, 0.9992, 3.9e-3, 0.25, 1),
    ),
    // `turboderp/Qwen3-0.6B-exl3` at 3.0 bpw (`model.safetensors` sha256
    // `9c0159c6...`), a directory model (`forced::DIR_MODELS`) scored against the CPU reference
    // in its f32-weight mode (`Exl3Weights::DenseF32`). One row holds both Vulkan routes, since
    // the table keys rows by model and class: the native path (the packed trellis, `exl3_mmv`
    // for one row, `exl3_mmv_mrow` for 2 to `EXL3_MROW_MAX` rows, past that `exl3_dequant` and
    // the f16 product of `W_hat`, which is the multi-row f16 GEMV up to `GEMV_MROW_M16_ROWS`
    // rows and the GEMM beyond; what the gate runs) and the dense fallback (`exl3.native` off,
    // the F16 weights of the host dequant; not a gate run). The gate's prompts reach the
    // one-row GEMV and the dequantizer only: no prefill chunk of theirs has 2 to
    // `EXL3_MROW_MAX` rows. `gpu_native_exl3_directory_agrees_with_the_cpu_reference` holds the
    // multi-row route to this row, on a synthetic model. From `measure_gpu_tolerance` on
    // 2026-12-08, Linux 7.3.7-arch1-1, native lanes, tuning rows on, at the prompts' own ends,
    // the eight configurations of `GPU_CONFIGS` with the f16 KV cache scored against the
    // reference: native on `Vulkan0` (Intel Raptor Lake-U, Xe-LP, Mesa ANV) and on `Vulkan1`
    // (NVIDIA MX550, proprietary driver), dense on `Vulkan0` alone (the MX550 cannot hold the
    // dense weights). Worst legitimate values from position 2 on, by route and device:
    //   native Xe1:   KL 1.1737e-5, mean 1.0895e-6, cosine 0.999987, deviation 9.7415e-4, rank 0.
    //   native MX550: KL 1.2979e-5, mean 1.2865e-6, cosine 0.999994, deviation 9.4513e-4, rank 0.
    //   dense Xe1:    KL 2.6057e-5, mean 2.6603e-6, cosine 0.999988, deviation 1.0089e-3, rank 1,
    //                 top-1 misses only at a margin of 0.001 nats.
    // The native figures predate the multi-row trellis GEMV and the f16 multi-row GEMV: every
    // multi-row chunk of those runs took `exl3_dequant` and the GEMM.
    // The dense route sets every worst value but the cosine's (the native Xe1's, 0.999987), so the
    // row is the dense route's, at the rule's factors, to 5.3e-5, 5.4e-6, 0.99997, 1.6e-3, near
    // tie 0.25 and rank 3: about twice the KL the native path needs, which is the dense weight's
    // f16 rounding of `W` after the rotations. The first rows' worst (dense
    // Xe1: KL 9.6648e-6, mean 5.1762e-6, deviation 1.1359e-3; native at most KL 9.3e-7 and
    // deviation 2.7e-4) take the steady KL and cosine bounds: no row holds the first rows tighter
    // than the rest, and their cosine prints as 1.000000, a distance under the log's resolution.
    // The dense run re-measured on this tree reproduces its first measurement to every digit.
    //
    // **Prefill GEMM class of the measuring devices.** The Xe1 and the MX550 ran
    // `native_gemm_fma_f16` on the scratch `W_hat` (an fma GEMM, f32 activations: neither reports
    // f16 cooperative matrices). The RX 7900 XTX (`Vulkan0`, RADV, 2026-12-09) has them and, with
    // `exl3.prefill_coopmat` on, runs the f16-operand coopmat GEMM (`native_gemm_f16`,
    // `native_gemm_warp_f16_sk`) and fails this row at prefill position 0: prompt 2 first-row KL
    // 1.9458e-4 and prompt 1 7.0588e-5 (bound 5.3e-5), mean KL 1.96e-5 (prompt 0) and 3.67e-5
    // (prompt 1), both over the first-row mean bound 1.1e-5. Qwen3's first token carries a
    // massive activation that the `suh` rotation spreads over every lane before the f16 rounding.
    // With the default (`exl3.prefill_coopmat` off, the fma GEMM) the same tree passes on the
    // XTX: worst KL 1.1259e-5 anywhere, first-row worst KL 5.2570e-7 (prompt 0, position 0) and
    // 3.9369e-7 (prompt 2, position 1), all from `gpu_seam_tolerance_exl3_qwen3` runs of that tree
    // on 2026-12-09, Vulkan0, `INFR_TOL_REFCACHE=on`. The row is not widened for the coopmat route.
    // The RX 9060 XT under the AMD Windows driver failed one cell on that kernel (`gpu-ub32` prompt
    // 2 prefill, top-k cosine 0.999958 at position 40, under this row's 0.99997); the default route
    // is the fix there too, pending a confirming run (docs/backlog/exl3-vulkan-left.md).
    row(
        "exl3-qwen3-0.6b-3.0bpw",
        Float,
        t(5.3e-5, 5.4e-6, 0.99997, 1.6e-3, 0.25, 3),
        t(5.3e-5, 1.1e-5, 0.99997, 1.8e-3, 0.25, 1),
    ),
    // The synthetic routed-expert model (`synthetic_moe` in `tests/support/routed.rs`: f32
    // experts, a softmax router with a selection bias), forced along the reference's expert
    // selections. From RADV alone, both GPUs, 2026-11-23 (configurations `gpu` and
    // `gpu-float-static`; native lanes, forced wave64 and tuning rows off at the prompts' own
    // ends; native lanes and, on the RX 7900 XTX, forced wave64 with every prompt ended after 4
    // tokens, which scores every later position: the model takes no batched prefill, so a gate
    // run scores its decode rows only). Worst legitimate values: KL 2.31e-4 (prompt 2 ended after
    // 4 tokens, position 90; 1.03e-4 at the prompts' own ends), mean 1.52e-5, cosine 0.999750,
    // logit deviation 2.89e-3, no top-1 miss; and one selection that differs from the reference's,
    // on every path, at a reference margin of 2.14e-4 in selection score (prompt 2, position 107,
    // layer 0), which sets the routing near tie. No position under `FIRST_ROWS` is ever scored,
    // so the first rows take the steady bound. The cosine bound is the rule applied to the value
    // as the log prints it, to six places, and cut to four as gemma-3's rows are.
    moe_row(
        "synthetic-moe",
        Float,
        t(4.7e-4, 3.1e-5, 0.9995, 4.4e-3, 0.25, 1),
        t(4.7e-4, 3.1e-5, 0.9995, 4.4e-3, 0.25, 1),
        3.3e-4,
    ),
    // GLM-4.7-Flash `Q2_K` (`unsloth`), a `deepseek2` file: latent attention (`Op::Mla`) and
    // routed experts. 2026-12-28, Mesa RADV 26.3.1, native lanes, tuning rows on, each prompt at
    // its own end; configurations `gpu`, `gpu-ub32`, `gpu-float`, `gpu-float-ub32`,
    // `gpu-float-static`, `gpu-float-nocoopmat`, `gpu-float-nocoopmat-ub32` and
    // `gpu-float-nocoopmat-static`. On the RX 9060 XT ALONE, so these rows rest on one card: the
    // integrated GPU cannot hold the model (a 10.6 GiB file against the 10.5 GiB of device-local
    // memory Raphael reports on a 32 GB host, before the widened matrices and the KV cache). The
    // first draft came from the gate's three shared prompts (`gate::PROMPTS`, `main` at
    // `2f95b4384`); prompt 3, the model's own, sets the Float row's KL and cosine, and is below
    // the values listed in every other class and figure.
    //
    // Worst values, from position `FIRST_ROWS` on unless said:
    // - Int8: KL 2.77e-3 (`gpu`, prompt 0, decode, position 16), mean 2.51e-4, cosine 0.998380,
    //   deviation 1.61e-2, rank 1, a top-1 miss at 0.013 nats, a routing flip at a margin of
    //   2.05e-2 (the Int8 row's routing near tie was set from these same runs).
    // - Float: KL 1.38e-5 and cosine 0.999987 (prompt 3, prefill, position 21, in `gpu-float`,
    //   `gpu-float-ub32` and `gpu-float-static` alike), mean 1.34e-6 (first rows 2.38e-6),
    //   deviation 6.20e-4 (first rows 7.22e-4), no top-1 miss, a flip at 6.95e-4.
    // - FloatNoCoopmat: KL 9.20e-7 (prompt 2, prefill, position 56), mean 1.24e-7, cosine
    //   0.999999, deviation 3.14e-4, no miss, a flip at 2.07e-4.
    //
    // By prompt, the worst KL / the lowest cosine:
    //
    //   prompt | Int8               | Float              | FloatNoCoopmat
    //   0      | 2.77e-3 / 0.998380 | 3.58e-6 / 0.999998 | 1.03e-7 / 1.000000
    //   1      | 1.61e-4 / 0.999924 | 4.32e-6 / 0.999998 | 6.31e-7 / 1.000000
    //   2      | 9.83e-4 / 0.999239 | 9.96e-6 / 0.999994 | 9.20e-7 / 0.999999
    //   3      | 7.29e-4 / 0.999610 | 1.38e-5 / 0.999987 | 2.43e-7 / 1.000000
    //
    // Prompt 3's Float distance at position 21 is legitimate. The CPU reference emulated with
    // f16 operands lies there, in its five summation orders, KL 2.9e-6, 1.0e-5, 1.3e-5, 2.0e-5
    // and 2.0e-5 from the f32 one: the card's 1.38e-5 is inside that spread, and the reference's
    // top-1 margin there is 0.56 nats. The runs with f32 operands stay within 2.4e-7 on that
    // prompt. The q8 KV configurations do not apply: `deepseek2`'s KV is f16 only on Vulkan.
    moe_row(
        "GLM-4.7-Flash-Q2_K.gguf",
        Int8,
        t(5.5e-3, 5.0e-4, 0.9968, 2.4e-2, 1.00, 3),
        t(5.5e-3, 5.0e-4, 0.9968, 2.4e-2, 1.00, 3),
        3.0e-2,
    ),
    moe_row(
        "GLM-4.7-Flash-Q2_K.gguf",
        Float,
        t(2.7e-5, 2.6e-6, 0.99997, 9.2e-4, 0.25, 1),
        t(2.7e-5, 4.7e-6, 0.99999, 1.0e-3, 0.25, 1),
        1.0e-3,
    ),
    moe_row(
        "GLM-4.7-Flash-Q2_K.gguf",
        FloatNoCoopmat,
        t(1.8e-6, 2.4e-7, 0.999998, 4.7e-4, 0.25, 1),
        t(1.8e-6, 2.4e-7, 0.999998, 4.7e-4, 0.25, 1),
        3.1e-4,
    ),
    // The synthetic latent-attention model (`synthetic_mla` in `tests/support/latent.rs`).
    // 2026-12-28, Mesa RADV 26.3.1, `main` at `2f95b4384`, the same prompt ends, lanes, tuning
    // rows and configurations as GLM's, on the RX 9060 XT and the integrated GPU (Raphael,
    // RDNA2). Worst values in both classes: KL 5.12e-7 (prompt 1, prefill, position 31), mean
    // 6.08e-8, cosine 1.000000 as printed (so at most 5e-7 from 1), deviation 5.78e-4, no top-1
    // miss and no routing flip. No legitimate run flipped, and the reference's narrowest margin
    // on these prompts is 7.1e-4: the routing near tie is the smallest that is still a set one,
    // and any value below that margin admits no flip here. The q8 KV configurations do not apply,
    // as for GLM.
    moe_row(
        "synthetic-mla",
        Float,
        t(1.0e-6, 1.2e-7, 0.999999, 8.6e-4, 0.25, 1),
        t(1.0e-6, 1.2e-7, 0.999999, 8.6e-4, 0.25, 1),
        1.0e-7,
    ),
    moe_row(
        "synthetic-mla",
        FloatNoCoopmat,
        t(1.0e-6, 1.2e-7, 0.999999, 8.6e-4, 0.25, 1),
        t(1.0e-6, 1.2e-7, 0.999999, 8.6e-4, 0.25, 1),
        1.0e-7,
    ),
];

/// The rows of the deep-context case (`docs/testing/gpu-tolerance.md`, "At depth"): the same models
/// and classes as [`TABLE`], scored on the last `gate::DEEP_TAIL` prefill rows and the decode
/// rows of one prompt `gate::DEEP_DEPTH` tokens deep, where the attention reads a cache that
/// long. Every position scored is far past [`FIRST_ROWS`], so each row's `first` bound is its
/// `steady` one, which nothing reads.
///
/// **Provenance.** `measure_gpu_tolerance` at `INFR_TOL_DEPTH=16384`, native lanes, tuning rows
/// on, reference never cached, on Windows 11 with the AMD proprietary driver
/// (`driver_version=0x800161`), `main` at `f67c4ced` plus this case: `Vulkan0` the RX 7900 XTX
/// at its defaults and with `INFR_NO_COOPMAT=1`, and `Vulkan1` the Ryzen 9950X3D's integrated
/// GPU (RDNA2). Each row's comment names the device and configuration that set its worst
/// values. Set by the rule [`TABLE`]'s doc gives (KL max and mean times 2, the cosine's distance
/// from 1 times 2, the logit deviation times 1.5, the rank at twice the worst plus one, the near
/// tie at 1.5 times the widest legitimate top-1 miss with the floors of 0.25 and 1 nat), each
/// rounded outward. Not measured: forced wave64 and the tuning rows off. Left out, as a defect
/// rather than a legitimate value: the int8-free runs of Qwen3-0.6B and gemma-3-1b on the
/// integrated GPU, whose logits were NaN or off by about 1e6 when these rows were set
/// (docs/backlog/deep-igpu-float-rerun.md). gemma-3's cause was that driver's `tanh`, since clamped
/// (`safe_tanh.glsl`), and its runs there pass these rows; Qwen3's has not been re-run.
///
/// **No ratchet**, as for [`TABLE`]. A row here looser than the same model's [`TABLE`] row is an
/// accuracy gap at depth, recorded in `docs/backlog/deep-tolerance-gaps.md` to be closed, not
/// a cost accepted.
pub const DEEP_TABLE: &[Entry] = &[
    // KL 9.66e-5, mean 6.56e-6, cosine 0.999917 and logit deviation 1.61e-3 (RX 7900 XTX at its
    // defaults, `gpu-float-ub32`; the cosine its prefill, the rest its decode), no top-1 miss.
    row(
        "Qwen3-0.6B-Q4_K_M.gguf",
        Float,
        t(2.0e-4, 1.4e-5, 0.9998, 2.5e-3, 0.25, 1),
        t(2.0e-4, 1.4e-5, 0.9998, 2.5e-3, 0.25, 1),
    ),
    // KL 1.96e-2, mean 1.19e-3 and cosine 0.97572 (RX 7900 XTX with `INFR_NO_COOPMAT=1`, decode),
    // logit deviation 1.89e-2 (the same, prefill), no top-1 miss.
    row(
        "Qwen3-0.6B-Q4_K_M.gguf",
        Int8,
        t(4.0e-2, 2.4e-3, 0.9514, 2.9e-2, 1.00, 1),
        t(4.0e-2, 2.4e-3, 0.9514, 2.9e-2, 1.00, 1),
    ),
    // KL 7.26e-2, cosine 0.92698 and one token ranked above the reference's choice (RX 7900 XTX
    // with `INFR_NO_COOPMAT=1`, decode, its one top-1 miss at a 0.151-nat margin), mean 3.19e-3
    // (at its defaults, decode), logit deviation 5.42e-2 (`INFR_NO_COOPMAT=1`, prefill).
    row(
        "Qwen3-0.6B-Q4_K_M.gguf",
        KvQ8,
        t(1.5e-1, 6.4e-3, 0.8539, 8.2e-2, 1.00, 3),
        t(1.5e-1, 6.4e-3, 0.8539, 8.2e-2, 1.00, 3),
    ),
    // A smoke check of the cooperative-matrix f16 prefill path, as in [`TABLE`]: KL 2.32e-4, mean
    // 6.78e-6, cosine 0.999827 and logit deviation 3.12e-3 (RX 7900 XTX at its defaults,
    // `gpu-float`, prefill), no top-1 miss.
    row(
        "gemma-3-1b-it-Q4_K_M.gguf",
        Float,
        t(4.7e-4, 1.4e-5, 0.9996, 4.7e-3, 0.25, 1),
        t(4.7e-4, 1.4e-5, 0.9996, 4.7e-3, 0.25, 1),
    ),
    // KL 9.76e-2 (the integrated GPU, decode), mean 3.25e-3 (the same), cosine 0.95656 and one
    // token ranked above the reference's choice (RX 7900 XTX with `INFR_NO_COOPMAT=1`, prefill,
    // its one top-1 miss at a 0.189-nat margin), logit deviation 6.18e-2 (the integrated GPU,
    // prefill).
    row(
        "gemma-3-1b-it-Q4_K_M.gguf",
        Int8,
        t(2.0e-1, 6.6e-3, 0.9131, 9.3e-2, 1.00, 3),
        t(2.0e-1, 6.6e-3, 0.9131, 9.3e-2, 1.00, 3),
    ),
    // gemma-3's fine check: KL 2.03e-5 (decode), mean 8.31e-7, cosine 0.999989 and logit
    // deviation 8.65e-4 (prefill), the RX 7900 XTX with and without `INFR_NO_COOPMAT=1` alike, no
    // top-1 miss. No run of it on the integrated GPU set a value: those were NaN until the `tanh`
    // clamp (docs/backlog/deep-igpu-float-rerun.md), and pass since.
    row(
        "gemma-3-1b-it-Q4_K_M.gguf",
        FloatNoCoopmat,
        t(4.1e-5, 1.7e-6, 0.99997, 1.3e-3, 0.25, 1),
        t(4.1e-5, 1.7e-6, 0.99997, 1.3e-3, 0.25, 1),
    ),
    // KL 2.12e-5, mean 1.78e-6, cosine 0.999982, logit deviation 8.08e-4 and one token ranked
    // above the reference's choice at an exact tie (RX 7900 XTX at its defaults, `gpu-float`,
    // prefill); the same device without the tier and the integrated GPU measure below 1e-6.
    row(
        "Qwen3.5-0.8B-Q4_K_M.gguf",
        Float,
        t(4.3e-5, 3.6e-6, 0.99996, 1.3e-3, 0.25, 3),
        t(4.3e-5, 3.6e-6, 0.99996, 1.3e-3, 0.25, 3),
    ),
    // KL 5.17e-3, cosine 0.99592 and logit deviation 1.56e-2 (the integrated GPU, prefill), mean
    // 5.17e-4 (RX 7900 XTX at its defaults, prefill), one token at most ranked above the
    // reference's choice, the widest top-1 miss at a 0.069-nat margin (`INFR_NO_COOPMAT=1`).
    row(
        "Qwen3.5-0.8B-Q4_K_M.gguf",
        Int8,
        t(1.1e-2, 1.1e-3, 0.9918, 2.4e-2, 1.00, 3),
        t(1.1e-2, 1.1e-3, 0.9918, 2.4e-2, 1.00, 3),
    ),
];

/// The [`TABLE`] entry for `model` and `class`, if the table has one.
pub fn lookup(model: &str, class: PathClass) -> Option<&'static Entry> {
    lookup_in(TABLE, model, class)
}

/// The entry of `rows` ([`TABLE`] or [`DEEP_TABLE`]) for `model` and `class`, if it has one.
pub fn lookup_in(rows: &'static [Entry], model: &str, class: PathClass) -> Option<&'static Entry> {
    rows.iter().find(|e| e.model == model && e.class == class)
}

/// The [`TABLE`] entry for `model` and `class`, for a caller that has already established the
/// model's rows ([`lookup`] is the question).
///
/// # Panics
///
/// If the table has no such entry.
pub fn tolerance(model: &str, class: PathClass) -> &'static Entry {
    lookup(model, class).unwrap_or_else(|| panic!("no tolerance for {model} {class:?}"))
}

impl Tolerance {
    /// Every limit of this tolerance against `s`, in a fixed order, each with the measured
    /// value.
    ///
    /// # Panics
    ///
    /// If `s` was not scored with this tolerance's near-tie threshold.
    pub fn checks(&self, s: &RunScore) -> [Check; 6] {
        assert_eq!(
            s.near_tie, self.near_tie,
            "scored at another near-tie threshold"
        );
        [
            Check::at_most("kl_max", s.kl.worst.value, self.kl_max),
            Check::at_most("kl_mean", s.kl.mean(), self.kl_mean),
            Check::at_least("topk_cos_min", s.topk_cos.worst.value, self.topk_cos_min),
            Check::at_most("logit_dev_max", s.logit_dev.worst.value, self.logit_dev_max),
            Check::at_most("top1_misses", s.top1_misses.len() as f64, 0.0),
            Check::at_most(
                "rank_max",
                s.ref_top1_rank.worst.value,
                self.rank_max as f64,
            ),
        ]
    }

    /// Every metric of `s` that is outside this tolerance, described; empty when the run passes.
    /// These are the [`checks`](Self::checks) that do not pass, so the two cannot disagree.
    ///
    /// # Panics
    ///
    /// If `s` was not scored with this tolerance's near-tie threshold.
    pub fn violations(&self, s: &RunScore) -> Vec<String> {
        // One description per check, in the order `checks` gives them.
        let describe: [&dyn Fn() -> String; 6] = [
            &|| {
                format!(
                    "KL {:.4e} at position {} over {:.4e}",
                    s.kl.worst.value, s.kl.worst.pos, self.kl_max
                )
            },
            &|| format!("mean KL {:.4e} over {:.4e}", s.kl.mean(), self.kl_mean),
            &|| {
                format!(
                    "top-k cosine {:.6} at position {} under {:.6}",
                    s.topk_cos.worst.value, s.topk_cos.worst.pos, self.topk_cos_min
                )
            },
            &|| {
                format!(
                    "logit deviation {:.4e} at position {} over {:.4e}",
                    s.logit_dev.worst.value, s.logit_dev.worst.pos, self.logit_dev_max
                )
            },
            &|| {
                format!(
                    "top-1 differs at positions {:?}, each with a reference margin over {} nats",
                    s.top1_misses, self.near_tie
                )
            },
            &|| {
                format!(
                    "the reference's top-1 ranked {} at position {} (at most {} above it allowed)",
                    s.ref_top1_rank.worst.value, s.ref_top1_rank.worst.pos, self.rank_max
                )
            },
        ];
        self.checks(s)
            .iter()
            .zip(describe)
            .filter(|(c, _)| !c.pass)
            .map(|(_, d)| d())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: Tolerance = Tolerance {
        kl_max: 1e-3,
        kl_mean: 1e-4,
        topk_cos_min: 0.999,
        logit_dev_max: 1e-2,
        near_tie: 0.5,
        rank_max: 1,
    };

    /// A run of `n` positions of a 4-token row, the test row `t` against the reference `r`.
    fn run(r: [f32; 4], t: [f32; 4], n: usize) -> RunScore {
        let mut s = RunScore::new(TOL.near_tie);
        for pos in 0..n {
            s.add_rows(&r, &t, 4, &[pos]).unwrap();
        }
        s
    }

    const R: [f32; 4] = [4.0, 1.0, 0.0, -1.0];

    #[test]
    fn a_matching_run_passes() {
        assert!(TOL.violations(&run(R, R, 3)).is_empty());
    }

    /// Each limit is checked on its own: with every other limit open, a run past that one fails,
    /// naming it, and nothing else.
    #[test]
    fn each_limit_fails_alone() {
        let open = Tolerance {
            kl_max: 1e9,
            kl_mean: 1e9,
            topk_cos_min: 0.0,
            logit_dev_max: 1e9,
            near_tie: TOL.near_tie,
            rank_max: 9,
        };
        // A small distance that keeps the top-1, and a flip of it by more than the near tie.
        let near = [4.0, 1.1, 0.0, -1.0];
        let flip = [4.0, 4.8, 0.0, -1.0];
        let cases: [(&str, Tolerance, [f32; 4]); 6] = [
            (
                "KL",
                Tolerance {
                    kl_max: 0.0,
                    ..open
                },
                near,
            ),
            (
                "mean KL",
                Tolerance {
                    kl_mean: 0.0,
                    ..open
                },
                near,
            ),
            (
                "top-k cosine",
                Tolerance {
                    topk_cos_min: 1.0,
                    ..open
                },
                near,
            ),
            (
                "logit deviation",
                Tolerance {
                    logit_dev_max: 0.0,
                    ..open
                },
                near,
            ),
            (
                "ranked",
                Tolerance {
                    rank_max: 0,
                    near_tie: 1e9,
                    ..open
                },
                flip,
            ),
            ("top-1 differs", open, flip),
        ];
        assert!(open.violations(&run(R, near, 2)).is_empty());
        for (name, tol, t) in cases {
            let mut s = RunScore::new(tol.near_tie);
            for pos in 0..2 {
                s.add_rows(&R, &t, 4, &[pos]).unwrap();
            }
            let v = tol.violations(&s);
            assert!(v.len() == 1 && v[0].contains(name), "{name}: {v:?}");
            let failing = tol.checks(&s).iter().filter(|c| !c.pass).count();
            assert_eq!(failing, 1, "{name}: one failing check per violation");
        }
    }

    /// A check passes on its bound and fails past it, on either side; an empty run's NaN mean
    /// crosses nothing; and the worse of two is the failing one, then the one further out.
    #[test]
    fn a_check_fails_past_its_bound() {
        assert!(Check::at_most("m", 1.0, 1.0).pass);
        assert!(!Check::at_most("m", 1.5, 1.0).pass);
        assert!(Check::at_least("m", 1.0, 1.0).pass);
        assert!(!Check::at_least("m", 0.5, 1.0).pass);
        assert!(Check::at_most("m", f64::NAN, 1.0).pass);
        assert!(
            TOL.checks(&RunScore::new(TOL.near_tie))
                .iter()
                .all(|c| c.pass)
        );
        let (ok, bad, worse) = (
            Check::at_most("m", 0.5, 1.0),
            Check::at_most("m", 1.5, 1.0),
            Check::at_most("m", 2.0, 1.0),
        );
        assert_eq!(ok.worse(bad), bad);
        assert_eq!(bad.worse(ok), bad);
        assert_eq!(bad.worse(worse), worse);
        assert_eq!(ok.worse(Check::at_most("m", 0.25, 1.0)), ok);
        let low = Check::at_least("m", 0.5, 1.0);
        assert_eq!(Check::at_least("m", 2.0, 1.0).worse(low), low);
    }

    /// The table is well formed: one row per (model, class), every limit in its range.
    #[test]
    fn the_table_is_well_formed() {
        for rows in [TABLE, DEEP_TABLE] {
            assert!(!rows.is_empty());
            well_formed(rows);
        }
        // Every deep row is of a model and class the short prompts hold too.
        for e in DEEP_TABLE {
            assert!(
                lookup(e.model, e.class).is_some(),
                "{} {:?}",
                e.model,
                e.class
            );
        }
    }

    /// The checks of [`the_table_is_well_formed`] on one table.
    fn well_formed(rows: &'static [Entry]) {
        for (i, e) in rows.iter().enumerate() {
            for t in [&e.steady, &e.first] {
                assert!(
                    t.kl_mean > 0.0 && t.kl_mean <= t.kl_max,
                    "{} {:?}: mean above max",
                    e.model,
                    e.class
                );
                assert!(
                    t.topk_cos_min > 0.0 && t.topk_cos_min < 1.0,
                    "{} {:?}",
                    e.model,
                    e.class
                );
                assert!(
                    t.logit_dev_max > 0.0 && t.near_tie > 0.0,
                    "{} {:?}",
                    e.model,
                    e.class
                );
            }
            // The first rows are never held tighter than the rest.
            assert!(
                e.first.kl_max >= e.steady.kl_max,
                "{} {:?}",
                e.model,
                e.class
            );
            assert!(e.route_near_tie.is_none_or(|t| t > 0.0), "{}", e.model);
            assert!(
                rows[..i]
                    .iter()
                    .all(|o| (o.model, o.class) != (e.model, e.class)),
                "{} {:?} listed twice",
                e.model,
                e.class
            );
            assert_eq!(lookup_in(rows, e.model, e.class), Some(e));
        }
    }
}
