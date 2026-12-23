//! How much work goes into one dispatch and one submit, so that a GPU's hang watchdog does not end
//! it.

/// The DEFAULT prefill chunk (rows) for an INTEGRATED GPU with `cu` compute units (0 = unknown).
///
/// This bounds the cost of ONE DISPATCH: the GPU hang watchdog kills a whole submit, and while a
/// submit can be cut into more command buffers (`VulkanBackend::submit_dispatch_cap`'s job), not
/// every dispatch can be cut (`VulkanBackend`'s work bound cuts the ones it estimates), so a
/// dispatch's own runtime has to stay well inside the budget on its own.
///
/// It is NOT the watchdog bound: on the surveyed 2-CU RDNA2 part (Ryzen 9 9950X3D /
/// RAPHAEL_MENDOCINO) a Qwen3-8B Q4_K_M prefill chunk, recorded whole, is one command buffer of 757
/// dispatches and 684 barriers, and its GPU time is nearly FLAT in the row count:
///
///   rows |   8    |  16    |  32    |  64    | 128
///   ─────┼────────┼────────┼────────┼────────┼───────
///   time | 1163ms | 1199ms | 1861ms | 2047ms | 2048ms
///
/// A 16x cut in rows buys 1.76x of submit time and bottoms out around 1.15 s, because what the
/// forward actually costs on a 2-CU part is per-dispatch launch + barrier overhead and one sweep
/// of the model's weights — neither of which shrinks with rows. Since that part kills a submit at
/// ~2.06 s, NO row cap can put a whole-forward command buffer safely under the watchdog. Shrinking
/// rows here to dodge a TDR is cargo cult; splitting the submit is the fix.
pub fn integrated_ubatch_rows(cu: u32) -> usize {
    /// The surveyed iGPU (RDNA2 Raphael/Mendocino) — the part the 128-row figure is calibrated on.
    const BASE_CU: u32 = 2;
    /// Rows at BASE_CU: a chunk whose heaviest single dispatch (`native_gemm_mmq_q6k`, measured at
    /// 15.0 ms/dispatch here) stays two orders of magnitude inside the watchdog.
    const BASE_ROWS: usize = 128;
    /// Never exceed the discrete default — this is a hardening cap, not a tuning knob.
    const MAX_ROWS: usize = 1024;
    if cu == 0 {
        return BASE_ROWS; // unknown: assume the weakest part we have measured
    }
    (BASE_ROWS * (cu as usize).div_ceil(BASE_CU as usize).max(1)).clamp(BASE_ROWS, MAX_ROWS)
}

/// Target GPU time for ONE submit, in nanoseconds — the budget the submit splitter aims at.
///
/// The surveyed iGPU kills a submit at ~2.06 s (measured: a job submitted at T is ring-reset at
/// T+2.06 s, and its fence is force-signaled so the wait even returns "successfully"). 250 ms
/// leaves an ~8x margin, which absorbs run-to-run jitter: an un-split 2.05 s forward is a coin flip
/// against that limit.
pub const SUBMIT_BUDGET_NS: u64 = 250_000_000;

/// Initial cap on DISPATCHES PER SUBMIT for a device that has not been measured yet — the value
/// that has to protect the very first forward, before [`submit_cap_from_measurement`] has anything
/// to go on. `0` = unlimited (never split).
///
/// Discrete GPUs get 0, unless `slow`: a whole forward there is tens of milliseconds, two orders of
/// magnitude inside any watchdog, and splitting it would only add barriers and submit overhead to
/// the tuned path. Integrated GPUs get a real cap, because they are the parts whose forward is
/// measured in SECONDS. So do `slow` discrete GPUs (wave64-only, or with neither matrix units nor
/// an accelerated int8 dot, e.g. GCN), where the Vulkan backend applies it to prefill only.
///
/// 128 comes from the surveyed 2-CU part: 757 dispatches ≈ 2.05 s ⇒ ~2.7 ms/dispatch ⇒ 128
/// dispatches ≈ 0.35 s: over [`SUBMIT_BUDGET_NS`], far under the ~2.06 s that part kills a submit
/// at. It is deliberately NOT scaled by CU count: a bigger iGPU takes proportionally more rows
/// (`integrated_ubatch_rows`), so its per-dispatch cost lands in the same place, and the same
/// dispatch count lands in the same segment time. Where this is too high for an unsurveyed part,
/// the measured feedback loop in [`submit_cap_from_measurement`] tightens it after one forward; it
/// never loosens it.
///
/// PRIOR ART (independent confirmation of both the diagnosis and the shape of the fix):
/// llama.cpp's Vulkan backend splits its graph the same way, and its comment says the same thing —
/// "On weaker AMD GPUs larger submissions can hit a driver timeout, submit more often to avoid
/// this" (ggml-vulkan.cpp). It submits on `submitted_nodes >= max_nodes_per_submit` (100, every
/// device) OR on a per-submit FLOP budget whose starting value is capped by the CU count
/// (`2e9 * shader_core_count` for a non-GCN AMD part under 24 CUs — ~4 GFLOP on this 2-CU iGPU) and
/// which doubles after each of the first three submits. The Vulkan backend also bounds WORK per
/// submit (`submit.budget_ms`, `docs/internals/dispatch.md`) for the dispatches it can estimate,
/// which still holds where a larger `INFR_UBATCH` on an iGPU makes each dispatch heavier while the
/// count stays put.
pub fn initial_submit_dispatch_cap(integrated: bool, slow: bool) -> usize {
    if integrated {
        128
    } else if slow {
        64
    } else {
        0
    }
}

/// The measured feedback loop behind the submit splitter: given how long the last forward's
/// dispatches ACTUALLY took on this device (`elapsed_ns` across `dispatches` of them), return the
/// dispatch cap that would have put each submit at [`SUBMIT_BUDGET_NS`]. `0` = unlimited.
///
/// This is what makes the splitter hardware-agnostic instead of a table of magic numbers: it does
/// not care whether the GPU is a 2-CU iGPU, a 96-CU dGPU, or something that does not exist yet —
/// it divides the budget by the per-dispatch cost this device just demonstrated. A fast GPU
/// produces a cap far larger than any forward's dispatch count, which never splits anything (a cap
/// past `UNLIMITED_ABOVE` is returned as `0`); a slow one converges to segments of
/// ~[`SUBMIT_BUDGET_NS`].
pub fn submit_cap_from_measurement(elapsed_ns: u64, dispatches: usize) -> usize {
    /// Never split below this — a submit is not free, and a cap this small means something other
    /// than dispatch cost (a first-forward pipeline compile, a stalled host) dominated the sample.
    const MIN_SPLIT_DISPATCHES: usize = 16;
    /// A cap at or above this covers any forward we record, so it means "never split".
    const UNLIMITED_ABOVE: usize = 1 << 20;
    if dispatches == 0 || elapsed_ns == 0 {
        return 0;
    }
    let ns_per_dispatch = (elapsed_ns / dispatches as u64).max(1);
    let cap = (SUBMIT_BUDGET_NS / ns_per_dispatch) as usize;
    if cap >= UNLIMITED_ABOVE {
        0
    } else {
        cap.max(MIN_SPLIT_DISPATCHES)
    }
}

/// A forward this slow (whole pass, nanoseconds) is close enough to a GPU hang watchdog to be
/// worth splitting even on a device we did NOT pre-classify as needing it.
///
/// This is what arms the dispatch cap on a device that starts without one (cap 0: by default a
/// discrete GPU outside the slow class — see [`initial_submit_dispatch_cap`]), and it is
/// deliberately far above any healthy discrete forward (tens of ms) so that the tuned discrete path
/// is never touched by the feedback loop, no matter how many dispatches a model's graph happens to
/// have. What it DOES cover is the case the device-class heuristics cannot know about: a discrete
/// GPU slow enough — or a model big enough — that a forward pass lands in watchdog territory
/// anyway.
pub const SUBMIT_DANGER_NS: u64 = 1_000_000_000;
