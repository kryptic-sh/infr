//! The submit splitter's parameters.

use super::types::{Axis, Kind, Param, U32, USIZE, Value, uint};

/// `submit.early_dispatches`'s default.
const DEFAULT_EARLY_DISPATCHES: u64 = 64;

pub(super) const PARAMS: &[Param] = &[
    Param {
        family: "submit",
        name: "initial_dispatches",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "dispatches per submit before any forward has been measured (0 = never split); \
              protects the first forward from a driver's job timeout until the measured \
              splitter takes over. An explicit 0 (not the discrete non-slow-class derived \
              default) is the kill switch: it keeps measurement from arming the splitter and \
              disables the work bound",
        rule: "128 integrated; 64 on a discrete device without matrix units and accelerated \
               int8 dot, or wave64-only; else 0",
        default: |f, _| {
            Value::Uint(infr_core::initial_submit_dispatch_cap(f.integrated, f.slow_class()) as u64)
        },
        get: |t, _| Value::Uint(t.submit_initial_dispatches as u64),
        set: |t, _, v| t.submit_initial_dispatches = v.usize(),
    },
    Param {
        family: "submit",
        name: "budget_ms",
        kind: Kind::Host,
        ty: uint(0, 60_000),
        axis: Axis::None,
        doc: "estimated GPU time, in ms, past which a forward's work is cut: a prefill GEMM, \
              GEMV or attention, or latent attention at any row count, estimated above it is \
              recorded as ranges of its grid, each in its own submit \
              (at most one range per workgroup along the cut dimension), and a submit is closed \
              at the next op boundary once its estimated work reaches it, so a submit can hold \
              up to about twice this (0 = no work bound; the dispatch-count splitter still \
              applies)",
        rule: "on an integrated or slow-class device, the dispatch-count splitter's target for \
               one submit (SUBMIT_BUDGET_NS); else the time from which that splitter treats a \
               forward as dangerous (SUBMIT_DANGER_NS) over the budgets one submit can hold",
        default: |f, _| Value::Uint(u64::from(crate::work::default_budget_ms(f.reset_prone()))),
        get: |t, _| Value::Uint(u64::from(t.submit_budget_ms)),
        set: |t, _, v| t.submit_budget_ms = v.u32(),
    },
    Param {
        family: "submit",
        name: "prior_gflops",
        kind: Kind::Host,
        ty: uint(1, U32),
        axis: Axis::None,
        doc: "throughput, in GFLOP/s for the whole device, the work estimate assumes for the \
              slowest GEMV before this process has measured the kernel (faster families scale \
              it up and latent attention down; a timed dispatch or a segment's GPU time \
              replaces it, within a bounded gain)",
        rule: "8 per compute unit (2 units when the count is unknown)",
        default: |f, _| Value::Uint(crate::work::prior_gflops(f.compute_units) as u64),
        get: |t, _| Value::Uint(u64::from(t.submit_prior_gflops)),
        set: |t, _, v| t.submit_prior_gflops = v.u32(),
    },
    Param {
        family: "submit",
        name: "ubatch_rows",
        kind: Kind::Host,
        ty: uint(16, 4096),
        axis: Axis::None,
        doc: "default prefill chunk height (rows per forward) when device.ubatch / INFR_UBATCH / \
              --ubatch is unset; adaptive VRAM placement may still clamp lower",
        rule: "1024 on a discrete device; infr_core::integrated_ubatch_rows(compute_units) (128 \
               at <=2 CU or unknown) on an integrated device; row \
               intel-xe-lp-anv-integrated-submit-ubatch-rows raises integrated Intel Xe1 under \
               Mesa ANV to 256",
        default: |f, _| {
            Value::Uint(if f.integrated {
                infr_core::integrated_ubatch_rows(f.compute_units)
            } else {
                1024
            } as u64)
        },
        get: |t, _| Value::Uint(t.submit_ubatch_rows as u64),
        set: |t, _, v| t.submit_ubatch_rows = v.usize(),
    },
    Param {
        family: "submit",
        name: "early_dispatches",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "dispatches after which a resident forward closes its open segment and submits it, \
              once per forward, so the GPU starts on it while the host records the rest (0 = \
              off). A paged forward takes `paging.early_submit_dispatches` instead, and a \
              profiled one is never cut here",
        rule: "64 on every device",
        default: |_, _| Value::Uint(DEFAULT_EARLY_DISPATCHES),
        get: |t, _| Value::Uint(t.submit_early_dispatches as u64),
        set: |t, _, v| t.submit_early_dispatches = v.usize(),
    },
];
