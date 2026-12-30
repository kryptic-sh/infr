#![cfg(not(target_os = "macos"))]
//! The early submit of a static forward.
//!
//! A PAGED forward's cadence (`paging.early_submit_dispatches`) cuts the forward into segments the
//! GPU starts on while the host is still recording, starts over after a staging-ring rotation, is
//! off when configured off, and never stops the submit splitter's watchdog cut. A RESIDENT
//! forward's (`submit.early_dispatches`) cuts it once.
//!
//! The forward is a chain of `Op::Linear`s, each followed by an `Op::RmsNorm` that keeps the
//! activations in range for the next one. For the paged legs every Linear's weight is a block of
//! one dense streaming pool with fewer slots than blocks, so the pass stages and evicts between the
//! cuts. With the upload ring at its smallest (`Ring::Rotating`, one slot per half) nearly every
//! miss also rotates the ring, so ring halves are rewritten while copies that read them sit in
//! segments the cadence submitted early.
//!
//! Observables: `VulkanBackend::segment_cuts`, which counts the segments a forward submitted
//! before its recording ended by cause (watchdog cut, early cut, ring rotation), and the chain's
//! output against the same chain over resident weights on a backend with no pager at all.
//!
//! What this does NOT prove: that `Recorder::seed_barrier` orders a segment after the ones before
//! it. Each layer reads what an earlier segment wrote, but the bit-identity checks stayed green
//! with the barrier removed on the RX 7900 XTX under the AMD Windows driver (
//! docs/backlog/paged-early-submit-left.md). On that driver they show that the cadence ran (the
//! cut counts) and left the output unchanged, not that the barrier is what keeps it so.
//! Only synchronization validation holds `seed_barrier`: on the Raphael integrated GPU under RADV
//! with the Khronos layer (`VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation
//! VK_LAYER_VALIDATE_SYNC=1 VK_LAYER_SYNCVAL_SHADER_ACCESSES_HEURISTIC=1`), a run without it
//! reports `SYNC-HAZARD`s in its log while every test here still passes.
//!
//! Run: `cargo test -p infr-vulkan --release --test paged_early_submit -- --ignored --nocapture`
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::config::Config;
use infr_core::{Activation, DType, Graph, Op, TensorDesc};
use infr_vulkan::pager::{
    DenseBytes, DensePagerLayout, DensePoolSpec, DenseSource, buffer_identity,
};
use infr_vulkan::{SegmentCuts, VulkanBackend};
use std::sync::Arc;

const DT: DType = DType::Q8_0;
const DIM: usize = 256;
/// Linear layers in the chain, one streamed block each.
const LAYERS: usize = 8;
/// Arena slots: fewer than the layers, so every pass misses and evicts.
const SLOTS: usize = 3;
/// Linear layers of the resident chain: enough dispatches that a doubling count starting at
/// `EARLY` would be reached more than once.
const LONG_LAYERS: usize = 32;
/// The resident legs' `submit.early_dispatches`.
const EARLY: usize = 8;
/// The Linears over [`WORK_ROWS`] rows that stand before the chain in the work-cut leg: the only
/// ops there that carry a work estimate.
const WORK_OPS: usize = 24;
const WORK_ROWS: usize = 32;
/// That leg's chain, long enough to pass [`EARLY_AFTER_WORK`] by itself.
const WORK_CHAIN_LAYERS: usize = 2 * LONG_LAYERS;
/// That leg's `submit.early_dispatches`: more than [`WORK_OPS`] record on any route that carries a
/// work estimate (up to three dispatches each), so that no early cut can come before the work
/// bound's, and fewer than its chain records. The leg turns off the Q8_0 routes without one
/// (`docs/backlog/work-bound-gaps.md`).
const EARLY_AFTER_WORK: usize = 96;

/// A backend on the `INFR_DEV` device with the given early-submit cadence and, optionally, a
/// forced submit-splitter cap.
fn backend(early_submit_dispatches: usize, submit_dispatches: Option<usize>) -> VulkanBackend {
    let mut cfg = infr_testkit::env_device_config();
    cfg.paging.early_submit_dispatches = early_submit_dispatches;
    if let Some(n) = submit_dispatches {
        cfg.kernels
            .vulkan
            .tune
            .pin("submit.initial_dispatches", &n.to_string());
    }
    VulkanBackend::new_with(Arc::new(cfg)).expect("Vulkan device")
}

/// A backend for resident forwards with `submit.early_dispatches` at `early`, profiled as `prof`
/// says, and the submit splitter off, so the early submit is the only cut a forward can take.
fn resident_backend(early: usize, prof: impl FnOnce(&mut Config)) -> VulkanBackend {
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels
        .vulkan
        .tune
        .pin("submit.initial_dispatches", "0");
    cfg.kernels
        .vulkan
        .tune
        .pin("submit.early_dispatches", &early.to_string());
    prof(&mut cfg);
    VulkanBackend::new_with(Arc::new(cfg)).expect("Vulkan device")
}

fn weights(layers: usize) -> Vec<Vec<u8>> {
    (0..layers)
        .map(|l| infr_testkit::synth_weight(DT, DIM * DIM, 100 + l as u32))
        .collect()
}

/// Which upload ring a streamed leg stages through.
#[derive(Clone, Copy)]
enum Ring {
    /// The default ring (`ring_bytes: 0`), far larger than the whole chain: it never rotates.
    Default,
    /// The smallest ring, one slot per half: staging rotates at nearly every miss.
    Rotating,
}

/// Install a dense streaming session holding every layer's weight as one block of one pool, and
/// return the placeholder buffers that stand for them in the graph's bindings.
fn stream_weights(be: &VulkanBackend, ws: &[Vec<u8>], ring: Ring) -> Vec<Box<dyn Buffer>> {
    let (_, blk_bytes) = infr_gguf::block_layout(DT);
    let stride = ws[0].len().next_multiple_of(blk_bytes * 4);
    be.init_dense_pager(DensePagerLayout {
        pools: vec![DensePoolSpec {
            dtype: DT,
            slot_bytes: stride,
            n_slots: SLOTS,
            n_blocks: LAYERS,
            host: None,
        }],
        ring_bytes: match ring {
            Ring::Default => 0,
            // `DensePagerSession::new` floors each half at the largest slot, so this is the
            // smallest ring there is: one slot per half.
            Ring::Rotating => 2 * stride,
        },
    })
    .unwrap();
    ws.iter()
        .enumerate()
        .map(|(l, wb)| {
            let placeholder = be.alloc_uninit(4, BufferUsage::Weights).unwrap();
            be.register_dense_stream(
                0,
                buffer_identity(placeholder.as_ref()),
                DenseSource {
                    bytes: DenseBytes::Mmap(vec![
                        Arc::new(wb.clone()) as Arc<dyn AsRef<[u8]> + Send + Sync>
                    ]),
                    block_id: l as u32,
                },
            )
            .unwrap();
            placeholder
        })
        .collect()
}

fn resident_weights(be: &VulkanBackend, ws: &[Vec<u8>]) -> Vec<Box<dyn Buffer>> {
    ws.iter()
        .map(|wb| {
            let b = be.alloc(wb.len(), BufferUsage::Weights).unwrap();
            be.upload(b.as_ref(), wb).unwrap();
            b
        })
        .collect()
}

/// One decode-shaped pass (m = 1) of the chain, the weights bound to `ws`.
fn run(be: &VulkanBackend, ws: &[Box<dyn Buffer>], x: &[f32]) -> Vec<f32> {
    try_run(be, ws, 0, false, x).expect("execute")
}

/// The output of a chain of one Linear for each of `ws`, with `work_ops` Linears over
/// [`WORK_ROWS`] rows recorded ahead of it; what those write is not read. `refused_tail` ends the
/// graph with an op that lowering refuses, a clamped ReLU² gate over the chain's output.
fn try_run(
    be: &VulkanBackend,
    ws: &[Box<dyn Buffer>],
    work_ops: usize,
    refused_tail: bool,
    x: &[f32],
) -> infr_core::Result<Vec<f32>> {
    let layers = ws.len();
    let mut g = Graph::new();
    let rows = g.input(TensorDesc::new(vec![WORK_ROWS, DIM], DType::F32));
    let xi = g.input(TensorDesc::new(vec![1, DIM], DType::F32));
    let norm_w = g.weight(TensorDesc::new(vec![DIM], DType::F32));
    let wis: Vec<_> = (0..layers)
        .map(|_| g.weight(TensorDesc::new(vec![DIM, DIM], DT)))
        .collect();
    let side: Vec<_> = (0..work_ops)
        .map(|_| {
            let t = g.output(TensorDesc::new(vec![WORK_ROWS, DIM], DType::F32));
            g.push(Op::Linear {
                x: rows,
                weight: wis[0],
                dst: t,
                m: WORK_ROWS as u32,
                in_f: DIM as u32,
                out_f: DIM as u32,
                w_off: 0,
            });
            t
        })
        .collect();
    let mut h = xi;
    let mut out = xi;
    for (l, &wi) in wis.iter().enumerate() {
        let t = g.internal(TensorDesc::new(vec![1, DIM], DType::F32));
        g.push(Op::Linear {
            x: h,
            weight: wi,
            dst: t,
            m: 1,
            in_f: DIM as u32,
            out_f: DIM as u32,
            w_off: 0,
        });
        let next = if l + 1 == layers {
            out = g.output(TensorDesc::new(vec![1, DIM], DType::F32));
            out
        } else {
            g.internal(TensorDesc::new(vec![1, DIM], DType::F32))
        };
        g.push(Op::RmsNorm {
            x: t,
            weight: norm_w,
            dst: next,
            rows: 1,
            dim: DIM as u32,
            eps: 1e-6,
        });
        h = next;
    }
    let gated = refused_tail.then(|| {
        let gated = g.output(TensorDesc::new(vec![1, DIM], DType::F32));
        g.push(Op::GatedAct {
            gate: out,
            up: out,
            dst: gated,
            rows: 1,
            nff: DIM as u32,
            act: Activation::ReluSquared,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: Some(infr_core::graph::SwigluClamp::PreAct(1.0)),
        });
        gated
    });
    let plan = be.compile(&g).expect("compile");
    let xb = be.alloc(DIM * 4, BufferUsage::Activations).unwrap();
    be.upload(xb.as_ref(), bytemuck::cast_slice(x)).unwrap();
    let nb = be.alloc(DIM * 4, BufferUsage::Weights).unwrap();
    be.upload(nb.as_ref(), bytemuck::cast_slice(&vec![1f32; DIM]))
        .unwrap();
    let yb = be.alloc(DIM * 4, BufferUsage::Readback).unwrap();
    let rb = be
        .alloc(WORK_ROWS * DIM * 4, BufferUsage::Activations)
        .unwrap();
    be.upload(
        rb.as_ref(),
        bytemuck::cast_slice(&vec![1f32; WORK_ROWS * DIM]),
    )
    .unwrap();
    let side_bufs: Vec<_> = side
        .iter()
        .map(|_| {
            be.alloc(WORK_ROWS * DIM * 4, BufferUsage::Readback)
                .unwrap()
        })
        .collect();
    let mut binds = Bindings::new();
    binds.bind(rows, rb.as_ref());
    for (&t, b) in side.iter().zip(&side_bufs) {
        binds.bind(t, b.as_ref());
    }
    binds.bind(xi, xb.as_ref());
    binds.bind(norm_w, nb.as_ref());
    for (&wi, w) in wis.iter().zip(ws) {
        binds.bind(wi, w.as_ref());
    }
    binds.bind(out, yb.as_ref());
    let gb = be.alloc(DIM * 4, BufferUsage::Activations).unwrap();
    if let Some(gated) = gated {
        binds.bind(gated, gb.as_ref());
    }
    be.execute(plan.as_ref(), &binds)?;
    let mut y = vec![0f32; DIM];
    be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut y))
        .unwrap();
    Ok(y)
}

/// The chain over resident weights on a backend with no pager: the reference every paged leg must
/// reproduce bit for bit.
fn reference(ws: &[Vec<u8>], x: &[f32]) -> Vec<f32> {
    let be = backend(0, None);
    let y = run(&be, &resident_weights(&be, ws), x);
    assert!(y.iter().all(|v| v.is_finite()), "reference is not finite");
    y
}

/// Two passes of the streamed chain on `be`, the cuts they made, and their outputs.
fn streamed(
    be: &VulkanBackend,
    ws: &[Vec<u8>],
    x: &[f32],
    ring: Ring,
) -> (SegmentCuts, Vec<Vec<f32>>) {
    let placeholders = stream_weights(be, ws, ring);
    let before = be.segment_cuts();
    let ys = (0..2).map(|_| run(be, &placeholders, x)).collect();
    (cuts_since(be, before), ys)
}

/// The cuts `be` made since `before` (an earlier [`VulkanBackend::segment_cuts`]).
fn cuts_since(be: &VulkanBackend, before: SegmentCuts) -> SegmentCuts {
    let after = be.segment_cuts();
    SegmentCuts {
        watchdog: after.watchdog - before.watchdog,
        early: after.early - before.early,
        rotation: after.rotation - before.rotation,
        drain: after.drain - before.drain,
        work: after.work - before.work,
    }
}

fn assert_bitwise(label: &str, ys: &[Vec<f32>], want: &[f32]) {
    for (pass, y) in ys.iter().enumerate() {
        let mismatch = y
            .iter()
            .zip(want)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(
            mismatch, None,
            "{label}, pass {pass}: differs from the resident reference at element {mismatch:?}"
        );
    }
}

/// With the cadence at one dispatch, the forward is cut before its recording ends (an early cut is
/// counted), and the output is the resident one bit for bit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn early_submit_cuts_a_paged_forward_and_keeps_its_output() {
    let ws = weights(LAYERS);
    let x = infr_testkit::gen_f32(DIM, 7);
    let want = reference(&ws, &x);
    // No forced cap: on a discrete GPU the splitter never cuts here, on a splitting device it may.
    let be = backend(1, None);
    let (cuts, ys) = streamed(&be, &ws, &x, Ring::Default);
    println!("early_submit_dispatches=1, default ring: {cuts:?}");
    assert!(cuts.early > 0, "no segment was submitted early: {cuts:?}");
    assert_eq!(cuts.rotation, 0, "the default ring rotated: {cuts:?}");
    assert_bitwise("early_submit_dispatches=1", &ys, &want);
}

/// The same chain through a ring that rotates at nearly every miss: ring halves are rewritten
/// while early-cut segments are in flight, and the output is still the resident one bit for bit.
/// The cadence starts over at every rotation (the adapter's `EarlySubmit`), so the rotating run
/// takes more early cuts than the run that never rotates; a cadence that carried on across
/// rotations would take no more, since a rotation only shortens the recorder the cadence counts in.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn early_submit_starts_over_after_a_ring_rotation() {
    let ws = weights(LAYERS);
    let x = infr_testkit::gen_f32(DIM, 7);
    let want = reference(&ws, &x);
    let (plain, _) = streamed(&backend(1, None), &ws, &x, Ring::Default);
    let be = backend(1, None);
    let (cuts, ys) = streamed(&be, &ws, &x, Ring::Rotating);
    println!("early_submit_dispatches=1: default ring {plain:?}, rotating ring {cuts:?}");
    assert!(cuts.rotation > 0, "the ring never rotated: {cuts:?}");
    assert!(
        cuts.early > plain.early,
        "ring rotations did not restart the early cadence: {} early cuts rotating, {} without",
        cuts.early,
        plain.early
    );
    assert_bitwise("early_submit_dispatches=1, rotating ring", &ys, &want);
}

/// One resident pass of `ws` on `be`: the cuts it made and its output.
fn resident(be: &VulkanBackend, ws: &[Vec<u8>], x: &[f32]) -> (SegmentCuts, Vec<f32>) {
    let bound = resident_weights(be, ws);
    let before = be.segment_cuts();
    let y = run(be, &bound, x);
    (cuts_since(be, before), y)
}

/// A resident forward longer than `submit.early_dispatches` is submitted early exactly once, one
/// shorter than it or with it at `0` not at all, and the output is the same bits either way.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_resident_forward_is_submitted_early_once() {
    let ws = weights(LONG_LAYERS);
    let x = infr_testkit::gen_f32(DIM, 7);
    let (off, want) = resident(&resident_backend(0, |_| {}), &ws, &x);
    assert_eq!(off.early, 0, "early cuts with the count at 0: {off:?}");
    assert!(want.iter().all(|v| v.is_finite()), "output is not finite");

    let (cuts, y) = resident(&resident_backend(EARLY, |_| {}), &ws, &x);
    println!("submit.early_dispatches={EARLY}: {cuts:?}");
    assert_eq!(cuts.early, 1, "not submitted early exactly once: {cuts:?}");
    assert_bitwise("submit.early_dispatches", &[y], &want);

    // Each layer records at least two dispatches and far fewer than this.
    let (cuts, y) = resident(&resident_backend(LONG_LAYERS * 16, |_| {}), &ws, &x);
    assert_eq!(cuts.early, 0, "a shorter forward was cut early: {cuts:?}");
    assert_bitwise("a count past the forward", &[y], &want);
}

/// A cut the work bound makes between ops ends the early submit too: no early cut follows it,
/// though the segment it opened goes past the count. There are enough work ops that the
/// estimate reaches the budget at an op boundary also where one op is under it or is itself cut
/// into ranges.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn no_early_submit_follows_a_work_cut() {
    let ws = weights(WORK_CHAIN_LAYERS);
    let x = infr_testkit::gen_f32(DIM, 7);
    let (_, want) = resident(&resident_backend(0, |_| {}), &ws, &x);
    // The splitter on, its dispatch cap past the forward, and an estimate the first ops pass.
    let mut cfg = infr_testkit::env_device_config();
    for (key, value) in [
        (
            "submit.initial_dispatches",
            (WORK_CHAIN_LAYERS * 16).to_string(),
        ),
        ("submit.early_dispatches", EARLY_AFTER_WORK.to_string()),
        ("submit.budget_ms", "5".to_string()),
        ("submit.prior_gflops", "1".to_string()),
        ("gemm.i8_coopmat_q8", "false".to_string()),
        ("gemm_f8cm.enabled", "false".to_string()),
    ] {
        cfg.kernels.vulkan.tune.pin(key, &value);
    }
    let be = VulkanBackend::new_with(Arc::new(cfg)).expect("Vulkan device");
    let bound = resident_weights(&be, &ws);
    let before = be.segment_cuts();
    let y = try_run(&be, &bound, WORK_OPS, false, &x).expect("execute");
    let cuts = cuts_since(&be, before);
    println!("after a work cut: {cuts:?}");
    assert!(cuts.work > 0, "the work bound never cut: {cuts:?}");
    assert_eq!(cuts.early, 0, "an early cut followed a work cut: {cuts:?}");
    assert_bitwise("after a work cut", &[y], &want);
}

/// A profiled recording drains the GPU at every submit, so a profiled resident forward is not
/// submitted early.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_profiled_resident_forward_is_not_submitted_early() {
    let ws = weights(LONG_LAYERS);
    let x = infr_testkit::gen_f32(DIM, 7);
    let stages = resident_backend(EARLY, |c| c.prof.stages = true);
    let ops = resident_backend(EARLY, |c| c.prof.ops = true);
    for (label, be) in [("prof.stages", stages), ("prof.ops", ops)] {
        let (cuts, _) = resident(&be, &ws, &x);
        assert_eq!(cuts.early, 0, "{label}: cut early: {cuts:?}");
    }
}

/// An op that fails after the early submit ends the forward with its error, the submitted segment
/// is waited for before the forward's buffers go, and the backend runs the next forward as before.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_failure_after_the_early_submit_leaves_the_backend_healthy() {
    let ws = weights(LONG_LAYERS);
    let x = infr_testkit::gen_f32(DIM, 7);
    let (_, want) = resident(&resident_backend(0, |_| {}), &ws, &x);
    let be = resident_backend(EARLY, |_| {});
    let bound = resident_weights(&be, &ws);
    let before = be.segment_cuts();
    let err = try_run(&be, &bound, 0, true, &x).expect_err("a clamped ReluSquared gate ran");
    let cuts = cuts_since(&be, before);
    assert_eq!(
        cuts.early, 1,
        "failed before the early submit: {cuts:?}, {err}"
    );
    assert!(
        err.to_string()
            .contains("GatedAct ReluSquared swiglu_clamp unsupported"),
        "another error: {err}"
    );

    let before = be.segment_cuts();
    let y = run(&be, &bound, &x);
    let cuts = cuts_since(&be, before);
    assert_eq!(cuts.early, 1, "the next forward: {cuts:?}");
    assert_bitwise("after a failed forward", &[y], &want);
}

/// `paging.early_submit_dispatches = 0` turns a paged forward's cadence off: no early cut, same
/// output. A paged forward does not take `submit.early_dispatches`, which is set to one here.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn early_submit_off_makes_no_early_cut() {
    let ws = weights(LAYERS);
    let x = infr_testkit::gen_f32(DIM, 7);
    let want = reference(&ws, &x);
    let mut cfg = infr_testkit::env_device_config();
    cfg.paging.early_submit_dispatches = 0;
    cfg.kernels.vulkan.tune.pin("submit.early_dispatches", "1");
    let be = VulkanBackend::new_with(Arc::new(cfg)).expect("Vulkan device");
    let (cuts, ys) = streamed(&be, &ws, &x, Ring::Rotating);
    println!("early_submit_dispatches=0: {cuts:?}");
    assert_eq!(cuts.early, 0, "early cuts with the cadence off: {cuts:?}");
    assert_bitwise("early_submit_dispatches=0", &ys, &want);
}

/// The splitter's cap still cuts with the cadence on: with the cadence starting AT the cap, every
/// cut is the watchdog's (it is checked first, and the cadence only grows from there), and the
/// forward does not loosen the cap.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_watchdog_cut_survives_early_submit() {
    let ws = weights(LAYERS);
    let x = infr_testkit::gen_f32(DIM, 7);
    let want = reference(&ws, &x);
    const CADENCE: usize = 2;
    let be = backend(CADENCE, Some(CADENCE));
    let (cuts, ys) = streamed(&be, &ws, &x, Ring::Rotating);
    println!("early_submit_dispatches={CADENCE}, submit.initial_dispatches={CADENCE}: {cuts:?}");
    assert!(cuts.watchdog > 0, "the splitter never cut: {cuts:?}");
    assert_eq!(
        cuts.early, 0,
        "a cut at the splitter's cap was attributed to the cadence: {cuts:?}"
    );
    assert!(
        be.submit_cap_now() <= CADENCE && be.submit_cap_now() > 0,
        "the splitter's cap moved off {CADENCE}: {}",
        be.submit_cap_now()
    );
    assert_bitwise("early_submit_dispatches=2, cap=2", &ys, &want);
}
