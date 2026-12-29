//! A bench rep after a restored depth computes what one after a refilled depth does.
use super::device_memory::{DeviceCpu, POST_KV};
#[cfg(not(target_os = "macos"))]
use super::harness::with_vulkan_run;
use super::harness::{
    LFM3_RING_CTX, Q35_VOCAB, Q35Run, bits, gemma3_gguf, lfm3_gguf, llama_gguf, open_synthetic,
    qwen35_gguf, with_tokenizer,
};
use super::{BindWeight, Config, EngineConfig, ForwardJob, Gguf, SeamKv, generate_dense_backend};
use crate::BenchWorkload;
use crate::seam::TokenEmbd;
use crate::seam::bench_depth::BenchDepth;
use crate::seam::dsv4_emit::dsv4_fixture::{dsv4_dims, dsv4_model};
use infr_core::backend::{Backend, DeviceMemory as _, PagedMoeLayer};
use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
use std::sync::atomic::Ordering;

/// The V4 fixture's context: room for a depth past its HCA block and a rep past that.
const DSV4_CTX: usize = 640;

/// The synthetic DeepSeek V4: window layers, two CSA-compressed ones, an HCA one.
pub(super) fn v4_gguf() -> SyntheticModel {
    let mut model = dsv4_model(&dsv4_dims());
    for (k, v) in &mut model.meta {
        if k == "deepseek4.context_length" {
            *v = Meta::U32(DSV4_CTX as u32);
        }
    }
    model
}

/// A prefill chunk short enough that a window layer's ring holds far fewer rows than the slot.
const RING_UBATCH: usize = 16;

/// A depth whose last window rows lie across the end of a 64-row ring, so a copy that leaves
/// any part of the ring out misses one of them.
const RING_END_DEPTH: usize = 66;

/// The same for gemma3's wider window.
const GEMMA3_RING_END_DEPTH: usize = 68;

/// The same for V4's 128-row rings, past its first HCA block.
const DSV4_RING_END_DEPTH: usize = 160;

fn ring_config() -> EngineConfig {
    let mut ec = EngineConfig::default();
    ec.device.ubatch = Some(RING_UBATCH);
    ec.sampling.ignore_eos = true;
    ec
}

fn load(tag: &str, mut model: SyntheticModel) -> crate::SeamModel {
    if !model.meta.iter().any(|(k, _)| k == "tokenizer.ggml.model") {
        with_tokenizer(&mut model, Q35_VOCAB);
    }
    let tmp = TempGguf::write(tag, &model);
    crate::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(ring_config()))
        .expect("synthetic model load")
}

/// Ids of the synthetic vocabulary, as a text workload: its decode feeds the model's own tokens,
/// so a wrong state shows in every token after it.
fn own_tokens() -> BenchWorkload {
    BenchWorkload::Text {
        label: "text".into(),
        ids: (0..512)
            .map(|i| (i * 7 + i / 5) % Q35_VOCAB as u32)
            .collect(),
    }
}

/// One bench cell run both ways: the depth filled once and gone back to, and refilled per rep.
fn reps_match_a_refill(
    model: &crate::SeamModel,
    w: &BenchWorkload,
    (n_prompt, n_gen, depth, pg): (usize, usize, usize, Option<(usize, usize)>),
) {
    let reps = 3;
    let run = |bench_depth| {
        model
            .bench_cpu_reps_traced(w, n_prompt, n_gen, depth, pg, reps, bench_depth)
            .unwrap()
    };
    let (kept, fills) = run(BenchDepth::new(model.config(), depth, pg));
    let (refilled, refill_fills) = run(BenchDepth::refill(depth));
    let cell = format!("{n_prompt}/{n_gen}/{depth}/{pg:?} [{}]", w.label());
    assert_eq!(fills, 1, "the depth was not filled once for {cell}");
    // One per measured rep and one for the warm rep.
    assert_eq!(refill_fills, reps + 1);
    for (rep, (a, b)) in kept.iter().zip(&refilled).enumerate() {
        let at = format!("rep {rep} of {cell}");
        assert_eq!(a.1.n_cached, b.1.n_cached, "{at}: reused rows");
        assert_eq!(a.1.n_prompt, b.1.n_prompt, "{at}: prefilled rows");
        assert_eq!(a.1.n_gen, b.1.n_gen, "{at}: decoded tokens");
        assert_eq!(a.2, b.2, "{at}: tokens");
        assert_eq!(bits(&a.3), bits(&b.3), "{at}: logits");
    }
}

/// The prompt, decode and turn cells of a model at a depth its rings have wrapped at, each rep
/// writing more rows than the ring has spare.
fn every_cell_restores(model: &crate::SeamModel, depth: usize, rows: usize) {
    for w in [BenchWorkload::LlamaBench, own_tokens()] {
        for cell in [
            (rows, 0, depth, None),
            (0, rows, depth, None),
            (0, 0, depth, Some((rows, 3))),
        ] {
            reps_match_a_refill(model, &w, cell);
        }
    }
}

#[test]
fn a_recurrent_model_restores_the_depth_it_filled_once() {
    every_cell_restores(&load("bench-depth-q35", qwen35_gguf(false)), 16, 12);
    every_cell_restores(&load("bench-depth-q35-attn", qwen35_gguf(true)), 16, 12);
}

/// LFM3 keeps a short-convolution state and a window layer whose ring the reps wrap.
#[test]
fn a_recurrent_model_with_a_window_restores_its_wrapped_ring() {
    let model = load("bench-depth-lfm3", lfm3_gguf());
    every_cell_restores(&model, 80, 70);
}

/// Bring a slot to `depth` as a rep does, counting the fills. The fill runs on the CPU backend
/// under `be`, so the room `be` scripts is the copy's alone to read.
fn back_to_depth(
    bench: &mut BenchDepth,
    be: &DeviceCpu,
    g: &Gguf,
    cfg: &Config,
    state: &mut Option<SeamKv>,
    fills: &mut usize,
    depth: usize,
) -> anyhow::Result<()> {
    let bind = crate::seam::cpu_upload_bind(&be.cpu);
    bench.back_to_depth(
        cfg,
        &mut &*be,
        |be| *be,
        state,
        |_, state| {
            *fills += 1;
            *state = filled(&be.cpu, &bind, g, cfg, &ring_config(), depth);
            Ok(())
        },
    )
}

#[test]
fn a_window_model_restores_its_wrapped_ring() {
    every_cell_restores(&load("bench-depth-gemma3", gemma3_gguf()), 80, 70);
}

/// V4's raw window rings and compressor rings, past the first HCA block.
#[test]
fn a_compressed_model_restores_its_rings() {
    every_cell_restores(&load("bench-depth-v4", v4_gguf()), 200, 70);
}

/// A DiffusionGemma config, which cannot truncate either, takes no copy.
#[test]
fn a_diffusion_config_refills() {
    let (_, mut cfg) = open_synthetic("bench-depth-diffusion", &lfm3_gguf());
    assert!(!BenchDepth::new(&cfg, 24, None).refills());
    cfg.diffusion_gemma = true;
    assert!(BenchDepth::new(&cfg, 24, None).refills());
}

#[test]
fn a_copy_that_does_not_fit_leaves_the_refill() {
    let (g, cfg) = open_synthetic("bench-depth-no-room", &lfm3_gguf());
    let be = DeviceCpu::new();
    be.room.store(0, Ordering::SeqCst);
    let mut bench = BenchDepth::new(&cfg, 24, None);
    let (mut state, mut fills) = (None, 0);
    for _ in 0..4 {
        back_to_depth(&mut bench, &be, &g, &cfg, &mut state, &mut fills, 24).unwrap();
        assert!(!bench.restores());
    }
    assert_eq!(fills, 4);
}

/// The room the copy needs is the copy, the decode loop's own copy of the recurrent state where
/// the slot has none yet, the activations and what the device holds back after the KV cache.
#[test]
fn the_copy_needs_room_beside_what_the_reps_still_allocate() {
    let (g, cfg) = open_synthetic("bench-depth-room", &lfm3_gguf());
    let be = DeviceCpu::new();
    let mut state = None;
    let mut bench = BenchDepth::new(&cfg, 24, None);
    back_to_depth(&mut bench, &be, &g, &cfg, &mut state, &mut 0, 24).unwrap();
    let kv = state.as_mut().expect("a filled slot");
    let recurrent: u64 = (0..cfg.n_layer)
        .filter_map(|l| cfg.recurrent_state_elems(l))
        .map(|(k, v)| 4 * (k + v) as u64)
        .sum();
    // The window layer, whose ring is shorter than the slot.
    let ring = (kv.kbufs[1].len_bytes() + kv.vbufs[1].len_bytes()) as u64;
    assert!(recurrent > 0 && ring > 0);
    let act = crate::seam::dense_act_reserve_at(&cfg, kv.max_ctx(), kv.ubatch);
    assert!(act > 0);
    assert_eq!(be.post_kv_reserve(), POST_KV);
    let copy = recurrent + ring;
    assert_eq!(
        kv.room_for_depth_snapshot(&be, &cfg),
        copy + recurrent + act + POST_KV
    );
    kv.mtp_snapshot_delta(&be, &cfg).unwrap();
    assert_eq!(kv.room_for_depth_snapshot(&be, &cfg), copy + act + POST_KV);
}

/// The copy is taken at exactly the room it needs and not a byte below, and never on a session
/// whose weights take whatever room is left.
#[test]
fn the_copy_is_taken_only_where_it_fits() {
    let (g, cfg) = open_synthetic("bench-depth-fit", &lfm3_gguf());
    let restores = |be: &DeviceCpu| {
        let mut bench = BenchDepth::new(&cfg, 24, None);
        back_to_depth(&mut bench, be, &g, &cfg, &mut None, &mut 0, 24).unwrap();
        bench.restores()
    };
    let be = DeviceCpu::new();
    let mut state = None;
    let mut bench = BenchDepth::new(&cfg, 24, None);
    back_to_depth(&mut bench, &be, &g, &cfg, &mut state, &mut 0, 24).unwrap();
    let need = state
        .as_ref()
        .expect("a filled slot")
        .room_for_depth_snapshot(&be, &cfg);
    assert!(restores(&be));
    be.room.store(need, Ordering::SeqCst);
    assert!(restores(&be));
    be.room.store(need - 1, Ordering::SeqCst);
    assert!(!restores(&be));
    // What the device can reclaim is room too.
    be.reclaimable.store(1, Ordering::SeqCst);
    assert!(restores(&be));

    let mut streamed = DeviceCpu::new();
    streamed.dense_paged = true;
    assert!(!restores(&streamed));
    let paged = DeviceCpu::new();
    paged.paged.lock().unwrap().push(PagedMoeLayer {
        layer: 0,
        buf_ids: Vec::new(),
        bytes: 1,
    });
    assert!(!restores(&paged));
}

/// Rows the slot held before the cell, the warm-up's, are not the cell's depth: it fills its own
/// before it truncates to it.
#[test]
fn a_cell_truncates_only_to_its_own_fill() {
    let (g, cfg) = open_synthetic("bench-depth-own-fill", &llama_gguf("llama", None));
    assert!(cfg.can_truncate_to_depth());
    let be = DeviceCpu::new();
    let bind = crate::seam::cpu_upload_bind(&be.cpu);
    let mut state = filled(&be.cpu, &bind, &g, &cfg, &ring_config(), 30);
    let mut bench = BenchDepth::new(&cfg, 24, None);
    let mut fills = 0;
    for _ in 0..2 {
        back_to_depth(&mut bench, &be, &g, &cfg, &mut state, &mut fills, 24).unwrap();
        assert_eq!(fills, 1);
    }
}

/// A copy that restores nothing fails the rep instead of timing whatever the last one left.
#[test]
fn a_copy_that_restores_nothing_is_an_error() {
    let (g, cfg) = open_synthetic("bench-depth-spoilt", &lfm3_gguf());
    let be = DeviceCpu::new();
    let mut bench = BenchDepth::new(&cfg, 24, None);
    let mut state = None;
    back_to_depth(&mut bench, &be, &g, &cfg, &mut state, &mut 0, 24).unwrap();
    bench.spoil_the_copy();
    let err = back_to_depth(&mut bench, &be, &g, &cfg, &mut state, &mut 0, 24).unwrap_err();
    assert!(
        err.to_string().contains("recurrent state holds None"),
        "{err}"
    );
}

/// A slot of [`LFM3_RING_CTX`] tokens filled to `depth` rows.
fn filled(
    be: &dyn Backend,
    bind: &BindWeight<'_>,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    depth: usize,
) -> Option<SeamKv> {
    let embd = std::sync::OnceLock::new();
    let prompt = BenchWorkload::LlamaBench
        .prompt(depth + 1, cfg.vocab)
        .unwrap();
    let mut state = None;
    generate_dense_backend(
        be,
        bind,
        g,
        cfg,
        ec,
        TokenEmbd::new(&embd, g, cfg),
        None,
        &prompt,
        0,
        |_| {},
        &mut state,
        LFM3_RING_CTX,
        ForwardJob::default(),
    )
    .expect("synthetic fill");
    state
}

/// Fill to `depth`, copy, then three times over: run `rows` tokens past the depth and go back,
/// and probe the first position past it. The probe reads what the long run wrote over, and its
/// logits, and the long run's, are those of a fresh fill.
fn restores_what_a_fill_holds(
    be: &dyn Backend,
    cfg: &Config,
    run: &Q35Run<'_>,
    depth: usize,
    rows: usize,
) {
    let all = BenchWorkload::LlamaBench
        .prompt(depth + rows + 1, cfg.vocab)
        .unwrap();
    let (fill, probe) = (&all[..depth + 1], &all[..depth + 1]);
    let logits_of = |prompt: &[u32], state: &mut Option<SeamKv>| {
        let mut logits = Vec::new();
        let (got, stats) = run(be, prompt, 1, state, None, Some(&mut logits));
        assert_eq!(stats.n_cached, depth, "the depth was not reused");
        (got, bits(&logits))
    };
    let filled = || {
        let mut state = None;
        run(be, fill, 0, &mut state, None, None);
        state
    };
    let want_probe = logits_of(probe, &mut filled());
    let want_long = logits_of(&all, &mut filled());

    let mut state = None;
    let mut bench = BenchDepth::new(cfg, depth, None);
    let mut fills = 0;
    let mut back = |state: &mut Option<SeamKv>| {
        bench
            .back_to_depth(
                cfg,
                &mut &*be,
                |be| *be,
                state,
                |_, state| {
                    fills += 1;
                    *state = filled();
                    Ok(())
                },
            )
            .unwrap();
        assert!(bench.restores(), "no copy of the state was taken");
    };
    for rep in 0..3 {
        back(&mut state);
        assert_eq!(
            logits_of(&all, &mut state),
            want_long,
            "rep {rep}: long run"
        );
        back(&mut state);
        assert_eq!(logits_of(probe, &mut state), want_probe, "rep {rep}: probe");
    }
    assert_eq!(fills, 1);
}

fn restores_on_cpu(tag: &str, model: &SyntheticModel, ctx: usize, depth: usize, rows: usize) {
    let (g, cfg) = open_synthetic(tag, model);
    let be = infr_cpu::CpuBackend::new();
    let bind = crate::seam::cpu_upload_bind(&be);
    let ec = ring_config();
    let embd = std::sync::OnceLock::new();
    let run = |be: &dyn Backend,
               prompt: &[u32],
               max_new: usize,
               state: &mut Option<SeamKv>,
               req: Option<&crate::sampling::RequestCtx>,
               logits: Option<&mut Vec<f32>>| {
        let mut got = Vec::new();
        let stats = generate_dense_backend(
            be,
            &bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            prompt,
            max_new,
            |id| got.push(id),
            state,
            ctx,
            ForwardJob {
                logits_out: logits,
                req,
                ..Default::default()
            },
        )
        .expect("synthetic generation")
        .1;
        (got, stats)
    };
    restores_what_a_fill_holds(&be, &cfg, &run, depth, rows);
}

// A `LlamaBench` cell above compares only the logits a whole rep ends on, an `own_tokens` cell
// every decoded token too, though its prompt cell decodes none. A window layer's rows before the
// depth may no longer reach any of them. The probes below read the first position past the depth.

#[test]
fn a_probe_reads_the_recurrent_state_a_fill_left() {
    restores_on_cpu("bench-depth-probe-q35", &qwen35_gguf(true), 64, 16, 12);
}

#[test]
fn a_probe_reads_the_state_and_ring_a_fill_left() {
    let model = lfm3_gguf();
    restores_on_cpu(
        "bench-depth-probe-lfm3",
        &model,
        LFM3_RING_CTX,
        RING_END_DEPTH,
        70,
    );
}

#[test]
fn a_probe_reads_the_wrapped_ring_a_fill_left() {
    restores_on_cpu(
        "bench-depth-probe-gemma3",
        &gemma3_gguf(),
        256,
        GEMMA3_RING_END_DEPTH,
        70,
    );
}

#[test]
fn a_probe_reads_the_compressed_rings_a_fill_left() {
    let model = v4_gguf();
    restores_on_cpu(
        "bench-depth-probe-v4",
        &model,
        DSV4_CTX,
        DSV4_RING_END_DEPTH,
        70,
    );
}

#[cfg(not(target_os = "macos"))]
fn restores_on_vulkan(tag: &str, model: &SyntheticModel, ctx: usize, depth: usize, rows: usize) {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let parsed = std::cell::OnceCell::new();
    with_vulkan_run(
        &vk,
        tag,
        model,
        ring_config(),
        ctx,
        |c| assert!(parsed.set(c.clone()).is_ok()),
        |be, run| {
            let cfg = parsed.get().expect("checked config");
            restores_what_a_fill_holds(be, cfg, run, depth, rows);
        },
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "needs a Vulkan device"]
fn a_recurrent_model_restores_the_depth_on_vulkan() {
    restores_on_vulkan("bench-depth-q35-vk", &qwen35_gguf(true), 64, 16, 12);
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "needs a Vulkan device"]
fn a_wrapped_ring_beside_recurrent_state_restores_on_vulkan() {
    restores_on_vulkan(
        "bench-depth-lfm3-vk",
        &lfm3_gguf(),
        LFM3_RING_CTX,
        RING_END_DEPTH,
        70,
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "needs a Vulkan device"]
fn a_wrapped_ring_restores_on_vulkan() {
    restores_on_vulkan(
        "bench-depth-gemma3-vk",
        &gemma3_gguf(),
        256,
        GEMMA3_RING_END_DEPTH,
        70,
    );
}

/// The stop ends this one-token prompt's decode before its first token, so the call that is timed
/// succeeds with nothing generated: a rate over the four tokens asked for would be false.
#[test]
fn a_bench_rep_the_shutdown_cuts_is_an_abort_and_no_figure() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_bench_rep_the_shutdown_cuts_is_an_abort_and_no_figure",
        || {
            let model = load("bench-shutdown", llama_gguf("llama", None));
            infr_core::shutdown::request_shutdown(15);
            let err = model
                .bench_cpu(&BenchWorkload::LlamaBench, 0, 4, 0, None, 1)
                .expect_err("a stopped bench has no figure");
            assert!(infr_core::shutdown::is_shutdown_abort(&*err), "{err:#}");
        },
    );
}
