//! Default contexts for models whose weights page or stream.

use super::super::SeamModel;
use super::harness::{
    device_holds, ensure, limited_cfg, limited_cfg_with, load, long_prompt, qwen3_30b, qwen3_8b,
    reader, reader_with_room, retry_if_moved, slot, MIB,
};
use super::vram_settle::settled_use;
use crate::seam::{KvAlign, MIN_SESSION_CTX};
use infr_core::backend::Backend;
use infr_core::DType;
use infr_gguf::Gguf;

/// The device room the paged-default-context tests limit to: below Qwen3-30B-A3B's 17.28 GiB
/// footprint, above its 0.93 GiB of always-resident weights plus a paged expert tier.
const PAGED_ROOM: u64 = 10 << 30;

/// The device room the streamed-default-context tests limit to: below Qwen3-8B Q6_K's 6.28
/// GiB footprint, above its always-resident weights plus the dense streaming arenas and a
/// usable window.
const STREAMED_ROOM: u64 = 3 << 30;

/// The refusal retake's footprint flag: only the streamed-layers branch prices the layer-major
/// residual stream the post-load re-clamp prices. A paged MoE keeps its dense half chunk-major,
/// and the resident retake follows `preload_held`. This is the flag `clamp_default_ctx` hands
/// `refuse_unhostable_ctx` (and so `preload_spill_split`).
#[test]
fn only_the_streamed_retake_prices_the_residual_stream() {
    assert!(super::super::PreloadRetake::StreamedLayers.streams());
    assert!(!super::super::PreloadRetake::Resident.streams());
    assert!(!super::super::PreloadRetake::PagedExperts.streams());
}

/// A default context the whole footprint leaves no usable cache for is still servable when the
/// model's expert banks can page, and the default-context fit now prices that before it
/// refuses (`SeamModel::paged_preload_fit`). Qwen3-30B-A3B at the 10 GiB room: pricing every
/// expert resident leaves 0 tokens (the refusal B-VRAM-LIMIT-REFUSES-STREAM saw), while
/// pricing what stays resident beside the pager's arenas and upload ring leaves a usable
/// window.
///
/// The paged fit is priced exactly as `paged_load_held` prices it: the resident tensors the
/// binder does not page (`moe_bank_pages`, the arena floor's units), the pager's arena floor
/// and upload ring, the upload staging past the reserve and the post-load reserve.
///
/// GPU-free: the arithmetic only, from the model's real geometry.
#[test]
fn a_paged_expert_tier_leaves_a_usable_default_context() {
    let Some(path) = qwen3_30b() else {
        eprintln!("skip: Qwen3-30B-A3B is not in the HF cache");
        return;
    };
    let g = Gguf::open(&path).expect("open Qwen3-30B-A3B");
    let cfg = crate::Config::from_gguf(&g).expect("its config");
    let ec = crate::EngineConfig::default();
    let fp = crate::weights::weight_footprint(&g);
    assert!(fp.expert > fp.dense, "not an expert-heavy MoE: {fp:?}");
    let floor = crate::seam::moe_page_floor(&g, &cfg).expect("pageable expert banks");
    assert!(
        floor > 0 && floor < fp.expert,
        "a {floor}-byte pager floor against {} expert bytes",
        fp.expert
    );
    // The binder pages an expert bank in a model layer and nothing else; a bank past the
    // model's layers is uploaded resident, so the fit must price it there.
    assert!(crate::seam::moe_bank_pages(
        "blk.0.ffn_gate_exps.weight",
        &cfg
    ));
    assert!(!crate::seam::moe_bank_pages("blk.0.attn_q.weight", &cfg));
    assert!(!crate::seam::moe_bank_pages(
        &format!("blk.{}.ffn_gate_exps.weight", cfg.n_layer),
        &cfg
    ));
    // A Vulkan load's `weight_load_cost`, whose `staging` is the 4 x 32 MiB upload ring.
    let cost = infr_vulkan::WeightLoadCost {
        align: 256,
        block_min: 64 << 20,
        staging: (4 * 32) << 20,
    };
    let reserve = crate::seam::POST_KV_DEVICE_RESERVE;
    let vram = infr_vulkan::VramInfo {
        total: PAGED_ROOM,
        available: PAGED_ROOM - MIB,
        live: false,
        uma: false,
        limited_from: Some(PAGED_ROOM),
        configured_limit: Some(PAGED_ROOM),
        ..Default::default()
    };
    let fit = |held: u64| {
        crate::seam::kv_fit_ctx_for(
            &cfg,
            &ec,
            held,
            &vram,
            KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
        .expect("an attention model")
    };
    // The upload staging a fit holds back beside the reserve (`staging_past_reserve`).
    let staging = crate::seam::staging_past_reserve(cost.staging, reserve);
    // The resident fit: every tensor, as the arena commits them plus pre-load overhead, plus
    // staging and reserve.
    let resident_units =
        crate::seam::weight_upload_units(&g, &cfg, &ec, true, infr_core::Exl3Weights::Refused);
    let resident = fit(crate::seam::with_preload_weight_overhead(
        crate::seam::weight_arena_floor(&resident_units, cost),
        infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
    )
    .saturating_add(staging)
    .saturating_add(reserve));
    // The paged fit: exactly `paged_load_held`'s bytes, at the session's chunk only — the one
    // the paged placement prices (`SeamModel::paged_preload_fit`).
    let paged_units = crate::seam::weight_upload_units_of(
        &g,
        &cfg,
        &ec,
        true,
        infr_core::Exl3Weights::Refused,
        |name| !crate::seam::moe_bank_pages(name, &cfg),
    );
    let pager_min = floor.saturating_add(crate::seam::pager_ring_over(
        floor,
        ec.paging.ring,
        crate::seam::moe_max_slot(&g, &cfg),
    ));
    let paged_held = crate::seam::with_preload_weight_overhead(
        crate::seam::weight_arena_floor(&paged_units, cost),
        infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
    )
    .saturating_add(crate::seam::with_preload_weight_overhead(
        pager_min,
        infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
    ))
    .saturating_add(staging)
    .saturating_add(reserve);
    let paged = crate::seam::paged_fit_ctx(
        &cfg,
        &ec,
        paged_held,
        &vram,
        KvAlign::NONE,
        DType::F16,
        DType::F16,
    )
    .expect("an attention model");
    eprintln!(
        "{} expert + {} dense bytes: resident fit {resident}, paged fit {paged} \
         ({} held)",
        fp.expert, fp.dense, paged_held
    );
    assert!(
        resident < MIN_SESSION_CTX,
        "pricing every expert resident leaves {resident} tokens, not the refusal this test \
         guards"
    );
    assert!(
        paged >= MIN_SESSION_CTX,
        "pricing the resident weights, the {floor}-byte pager floor and the pager's ring \
         leaves only {paged} tokens"
    );
}

/// A dense default context the whole footprint leaves no usable cache for is still servable
/// when the model's per-layer weights can stream, and the default-context fit now prices that
/// before it refuses (`SeamModel::streamed_preload_fit`). Qwen3-8B Q6_K at the 3 GiB room:
/// pricing its 6.28 GiB resident leaves 0 tokens (the refusal B-VRAM-LIMIT-REFUSES-STREAM saw
/// for the dense half), while pricing what stays resident beside the streaming arenas leaves a
/// usable window.
///
/// The streamed fit is priced exactly as `dense_stream_load_held` prices it: the tensors no
/// streamable group covers (`dense_stream_groups`, at their arena floor), the arenas' slot
/// floor and upload ring (widened to the largest slot), the upload staging past the reserve
/// and the post-load reserve. GPU-free: the arithmetic only, from the model's real geometry.
#[test]
fn a_streamed_dense_tier_leaves_a_usable_default_context() {
    let Some(path) = qwen3_8b() else {
        eprintln!("skip: Qwen3-8B is not in the HF cache");
        return;
    };
    let g = Gguf::open(&path).expect("open Qwen3-8B");
    let cfg = crate::Config::from_gguf(&g).expect("its config");
    assert!(cfg.moe.is_none(), "Qwen3-8B is not a dense model");
    let ec = crate::EngineConfig::default();
    let fp = crate::weights::weight_footprint(&g);
    let groups = crate::seam::dense_stream_groups(&g, &cfg, &ec, true);
    assert!(
        !groups.is_empty(),
        "Qwen3-8B has no streamable weight group"
    );
    let pools = crate::seam::dense_stream_pools(&groups);
    let floor = crate::seam::dense_stream_floor(&pools);
    let max_slot = crate::seam::dense_stream_max_slot(&pools);
    assert!(
        floor > 0 && floor < fp.total(),
        "a {floor}-byte arena floor against {} weight bytes",
        fp.total()
    );
    // A Vulkan load's `weight_load_cost`, whose `staging` is the 4 x 32 MiB upload ring.
    let cost = infr_vulkan::WeightLoadCost {
        align: 256,
        block_min: 64 << 20,
        staging: (4 * 32) << 20,
    };
    let reserve = crate::seam::POST_KV_DEVICE_RESERVE;
    // The upload staging a fit holds back beside the reserve (`staging_past_reserve`).
    let staging = crate::seam::staging_past_reserve(cost.staging, reserve);
    let vram = infr_vulkan::VramInfo {
        total: STREAMED_ROOM,
        available: STREAMED_ROOM - MIB,
        live: false,
        uma: false,
        limited_from: Some(STREAMED_ROOM),
        configured_limit: Some(STREAMED_ROOM),
        ..Default::default()
    };
    let fit = |held: u64| {
        crate::seam::kv_fit_ctx_for(
            &cfg,
            &ec,
            held,
            &vram,
            KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
        .expect("an attention model")
    };
    // The resident fit: every tensor, as the arena commits them plus pre-load overhead, plus
    // staging and reserve.
    let resident_units =
        crate::seam::weight_upload_units(&g, &cfg, &ec, true, infr_core::Exl3Weights::Refused);
    let resident = fit(crate::seam::with_preload_weight_overhead(
        crate::seam::weight_arena_floor(&resident_units, cost),
        infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
    )
    .saturating_add(staging)
    .saturating_add(reserve));
    // The streamed fit: exactly `dense_stream_load_held`'s bytes.
    let streamed: std::collections::HashSet<&str> = groups
        .iter()
        .flat_map(|grp| grp.comps.iter().map(String::as_str))
        .collect();
    let streamed_units = crate::seam::weight_upload_units_of(
        &g,
        &cfg,
        &ec,
        true,
        infr_core::Exl3Weights::Refused,
        |name| !streamed.contains(name),
    );
    let resident_floor = crate::seam::with_preload_weight_overhead(
        crate::seam::weight_arena_floor(&streamed_units, cost),
        infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
    );
    let ring = crate::seam::pager_ring_over(floor, ec.paging.ring, max_slot);
    let streamed_held = resident_floor
        .saturating_add(crate::seam::with_preload_weight_overhead(
            floor.saturating_add(ring),
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        ))
        .saturating_add(staging)
        .saturating_add(reserve);
    let streamed_fit = crate::seam::dense_stream_fit_ctx(
        &cfg,
        &ec,
        streamed_held,
        &vram,
        KvAlign::NONE,
        DType::F16,
        DType::F16,
    )
    .expect("an attention model");
    // The rung the fit was admitted at, and the grant placement prices once it is pinned:
    // the streaming budget at that rung must still hold the arenas' slot floor.
    let rung = crate::seam::dense_stream_fit_rung(
        &cfg,
        &ec,
        streamed_held,
        streamed_fit,
        &vram,
        KvAlign::NONE,
        DType::F16,
        DType::F16,
    )
    .expect("the streamed fit holds at a rung");
    let grant = crate::seam::dense_stream_budget_at(
        &cfg,
        &ec,
        resident_floor,
        staging,
        &vram,
        streamed_fit,
        rung,
        KvAlign::NONE,
        DType::F16,
        DType::F16,
    );
    let ring_grant = crate::seam::pager_ring_bytes(grant, ec.paging.ring, max_slot);
    assert!(
        grant.saturating_sub(ring_grant) >= floor,
        "the grant at the fit's {rung}-row rung is {grant} bytes, less a {ring_grant}-byte \
         ring: not the {floor}-byte arena floor the fit held back"
    );
    eprintln!(
        "{} weight bytes: resident fit {resident}, streamed fit {streamed_fit} \
         ({streamed_held} held: {resident_floor} resident + {floor} arena floor + {ring} ring \
         + {staging} staging + {reserve} reserve)",
        fp.total()
    );
    assert!(
        resident < MIN_SESSION_CTX,
        "pricing every weight resident leaves {resident} tokens, not the refusal this test \
         guards"
    );
    assert!(
        streamed_fit >= MIN_SESSION_CTX,
        "pricing the resident weights, the {floor}-byte arena floor (widest slot {max_slot}, \
         {ring}-byte ring), the {staging}-byte staging and the {reserve}-byte reserve leaves \
         only {streamed_fit} tokens against a {streamed_held}-byte held total"
    );
}

/// The regression B-VRAM-LIMIT-REFUSES-STREAM reports: a model larger than the device at
/// `INFR_VRAM_LIMIT` is refused at its DEFAULT context instead of streamed, while an explicit
/// `--ctx` of the same model pages and runs. Qwen3-30B-A3B at [`PAGED_ROOM`] opens and
/// generates with its expert banks paged, the same way the explicit window does, and its
/// default window is at least [`MIN_SESSION_CTX`].
///
/// Heavy (loads a 17 GiB model twice, sequentially) and model-gated: run it with
/// `--include-ignored` on a GPU box that has the model.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn default_ctx_pages_a_model_past_the_limit_instead_of_refusing() {
    let Some(path) = qwen3_30b() else {
        eprintln!("skip: Qwen3-30B-A3B is not in the HF cache");
        return;
    };
    let Some(reader) = reader_with_room(PAGED_ROOM) else {
        return;
    };
    let run = || -> Result<(), String> {
        let used = settled_use(reader);
        let model = load(&path, used + PAGED_ROOM, None);
        let mut default = model
            .vulkan_session_default()
            .map_err(|e| format!("the default session was refused instead of streamed: {e}"))?;
        ensure(default.max_ctx >= MIN_SESSION_CTX, || {
            format!("the default session opened with {} tokens", default.max_ctx)
        })?;
        model
            .generate_vulkan_session(&mut default, "The capital of France is", 4, None, |_| {})
            .map_err(|e| format!("the default session did not run: {e}"))?;
        ensure(default.be.moe_paged(), || {
            "the default session kept every expert resident".to_string()
        })?;
        // The post-load re-clamp's window, not only the pre-load clamp's: a re-clamp that
        // cut the accepted context below the minimum would refuse here.
        let ctx = slot(&default).1.max_ctx;
        ensure(ctx >= MIN_SESSION_CTX, || {
            format!(
                "the re-clamp left a {ctx}-token slot (the clamp opened {})",
                default.max_ctx
            )
        })?;
        eprintln!(
            "default ctx {ctx} (clamped to {}): experts paged, 4 tokens decoded",
            default.max_ctx
        );
        drop(default);

        let mut explicit = model
            .vulkan_session(4096)
            .map_err(|e| format!("the explicit 4096-token session did not open: {e}"))?;
        model
            .generate_vulkan_session(&mut explicit, "The capital of France is", 4, None, |_| {})
            .map_err(|e| format!("the explicit session did not run: {e}"))?;
        ensure(explicit.be.moe_paged(), || {
            "the explicit session kept every expert resident".to_string()
        })
    };
    retry_if_moved("the paged default context", run).unwrap_or_else(|e| panic!("{e}"));
}

/// The dense half of B-VRAM-LIMIT-REFUSES-STREAM: a model larger than the device at
/// `INFR_VRAM_LIMIT` was refused at its DEFAULT context instead of streamed, while an explicit
/// `--ctx` of the same model streamed and ran. Qwen3-8B Q6_K at [`STREAMED_ROOM`] opens and
/// generates with its per-layer weights streamed, the same way the explicit window does, and
/// its default window is at least [`MIN_SESSION_CTX`].
///
/// Heavy (loads a 6.28 GiB model) and model-gated: run it with `--include-ignored` on a GPU box
/// that has the model.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn default_ctx_streams_a_dense_model_past_the_limit_instead_of_refusing() {
    let Some(path) = qwen3_8b() else {
        eprintln!("skip: Qwen3-8B is not in the HF cache");
        return;
    };
    let Some(reader) = reader_with_room(STREAMED_ROOM) else {
        return;
    };
    let run = || -> Result<(), String> {
        let used = settled_use(reader);
        let model = load(&path, used + STREAMED_ROOM, None);
        let mut default = model
            .vulkan_session_default()
            .map_err(|e| format!("the default session was refused instead of streamed: {e}"))?;
        ensure(default.max_ctx >= MIN_SESSION_CTX, || {
            format!("the default session opened with {} tokens", default.max_ctx)
        })?;
        model
            .generate_vulkan_session(&mut default, "The capital of France is", 4, None, |_| {})
            .map_err(|e| format!("the default session did not run: {e}"))?;
        ensure(default.dense_pager_totals().is_some(), || {
            "the default session kept every layer resident".to_string()
        })?;
        // The post-load re-clamp's window, not only the pre-load clamp's: a re-clamp that
        // cut the accepted context below the minimum would refuse here.
        let ctx = slot(&default).1.max_ctx;
        ensure(ctx >= MIN_SESSION_CTX, || {
            format!(
                "the re-clamp left a {ctx}-token slot (the clamp opened {})",
                default.max_ctx
            )
        })?;
        eprintln!(
            "default ctx {ctx} (clamped to {}): layer weights streamed, 4 tokens decoded",
            default.max_ctx
        );
        Ok(())
    };
    retry_if_moved("the streamed default context", run).unwrap_or_else(|e| panic!("{e}"));
}

/// A default context whose PAGED fit lands just above [`MIN_SESSION_CTX`] is accepted by the
/// pre-load clamp, and the post-load re-clamp keeps it: the room is chosen from the same
/// arithmetic the engine's pre-load fit prices (`paged_load_held` for the held bytes,
/// `paged_fit_ctx` at the session's chunk for the fit), and the generation — where the
/// re-clamp runs, after the weights are resident — must reach its end.
///
/// The re-clamp only shrinks, so this end-to-end run cannot separate the fit from the
/// re-clamp's measurement on its own: on Qwen3-30B-A3B the arena floor's conservative estimate
/// (tensors the run never uploads) absorbs the old budget's missed holdbacks. What this adds is
/// the whole path at a room near the minimum, where a re-clamp refusal would arrive only after
/// the full weight load; the fit-vs-measurement agreement is pinned arithmetically by
/// `seam_helper_tests::moe_fit::the_pager_grant_leaves_the_fitted_context_its_room`. Heavy (loads the
/// model once) and model-gated: run it with `--include-ignored` on a GPU box.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_paged_default_context_just_above_the_minimum_generates() {
    let Some(path) = qwen3_30b() else {
        eprintln!("skip: Qwen3-30B-A3B is not in the HF cache");
        return;
    };
    let Some(reader) = reader() else {
        return;
    };
    let g = Gguf::open(&path).expect("open Qwen3-30B-A3B");
    let cfg = crate::Config::from_gguf(&g).expect("its config");
    let ec = limited_cfg(u64::MAX, None);
    let (weights, staging) = crate::seam::paged_load_held(reader, &g, &cfg, &ec)
        .expect("Qwen3-30B-A3B's expert banks page");
    let held = weights
        .saturating_add(staging)
        .saturating_add(crate::seam::POST_KV_DEVICE_RESERVE);
    // The room that makes the paged default fit `target` tokens: the fit is monotone in the
    // allocator's room, so bisect it. Two minimums is just above `MIN_SESSION_CTX` and still
    // inside the band the staging-and-reserve overstatement used to cost.
    let target = 2 * MIN_SESSION_CTX;
    let align = crate::seam::KvAlign::of(reader);
    // Under the pins the engine's session runs with (`vulkan_session_default_on`): the
    // device's own chunk, any MoE chunk cap and its decode-logits pricing. Without them
    // `ubatch_rows` reads the process-wide 1024-row fallback on every device.
    let pins = std::sync::Arc::new(
        crate::seam::PlacementPins::for_model(
            &reader.capabilities(),
            &cfg,
            crate::seam::moe_experts_run_int8(reader),
        )
        .with_decode_logits_of(reader),
    );
    let scope = crate::seam::PlacementScope::enter(pins);
    let (k_fmt, v_fmt) = crate::seam::kv_fit_fmts(&cfg, &ec);
    // Priced as `SeamModel::paged_preload_fit` prices it: `paged_fit_ctx`, at the session's
    // chunk alone. The ladder fit (`kv_fit_ctx_for`) accepts a window at any shorter rung too,
    // so a room bisected with it can hold fewer tokens than it says where the default chunk is
    // tall (1024 rows on a discrete GPU).
    let vram_of = |room: u64| infr_vulkan::VramInfo {
        total: room,
        available: room,
        live: false,
        uma: false,
        ..Default::default()
    };
    let fit = |room: u64| {
        crate::seam::paged_fit_ctx(&cfg, &ec, held, &vram_of(room), align, k_fmt, v_fmt)
            .expect("an attention model")
    };
    let (mut lo, mut hi) = (1u64 << 30, 64u64 << 30);
    assert!(
        fit(lo) < target && fit(hi) >= target,
        "the paged fit never reaches {target} tokens: {} .. {}",
        fit(lo),
        fit(hi)
    );
    while hi - lo > MIB {
        let mid = lo + (hi - lo) / 2;
        if fit(mid) >= target {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let room = hi;
    // The bisection stops within one MiB of the smallest room that fits `target`, so the fit
    // there exceeds `target` by no more than one more MiB of room buys.
    let slack = fit(room + MIB) - fit(room);
    let engine_fit = fit(room);
    assert!(
        (target..=target + slack).contains(&engine_fit),
        "the bisected room of {room} bytes makes the engine's paged pre-load fit {engine_fit} \
         tokens, not within {slack} of the {target} the test sizes it for"
    );
    drop(scope);
    if let Err(why) = device_holds(reader, room) {
        eprintln!("skip: {why}");
        return;
    }
    let run = || -> Result<(), String> {
        let used = settled_use(reader);
        let model = load(&path, used + room, None);
        let mut default = model
            .vulkan_session_default()
            .map_err(|e| format!("the {target}-token paged default session was refused: {e}"))?;
        let clamped = default.max_ctx;
        ensure(clamped >= MIN_SESSION_CTX, || {
            format!("the clamp accepted only {clamped} tokens")
        })?;
        ensure(clamped <= target + slack, || {
            format!("the clamp opened {clamped} tokens, not just above the minimum ({target})")
        })?;
        model
            .generate_vulkan_session(&mut default, "Say hi.", 8, None, |_| {})
            .map_err(|e| {
                format!("the {target}-token paged default session was refused after the load: {e}")
            })?;
        ensure(default.be.moe_paged(), || {
            "the default session kept every expert resident".to_string()
        })?;
        let ctx = slot(&default).1.max_ctx;
        ensure(ctx >= MIN_SESSION_CTX, || {
            format!("the re-clamp served {ctx} tokens (the clamp opened {clamped})")
        })?;
        eprintln!("paged fit {target}, clamped {clamped}, served {ctx}: 8 tokens decoded");
        Ok(())
    };
    retry_if_moved("the just-above-minimum paged default context", run)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// gemma-4-12b-it Q4_K_M, the largest dense model the GPU tests use, or `None` (saying so)
/// when it is not in the HF cache. Not required by `INFR_TEST_REQUIRE_MODELS`: the gate runs
/// without it on a box that lacks it.
fn gemma4_12b() -> Option<std::path::PathBuf> {
    let found = infr_hub::Store::discover()
        .ok()
        .and_then(|s| s.snapshot_file("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf"));
    if found.is_none() {
        eprintln!("skip: unsloth/gemma-4-12b-it-GGUF is not in the HF cache");
    }
    found
}

/// The (room in MiB, pinned chunk) pairs `auto_ctx_prefills_full_chunks_on_a_large_model`
/// requires to run: every room at the default chunk, and every room but the tightest at a
/// 1024-row chunk, which ran with windows of 1 241 to 3 072 tokens across runs here, on either
/// side of the prompt.
const LARGE_MODEL_MUST_RUN: [(u64, Option<usize>); 7] = [
    (9800, None),
    (10500, None),
    (11500, None),
    (12800, None),
    (10500, Some(1024)),
    (11500, Some(1024)),
    (12800, Some(1024)),
];

/// More tokens than [`long_prompt`]`(1600)` tokenizes to on gemma-4 (1607 measured), with the
/// tokens decoded after it.
const PROMPT_TOKENS_MAX: usize = 1700;

/// The activation reserve as estimated in bytes ([`crate::seam::dense_act_reserve_at`]) covers
/// the allocator blocks the VRAM guard charges whole, on a run that opens several of them:
/// gemma-4-12b's auto-sized session, on a limited device where the context clamps, prefills a
/// prompt of many chunks and decodes, at the default chunk height and at a pinned 1024-row
/// chunk (whose activations peaked at 1.12 GB here), with no allocation refused. The fit holds
/// the reserve back in bytes and the guard charges a new shared block in full, so what covers
/// the blocks' rounding is the estimate's own margin over the activations it predicts. Every
/// room in [`LARGE_MODEL_MUST_RUN`] must load, prefill and decode at the chunk height it
/// names; the tightest room at the pinned chunk may instead leave a window shorter than the
/// prompt (before the load, or as the re-clamp after it keeps it), which is not run. That more
/// than one shared block opened is not asserted: the blocks a prefill opens are freed with its
/// scratch, and the backend keeps no count of the blocks opened.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn auto_ctx_prefills_full_chunks_on_a_large_model() {
    let Some(path) = gemma4_12b() else {
        return;
    };
    let Some(reader) = reader() else {
        return;
    };
    if reader.capabilities().integrated {
        // Measured: about seven minutes on the 2-CU integrated GPU here, past what the gate
        // can spend; the blocks the guard charges are the same on every device.
        eprintln!("skip: a 12B prefill sweep on an integrated GPU (run it on a discrete one)");
        return;
    }
    let prompt = long_prompt(1600);
    let mut ran = Vec::new();
    let mut failed = Vec::new();
    for ubatch in [None, Some(1024)] {
        for room in [9800, 10500, 11500, 12800] {
            // `Ok(true)` when the room ran the prompt, `Ok(false)` when its window is shorter
            // than the prompt (which is not run), `Err` when it failed.
            let run = || -> Result<bool, String> {
                let used = settled_use(reader);
                let cfg = limited_cfg_with(used + room * MIB, None, |c| {
                    c.device.ubatch = ubatch;
                    c.device.ubatch_specified = ubatch.is_some();
                });
                let model = SeamModel::load_with(&path, None, cfg).expect("model load");
                let mut sess = match model.vulkan_session_default() {
                    Ok(sess) => sess,
                    Err(e) if e.to_string().contains("no usable KV cache fits") => {
                        eprintln!("{room} MiB, chunk {ubatch:?}: refused before the load");
                        return Ok(false);
                    }
                    Err(e) => {
                        return Err(format!("{room} MiB, chunk {ubatch:?}: did not open: {e}"))
                    }
                };
                if sess.max_ctx < PROMPT_TOKENS_MAX {
                    eprintln!(
                        "{room} MiB, chunk {ubatch:?}: a {}-token window, shorter than the \
                         prompt",
                        sess.max_ctx
                    );
                    return Ok(false);
                }
                match model.generate_vulkan_session(&mut sess, &prompt, 8, None, |_| {}) {
                    Ok(stats) => {
                        let (_, kv) = slot(&sess);
                        eprintln!(
                            "{room} MiB, chunk {ubatch:?}: ctx {} at a {}-row chunk, \
                             prefilled {} tokens, decoded {}",
                            kv.max_ctx, kv.ubatch, stats.n_prompt, stats.n_gen
                        );
                        if let Some(pinned) = ubatch {
                            ensure(kv.ubatch == pinned, || {
                                format!(
                                    "{room} MiB: the pinned chunk {pinned} did not take \
                                     effect ({} rows)",
                                    kv.ubatch
                                )
                            })?;
                        }
                        Ok(true)
                    }
                    // The window the post-load re-clamp kept, shorter than the prompt: a
                    // context the room cannot hold, not an allocation the guard refused.
                    Err(e) if e.to_string().contains("exceeds the session KV capacity") => {
                        eprintln!("{room} MiB, chunk {ubatch:?}: {e}");
                        Ok(false)
                    }
                    Err(e) => Err(format!("{room} MiB, chunk {ubatch:?}: {e}")),
                }
            };
            match retry_if_moved(format!("{room} MiB, chunk {ubatch:?}"), run) {
                Ok(true) => ran.push((room, ubatch)),
                Ok(false) => {}
                Err(e) => failed.push(e),
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
    let missing: Vec<_> = LARGE_MODEL_MUST_RUN
        .iter()
        .filter(|must| !ran.contains(must))
        .collect();
    assert!(
        missing.is_empty(),
        "rooms (MiB, pinned chunk) that must run did not: {missing:?}; ran {ran:?}"
    );
}
