//! One-time session init: what is derived from the model once, and the cold init of a slot's
//! weights, KV cache and per-step IO.
use super::weight_order::{LoadCtx, Loaded, load_weights};
use super::{
    fuse_gu_decision, fuse_qkv_decision, refuse_rope_past_angle_limit, shexp_wgu_decision,
};
use crate::seam::BindWeight;
use crate::seam::weights::{BoundWeights, SeamKv, SeamWeights, SessionStable};
use crate::{Config, EngineConfig};
use anyhow::{Result as AResult, anyhow};
use infr_core::WeightSource;
use infr_core::backend::{Backend, Buffer, BufferUsage, DeviceMemory};
use infr_core::tensor::DType;
use infr_gguf::Gguf;

/// What a cold init reads: the call's model and backend, and what it settled before the slot had
/// anything.
pub(super) struct InitCtx<'a> {
    pub(super) be: &'a dyn Backend,
    pub(super) bind_weight: &'a BindWeight<'a>,
    pub(super) g: &'a Gguf,
    pub(super) c: &'a Config,
    pub(super) ec: &'a EngineConfig,
    pub(super) req: Option<&'a crate::sampling::RequestCtx>,
    pub(super) prebound: Option<&'a BoundWeights>,
    pub(super) stable: &'a std::sync::Arc<SessionStable>,
    pub(super) want_ctx: usize,
    pub(super) k_fmt: DType,
    pub(super) v_fmt: DType,
    pub(super) kv_ring: bool,
    pub(super) ne: usize,
    pub(super) npl: usize,
    pub(super) e2b: bool,
    pub(super) gpu_embed: bool,
    pub(super) untied_lm: bool,
    pub(super) gpu_ple: bool,
}

/// Load the weights, fit the context to what is left, allocate the KV cache and the step buffers,
/// and fill `state`. Returns whether the window shrank below what was asked for, and the KV
/// formats the slot was made with.
pub(super) fn init_session(
    cx: &InitCtx<'_>,
    state: &mut Option<SeamKv>,
) -> AResult<(bool, DType, DType)> {
    let InitCtx {
        be,
        c,
        ec,
        req,
        prebound,
        stable,
        want_ctx,
        mut k_fmt,
        mut v_fmt,
        kv_ring,
        ne,
        npl,
        e2b,
        gpu_ple,
        ..
    } = *cx;
    // Every backend call below (alloc, upload) records into the shared Vulkan command pool, so
    // it must hold the GPU baton like any other step — see `StepGate`'s "correctness" note.
    // `infr serve` pre-forks its slots at startup, so a REQUEST never lands here; this is the
    // lazy `infr run` / CPU / Metal path, plus that startup fork itself.
    let _gp = req.and_then(|r| r.gate_pass());
    let Loadout {
        fresh,
        #[cfg(all(test, not(target_os = "macos")))]
        staging_ring,
        #[cfg(all(test, not(target_os = "macos")))]
        heaps_after_load,
        #[cfg(all(test, not(target_os = "macos")))]
        room_after_load,
        #[cfg(all(test, not(target_os = "macos")))]
        reclaimable_after_load,
    } = load(cx)?;
    // ── re-decide the context against what the device says is LEFT ───────────────────────
    // Every weight this session will hold is resident by now — including the arena block tails past
    // the floor the pre-load fit priced, and the driver's own memory — and the upload staging is
    // freed, so the budget query here is a MEASUREMENT of the room the session's own buffers get,
    // where the clamp that sized `want_ctx` could only estimate. Shrinks only, and never a context
    // the user pinned. See `reclamp_ctx_to_live_room`. The formats come back as given.
    let live = crate::seam::reclamp_ctx_to_live_room(be, c, ec, want_ctx, k_fmt, v_fmt)?;
    (k_fmt, v_fmt) = (live.k_fmt, live.v_fmt);
    let cold_reclamped = live.ctx < want_ctx;
    let want_ctx = live.ctx;
    // A model infr only matches the reference over a bounded context gets no larger cache. Sessions
    // and one-shots arrive already capped (`SeamModel::session_ctx`, `one_shot_ctx`); this holds
    // the cap for a caller that did not. The load already warned.
    let want_ctx = c
        .faithful_ctx_limit()
        .map_or(want_ctx, |limit| want_ctx.min(limit));
    // Every backend's session sizing passes here, before this session's KV cache exists and
    // before anything rotates (an MTP draft head allocates its own cache earlier): refuse a
    // window whose RoPE angles would leave the range every backend computes them in.
    refuse_rope_past_angle_limit(
        want_ctx,
        stable
            .rope_freqs
            .iter()
            .chain(&stable.yarn_ff)
            .flatten()
            .copied(),
    )?;

    let KvAlloc {
        ubatch,
        kbufs,
        vbufs,
        cbufs,
        q4_ple_state,
        #[cfg(all(test, not(target_os = "macos")))]
        kv_committed,
        #[cfg(all(test, not(target_os = "macos")))]
        readings,
        #[cfg(all(test, not(target_os = "macos")))]
        heaps_before_kv,
        #[cfg(all(test, not(target_os = "macos")))]
        heaps_after_kv,
    } = alloc_kv(cx, &fresh, &live, want_ctx, k_fmt, v_fmt)?;
    // ── per-step IO buffers ────────────────────────────────────────────────────────
    let hidden_buf = be
        .alloc(ne * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let pos_buf = be
        .alloc(4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let weights = match fresh {
        Some(Loaded {
            wbufs,
            wspecs,
            layer_has_epb,
            layout,
        }) => {
            let rf_buf = match &stable.rope_freqs {
                Some(rf) => {
                    let b = be
                        .alloc(rf.len() * 4, BufferUsage::Staging)
                        .map_err(|e| anyhow!("{e}"))?;
                    be.upload(b.as_ref(), bytemuck::cast_slice(rf))
                        .map_err(|e| anyhow!("{e}"))?;
                    Some((b, rf.len()))
                }
                None => None,
            };
            let yff_buf = match &stable.yarn_ff {
                Some(yff) => {
                    let b = be
                        .alloc(yff.len() * 4, BufferUsage::Staging)
                        .map_err(|e| anyhow!("{e}"))?;
                    be.upload(b.as_ref(), bytemuck::cast_slice(yff))
                        .map_err(|e| anyhow!("{e}"))?;
                    Some((b, yff.len()))
                }
                None => None,
            };
            std::sync::Arc::new(SeamWeights {
                wbufs,
                wspecs,
                rf_buf,
                yff_buf,
                layer_has_epb,
                layout,
            })
        }
        None => std::sync::Arc::clone(
            &prebound
                .expect("no fresh weights without prebound ones")
                .weights,
        ),
    };
    // gemma4 E2B per-(token,layer) input vector `[n_layer*npl]`, recomputed + re-uploaded each
    // step. (Host path only — `gpu_ple` gathers it on-device from the resident table.)
    let ipl_buf = if e2b && !gpu_ple {
        Some(
            be.alloc(c.n_layer * npl * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    let q4_ple_buf = if c.qwen4_ple.is_some() {
        Some(
            be.alloc(ne * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    let dsv41_engram_buf = match c.dsv41_engram.as_ref() {
        Some(engram) => Some(
            be.alloc(
                engram.layers.len() * engram.row_width() * 4,
                BufferUsage::Staging,
            )
            .map_err(|e| anyhow!("{e}"))?,
        ),
        None => None,
    };
    let engram_valid_buf = if c.hy_v4_flash && c.dsv41_engram.is_some() {
        Some(
            be.alloc(4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    // Its device buffer, where it has one, is priced in the activation reserve
    // (`dense_act_reserve_at`'s `logits_row_bytes` term).
    let logits = crate::seam::logits::HostLogits::session_row(be, c.effective_output_vocab() * 4)?;
    // `prof.vram`: the device once a fresh load's session init is done — its weights, KV
    // cache and step buffers allocated. Through a weight buffer, as the checkpoint in `alloc_kv`.
    #[cfg(not(target_os = "macos"))]
    if ec.prof.vram
        && prebound.is_none()
        && let Some(buf) = weights.wbufs.first()
    {
        infr_vulkan::prof_vram_session_init(buf.as_ref());
    }
    *state = Some(SeamKv {
        weights,
        stable: std::sync::Arc::clone(stable),
        kbufs,
        vbufs,
        cbufs,
        k_fmt,
        v_fmt,
        hidden_buf,
        pos_buf,
        ipl_buf,
        q4_ple_buf,
        q4_ple_state,
        dsv41_engram_buf,
        engram_valid_buf,
        logits,
        max_ctx: want_ctx,
        #[cfg(all(test, not(target_os = "macos")))]
        kv_committed,
        #[cfg(all(test, not(target_os = "macos")))]
        room_after_weights: readings.map(|(room, _)| room),
        #[cfg(all(test, not(target_os = "macos")))]
        reclaimable_after_weights: readings.map(|(_, reclaimable)| reclaimable),
        #[cfg(all(test, not(target_os = "macos")))]
        staging_ring,
        #[cfg(all(test, not(target_os = "macos")))]
        room_after_load,
        #[cfg(all(test, not(target_os = "macos")))]
        reclaimable_after_load,
        #[cfg(all(test, not(target_os = "macos")))]
        heaps_after_load,
        #[cfg(all(test, not(target_os = "macos")))]
        heaps_before_kv,
        #[cfg(all(test, not(target_os = "macos")))]
        heaps_after_kv,
        kv_ring,
        ubatch,
        cached: Vec::new(),
        written_end: 0,
        delta_snapshot_refused: false,
        denoise_cache: None,
        self_cond_w: None,
        sc_embt: None,
        sc_ping: None,
        sc_ping_write: 0,
        sc_ping_valid: false,
        sc_temp_inv_buf: None,
        eb_plan: None,
        mtp_delta_ckpt: None,
        moe_promotion: crate::seam::MoePromotion::load(be, ec),
    });

    Ok((cold_reclamped, k_fmt, v_fmt))
}

/// What [`load`] bound and, for the tests, what it read of the device around the load.
struct Loadout {
    /// `None` when `prebound` carries the weights.
    fresh: Option<Loaded>,
    #[cfg(all(test, not(target_os = "macos")))]
    staging_ring: Option<(u64, u64)>,
    #[cfg(all(test, not(target_os = "macos")))]
    heaps_after_load: Option<Vec<(u64, bool, u64, u64)>>,
    #[cfg(all(test, not(target_os = "macos")))]
    room_after_load: Option<u64>,
    #[cfg(all(test, not(target_os = "macos")))]
    reclaimable_after_load: Option<u64>,
}

/// Upload the weights under the progress scope, unless `prebound` already holds them.
fn load(cx: &InitCtx<'_>) -> AResult<Loadout> {
    let InitCtx {
        be,
        bind_weight,
        g,
        c,
        prebound,
        stable,
        gpu_embed,
        untied_lm,
        gpu_ple,
        ..
    } = *cx;
    let has_wv = &stable.has_wv;
    let has_wk = &stable.has_wk;
    let has_q_norm = &stable.has_q_norm;
    let has_k_norm = &stable.has_k_norm;
    let has_q_norm_b = &stable.has_q_norm_b;
    let has_k_norm_b = &stable.has_k_norm_b;
    let has_layer0_attn_norm = stable.has_layer0_attn_norm;
    let has_attn_norm_2 = &stable.has_attn_norm_2;
    let has_attn_post_norm = &stable.has_attn_post_norm;
    let has_ffn_post_norm = &stable.has_ffn_post_norm;
    let has_tok_embd = stable.has_tok_embd;
    let has_lm_head = stable.has_lm_head;
    let has_tok_norm = stable.has_tok_norm;
    let has_ffn_gate = &stable.has_ffn_gate;
    let has_fused_ffn_up = &stable.has_fused_ffn_up;
    let has_sinks = &stable.has_sinks;
    let has_disk_wqkv = &stable.has_disk_wqkv;
    let has_attn_gate = &stable.has_attn_gate;
    let has_ssm_conv_bias = &stable.has_ssm_conv_bias;
    let has_ssm_norm = &stable.has_ssm_norm;
    let has_attn_out_bias = &stable.has_attn_out_bias;
    let has_ffn_gate_bias = &stable.has_ffn_gate_bias;
    let has_ffn_up_bias = &stable.has_ffn_up_bias;
    let has_ffn_down_bias = &stable.has_ffn_down_bias;
    let has_latent_moe = &stable.has_latent_moe;
    let has_routed_norm = &stable.has_routed_norm;
    let has_ungated_exps = &stable.has_ungated_exps;
    let has_type_embd = stable.has_type_embd;
    let fuse_gu = stable.fuse_gu;
    let shexp_wgu = stable.shexp_wgu;
    let fuse_qkv = stable.fuse_qkv;
    // Weight-load progress: opened HERE — the single weight-upload funnel every runner path
    // (CPU/Vulkan/Metal × one-shot/session/bench/serve) goes through — so no entry point can
    // load without it. The ticking lives in each backend's `alloc` (Weights/HostWeights);
    // backends without a display return a no-op scope. Closed right after the last weight
    // upload, before the context fit: on Vulkan closing it drains and frees the upload
    // staging ring, which the fit must not count as held.
    let weight_pb = prebound.is_none().then(|| {
        let fp = crate::weights::weight_footprint_for_backend(g, be);
        let extra = crate::weights::exl3_extra_bytes(g, be.capabilities().exl3);
        be.weight_progress(Some(fp.dense + fp.expert + extra))
    });
    // `None` when `prebound` carries this backend's weights from an earlier call: nothing is
    // loaded or bound, and the session's `SeamWeights` is that call's.
    let fresh = if prebound.is_some() {
        None
    } else {
        let cx = LoadCtx {
            be,
            bind_weight,
            g,
            c,
            has_wv,
            has_wk,
            has_q_norm,
            has_k_norm,
            has_q_norm_b,
            has_k_norm_b,
            has_layer0_attn_norm,
            has_attn_norm_2,
            has_attn_post_norm,
            has_ffn_post_norm,
            has_tok_embd,
            has_lm_head,
            has_tok_norm,
            has_ffn_gate,
            has_fused_ffn_up,
            has_sinks,
            has_disk_wqkv,
            has_attn_gate,
            has_ssm_conv_bias,
            has_ssm_norm,
            has_attn_out_bias,
            has_ffn_gate_bias,
            has_ffn_up_bias,
            has_ffn_down_bias,
            has_latent_moe,
            has_routed_norm,
            has_ungated_exps,
            has_type_embd,
            fuse_qkv,
            fuse_gu,
            shexp_wgu,
            gpu_embed,
            untied_lm,
            gpu_ple,
        };
        Some(load_weights(&cx)?)
    };
    // The weight-upload staging ring's bytes on this session's device, for the test that
    // the fit reads the room with the ring freed.
    #[cfg(all(test, not(target_os = "macos")))]
    let ring_bytes = || -> Option<u64> {
        fresh
            .as_ref()
            .map(|f| &f.wbufs)
            .or_else(|| prebound.map(|p| &p.weights.wbufs))
            .and_then(|w| w.first())
            .and_then(|b| infr_vulkan::staging_ring_bytes(b.as_ref()))
    };
    #[cfg(all(test, not(target_os = "macos")))]
    let ring_at_load_end = ring_bytes();
    // Every weight is uploaded: end the load scope, which on Vulkan waits for the staging
    // ring's last copies and frees the ring. Nothing after it uploads through it (the KV cache
    // is filled on the device, and the step buffers are host-mapped), and a paged or streamed
    // model's pager has its own upload ring, which the weights already hold.
    drop(weight_pb);
    #[cfg(all(test, not(target_os = "macos")))]
    let staging_ring = ring_at_load_end.zip(ring_bytes());

    // What the load left, read before anything gives memory back (the re-clamp's spill rung
    // and the KV placement both can), so the load's span, from the open to here, has no
    // release in it: the heap readings and the room beside the reclaimable estimate, for the
    // tests that compare the fit with what the load took.
    #[cfg(all(test, not(target_os = "macos")))]
    let heaps_after_load = fresh
        .as_ref()
        .map(|f| &f.wbufs)
        .or_else(|| prebound.map(|p| &p.weights.wbufs))
        .and_then(|w| w.first())
        .and_then(|b| infr_vulkan::heap_readings_of(b.as_ref()));
    #[cfg(all(test, not(target_os = "macos")))]
    let (room_after_load, reclaimable_after_load) = (
        be.memory().map(|memory| memory.alloc_room()),
        be.memory().map(|memory| memory.reclaimable()),
    );

    Ok(Loadout {
        fresh,
        #[cfg(all(test, not(target_os = "macos")))]
        staging_ring,
        #[cfg(all(test, not(target_os = "macos")))]
        heaps_after_load,
        #[cfg(all(test, not(target_os = "macos")))]
        room_after_load,
        #[cfg(all(test, not(target_os = "macos")))]
        reclaimable_after_load,
    })
}

/// The KV cache [`alloc_kv`] placed and, for the tests, what the device reported around it.
struct KvAlloc {
    ubatch: usize,
    kbufs: Vec<Box<dyn Buffer>>,
    vbufs: Vec<Box<dyn Buffer>>,
    cbufs: Vec<Vec<Box<dyn Buffer>>>,
    q4_ple_state: Option<Box<dyn Buffer>>,
    #[cfg(all(test, not(target_os = "macos")))]
    kv_committed: Option<u64>,
    #[cfg(all(test, not(target_os = "macos")))]
    readings: Option<(u64, u64)>,
    #[cfg(all(test, not(target_os = "macos")))]
    heaps_before_kv: Option<Vec<(u64, bool, u64, u64)>>,
    #[cfg(all(test, not(target_os = "macos")))]
    heaps_after_kv: Option<Vec<(u64, bool, u64, u64)>>,
}

/// Size the KV cache for `want_ctx`, refuse one that cannot be allocated, and allocate it.
fn alloc_kv(
    cx: &InitCtx<'_>,
    #[cfg_attr(
        target_os = "macos",
        expect(
            unused_variables,
            reason = "only inspected by Vulkan heap/VRAM diagnostics"
        )
    )]
    fresh: &Option<Loaded>,
    live: &crate::seam::kv_spill::LiveCtx,
    want_ctx: usize,
    k_fmt: DType,
    v_fmt: DType,
) -> AResult<KvAlloc> {
    let InitCtx {
        be,
        c,
        ec,
        #[cfg(not(target_os = "macos"))]
        prebound,
        kv_ring,
        ..
    } = *cx;
    // ── persistent KV cache buffers, sized per-layer (gemma4 SWA layers are narrower) and
    //    per-side (K and V pick their dtype independently) ────────────────────────────────
    // qwen35 DeltaNet layers have NO KV cache: `kbufs[l]`/`vbufs[l]` instead hold that layer's
    // conv-history state (`[(d_conv-1), conv_channels]` f32) and DeltaNet recurrent state
    // (`[n_vhead, head_k, head_v]` f32) — fixed-size (NOT `want_ctx`-scaled) and always f32
    // regardless of the session's chosen KV dtype (see `MixerW::DeltaNet` / `build_graph`).
    // DeepSeek2 MLA layers have ONE k_cache (key_length = kv_lora_rank + qk_rope_dim wide) per
    // token; V is an aliased prefix view — no separate v_cache.
    let ubatch = crate::seam::ubatch_rows(ec);
    // Every KV-class allocation this init makes, which the guard sees whole: the K/V pairs,
    // which lead the list and are what the loop below allocates, then a V4 compressed layer's
    // block caches and rings, one entry each.
    let guarded: Vec<(usize, usize)> = crate::seam::kv_init_allocs(
        c,
        want_ctx,
        kv_ring,
        ubatch,
        be.kv_row_align(),
        k_fmt,
        v_fmt,
    )
    .collect();
    let kv_sizes = &guarded[..c.n_layer];
    let memory = be.memory();
    let spill = memory.is_some_and(|memory| memory.kv_spill_armed());
    // Where the cache may spill, the placement gives back what the backend holds that nothing
    // uses before it sends a buffer to system RAM, and the room it then sees is not the
    // estimate (`DeviceMemory::release_reclaimable`). `placement_room` gives it back first, so
    // the room read is the one the split is priced from and the placement decides on, and no
    // release falls between the two readings `kv_committed` is taken over.
    let readings = memory.map(|memory| crate::seam::placement_room(memory, spill));
    // The guard's room plus what the backend gives back before it refuses a KV buffer
    // (`DeviceMemory::reclaimable`): what `refuse_unallocatable_kv` may refuse against
    // without refusing a run the guard's release-and-retry admits, and the first of the two
    // readings `kv_committed` is taken over.
    let placement_room = readings.map(|(room, reclaimable)| room.saturating_add(reclaimable));
    // The heap readings beside `readings`, taken after the release, where the KV span starts.
    #[cfg(all(test, not(target_os = "macos")))]
    let heaps_before_kv = fresh
        .as_ref()
        .map(|f| &f.wbufs)
        .or_else(|| prebound.map(|p| &p.weights.wbufs))
        .and_then(|w| w.first())
        .and_then(|b| infr_vulkan::heap_readings_of(b.as_ref()));
    crate::seam::refuse_unallocatable_kv(
        ec,
        spill,
        &guarded,
        placement_room,
        want_ctx,
        k_fmt,
        v_fmt,
        "after the weights",
        || {
            let budget = placement_room?.saturating_sub(memory?.post_kv_reserve());
            crate::seam::kv_fit_ctx_in_budget_for(
                c,
                ec,
                budget,
                &[ubatch],
                crate::seam::KvAlign::of(be),
                k_fmt,
                v_fmt,
                be.dense_paged(),
            )
        },
    )?;
    // `prof.vram`: the device as the context fit left it, before this session's KV cache. On a
    // fresh load the fit follows the last weight upload and the freeing of its staging ring,
    // and allocates nothing, so this is also the device right after the weight load. Reached
    // through a weight buffer, as the seam holds the backend only as `&dyn Backend`; a backend
    // other than single-device Vulkan logs nothing.
    #[cfg(not(target_os = "macos"))]
    if ec.prof.vram {
        let weights = fresh.as_ref().map(|f| &f.wbufs);
        let any = weights
            .or_else(|| prebound.map(|p| &p.weights.wbufs))
            .and_then(|w| w.first());
        if let Some(buf) = any {
            infr_vulkan::prof_vram_checkpoint(
                buf.as_ref(),
                "after the weight load and context fit, before the KV cache",
            );
        }
    }
    // `kv.overflow` (where it can spill): a KV buffer that would take the memory the rest of
    // the run is priced to need after the cache goes to system RAM instead, so no later
    // allocation is refused for want of it — the one figure the spill was priced with
    // (`kv_spill_split`). A cache the ladder spilled is allocated under it. One it served
    // whole was fitted as without the flag, so its own buffers are allocated with no reserve,
    // as without the flag. Everything allocated after it (a fork, a recurrent-state snapshot,
    // the next slot's cold init) is held to the reserve, which `restore` puts back however
    // this allocation exits.
    struct RestoreReserve<'a>(&'a dyn DeviceMemory, u64);
    impl Drop for RestoreReserve<'_> {
        fn drop(&mut self) {
            self.0.set_kv_spill_reserve(self.1);
        }
    }
    let restore = memory.filter(|_| spill).map(|memory| {
        let reserve = crate::seam::kv_spill_reserve(
            c,
            ec,
            want_ctx,
            ubatch,
            be.dense_paged(),
            memory.post_kv_reserve(),
        );
        memory.set_kv_spill_reserve(if live.spilled { reserve } else { 0 });
        RestoreReserve(memory, reserve)
    });
    let mut kbufs: Vec<Box<dyn Buffer>> = Vec::new();
    let mut vbufs: Vec<Box<dyn Buffer>> = Vec::new();
    for &(k_bytes, v_bytes) in kv_sizes {
        kbufs.push(
            be.alloc(k_bytes, BufferUsage::KvCache)
                .map_err(|e| anyhow!("{e}"))?,
        );
        vbufs.push(
            be.alloc(v_bytes, BufferUsage::KvCache)
                .map_err(|e| anyhow!("{e}"))?,
        );
    }
    let cbufs = crate::seam::weights::alloc_dsv4_comp_bufs(be, c, want_ctx, k_fmt)?;
    let q4_ple_state = match crate::seam::q4_ple_state_bytes(c) {
        Some(bytes) => Some(
            be.alloc(bytes, BufferUsage::KvCache)
                .map_err(|e| anyhow!("{e}"))?,
        ),
        None => None,
    };
    drop(restore);
    // The heap readings behind the KV allocation, beside `heaps_before_kv`: the process's
    // own usage, which another process on the device cannot move.
    #[cfg(all(test, not(target_os = "macos")))]
    let heaps_after_kv = kbufs
        .first()
        .and_then(|b| infr_vulkan::heap_readings_of(b.as_ref()));
    // What the allocations above took from the device's budget, as the device reports it: the
    // buffers themselves plus whatever the driver committed around them (on Vulkan each
    // buffer's own allocation, rounded up by the driver). A budget figure, so on a
    // unified-memory device it also moves with other processes' allocations: not this
    // process's own commitment, which `heaps_after_kv` (usage) is. One driver query, made
    // only when the debug line below is on or a test reads the figure.
    let kv_committed = (cfg!(test) || tracing::enabled!(tracing::Level::DEBUG))
        .then(|| placement_room.zip(memory.map(crate::seam::room_with_reclaimable)))
        .flatten()
        .map(|(before, after)| before.saturating_sub(after));
    // What the buffers just allocated hold, beside the estimate the context was fitted with.
    // The two differ by the recurrent-state snapshot, which a slot allocates on first use, and
    // by what the device commits for each buffer past its size (`KvAlign::commit`).
    tracing::debug!(
        want_ctx,
        kv_committed_bytes = kv_committed,
        kv_alloc_cost = ?be.kv_alloc_cost(),
        kv_alloc_bytes = kbufs
            .iter()
            .chain(&vbufs)
            .chain(cbufs.iter().flatten())
            .map(|b| b.len_bytes())
            .sum::<usize>(),
        kv_snapshot_bytes = (0..c.n_layer)
            .filter_map(|l| crate::seam::kv_recurrent_alloc_bytes(c, l))
            .map(|(k, v)| k + v)
            .sum::<usize>(),
        kv_estimate_bytes = crate::seam::kv_bytes_estimate_fmt(
            c,
            want_ctx,
            kv_ring,
            ubatch,
            crate::seam::KvAlign::of(be),
            k_fmt,
            v_fmt
        ),
        "KV cache allocated"
    );
    // VRAM-first KV overflow (`INFR_KV_OVERFLOW`): now that every per-layer/per-side KV buffer
    // is placed, let the backend log the resident-vs-spilled split once. No-op with the flag off.
    be.kv_overflow_report();

    Ok(KvAlloc {
        ubatch,
        kbufs,
        vbufs,
        cbufs,
        q4_ple_state,
        #[cfg(all(test, not(target_os = "macos")))]
        kv_committed,
        #[cfg(all(test, not(target_os = "macos")))]
        readings,
        #[cfg(all(test, not(target_os = "macos")))]
        heaps_before_kv,
        #[cfg(all(test, not(target_os = "macos")))]
        heaps_after_kv,
    })
}

/// Compute the [`SessionStable`] derivations — the per-layer tensor scans + real
/// `load_tensor_dequant`s that are pure in `(backend caps, gguf, config, env)`. Run ONCE at cold
/// session init (the result is stashed in `SeamKv` and reused via `Arc` on warm calls / forks)
/// instead of every request.
pub(super) fn session_stable(
    be: &dyn Backend,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
) -> AResult<SessionStable> {
    // Capabilities are a per-backend invariant; query ONCE (each call clones an owned struct with a
    // heap `String name`) and read fields off the cached copy — this function otherwise queried the
    // backend 8× per build.
    let caps = be.capabilities();
    let tensor_present = |l: usize, role: &str| {
        let name = format!("blk.{l}.{role}");
        g.tensors().iter().any(|t| t.name == name)
    };
    // Per-layer whether an explicit V projection is loaded when not using fused `attn_qkv`:
    // - `gemma4-assistant` shares target KV caches and never carries `attn_k`/`attn_v`.
    // - `gemma4` (excluding `gemma-embedding2`, which requires `attn_v`) and `dflash` define
    //   `V = K` (and `gemma4` KV-sharing layers need no own V), so `attn_v.weight` is optional there.
    // - Every other split-QKV attention layer must ship `attn_v.weight`: keeping `has_wv[l]`
    //   `true` makes `wload` refuse a missing `blk.{l}.attn_v.weight` by name instead of
    //   silently running with `V = K`. (Layers with `attn_qkv.weight` or non-plain-attention
    //   mixers never consult `has_wv`.)
    let has_wv: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            if c.gemma4_assistant {
                false
            } else if (c.gemma4 && !c.gemma_embedding2) || c.dflash {
                tensor_present(l, "attn_v.weight")
            } else {
                true
            }
        })
        .collect();
    // gemma4 KV sharing: a layer past `n_layer_kv_from_start` reads an earlier layer's cache, and
    // llama.cpp's `gemma4.cpp` loads its `attn_k`/`attn_k_norm` with `TENSOR_NOT_REQUIRED`. A
    // layer that owns its KV always loads them, so a file missing one is still refused by name in
    // `wload`.
    let loads_kv_tensor = |l: usize, role: &str| {
        if c.gemma4_assistant {
            return false;
        }
        c.has_own_kv(l) || tensor_present(l, role)
    };
    let has_wk: Vec<bool> = (0..c.n_layer)
        .map(|l| loads_kv_tensor(l, "attn_k.weight"))
        .collect();
    let has_q_norm: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            if c.step35 || c.jina_bert_v2 {
                tensor_present(l, "attn_q_norm.weight")
            } else if c.zonos3 {
                !c.is_delta_layer(l)
            } else {
                c.qk_norm
            }
        })
        .collect();
    let has_k_norm: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            if c.gemma4_assistant || c.zonos3 {
                false
            } else if c.step35 || c.jina_bert_v2 {
                tensor_present(l, "attn_k_norm.weight")
            } else {
                loads_kv_tensor(l, "attn_k_norm.weight")
            }
        })
        .collect();
    let has_q_norm_b: Vec<bool> = (0..c.n_layer)
        .map(|l| c.jina_bert_v2 && has_q_norm[l] && tensor_present(l, "attn_q_norm.bias"))
        .collect();
    let has_k_norm_b: Vec<bool> = (0..c.n_layer)
        .map(|l| c.jina_bert_v2 && has_k_norm[l] && tensor_present(l, "attn_k_norm.bias"))
        .collect();
    let has_layer0_attn_norm = !c.modern_bert || tensor_present(0, "attn_norm.weight");
    let has_attn_norm_2: Vec<bool> = (0..c.n_layer)
        .map(|l| (c.jina_bert_v2 || c.eagle3) && tensor_present(l, "attn_norm_2.weight"))
        .collect();
    let has_attn_post_norm: Vec<bool> = (0..c.n_layer)
        .map(|l| c.sandwich_norm || (c.dflash && tensor_present(l, "post_attention_norm.weight")))
        .collect();
    let has_ffn_post_norm: Vec<bool> = (0..c.n_layer)
        .map(|l| c.sandwich_norm || (c.dflash && tensor_present(l, "post_ffw_norm.weight")))
        .collect();
    let has_tok_embd = g.tensors().iter().any(|t| t.name == "token_embd.weight");
    let has_lm_head = g.tensors().iter().any(|t| t.name == "output.weight");
    let has_tok_norm = g
        .tensors()
        .iter()
        .any(|t| t.name == "token_embd_norm.weight");
    let has_ffn_gate: Vec<bool> = (0..c.n_layer)
        .map(|l| !c.jina_bert_v2 || tensor_present(l, "ffn_gate.weight"))
        .collect();
    let has_fused_ffn_up: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            c.jina_bert_v2
                && !has_ffn_gate[l]
                && g.tensors().iter().any(|t| {
                    t.name == format!("blk.{l}.ffn_up.weight")
                        && t.shape.get(1).copied() == Some(2 * c.layer_n_ff(l))
                })
        })
        .collect();
    let has_attn_gate: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            if c.lfm3 {
                !c.is_shortconv_layer(l)
            } else if c.step35 {
                g.tensors()
                    .iter()
                    .any(|t| t.name == format!("blk.{l}.attn_gate.weight"))
            } else if c.kimi_k3 && !c.is_kda_layer(l) {
                g.tensors()
                    .iter()
                    .any(|t| t.name == format!("blk.{l}.attn_gate.weight"))
            } else if c.zonos3 {
                !c.is_delta_layer(l)
            } else {
                c.minicpm5_moe || c.afmoe
            }
        })
        .collect();
    let has_sinks: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            c.gpt_oss
                || ((c.mimo2 || c.dflash)
                    && g.tensors()
                        .iter()
                        .any(|t| t.name == format!("blk.{l}.attn_sinks.weight")))
        })
        .collect();
    let has_disk_wqkv: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            let probe = if c.kokoro { 0 } else { l };
            g.tensors()
                .iter()
                .any(|t| t.name == format!("blk.{probe}.attn_qkv.weight"))
        })
        .collect();
    let tensor_present = |l: usize, role: &str| {
        let probe = if c.kokoro { 0 } else { l };
        let name = format!("blk.{probe}.{role}");
        g.tensors().iter().any(|t| t.name == name)
    };
    let has_ssm_conv_bias: Vec<bool> = (0..c.n_layer)
        .map(|l| c.is_mamba2_layer(l) && tensor_present(l, "ssm_conv1d.bias"))
        .collect();
    let has_ssm_norm: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            c.is_mamba2_layer(l)
                && !c.plamo2
                && (!c.falcon_h1 || tensor_present(l, "ssm_norm.weight"))
        })
        .collect();
    let has_attn_out_bias: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            c.attn_output_bias
                || ((c.paddleocr
                    || c.is_nemotron_attn_layer(l)
                    || (c.granite_hybrid && !c.is_mamba2_layer(l))
                    || c.apertus
                    || c.is_bert_encoder()
                    || c.llama_embed)
                    && tensor_present(l, "attn_output.bias"))
        })
        .collect();
    let has_ffn_gate_bias: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            (c.falcon_h1 || (c.granite_hybrid && c.moe.is_none()) || c.llama_embed)
                && tensor_present(l, "ffn_gate.bias")
        })
        .collect();
    let has_ffn_up_bias: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            ((c.nemotron_h && c.is_nemotron_ffn_layer(l) && c.moe.is_none())
                || c.falcon_h1
                || (c.granite_hybrid && c.moe.is_none())
                || (c.nomic_bert_moe && !c.is_moe_layer(l))
                || c.llama_embed
                || c.jina_bert_v2
                || c.jina_bert_v3
                || c.kokoro)
                && tensor_present(l, "ffn_up.bias")
        })
        .collect();
    let has_ffn_down_bias: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            ((c.nemotron_h && c.is_nemotron_ffn_layer(l) && c.moe.is_none())
                || c.falcon_h1
                || (c.granite_hybrid && c.moe.is_none())
                || (c.nomic_bert_moe && !c.is_moe_layer(l))
                || c.llama_embed
                || c.jina_bert_v2
                || c.jina_bert_v3
                || c.kokoro)
                && tensor_present(l, "ffn_down.bias")
        })
        .collect();
    let has_latent_moe: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            (c.nemotron_h && c.is_moe_layer(l) && tensor_present(l, "ffn_latent_down.weight"))
                || ((c.kimi_k3 || c.zonos3) && c.is_moe_layer(l) && c.moe_latent_size > 0)
        })
        .collect();
    let has_routed_norm: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            c.kimi_k3
                && c.is_moe_layer(l)
                && c.moe_latent_size > 0
                && tensor_present(l, "ffn_routed_norm.weight")
        })
        .collect();
    let has_ungated_exps: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            c.moe.is_some()
                && c.is_moe_layer(l)
                && (c.nemotron_h
                    || c.nomic_bert_moe
                    || (c.granite_hybrid && !tensor_present(l, "ffn_gate_exps.weight")))
        })
        .collect();
    let has_type_embd = c.is_bert_encoder()
        && !c.kokoro
        && g.tensors().iter().any(|t| t.name == "token_types.weight");
    // gemma4 per-layer output scale (`layer_output_scale.weight`, a single scalar multiplying the
    // layer output before the next layer). Read host-side; applied as an `Op::Scale`. diffusion-
    // gemma ships TWO per-layer scalars (encoder for the prompt, decoder for the canvas); the
    // causal prefill is encoder-only, so it reads `enc_layer_output_scale` — the decoder scalar is
    // the canvas denoise graph's.
    let out_scale_name = if c.diffusion_gemma {
        "enc_layer_output_scale"
    } else {
        "layer_output_scale"
    };
    let load_layer_scale = |role: &str| -> AResult<Vec<Option<f32>>> {
        (0..c.n_layer)
            .map(|l| {
                let name = format!("blk.{l}.{role}.weight");
                let Some(t) = g.tensors().iter().find(|t| t.name == name) else {
                    return Ok(None);
                };
                crate::seam::wshape::check_weight_shape(c, &name, &t.shape)?;
                let (v, _) = crate::load_tensor_dequant(g, &name)?;
                Ok(v.first().copied())
            })
            .collect()
    };
    let out_scale = load_layer_scale(out_scale_name)?;
    // diffusion-gemma's DECODER per-layer scalar (`layer_output_scale`, the canvas-denoise twin
    // of `out_scale`'s encoder-named array above) — read unconditionally alongside it (both are
    // tiny [1]-tensors, negligible host cost) so the denoise graph (`build_graph`'s `denoise` flag)
    // can select it without re-deriving the name. `None`/empty for every non-diffusion-gemma model
    // (never read there).
    let dec_out_scale = load_layer_scale("layer_output_scale")?;
    // Per-pair rope frequency divisors (`rope_freqs.weight`) on the archs whose
    // reference applies them (`Config::rope_freq_factors`): gemma4's proportional RoPE on its
    // full-attention layers, and llama/llama4/mistral3's llama3 long-context factors on every
    // rope layer; or the YaRN ramp of a qwen2 / qwen3 / qwen3moe / gpt-oss / mistral3 file
    // declaring it, or of any model taking run-time YaRN, smollm3 included
    // (`Config::yarn_rope_divisors`), or gemma3's
    // `linear` factor (`Config::linear_rope_divisors`).
    // Bound as a per-step f32 Input.
    let blk_rope_name: Option<String> = if c.eagle3 || c.dflash {
        let candidate = "blk.0.rope_freqs.weight".to_string();
        g.tensors()
            .iter()
            .any(|t| t.name == candidate)
            .then_some(candidate)
    } else if c.gemma4_assistant {
        (0..c.n_layer)
            .find(|&l| !c.is_swa_layer(l))
            .map(|l| format!("blk.{l}.rope_freqs.weight"))
            .filter(|name| g.tensors().iter().any(|t| t.name == *name))
    } else {
        None
    };
    let rope_freqs: Option<Vec<f32>> = if let Some(ref rf_name) = blk_rope_name {
        let (v, _) = crate::load_tensor_dequant(g, rf_name)?;
        let (sized_by, dim) = if c.dflash || c.gemma4_assistant {
            ("attention head dimension", c.head_dim)
        } else {
            ("rope.dimension_count", c.rope_dim)
        };
        if v.len() != dim / 2 {
            return Err(anyhow!(
                "{rf_name} has {} elements; {sized_by} {dim} needs {}",
                v.len(),
                dim / 2
            ));
        }
        Some(v)
    } else if c.rope_freq_factors
        && !c.mistral_large4
        && g.tensors().iter().any(|t| t.name == "rope_freqs.weight")
    {
        let (v, _) = crate::load_tensor_dequant(g, "rope_freqs.weight")?;
        // Every rope kernel reads `ff[p]` for each of the `rope_dim/2` pairs of the layers
        // that take the table (the sliding-window layers take none). Its length is the one
        // llama.cpp's loader pins: `{n_embd_head/2}` on gemma4 and LFM3, `{n_rot/2}` on the
        // others. `rope_dim` is never more than the head dimension.
        let (sized_by, dim) = if c.gemma4 || c.lfm3 {
            ("attention head dimension", c.head_dim)
        } else if c.step35 {
            ("max layer rope dimension", c.rope_dim.max(c.rope_dim_swa))
        } else {
            ("rope.dimension_count", c.rope_dim)
        };
        if v.len() != dim / 2 {
            return Err(anyhow!(
                "rope_freqs.weight has {} elements; {sized_by} {dim} needs {}",
                v.len(),
                dim / 2
            ));
        }
        Some(v)
    } else if !c.mistral_large4 {
        // The generic archs' YaRN ramp rides the same Input: those files carry no
        // `rope_freqs.weight`, and llama.cpp's rope divides by the ramp the same way.
        // gemma3's `linear` scaling rides it too: one uniform divisor, bound on its global
        // layers only (`Config::layer_linear_rope`).
        c.yarn_rope_divisors().or_else(|| c.linear_rope_divisors())
    } else {
        None
    };
    // DeepSeek V2+ YaRN per-pair frequency divisors (`qk_rope_dim/2` floats): the full
    // long-context ramp of `freq_scale = 1/factor` toward 1.0 below `corr_dim`, activated by
    // `rope.scaling.type == "yarn"` in the GGUF. Ported from llama.cpp's `ggml_rope_yarn`
    // (ggml/src/ggml-cpu/ops.cpp) with `yarn_ext_factor = 1.0` (llama-context.cpp) — the FULL
    // ramp applies at EVERY context length, not just past `n_ctx_train`. The ramp's `n_ctx_orig`
    // is `rope.scaling.original_context_length` (4096 for V2-Lite) — NOT `n_ctx_train`, which
    // this GGUF inflates to 163840. Bound as a per-step f32 Input exactly like `rope_freqs`.
    // On `mistral-large4`, `rope_freqs.weight` is combined multiplicatively with the YaRN ramp
    // (`ggml_rope_cache_init` passes `theta / ff` into `rope_yarn`).
    // `None` = plain rope (non-yarn models).
    let yarn_ff: Option<Vec<f32>> = if c.mistral_large4 {
        let (rf, _) = crate::load_tensor_dequant(g, "rope_freqs.weight")?;
        if rf.len() != c.qk_rope_dim / 2 {
            return Err(anyhow!(
                "rope_freqs.weight has {} elements; rope.dimension_count {} needs {}",
                rf.len(),
                c.qk_rope_dim,
                c.qk_rope_dim / 2
            ));
        }
        if c.rope_scaling_yarn && c.qk_rope_dim > 0 {
            let yff = crate::yarn::yarn_freq_divisors(
                c.qk_rope_dim,
                c.rope_theta,
                c.rope_scaling_orig_ctx,
                c.rope_scaling_factor,
                c.rope_yarn_ext_factor,
                c.rope_yarn_beta_fast,
                c.rope_yarn_beta_slow,
            );
            Some(rf.into_iter().zip(yff).map(|(f, y)| f * y).collect())
        } else {
            Some(rf)
        }
    } else if c.rope_scaling_yarn && c.qk_rope_dim > 0 {
        // The two ramp corners are `beta_fast`/`beta_slow` (`ggml_rope_yarn_corr_dims`).
        Some(crate::yarn::yarn_freq_divisors(
            c.qk_rope_dim,
            c.rope_theta,
            c.rope_scaling_orig_ctx,
            c.rope_scaling_factor,
            c.rope_yarn_ext_factor,
            c.rope_yarn_beta_fast,
            c.rope_yarn_beta_slow,
        ))
    } else if c.deepseek4 && (0..c.n_layer).any(|l| c.layer_compress_ratio(l) != 0) {
        // DeepSeek V4 has no `qk_rope_dim`; the same Input carries the divisors of every rope on
        // its COMPRESSED layers (`Config::dsv4_compressed_rope_divisors`). Ratio-0 layers rope
        // plain and never read it.
        c.dsv4_compressed_rope_divisors()
    } else {
        None
    };
    // Combined gate+up FFN weights (one GEMV/GEMM + GatedActFused instead of two Linears +
    // GatedAct: one dispatch per layer fewer on the decode hot loop).
    // Requires the backend to opt in (Vulkan; the CPU keeps zero-copy separate tensors) AND every
    // dense layer's gate/up to share a dtype (the concat is one [2*nff, ne] tensor). The decision
    // is global so the upload order and `build_graph`'s handle declarations always agree. NOT gated
    // on `c.moe.is_none()`: a pure MoE arch (qwen3moe) has no `ffn_gate.weight`/`ffn_up.weight`
    // tensors at all, so the `.all()` below is false for it regardless; diffusion-gemma DOES carry
    // both (its dense "shared expert" branch, separate from the MoE bank) and its dense n_ff=2112
    // out_f clears neither warp-tile gate on its own (%256 nor %128) so it fell to the slower mmq
    // path — fused out_f=2*2112=4224 clears %128. See `FfnW::DiffusionMoe::fused_gu`. Each native
    // EXL3 linear has its own `suh` and `svh`, so gate and up (and q, k and v) cannot share one
    // weight upload.
    let native_exl3 = caps.exl3 == infr_core::Exl3Weights::Native && !g.exl3_weights().is_empty();
    let fuse_gu = fuse_gu_decision(caps.combined_gu, g, c) && !native_exl3;
    // Combined shared-expert gate+up (qwen35moe/llama4/... MoE with a shared expert): same
    // backend opt-in and native-EXL3 exclusion as the dense `fuse_gu` above.
    let shexp_wgu = shexp_wgu_decision(caps.combined_gu, g, c) && !native_exl3;
    // Combined QKV: one [qrow+2·kvrow, ne] weight → prefill runs ONE wide GEMM (the separate
    // q/k/v GEMMs are narrow-n and underfill a big GPU — the pp512 sweep's dominant cost), and
    // decode keeps three offset GEMVs into the same buffer (`Op::Linear.w_off`), so its dispatch
    // count is unchanged. Needs every layer to own all three projections in ONE native-supported
    // dtype (gemma4's V-less full layers keep the split form), uniform dims (the offsets are
    // baked once), and a backend that opted into combined weights.
    // NOTE: llama.cpp's Q4_K_M etc. bump attn_v to Q6_K on alternating layers, so mixed-precision
    // GGUFs (e.g. Qwen3-8B Q4_K_M: v = 18×Q4K + 18×Q6K) fail the uniform-dtype gate and keep the
    // split form. INFR_QKV_FUSE=0 forces the split form for A/B (default unset = fuse; the split
    // form is bit-identical — same dots, same fixed-order sums).
    let fuse_qkv = fuse_qkv_decision(caps.combined_gu, g, c, ec);
    // Batched-prefill eligibility for MoE: every layer's expert banks must have a dp4a-mmq kernel
    // (`MOE_MMQ_DTYPES`) — see the decode_start call site's comment for the full rationale.
    // Scanned over the layers that actually HOLD expert banks (`Config::is_moe_layer`), not every
    // layer: DeepSeek's leading `n_layer_dense_lead` blocks (and llama4's non-interleaved ones)
    // ship a plain `ffn_gate/up/down` and no `_exps` tensor at all, so an unfiltered scan looked
    // up a name that does not exist, read `None`, and disqualified the whole model — which is what
    // made every DeepSeek prefill run one token per submit (see the CHANGELOG entry for the
    // before/after prefill throughput that fixing it bought).
    let moe_mmq_ok = |d: Option<DType>| d.is_some_and(infr_core::tensor::moe_mmq_ok);
    let moe_batched_ok = c.moe.is_some() && {
        let dt = |n: String| g.tensors().iter().find(|t| t.name == n).map(|t| t.dtype);
        let moe_layers = || (0..c.n_layer).filter(|&l| c.is_moe_layer(l));
        // `all` over an EMPTY iterator is `true`, and this filter can be empty on a file whose
        // metadata disagrees with itself — `leading_dense_block_count >= block_count`, or an
        // interleave step past the last layer. That would enable batched expert prefill for a model
        // carrying no expert banks, so require at least one MoE layer to have been scanned. The
        // pre-filter `(0..n_layer)` scan could not be vacuous; this one can.
        moe_layers().next().is_some()
            && if c.dual_moe() {
                moe_layers().all(|l| {
                    moe_mmq_ok(dt(format!("blk.{l}.ffn_gate_up_exps.weight")))
                        && moe_mmq_ok(dt(format!("blk.{l}.ffn_down_exps.weight")))
                })
            } else {
                moe_layers().all(|l| {
                    let gate_up: &[&str] = if has_ungated_exps[l] {
                        &["ffn_up_exps"]
                    } else if c.is_fused_exps_layer(l) {
                        &["ffn_gate_up_exps"]
                    } else {
                        &["ffn_gate_exps", "ffn_up_exps"]
                    };
                    gate_up
                        .iter()
                        .chain(&["ffn_down_exps"])
                        .all(|bank| moe_mmq_ok(dt(format!("blk.{l}.{bank}.weight"))))
                })
            }
    };
    let d2t: Option<Vec<i64>> = if (c.eagle3 || c.dflash) && c.draft_vocab > 0 {
        let info = g
            .tensors()
            .iter()
            .find(|t| t.name == "d2t")
            .ok_or_else(|| anyhow!("tensor not found: d2t"))?;
        crate::seam::wshape::check_weight_shape(c, "d2t", &info.shape)?;
        let raw = g.tensor_bytes_arc("d2t").map_err(|e| anyhow!("{e}"))?;
        if raw.len() != c.draft_vocab * 8 {
            return Err(anyhow!(
                "d2t: expected {} bytes ({} x i64), got {}",
                c.draft_vocab * 8,
                c.draft_vocab,
                raw.len()
            ));
        }
        let mut vals = Vec::with_capacity(c.draft_vocab);
        for (i, chunk) in raw.as_chunks::<8>().0.iter().enumerate() {
            let v = i64::from_le_bytes(*chunk);
            if v < 0 || (v as usize) >= c.vocab {
                return Err(anyhow!(
                    "d2t[{i}] = {v} out of range for target vocab {}",
                    c.vocab
                ));
            }
            vals.push(v);
        }
        Some(vals)
    } else {
        None
    };
    let q4_ple = crate::build_qwen4_ple_meta(g, c)?;
    let dsv41_engram = crate::build_dsv41_engram_meta(g, c)?;
    Ok(SessionStable {
        has_wv,
        has_wk,
        has_q_norm,
        has_k_norm,
        has_q_norm_b,
        has_k_norm_b,
        has_layer0_attn_norm,
        has_attn_norm_2,
        has_attn_post_norm,
        has_ffn_post_norm,
        has_tok_embd,
        has_lm_head,
        has_tok_norm,
        d2t,
        has_ffn_gate,
        has_fused_ffn_up,
        has_sinks,
        has_disk_wqkv,
        has_attn_gate,
        has_ssm_conv_bias,
        has_ssm_norm,
        has_attn_out_bias,
        has_ffn_gate_bias,
        has_ffn_up_bias,
        has_ffn_down_bias,
        has_latent_moe,
        has_routed_norm,
        has_ungated_exps,
        has_type_embd,
        out_scale,
        dec_out_scale,
        rope_freqs,
        yarn_ff,
        fuse_gu,
        shexp_wgu,
        fuse_qkv,
        moe_batched_ok,
        q4_ple,
        dsv41_engram,
    })
}
