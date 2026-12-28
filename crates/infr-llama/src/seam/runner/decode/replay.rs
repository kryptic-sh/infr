//! The record-once decode plan: whether this call replays one, and its build.
use super::super::build::{BuildArgs, build_graph};
use super::super::{DecodeHandles, SessionBufs};
use super::super::{bind_layer_io, replay_mirror_bypassed, replay_plan_covers_every_step};
use super::DecodeCx;
use crate::seam::kv_forces_static;
use crate::{Config, EngineConfig};
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Bindings, Buffer, Capabilities, Plan};
use infr_core::tensor::DType;

/// The record-once plan and what it binds.
pub(super) type Replay<'a> = (Box<dyn Plan>, Bindings<'a>);

// A decode step's two possible per-step inputs, which are INDEPENDENT rather than either/or.
// The token-id Input exists whenever `build_graph` declared it — for the on-device embed
// gather, and (deepseek4) for a hash-routed layer's `ffn_gate_tid2eid` selection gather, which
// needs the ids even when the embedding stayed on the host because `token_embd`'s dtype has no
// gather kernel. `hidden` is an Input exactly when the embedding did NOT come from the device
// gather. Both binds live here so the record-once and per-token paths cannot drift apart.
pub(super) fn bind_step_input<'b>(
    b: &mut Bindings<'b>,
    h: &DecodeHandles,
    gpu_embed: bool,
    ids_buf: &'b dyn Buffer,
    hidden_buf: &'b dyn Buffer,
) {
    if let Some(ids) = h.tok_ids {
        b.bind(ids, ids_buf);
    }
    if !gpu_embed {
        b.bind(h.hidden, hidden_buf);
    }
}

/// Whether to build a record-once plan for this call at all.
pub(super) fn replays(
    be: &dyn Backend,
    c: &Config,
    ec: &EngineConfig,
    caps: &Capabilities,
    k_fmt: DType,
    v_fmt: DType,
    h_out: &Option<&mut Vec<f32>>,
) -> bool {
    let mirror_admits = !be.moe_paged()
        // A dense streaming cache replays only while it holds every block: one that evicts
        // re-stages blocks into recycled slots every token, which a recording cannot follow.
        && (!be.dense_paged() || be.dense_holds_every_block())
        && ec.kernels.vulkan.replay
        // DiffusionGemma graphs opt out of the replay tape entirely (`Graph::no_decode_replay`,
        // set in `new_graph`).
        && !c.diffusion_gemma
        // DeepSeek2 MLA: `Op::Mla` has no record-once dyn twin. Before the backend was asked,
        // missing this term ran the pos-0 tape statically: every token wrote its K to row 0 and
        // attention saw a one-row cache.
        && !c.deepseek2
        && !c.hy_v4
        // DeepSeek V4: `Op::Attention { sinks }`, `Op::HyperConnectMix`/`Pre`/`Post`,
        // `Op::Rope { backward }` and `Op::QkNorm { weight: None }` have no dyn twin. The same
        // trap as deepseek2 once hid behind a `sliding_window = 1` test model, where attending
        // only your own row IS the right answer.
        && !c.deepseek4
        && !c.qwen4exp
        // A standalone f16 `WriteKv` has no dyn kernel: Vulkan replays an f16 K write only as
        // a fused rope/norm → WriteKv pair (`plan_kv_write`), including llama4's post-RoPE L2
        // norm chain. A NoPE layer (llama4's or smollm3's, `Config::is_nope_layer`) writes the
        // raw K through an `Op::Copy` cast with no rope at all, so the backend still refuses
        // that graph (`StandaloneF16WriteKv`) — the backend's answer decides it per graph.
        // Quantized/dense-alt KV caches ride a dequant→f16 prepass with a standalone WriteKv that
        // has no dyn kernel — EXCEPT coupled Q8_0 (K==V==Q8), which replays natively
        // (store_q8_dyn write + the planar-Q8 dyn attention read). A DECOUPLED Q8 side does not
        // (the dyn q8 kernels dequant both sides).
        && ((k_fmt == DType::Q8_0 && v_fmt == DType::Q8_0)
            || (!kv_forces_static(k_fmt) && !kv_forces_static(v_fmt)))
        // Vulkan's replayable attention head widths.
        && (0..c.n_layer)
            .all(|l| c.layer_head_dim(l).is_multiple_of(4) && c.layer_head_dim(l) <= 512);
    caps.decode_replay
        && (mirror_admits || replay_mirror_bypassed())
        // Not a mirror of a backend refusal, so the test bypass above does not lift it.
        && replay_plan_covers_every_step(c)
        // MTP h-tap (issue #33): the replay tape binds a FIXED set of tensors once: an
        // h-tap request changes the graph shape (an extra Output + Copy) per-call based on
        // whether THIS position is the one being sampled, which the static replay tape can't
        // express. Force the ordinary per-token rebuild (`run_step`) when a caller wants the tap —
        // slower, but this is a validation-only hook (see `h_out`'s doc), never a hot path.
        && h_out.is_none()
}

/// Build, compile and bind the one plan every decode step replays. `None` where the backend will
/// not replay it.
pub(super) fn record_plan<'a>(cx: &DecodeCx<'a, '_>) -> AResult<Option<Replay<'a>>> {
    let DecodeCx {
        be,
        c,
        req,
        build,
        bufs,
        dec_ids_buf,
        u_buf,
        pen_hist_buf,
        pen_state_buf,
        id_out,
        dec_route,
        gpu_embed,
        gpu_argmax,
        gpu_sample,
        gpu_penalties,
        ro_copy_logits_to_host,
        ..
    } = *cx;
    let SessionBufs {
        hidden_buf,
        pos_buf,
        ipl_buf,
        host_logits,
        ..
    } = bufs;
    // Held across the build and compile like any step's turn. No tape is recorded here:
    // Vulkan records on the plan's first execute, and Metal's `compile` drops any tape it
    // holds and records on execute too.
    let _gp = req.and_then(|r| r.gate_pass());
    let (mut g, h) = build_graph(
        build,
        BuildArgs {
            batch: 1,
            start_pos: 0,
            logits_rows: 1,
            denoise: false,
            gpu_sc: None,
            dyn_sc_scale: false,
            h_rows: 0,
            gpu_argmax,
            gpu_sample,
            gpu_penalties,
            copy_logits_to_host: ro_copy_logits_to_host,
            use_ids: gpu_embed,
            mtp_verify: false, // ordinary per-token decode, not MTP verify
            span: None,        // the whole model in one graph
        },
    );
    // Baked at position 0 and valid for no other unless replayed: the backend refuses to run
    // it any other way (see `Graph::replay_only`).
    g.replay_only = true;
    let plan = be.compile(&g).map_err(|e| anyhow!("{e}"))?;
    let mut b = Bindings::new();
    bind_step_input(&mut b, &h, gpu_embed, dec_ids_buf, hidden_buf);
    b.bind(h.positions, pos_buf);
    if let (Some(pid), Some(ib)) = (h.pl_tok_in, &ipl_buf) {
        b.bind(pid, ib.as_ref());
    }
    if let Some(bufs) = &dec_route {
        bufs.bind(&mut b, &h.route);
    }
    bind_layer_io(&mut b, &h, 0..c.n_layer, &bufs, &[]);
    b.bind(
        h.logits.expect("decode build has logits"),
        host_logits.target(),
    );
    if let Some(lh) = h.logits_host {
        b.bind(
            lh,
            host_logits
                .host_copy_target()
                .expect("logits_host implies staged HostLogits"),
        );
    }
    if let Some(tid) = h.tok_id {
        b.bind(tid, id_out);
    }
    if let Some(uin) = h.u_in {
        b.bind(uin, u_buf);
    }
    if let Some(ph) = h.pen_hist {
        b.bind(ph, pen_hist_buf.expect("pen_hist implies pen_hist_buf"));
    }
    if let Some(ps) = h.pen_state {
        b.bind(ps, pen_state_buf.expect("pen_state implies pen_state_buf"));
    }
    // The backend's own answer, not the gate's guess: a plan it will not replay is dropped
    // here and every token takes the per-token path, built at its true position. So is
    // a graph with per-step inputs (V4's compressor plan, which `replays` already
    // excludes): a replay keeps one position's values for every step, and they are not bound
    // here at all.
    Ok((h.step_i32.is_empty()
        && h.step_f32.is_empty()
        && be.decode_replay_ready(plan.as_ref(), &b))
    .then_some((plan, b)))
}
