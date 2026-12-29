//! The DiffusionGemma canvas-denoise forward over the session's prefilled prompt KV.
use super::build::{BuildArgs, BuildCx, build_graph};
use super::{SessionBufs, bind_layer_io, upload_step_inputs, validate_token_ids};
use crate::seam::TokenEmbd;
use crate::seam::routing::{RouteBufs, RouteTap};
use crate::seam::sc::{
    DenoiseCache, DenoiseReq, EbPlan, ScLogits, SelfCondWeights, build_sc_embt, diffusion_self_cond,
};
use crate::{Config, EngineConfig, GenStats};
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::precision::Phase;
use infr_gguf::Gguf;

/// What one denoise call reads of the call and the slot, and the slot state it writes: the
/// self-conditioning buffers and weights, the cached plan and the high-water mark.
pub(super) struct DenoiseCtx<'a, 'r, 't> {
    pub(super) be: &'a dyn Backend,
    pub(super) c: &'a Config,
    pub(super) ec: &'a EngineConfig,
    pub(super) g: &'a Gguf,
    pub(super) token_embd: TokenEmbd<'a>,
    pub(super) req: DenoiseReq<'r>,
    /// The routing tap: its positions are this call's canvas rows, from 0, so the selections of
    /// one tap assemble into a [`Routing`](crate::seam::Routing) that forces the same step of
    /// another run. A tap serves one call.
    pub(super) route: Option<&'a mut RouteTap<'t>>,
    pub(super) denoise_p: usize,
    pub(super) max_ctx: usize,
    pub(super) ne: usize,
    pub(super) bufs: SessionBufs<'a>,
    pub(super) written_end: &'a mut usize,
    pub(super) denoise_cache: &'a mut Option<DenoiseCache>,
    pub(super) self_cond_w: &'a mut Option<std::sync::Arc<SelfCondWeights>>,
    pub(super) sc_embt: &'a mut Option<std::sync::Arc<dyn Buffer>>,
    pub(super) sc_ping: &'a mut Option<[Box<dyn Buffer>; 2]>,
    pub(super) sc_ping_write: &'a mut usize,
    pub(super) sc_ping_valid: &'a mut bool,
    pub(super) sc_temp_inv_buf: &'a mut Option<Box<dyn Buffer>>,
    pub(super) eb_plan: &'a mut Option<EbPlan>,
    pub(super) build: &'a BuildCx<'a>,
}

/// Run one canvas-denoise forward; it generates nothing (the result goes out through the request).
pub(super) fn denoise_forward(mut cx: DenoiseCtx<'_, '_, '_>) -> AResult<(Vec<u32>, GenStats)> {
    if !cx.c.diffusion_gemma {
        return Err(anyhow!(
            "canvas denoise forward: diffusion-gemma models only"
        ));
    }
    // Clear the ping-read validity flag before any validation or execution so a failed step (or
    // a non-SC step that later fails) never leaves stale logits marked valid for a subsequent
    // `ScLogits::Kept` call.
    let was_valid = std::mem::replace(cx.sc_ping_valid, false);
    // Per-step timing, gated on INFR_PROF_STAGES=1 (stderr, one line/step). On Vulkan and Metal
    // the SC math runs in the graph, so `sc` reports only the host prep and `exec` includes it.
    let time_diffusion = cx.ec.prof.stages;
    let canvas = cx.req.canvas_tokens;
    // Canvas ids index the embedding table (`tok * n_embd`) in `canvas_inputs` — range-check
    // once so an out-of-vocab id is a clean error, not an OOB slice panic.
    validate_token_ids(canvas, cx.c.vocab)?;
    let cc = canvas.len();
    let p = cx.denoise_p;
    if p + cc > cx.max_ctx {
        let max_ctx = cx.max_ctx;
        return Err(anyhow!(
            "denoise: prompt {p} + canvas {cc} exceeds the session KV capacity {max_ctx}"
        ));
    }
    if let Some(tap) = &cx.route {
        tap.check_canvas(cx.c, cc)?;
    }
    let _phase = DenoisePhase::enter(cx.be);
    let mode = sc_mode(cx.be, cx.req.sc_logits.is_on());
    let (plan_sc, use_ping, dyn_sc) = (mode.plan_sc(), mode.use_ping(), mode.dyn_sc());
    prepare_sc_ping(&mut cx, mode, cc, was_valid)?;

    let t_sc0 = std::time::Instant::now();
    let CanvasInputs {
        token_embd,
        hidden: hidden_host,
        sc_logits: sc_logits_host,
    } = canvas_inputs(&mut cx, mode)?;
    let sc_secs = t_sc0.elapsed().as_secs_f64();
    let dn_positions: Vec<i32> = (p as i32..(p + cc) as i32).collect();

    // Cache the compiled plan + its staging buffers across denoise() calls,
    // keyed by (cc, p, sc, route) — see `DenoiseCache`'s doc. A hit skips `build_graph`+`compile`+N
    // `alloc`s entirely; a miss (first call, a block boundary, a resized canvas, or an SC on/off
    // transition on the gpu_sc path) rebuilds once and the NEXT call on this key hits.
    let t_build0 = std::time::Instant::now();
    let route_ask = cx.build.route_ask;
    let stale = match cx.denoise_cache {
        Some(dcache) => {
            (dcache.cc, dcache.p, dcache.sc, dcache.route) != (cc, p, plan_sc, route_ask)
        }
        None => true,
    };
    if stale {
        *cx.denoise_cache = Some(build_denoise_plan(&cx, mode, cc)?);
    }
    let DenoiseCtx {
        be,
        c,
        req,
        route,
        ne,
        bufs,
        written_end,
        denoise_cache,
        sc_embt,
        sc_ping,
        sc_ping_write,
        sc_ping_valid,
        sc_temp_inv_buf,
        eb_plan,
        ..
    } = cx;
    if req.u.is_some() && eb_plan.as_ref().is_none_or(|p| p.rows != cc) {
        *eb_plan = Some(EbPlan::new(be, cc, c.vocab)?);
    }
    let build_secs = t_build0.elapsed().as_secs_f64();

    // Ensure the one-time SC soft-embedding weight (Vulkan + SC only) — lazy,
    // built ONCE per session (shared across forked slots — see `SeamKv::sc_embt`) from the
    // already-dequantized `token_embd`.
    if plan_sc && sc_embt.is_none() {
        let t_embt0 = std::time::Instant::now();
        *sc_embt = Some(build_sc_embt(be, token_embd, ne, c.vocab)?);
        tracing::info!(
            "[diffusion denoise] built the SC soft-embedding weight ({:.0} MB) in {:.2}s",
            (ne * c.vocab * 2) as f64 / 1e6,
            t_embt0.elapsed().as_secs_f64()
        );
    }

    let dcache = denoise_cache.as_ref().expect("just ensured present above");

    be.upload(
        dcache.hidden_buf.as_ref(),
        bytemuck::cast_slice(&hidden_host),
    )
    .map_err(|e| anyhow!("{e}"))?;
    be.upload(dcache.pos_buf.as_ref(), bytemuck::cast_slice(&dn_positions))
        .map_err(|e| anyhow!("{e}"))?;
    let step_bufs = upload_step_inputs(be, &dcache.dh)?;
    let mut db = Bindings::new();
    db.bind(dcache.dh.hidden, dcache.hidden_buf.as_ref());
    db.bind(dcache.dh.positions, dcache.pos_buf.as_ref());
    bind_layer_io(&mut db, &dcache.dh, 0..c.n_layer, &bufs, &step_bufs[..]);
    let route_bufs = match (route.as_deref(), &c.moe) {
        (Some(tap), Some(mc)) if !dcache.dh.route.is_empty() => {
            let layers = dcache.dh.route.iter().map(|r| r.layer).collect();
            let bufs = RouteBufs::alloc(be, layers, cc, mc, tap)?;
            bufs.upload(be, tap, 0)?;
            Some(bufs)
        }
        _ => None,
    };
    if let Some(route_bufs) = &route_bufs {
        route_bufs.bind(&mut db, &dcache.dh.route);
    }
    if plan_sc {
        if dyn_sc {
            // Vulkan perf: the SC input is the OTHER ping slot (this call's write target is
            // the opposite one — see `sc_ping`'s doc). Production (`ScLogits::Kept`) reads the
            // already GPU-resident slot with no upload; `ScLogits::Supplied` writes the caller's
            // reference logits there so every side conditions on the same distribution.
            let ping = sc_ping.as_ref().expect("allocated above");
            let read_idx = 1 - *sc_ping_write;
            if let ScLogits::Supplied(supplied) = req.sc_logits {
                be.upload(ping[read_idx].as_ref(), bytemuck::cast_slice(supplied))
                    .map_err(|e| anyhow!("{e}"))?;
            }
            let temp_inv_buf = sc_temp_inv_buf.as_ref().expect("allocated above");
            be.upload(temp_inv_buf.as_ref(), &req.temp_inv.to_le_bytes())
                .map_err(|e| anyhow!("{e}"))?;
            db.bind(
                dcache
                    .dh
                    .sc_logits
                    .expect("plan_sc plan declares sc_logits"),
                ping[read_idx].as_ref(),
            );
            db.bind(
                dcache.dh.temp_inv.expect("dyn_sc plan declares temp_inv"),
                temp_inv_buf.as_ref(),
            );
        } else {
            // Metal: original host-premultiply-and-upload path, unchanged.
            let sc_logits_host = sc_logits_host
                .as_ref()
                .expect("plan_sc && !dyn_sc implies sc_logits_host is Some");
            let sc_logits_buf = dcache
                .sc_logits_buf
                .as_ref()
                .expect("plan_sc && !dyn_sc plan always allocates sc_logits_buf");
            be.upload(sc_logits_buf.as_ref(), bytemuck::cast_slice(sc_logits_host))
                .map_err(|e| anyhow!("{e}"))?;
            db.bind(
                dcache
                    .dh
                    .sc_logits
                    .expect("plan_sc plan declares sc_logits"),
                sc_logits_buf.as_ref(),
            );
        }
        db.bind(
            dcache.dh.sc_embt.expect("plan_sc plan declares sc_embt"),
            sc_embt.as_ref().expect("ensured present above").as_ref(),
        );
    }
    // With the ping pair: the slot THIS call writes into — the opposite of the one just bound
    // above as SC input (when `plan_sc`), or simply the current write slot on a non-SC step.
    // Metal and a plain CPU run keep the per-plan `logits_buf`.
    let logits_out_buf: &dyn Buffer = if use_ping {
        sc_ping.as_ref().expect("allocated above")[*sc_ping_write].as_ref()
    } else {
        dcache
            .logits_buf
            .as_ref()
            .expect("non-ping path always allocates logits_buf")
            .as_ref()
    };
    db.bind(
        dcache.dh.logits.expect("denoise build has logits"),
        logits_out_buf,
    );
    let t_exec0 = std::time::Instant::now();
    *written_end = (*written_end).max(p + cc);
    be.execute(dcache.plan.as_ref(), &db)?;
    let exec_secs = t_exec0.elapsed().as_secs_f64();
    if let (Some(route_bufs), Some(tap)) = (&route_bufs, route) {
        route_bufs.download(be, tap, 0)?;
    }

    let t_dl0 = std::time::Instant::now();
    // Reduce THIS step's freshly written
    // logits with `Op::EbSample` instead of downloading all `[cc, vocab]` of them — see
    // `EbReduced`'s doc. `req.u` is `None` for CPU/Metal and for Vulkan callers that opt out.
    let reduced_now = match req.u {
        Some(u_host) => {
            let eb = eb_plan.as_ref().expect("built above for a call with u");
            Some(eb.run(be, logits_out_buf, u_host, req.sample_temp_inv)?)
        }
        None => None,
    };
    if reduced_now.is_none() {
        req.out_logits.resize(cc * c.vocab, 0.0);
        be.download(logits_out_buf, bytemuck::cast_slice_mut(req.out_logits))
            .map_err(|e| anyhow!("{e}"))?;
    }
    *req.reduced = reduced_now;
    let dl_secs = t_dl0.elapsed().as_secs_f64();
    // Vulkan: flip which ping slot is "write" vs "read" for the NEXT call — this call's output
    // (just downloaded above) becomes the next call's self-conditioning input, already
    // GPU-resident (see `sc_ping`'s doc).
    if use_ping {
        *sc_ping_write = 1 - *sc_ping_write;
        *sc_ping_valid = true;
    }
    if time_diffusion {
        tracing::info!(
            "[diffusion denoise] sc={sc_secs:.3}s build={build_secs:.3}s exec={exec_secs:.3}s dl={dl_secs:.3}s total={:.3}s",
            sc_secs + build_secs + exec_secs + dl_secs,
        );
    }
    // `cached`/`start` were left untouched by the caller (the canvas isn't part of the
    // prompt/gen token stream) — the prompt-KV rows 0..P stay exactly as the prior prefill call
    // left them, so the NEXT denoise call (same or different canvas) re-overwrites rows P..P+C
    // again, and a later real prefill still resumes from P.
    Ok((
        Vec::new(),
        GenStats {
            n_prompt: 0,
            prompt_secs: sc_secs + build_secs + exec_secs + dl_secs,
            n_gen: 0,
            decode_secs: 0.0,
            n_cached: 0,
            ctx_full: false,
            natural_stop: false,
            grammar_stuck: false,
            n_chained: 0,
            decode_chain_allowed: None,
        },
    ))
}

/// Files the step's dispatches under [`Phase::Denoise`] while it lives, and leaves the backend in
/// [`Phase::Decode`], where the prefill before a denoise left it, however the step ends.
struct DenoisePhase<'a>(&'a dyn Backend);

impl<'a> DenoisePhase<'a> {
    fn enter(be: &'a dyn Backend) -> Self {
        be.op_phase(Phase::Denoise);
        Self(be)
    }
}

impl Drop for DenoisePhase<'_> {
    fn drop(&mut self) {
        self.0.op_phase(Phase::Decode);
    }
}

/// Where this call's self-conditioning runs and reads its input. `sc` is whether this step
/// self-conditions, which changes the graph only where the SC math runs in it.
#[derive(Clone, Copy)]
enum ScMode {
    /// On the host (a plain CPU run): the graph never holds it.
    Host,
    /// In the graph, from logits the host premultiplies by `temp_inv` and uploads (Metal).
    Uploaded { sc: bool },
    /// In the graph, from the session's ping-pong pair (`SeamKv::sc_ping`), which the LM head
    /// writes into (Vulkan, and an emulated CPU reference of a run that had it in its graph).
    /// The previous call's output is ALREADY resident in one of the pair
    /// (it is the very buffer that call downloaded from), so this call's softmax reads it
    /// directly, scaled by a bound `temp_inv`, instead of the host premultiplying and
    /// reuploading the whole `[cc, vocab]` array (docs/models/diffusion-gemma.md, and
    /// `dyn_sc_scale`'s doc on `build_graph`).
    Ping { sc: bool },
}

impl ScMode {
    /// The SC add and the canvas norm run in the graph.
    fn in_graph(self) -> bool {
        !matches!(self, Self::Host)
    }

    /// What `BuildArgs::gpu_sc` takes: `None` on the host, else whether the plan holds the SC
    /// subgraph.
    fn graph_sc(self) -> Option<bool> {
        match self {
            Self::Host => None,
            Self::Uploaded { sc } | Self::Ping { sc } => Some(sc),
        }
    }

    /// The plan holds the in-graph SC subgraph.
    fn plan_sc(self) -> bool {
        self.graph_sc() == Some(true)
    }

    /// The LM head writes into the ping pair, which also stands in for the plan's own logits
    /// buffers.
    fn use_ping(self) -> bool {
        matches!(self, Self::Ping { .. })
    }

    /// The graph reads the previous logits out of the ping pair.
    fn dyn_sc(self) -> bool {
        matches!(self, Self::Ping { sc: true })
    }
}

/// Whether a canvas step on `be` runs its norm and self-conditioning in the graph
/// ([`GraphShape::canvas_in_graph`](crate::seam::GraphShape::canvas_in_graph)).
pub(in crate::seam) fn canvas_in_graph(be: &dyn Backend) -> bool {
    sc_mode(be, false).in_graph()
}

fn sc_mode(be: &dyn Backend, sc: bool) -> ScMode {
    // An emulated reference of a run that built them into its graph builds Vulkan's graph. Its
    // ops are Metal's too: the two differ only in where the softmax's scale comes from.
    if be.asks_canvas_in_graph() {
        return ScMode::Ping { sc };
    }
    match be.name() {
        // In-graph self-conditioning (see docs/models/diffusion-gemma.md and the reference's
        // `dg_canvas_embed`).
        "vulkan" => ScMode::Ping { sc },
        // In-graph too: `Op::Softmax`'s wide kernel handles the [C, vocab] shape unmodified (a
        // plain grid-stride loop, no row/dim limit) and `sc_embT`'s `DType::F16` weight already
        // flows through Metal's ordinary non-quant `Op::Linear` path (`weight_buf`
        // dequant-caches it to f32: functionally correct, just not the dedicated native-f16 GEMV
        // a quant weight would get; see `weight_buf`'s VRAM-budget guard for the failure mode if
        // it doesn't fit). Metal keeps the host-premultiply path (unverified hardware).
        "metal" => ScMode::Uploaded { sc },
        // CPU keeps the host path (`diffusion_self_cond` + host weightless norm) in
        // `canvas_inputs`.
        _ => ScMode::Host,
    }
}

/// Make the ping pair and the `temp_inv` buffer ready for a `cc`-row canvas, where this call
/// uses them. `was_valid` records whether the read half of `sc_ping` held the immediately
/// preceding step's valid output on entry (before this step cleared `sc_ping_valid`).
fn prepare_sc_ping(
    cx: &mut DenoiseCtx<'_, '_, '_>,
    mode: ScMode,
    cc: usize,
    was_valid: bool,
) -> AResult<()> {
    if !mode.use_ping() {
        return Ok(());
    }
    let DenoiseCtx { be, c, ref req, .. } = *cx;
    let (sc_ping, sc_ping_write) = (&mut *cx.sc_ping, &*cx.sc_ping_write);
    let sc_temp_inv_buf = &mut *cx.sc_temp_inv_buf;
    let ping_bytes = cc * c.vocab * 4;
    // A canvas whose length changed has no previous step to self-condition on: the pair
    // holds the old canvas's logits, in the old canvas's layout. Supplied logits overwrite the
    // read slot after reallocation, so they do not depend on the old pair.
    if matches!(req.sc_logits, ScLogits::Kept(_))
        && sc_ping
            .as_ref()
            .is_some_and(|p| p[0].len_bytes() != ping_bytes)
    {
        return Err(anyhow!(
            "denoise: the canvas length changed to {cc} while self-conditioning reads the \
             previous step's logits"
        ));
    }
    // When `sc_ping` does not hold the previous step's valid output (first call ever, after a
    // failed step, or after a slot reset), `ScLogits::Kept` must carry full-length logits to
    // seed from rather than silently reading zeros or stale logits. `ScLogits::Supplied` always
    // uploads its own reference logits in `denoise_forward` and does not depend on `was_valid`.
    let need_seed = match req.sc_logits {
        ScLogits::Kept(seed) if !was_valid => {
            if seed.len() != cc * c.vocab {
                return Err(anyhow!(
                    "denoise: self-conditioning with kept logits requires a valid previous step \
                     or full-length seed logits (got {} != {cc}*{})",
                    seed.len(),
                    c.vocab
                ));
            }
            Some(seed)
        }
        _ => None,
    };
    let mut seeded = false;
    // The slot takes the pair and the `temp_inv` buffer only once both and the initial seed are
    // made: a slot holding some of them would skip the rest on its next call.
    crate::seam::sc::ensure_sc_ping(be, sc_ping, ping_bytes, |pair| {
        let temp_inv = match sc_temp_inv_buf {
            Some(_) => None,
            None => Some(
                be.alloc(4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
            ),
        };
        if let Some(seed) = need_seed {
            let read_idx = 1 - *sc_ping_write;
            be.upload(pair[read_idx].as_ref(), bytemuck::cast_slice(seed))
                .map_err(|e| anyhow!("{e}"))?;
            seeded = true;
        }
        if temp_inv.is_some() {
            *sc_temp_inv_buf = temp_inv;
        }
        Ok(())
    })?;
    if let Some(seed) = need_seed
        && !seeded
    {
        // `sc_ping` already existed (so `ensure_sc_ping` kept it) while `was_valid` was false:
        // seed the read slot explicitly so we never read zeros or stale logits from a failed step.
        let ping = sc_ping.as_ref().expect("ensured present above");
        let read_idx = 1 - *sc_ping_write;
        be.upload(ping[read_idx].as_ref(), bytemuck::cast_slice(seed))
            .map_err(|e| anyhow!("{e}"))?;
    }
    Ok(())
}

/// The host side of one step's graph inputs.
struct CanvasInputs<'a> {
    /// The dequantized embedding table the rows were gathered from.
    token_embd: &'a [f32],
    /// `[cc, n_embd]` canvas rows.
    hidden: Vec<f32>,
    /// The premultiplied previous logits of the in-graph path that uploads them.
    sc_logits: Option<Vec<f32>>,
}

/// Embed the canvas, and prepare or (on the host path) apply the self-conditioning.
fn canvas_inputs<'a>(cx: &mut DenoiseCtx<'a, '_, '_>, mode: ScMode) -> AResult<CanvasInputs<'a>> {
    let (gpu_sc, dyn_sc) = (mode.in_graph(), mode.dyn_sc());
    let DenoiseCtx {
        c,
        g,
        token_embd,
        ref req,
        ne,
        ..
    } = *cx;
    let self_cond_w = &mut *cx.self_cond_w;
    let canvas = req.canvas_tokens;
    let cc = canvas.len();
    // 1. Canvas embedding: e = embed(tok)·√n_embd. diffusion-gemma is always gemma-family, so
    // `embed_scale` is always √n_embd — computed locally (the "── drive ──" section of
    // `decode.rs` defines its own copy for the ordinary decode loop, which a denoise call never
    // reaches). On the gpu_sc path this is ALL of `hidden_host` — the SC add + weightless norm
    // run IN-GRAPH instead (see `build_graph`'s SC subgraph); on CPU
    // it's completed below on the host.
    let embed_scale = c.embed_scale();
    let mut hidden_host: Vec<f32> = Vec::with_capacity(cc * ne);
    let token_embd = token_embd.get()?; // host embed gather → materialize the table
    for &tok in canvas {
        let base = tok as usize * ne;
        hidden_host.extend(token_embd[base..base + ne].iter().map(|&x| x * embed_scale));
    }
    // Per-step host-premultiplied previous canvas logits for the Metal `gpu_sc` path — `Some`
    // only when `plan_sc && !dyn_sc` (populated below); returned so it outlives the
    // upload in `denoise_forward`. Vulkan's `dyn_sc` path never populates this — see
    // `ScMode::Ping`.
    let mut sc_logits_host: Option<Vec<f32>> = None;
    if let Some(sc_logits) = req.sc_logits.slice() {
        // On the Vulkan `dyn_sc` ping path with `ScLogits::Kept` the VALUES here are never read
        // (the previous step's raw logits are already GPU-resident in `sc_ping` — see
        // `ScMode::Ping`), so `sc_logits` may be a placeholder slice when the GPU reducer
        // produced the previous step's outcome. Enforce the exact shape whenever the slice is
        // actually read: on non-ping paths, or on the ping path with `ScLogits::Supplied`.
        let needs_shape = !dyn_sc || matches!(req.sc_logits, ScLogits::Supplied(_));
        if needs_shape && sc_logits.len() != cc * c.vocab {
            return Err(anyhow!(
                "denoise: sc_logits length {} != {cc}*{} (canvas rows * vocab)",
                sc_logits.len(),
                c.vocab
            ));
        }
        if gpu_sc {
            if !dyn_sc {
                // Premultiply by temp_inv on the HOST (one pass over cc*vocab floats,
                // threaded) so the in-graph `Op::Softmax`'s `scale` stays a CONSTANT 1.0
                // across steps whose temp_inv legitimately changes — see `sc_logits_in`'s doc
                // in `declare_inputs`. Metal only: Vulkan's `dyn_sc` path skips this entirely (the
                // previous step's RAW logits are already GPU-resident in `sc_ping` and the scale
                // rides `sc_temp_inv_buf` instead — see `denoise_forward`'s binds).
                use rayon::prelude::*;
                let mut scaled = vec![0f32; sc_logits.len()];
                scaled
                    .par_iter_mut()
                    .zip(sc_logits.par_iter())
                    .for_each(|(d, &s)| *d = s * req.temp_inv);
                sc_logits_host = Some(scaled);
            }
        } else {
            // The host path (CPU only). Dequantize the self-cond MLP weights ONCE per session,
            // not once per call: four `load_tensor_dequant`s every step are too slow.
            if self_cond_w.is_none() {
                let (pre_norm, _) = crate::load_tensor_dequant(g, "self_cond_pre_norm.weight")?;
                let (gate_w, _) = crate::load_tensor_dequant(g, "self_cond_gate.weight")?; // [nff, ne]
                let (up_w, _) = crate::load_tensor_dequant(g, "self_cond_up.weight")?; // [nff, ne]
                let (down_w, _) = crate::load_tensor_dequant(g, "self_cond_down.weight")?; // [ne, nff]

                // One-time f16 conversion of the embedding table (see `SelfCondWeights::emb16`).
                let mut emb16 = vec![0u16; token_embd.len()];
                {
                    use rayon::prelude::*;
                    emb16
                        .par_chunks_mut(1 << 16)
                        .zip(token_embd.par_chunks(1 << 16))
                        .for_each(|(dst, src)| {
                            for (d, &v) in dst.iter_mut().zip(src) {
                                *d = half::f16::from_f32(v).to_bits();
                            }
                        });
                }
                *self_cond_w = Some(std::sync::Arc::new(SelfCondWeights {
                    pre_norm,
                    gate_w,
                    up_w,
                    down_w,
                    emb16,
                }));
            }
            let scw = self_cond_w.as_ref().expect("just populated above");
            let sc_sig = diffusion_self_cond(scw, c, sc_logits, req.temp_inv, cc)?;
            for (h, s) in hidden_host.iter_mut().zip(sc_sig.iter()) {
                *h += s;
            }
        }
    }
    if !gpu_sc {
        // Host weightless canvas-embed norm (CPU only — the gpu_sc path applies this IN-GRAPH for
        // both the sc-on and no-sc plans, see `build_graph`).
        for row in hidden_host.chunks_mut(ne) {
            let ms: f32 = row.iter().map(|&x| x * x).sum::<f32>() / ne as f32;
            let inv = 1.0 / (ms + c.rms_eps).sqrt();
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
    Ok(CanvasInputs {
        token_embd,
        hidden: hidden_host,
        sc_logits: sc_logits_host,
    })
}

/// Build and compile the denoise graph of a `cc`-row canvas at the call's prompt length, and
/// allocate the buffers it keeps.
fn build_denoise_plan(
    cx: &DenoiseCtx<'_, '_, '_>,
    mode: ScMode,
    cc: usize,
) -> AResult<DenoiseCache> {
    let (plan_sc, use_ping, dyn_sc) = (mode.plan_sc(), mode.use_ping(), mode.dyn_sc());
    let DenoiseCtx {
        be,
        c,
        denoise_p: p,
        ne,
        build,
        ..
    } = *cx;
    // 2/3/4. Per-layer forward: the decoder-scalar / Canvas-mask denoise variant of
    // `build_graph`; 5. logits over ALL C rows (logits_rows = cc).
    let (dg, dh) = build_graph(
        build,
        BuildArgs {
            batch: cc,
            start_pos: p,
            logits_rows: cc,
            denoise: true,
            gpu_sc: mode.graph_sc(),
            dyn_sc_scale: dyn_sc,
            h_rows: 0,                  // diffusion-gemma denoise never taps hidden states
            gpu_argmax: false,          // denoise samples via the EB reducer, not Op::Argmax
            gpu_sample: false,          // same
            gpu_penalties: false,       // same
            copy_logits_to_host: false, // denoise binds sc_ping or direct Readback directly
            use_ids: false,             // the canvas rows are soft-embeds, not token ids
            replay_only: false,
            mtp_verify: false, // DG denoise is never an MTP-verify batch
            span: None,        // the whole model in one graph
            layer_taps: Vec::new(),
            shared_kv_tap: Vec::new(),
        },
    );
    let plan = be.compile(&dg).map_err(|e| anyhow!("{e}"))?;
    let hidden_buf = be
        .alloc(cc * ne * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let pos_buf = be
        .alloc(cc * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    // With the ping pair the output lives in the session-level `sc_ping` instead (see its doc)
    // — no per-plan logits_buf to allocate. Metal and a plain CPU run keep the per-plan buffer.
    let logits_buf = if use_ping {
        None
    } else {
        Some(
            be.alloc(cc * c.vocab * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?,
        )
    };
    let sc_logits_buf = if plan_sc && !dyn_sc {
        Some(
            be.alloc(cc * c.vocab * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    Ok(DenoiseCache {
        cc,
        p,
        sc: plan_sc,
        route: build.route_ask,
        plan,
        dh,
        hidden_buf,
        pos_buf,
        logits_buf,
        sc_logits_buf,
    })
}
