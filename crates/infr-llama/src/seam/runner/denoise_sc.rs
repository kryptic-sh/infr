//! The DiffusionGemma canvas step's self-conditioning mode and the one-time SC state a session
//! builds before its first step: the ping-pong logits pair and the `temp_inv` buffer, the
//! soft-embedding weight (`sc_embT`, or the experimental sparse gather table) and
//! [`prepare_denoise`].
use super::denoise::DenoiseCtx;
use crate::seam::TokenEmbd;
use crate::seam::sc::{
    ScLogits, ScSparseEmb, SelfCondWeights, build_sc_embt, build_sc_sparse_emb,
    device_session_start, resident_token_table,
};
use crate::{Config, EngineConfig};
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::tensor::DType;
use infr_gguf::Gguf;

/// Where this call's self-conditioning runs and reads its input. `sc` is whether this step
/// self-conditions, which changes the graph only where the SC math runs in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScMode {
    /// On the host (a plain CPU run): the graph never holds it.
    Host,
    /// In the graph, from the session's ping-pong pair (`SeamKv::sc_ping`), which the LM head
    /// writes into (Vulkan, Metal, and an emulated CPU reference of a run that had it in its
    /// graph). The previous call's output is ALREADY resident in one of the pair, so this call's
    /// softmax reads it directly, scaled by a bound `temp_inv`, instead of the host premultiplying
    /// and reuploading the whole `[cc, vocab]` array (docs/models/diffusion-gemma.md, and
    /// `dyn_sc_scale`'s doc on `build_graph`).
    Ping { sc: bool },
}

impl ScMode {
    /// The SC add and the canvas norm run in the graph.
    pub(super) fn in_graph(self) -> bool {
        !matches!(self, Self::Host)
    }

    /// What `BuildArgs::gpu_sc` takes: `None` on the host, else whether the plan holds the SC
    /// subgraph.
    pub(super) fn graph_sc(self) -> Option<bool> {
        match self {
            Self::Host => None,
            Self::Ping { sc } => Some(sc),
        }
    }

    /// The plan holds the in-graph SC subgraph.
    pub(super) fn plan_sc(self) -> bool {
        self.graph_sc() == Some(true)
    }

    /// The LM head writes into the ping pair, which also stands in for the plan's own logits
    /// buffers.
    pub(super) fn use_ping(self) -> bool {
        matches!(self, Self::Ping { .. })
    }

    /// The graph reads the previous logits out of the ping pair.
    pub(super) fn dyn_sc(self) -> bool {
        matches!(self, Self::Ping { sc: true })
    }
}

/// Whether a canvas step on `be` runs its norm and self-conditioning in the graph
/// ([`GraphShape::canvas_in_graph`](crate::seam::GraphShape::canvas_in_graph)).
pub(in crate::seam) fn canvas_in_graph(be: &dyn Backend) -> bool {
    sc_mode(be, false).in_graph()
}

pub(super) fn sc_mode(be: &dyn Backend, sc: bool) -> ScMode {
    sc_mode_for(be.name(), be.asks_canvas_in_graph(), sc)
}

pub(super) fn sc_mode_for(backend_name: &str, asks_canvas_in_graph: bool, sc: bool) -> ScMode {
    // An emulated reference of a run that built them into its graph builds the GPU ping graph.
    if asks_canvas_in_graph {
        return ScMode::Ping { sc };
    }
    match backend_name {
        // In-graph self-conditioning with GPU-resident ping-pong logits and dynamic `temp_inv`
        // scale buffer (see docs/models/diffusion-gemma.md and the reference's
        // `dg_canvas_embed`). Both Vulkan (`softmax.comp`) and Metal (`softmax_wide_f32`) support
        // `Op::Softmax::scale_buf`.
        "vulkan" | "metal" => ScMode::Ping { sc },
        // CPU keeps the host path (`diffusion_self_cond` + host weightless norm) in
        // `canvas_inputs`.
        _ => ScMode::Host,
    }
}

/// Make the ping pair and the `temp_inv` buffer ready for a `cc`-row canvas, where this call
/// uses them. `was_valid` records whether the read half of `sc_ping` held the immediately
/// preceding step's valid output on entry (before this step cleared `sc_ping_valid`).
pub(super) fn prepare_sc_ping(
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
        seeded = true;
    }
    if seeded {
        // Seeded logits carry no sampler statistics (the fused self-conditioning softmax reads the
        // previous step's row max and Z): forget any earlier step's, so a fused step refuses them.
        if let Some(b) = cx.eb_bufs.as_mut() {
            b.stats_temp_inv = None;
        }
    }
    Ok(())
}

/// [`build_sc_sparse_emb`], logging its size, the embedding-row norm and its build time.
pub(super) fn build_sc_sparse_emb_logged(
    be: &dyn Backend,
    token_embd: &[f32],
    ne: usize,
    vocab: usize,
) -> AResult<std::sync::Arc<ScSparseEmb>> {
    let t0 = std::time::Instant::now();
    let emb = build_sc_sparse_emb(be, token_embd, ne, vocab)?;
    tracing::info!(
        "[diffusion denoise] built the sparse SC embedding table ({:.0} MB, max row norm {:.4}) \
         in {:.2}s",
        (ne * vocab * 2) as f64 / 1e6,
        emb.row_norm_max,
        t0.elapsed().as_secs_f64()
    );
    Ok(std::sync::Arc::new(emb))
}

/// [`build_sc_embt`], logging its size, its path and build time.
pub(super) fn build_sc_embt_logged(
    be: &dyn Backend,
    device: Option<(&dyn Buffer, DType)>,
    token_embd: TokenEmbd<'_>,
    ne: usize,
    vocab: usize,
) -> AResult<std::sync::Arc<dyn Buffer>> {
    let t0 = std::time::Instant::now();
    let where_built = if device.is_some() {
        "on device"
    } else {
        "on host"
    };
    let embt = build_sc_embt(be, device, token_embd, ne, vocab)?;
    tracing::info!(
        "[diffusion denoise] built the SC soft-embedding weight ({:.0} MB) {where_built} in {:.3}s",
        (ne * vocab * 2) as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
    Ok(embt)
}

/// Build, ahead of the first denoise step, the per-session state that step would otherwise build
/// on first use: the model's host f32 `token_embd` table (every backend gathers canvas rows from
/// it, except the device session start), and the self-conditioning weights of `be`'s SC path —
/// the device soft-embedding weight (`SeamKv::sc_embt`, built from the resident quantized table
/// where `Backend::embed_transpose` accepts it, or `SeamKv::sc_sparse_emb` with the experimental
/// sparse knob on) where SC runs in the graph, the host MLP weights (`SeamKv::self_cond_w`) where
/// it runs on the host. What is already built is kept, so calling this twice, or after a denoise
/// step, builds nothing; the step's own lazy builds stay as the fallback for callers that never
/// prepare. Built from the same inputs by the same functions as the lazy path, so the output does
/// not depend on whether it ran.
pub(in crate::seam) fn prepare_denoise(
    be: &dyn Backend,
    c: &Config,
    ec: &EngineConfig,
    g: &Gguf,
    token_embd: TokenEmbd<'_>,
    kv: &mut crate::seam::SeamKv,
) -> AResult<()> {
    if !c.diffusion_gemma {
        return Err(anyhow!("denoise prepare: diffusion-gemma models only"));
    }
    let mode = sc_mode(be, true);
    if mode.plan_sc() {
        let table = resident_token_table(&kv.weights);
        let gpu_embed = super::setup::gpu_embed_active(c, ec, g, be.capabilities().embed_gather);
        let device_start = device_session_start(
            be,
            c,
            mode.in_graph(),
            ec.kernels.exp_sparse_sc,
            gpu_embed,
            table,
        );
        if ec.kernels.exp_sparse_sc {
            if kv.sc_sparse_emb.is_none() {
                kv.sc_sparse_emb = Some(build_sc_sparse_emb_logged(
                    be,
                    token_embd.get()?,
                    c.n_embd,
                    c.vocab,
                )?);
            }
        } else if kv.sc_embt.is_none() {
            let device = device_start.then_some(table).flatten();
            kv.sc_embt = Some(build_sc_embt_logged(
                be, device, token_embd, c.n_embd, c.vocab,
            )?);
        }
    } else if !mode.in_graph() && kv.self_cond_w.is_none() {
        kv.self_cond_w = Some(std::sync::Arc::new(SelfCondWeights::load(
            g,
            token_embd.get()?,
        )?));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ScMode, sc_mode, sc_mode_for};

    #[test]
    fn metal_and_vulkan_use_ping_self_conditioning() {
        for backend in ["metal", "vulkan"] {
            assert_eq!(
                sc_mode_for(backend, false, false),
                ScMode::Ping { sc: false }
            );
            assert_eq!(sc_mode_for(backend, false, true), ScMode::Ping { sc: true });
        }
        assert_eq!(sc_mode_for("cpu", false, true), ScMode::Host);
        assert_eq!(sc_mode_for("cpu", true, true), ScMode::Ping { sc: true });
        assert_eq!(sc_mode(&infr_cpu::CpuBackend::new(), true), ScMode::Host);
    }
}
