//! Multi-GPU pipeline (layer split): its binder and entry point.

use super::*;

/// The `multi.pipeline` device list (`INFR_PIPELINE=Vulkan0,Vulkan1,…`), or `None` for
/// single-device. Needs >=2 devices for a layer split; garbage or too-few errors LOUDLY at
/// `Config::load`, in `infr_core::config::parse_device_spec`.
pub fn pipeline_devices(ec: &EngineConfig) -> Option<&[usize]> {
    ec.multi.pipeline.as_deref()
}

/// A device-aware [`BindWeight`] for the multi-GPU pipeline: each weight is placed on the device
/// [`PipelineBackend::device_for_weight`] chooses (by tensor name — `blk.{l}.*` → layer `l`'s
/// device, `output*`/`token_embd` → last device) and wrapped in a single-device
/// [`infr_vulkan::PipelineBuffer`] so the executor can pin its readers to that device. Dense
/// resident weights only (pipeline v1 is dense-attention; the MoE-paged / dense-streamed placement
/// tiers of [`vulkan_moe_binder`] are out of scope).
pub fn pipeline_binder<'a>(
    pb: &'a infr_vulkan::PipelineBackend,
    g: &'a Gguf,
    cfg: &'a Config,
) -> Box<BindWeight<'a>> {
    Box::new(move |name: &str, tb: WBytes, dt: DType, numel: usize| {
        // lm_head / embedding tables (issue #77) are read only by dispatch-chunked ops, so they may
        // legitimately exceed the u32 element cap — mirror the resident/EP binders and exempt them
        // (a large/quantized-vocab lm_head must not hard-reject a model that runs
        // single-device/EP).
        if !chunk_covered_dense_tensor(name) {
            check_bda_element_cap(name, "tensor", numel)?;
        }
        let d = pb.device_for_weight(name);
        if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
            check_bda_dense_chunk_cap(name, dt, in_f, out_f, &pb.backend(d).cfg().kernels.vulkan)?;
        }
        let bytes = tb.materialize();
        let padded = infr_vulkan::linear::pad_to_u32_align(&bytes);
        let buf = pb
            .backend(d)
            .alloc_uninit(padded.len(), BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        pb.backend(d)
            .upload(buf.as_ref(), &padded)
            .map_err(|e| anyhow!("{e}"))?;
        Ok((infr_vulkan::PipelineBuffer::single(d, buf), dt))
    })
}

/// Open a multi-GPU [`infr_vulkan::PipelineBackend`] for `devices`, checking dense-model guards
/// and logging the balanced layer split. Shared by [`generate_dense_vulkan_pipeline`] and
/// [`crate::SeamModel::bench_vulkan_multi`].
pub fn open_pipeline_backend(
    devices: &[usize],
    cfg: &Config,
    ec: &EngineConfig,
) -> AResult<infr_vulkan::PipelineBackend> {
    dense_multi_gpu_guard(cfg, "INFR_PIPELINE")?;
    crate::seam::runner::refuse_unimplemented_arch_on(cfg, "vulkan")?;
    let backends = open_vulkan_devices(devices, ec)?;
    let layer_map = infr_vulkan::PipelineBackend::balanced_layer_map(cfg.n_layer, backends.len());
    // Placement report: how many layers landed on each physical device.
    let names = backends
        .iter()
        .map(|b| {
            use infr_core::backend::Backend;
            b.capabilities().name
        })
        .collect::<Vec<_>>();
    // `multi.pipeline_p2p` (`INFR_PIPELINE_P2P`): P2P unless turned off.
    let use_p2p = ec.multi.pipeline_p2p;
    let pb = infr_vulkan::PipelineBackend::new(backends, layer_map.clone(), use_p2p)
        .map_err(|e| anyhow!("{e}"))?;
    tracing::info!(
        "pipeline: {}-way layer split of {} layers:",
        devices.len(),
        cfg.n_layer
    );
    for (di, &idx) in devices.iter().enumerate() {
        let lo = layer_map.iter().position(|&d| d == di);
        let hi = layer_map.iter().rposition(|&d| d == di);
        let count = layer_map.iter().filter(|&&d| d == di).count();
        match (lo, hi) {
            (Some(lo), Some(hi)) => tracing::info!(
                "  Vulkan{idx} ({}): layers [{lo}..={hi}] ({count} layers){}",
                names[di],
                if di + 1 < devices.len() {
                    ""
                } else {
                    " + final norm + lm_head"
                }
            ),
            _ => tracing::info!("  Vulkan{idx} ({}): (no layers)", names[di]),
        }
    }
    Ok(pb)
}

/// Multi-GPU PIPELINE (layer-split) dense generation — the layers of ONE model are split across
/// the `devices` (a physical index list, e.g. `[0, 1]`), each layer's weights + KV resident on its
/// device, the residual hidden state handed across at the split (P2P dma-buf when available, else
/// host-bounce). The forward is BIT-IDENTICAL to the same model run single-device (identical ops +
/// per-device kernels; only the boundary residual crosses via a value-preserving copy).
///
/// Dense attention models only (Qwen3/Llama/Gemma-dense); MoE / qwen35 DeltaNet / gemma E2B / the
/// paged + streamed weight tiers are rejected with a clear message (they need per-layer placement
/// work beyond this slice). Runs one-shot (a single conversation, no slot pool).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn generate_dense_vulkan_pipeline(
    devices: &[usize],
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
) -> AResult<(Vec<u32>, GenStats)> {
    let pb = open_pipeline_backend(devices, cfg, ec)?;
    let bind = pipeline_binder(&pb, g, cfg);
    run_dense_oneshot(
        &pb, &*bind, g, cfg, ec, token_embd, ple, prompt, max_new, on_token,
    )
}
