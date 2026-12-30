//! Multi-GPU expert parallelism: its binder and entry point.

use super::*;

// ══════════════════════════════════════════════════════════════════════════════════════════════
// Expert parallelism (MoE) — shard the experts across devices. See `infr_vulkan::ep`.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The `multi.expert_parallel` device list (`INFR_EXPERT_PARALLEL=Vulkan0,Vulkan1,…`), or `None`
/// when unset. Sibling of [`tensor_parallel_devices`], but its minimum is **1**, not 2 (a single
/// device is the identity, used only as the correctness reference) — the three minimums differ and
/// are preserved by the env layer.
pub fn expert_parallel_devices(ec: &EngineConfig) -> Option<&[usize]> {
    ec.multi.expert_parallel.as_deref()
}

fn is_expert_scale_bank(name: &str) -> bool {
    name.ends_with("ffn_gate_exps.scale")
        || name.ends_with("ffn_up_exps.scale")
        || name.ends_with("ffn_down_exps.scale")
        || name.ends_with("ffn_gate_up_exps.scale")
}

/// Per-expert bias tables (`gpt-oss`: `[n_ff_exp, n_expert]` / `[n_embd, n_expert]`), split by
/// expert alongside the expert banks so each rank indexes its local band `0..n_expert/W`. The
/// router bias (`ffn_gate_inp.bias`) is intentionally excluded: routing runs over the full
/// `n_expert` on every rank, so it stays replicated.
fn is_expert_bias_bank(name: &str) -> bool {
    name.ends_with("ffn_gate_exps.bias")
        || name.ends_with("ffn_up_exps.bias")
        || name.ends_with("ffn_down_exps.bias")
}

/// A device-aware [`BindWeight`] for Expert Parallelism: the stacked expert banks
/// (`ffn_{gate,up,down}_exps`), their per-expert `.scale` tables, and their per-expert `.bias`
/// tables are split by EXPERT — rank `r` of `world` gets the contiguous band `[r·E/W, (r+1)·E/W)`
/// (each per-expert slice is `nbytes/n_expert`, block-aligned, so a whole-band cut never splits a
/// quant block) and uploads ONLY that band; every other weight (router, router bias, attention,
/// attention sinks, norms, embeddings, the LM head) is REPLICATED to every rank. Each
/// slice/replica is padded to u32 alignment and uploaded to its rank's device, returned as an
/// `infr_vulkan::EpBuffer`.
pub fn expert_parallel_binder<'a>(
    ep: &'a infr_vulkan::ExpertParallelBackend,
    g: &'a Gguf,
    cfg: &'a Config,
) -> Box<BindWeight<'a>> {
    let world = ep.world();
    let n_expert = cfg.moe.as_ref().map_or(0, |m| m.n_expert).max(1);
    Box::new(move |name: &str, tb: WBytes, dt: DType, numel: usize| {
        if is_expert_bank(name) || is_expert_scale_bank(name) || is_expert_bias_bank(name) {
            // Split the bank by expert. The stacked bank is `n_expert` contiguous per-expert slices
            // (the arena kernels index `arena + expert·stride`), so band `[r·nl, (r+1)·nl)` is a
            // contiguous byte range and its per-expert element cap is `numel/n_expert`.
            let total = tb.len();
            if !total.is_multiple_of(n_expert) {
                return Err(anyhow!(
                    "ep: expert bank '{name}' {total} bytes not divisible by n_expert={n_expert}"
                ));
            }
            let stride_bytes = total / n_expert;
            if !n_expert.is_multiple_of(world) {
                return Err(anyhow!(
                    "ep: n_expert={n_expert} not divisible by world {world}"
                ));
            }
            let nl = n_expert / world;
            check_bda_element_cap(name, "per-expert slice", numel / n_expert)?;
            // Each rank uploads its own band of the bank, so the bytes are needed here.
            let tb = tb.materialize();
            let mut bufs = Vec::with_capacity(world);
            for r in 0..world {
                let start = r * nl * stride_bytes;
                let slice = &tb[start..start + nl * stride_bytes];
                let padded = infr_vulkan::linear::pad_to_u32_align(slice);
                let buf = ep
                    .rank(r)
                    .alloc_uninit(padded.len(), BufferUsage::Weights)
                    .map_err(|e| anyhow!("{e}"))?;
                ep.rank(r)
                    .upload(buf.as_ref(), &padded)
                    .map_err(|e| anyhow!("{e}"))?;
                bufs.push(buf);
            }
            Ok((infr_vulkan::EpBuffer::shard(bufs), dt))
        } else {
            // Replicated: the full padded tensor on every rank. Mirror the resident binder's
            // per-expert-slice / chunk-covered / whole-tensor element-cap policy for non-bank
            // weights (a replicated router is a whole tensor; lm_head/token_embd are
            // chunk-covered).
            if chunk_covered_dense_tensor(name) {
                // no whole-tensor cap (dispatch-chunked reads)
            } else {
                check_bda_element_cap(name, "tensor", numel)?;
            }
            if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
                check_bda_dense_chunk_cap(name, dt, in_f, out_f, &ep.rank(0).cfg().kernels.vulkan)?;
            }
            let bytes = tb.materialize();
            let padded = infr_vulkan::linear::pad_to_u32_align(&bytes);
            let mut bufs = Vec::with_capacity(world);
            for r in 0..world {
                let buf = ep
                    .rank(r)
                    .alloc_uninit(padded.len(), BufferUsage::Weights)
                    .map_err(|e| anyhow!("{e}"))?;
                ep.rank(r)
                    .upload(buf.as_ref(), &padded)
                    .map_err(|e| anyhow!("{e}"))?;
                bufs.push(buf);
            }
            Ok((infr_vulkan::EpBuffer::wrap(bufs), dt))
        }
    })
}

/// The architectures expert parallelism refuses, checked before any device is opened. Returns the
/// model's routed-expert config, which EP requires.
pub fn expert_parallel_guard(cfg: &Config) -> AResult<&crate::MoeConfig> {
    crate::seam::runner::refuse_unimplemented_arch_on(cfg, "expert_parallel")?;
    let Some(moe) = cfg.moe.as_ref() else {
        return Err(anyhow!(
            "INFR_EXPERT_PARALLEL needs a routed-expert (MoE) model — this is a dense model (use \
             INFR_TENSOR_PARALLEL or INFR_PIPELINE)"
        ));
    };
    if cfg.qwen35 {
        return Err(anyhow!(
            "INFR_EXPERT_PARALLEL does not yet support qwen35 (DeltaNet recurrent-state replication \
             is a separate slice)"
        ));
    }
    if cfg.shexp_ff > 0 {
        return Err(anyhow!(
            "INFR_EXPERT_PARALLEL v1 does not yet place a SHARED expert (qwen35moe / llama4 \
             MoeSharedExpertAdd) — only routed-only MoE (qwen3moe). Shared-expert placement is a \
             separate slice"
        ));
    }
    if cfg.n_embd_per_layer > 0 {
        return Err(anyhow!(
            "INFR_EXPERT_PARALLEL does not support gemma E2B per-layer embeddings"
        ));
    }
    if cfg.diffusion_gemma {
        return Err(anyhow!(
            "INFR_EXPERT_PARALLEL does not support diffusion-gemma"
        ));
    }
    Ok(moe)
}

/// Open a multi-GPU [`infr_vulkan::ExpertParallelBackend`] for `devices`, checking EP guards and
/// logging the expert band split. Shared by [`generate_moe_vulkan_ep`] and
/// [`crate::SeamModel::bench_vulkan_multi`].
pub fn open_ep_backend(
    devices: &[usize],
    cfg: &Config,
    ec: &EngineConfig,
) -> AResult<infr_vulkan::ExpertParallelBackend> {
    let moe = expert_parallel_guard(cfg)?;
    let backends = open_vulkan_devices(devices, ec)?;
    let names = backends
        .iter()
        .map(|b| {
            use infr_core::backend::Backend;
            b.capabilities().name
        })
        .collect::<Vec<_>>();
    // `multi.ep_p2p` (`INFR_EP_P2P`): P2P unless turned off.
    let use_p2p = ec.multi.ep_p2p;
    let ep = infr_vulkan::ExpertParallelBackend::new(backends, moe.n_expert, use_p2p)
        .map_err(|e| anyhow!("{e}"))?;
    let nl = ep.experts_per_device();
    tracing::info!(
        "expert-parallel: {}-way expert split ({} experts, {} used/token → {nl} experts/device):",
        devices.len(),
        moe.n_expert,
        moe.n_used,
    );
    for (di, &idx) in devices.iter().enumerate() {
        tracing::info!(
            "  Vulkan{idx} ({}): rank {di} — experts [{}..{}) ({nl} of {})",
            names[di],
            di * nl,
            (di + 1) * nl,
            moe.n_expert,
        );
    }
    Ok(ep)
}

/// Multi-GPU EXPERT-PARALLEL (MoE) generation — the model's experts are split across the `devices`
/// (rank `r` owns experts `[r·E/W, (r+1)·E/W)`), the router + attention + norms run replicated on
/// every rank, each rank computes only its band's experts, and one P2P all-reduce per MoE layer
/// combines the partial expert outputs. The output equals the single-device MoE to reduction-order
/// tolerance (token-identical greedy). qwen3moe (split gate/up, softmax, no shared expert) in v1.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn generate_moe_vulkan_ep(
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
    let ep = open_ep_backend(devices, cfg, ec)?;
    let bind = expert_parallel_binder(&ep, g, cfg);
    run_dense_oneshot(
        &ep, &*bind, g, cfg, ec, token_embd, ple, prompt, max_new, on_token,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ep_shards_per_expert_biases_and_replicates_router_bias_and_sinks() {
        for name in [
            "blk.0.ffn_gate_exps.bias",
            "blk.3.ffn_up_exps.bias",
            "blk.7.ffn_down_exps.bias",
        ] {
            assert!(
                is_expert_bias_bank(name),
                "{name} must be band-sharded across EP ranks"
            );
        }
        for name in [
            "blk.0.ffn_gate_inp.bias",
            "blk.0.attn_sinks.weight",
            "blk.0.attn_q.bias",
            "blk.0.attn_output.bias",
        ] {
            assert!(
                !is_expert_bias_bank(name),
                "{name} must stay replicated across EP ranks"
            );
        }
    }
}
