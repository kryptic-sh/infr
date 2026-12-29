//! Multi-GPU tensor parallelism: its binder and entry point.

use super::*;

// ══════════════════════════════════════════════════════════════════════════════════════════════
// Tensor parallelism (dense) — Megatron-style intra-op weight sharding. See `infr_vulkan::tp`.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The `multi.tensor_parallel` device list (`INFR_TENSOR_PARALLEL=Vulkan0,Vulkan1,…`), or `None`
/// when unset. Sibling of [`pipeline_devices`]; needs >=2 devices for a real split.
pub fn tensor_parallel_devices(ec: &EngineConfig) -> Option<&[usize]> {
    ec.multi.tensor_parallel.as_deref()
}

/// The tensor-parallel device role of a weight (by GGUF tensor name), plus its INNER dim `in_f`
/// (for the row-parallel byte stride). `None` = replicated (norms, biases, embeddings, the LM
/// head).
///
/// Column-parallel (sliced by output rows): q/k/v/gate/up. Row-parallel (sliced by input columns):
/// attn_output / ffn_down.
pub fn tp_weight_role(name: &str, cfg: &Config) -> Option<(infr_vulkan::TpRole, usize)> {
    let layer = name
        .strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|s| s.parse::<usize>().ok());
    let l = layer?;
    // Only a projection MATRIX is sharded. Its bias (qwen2's `attn_q.bias`) shares the projection
    // name, but it is a 1-D vector the column slicer cannot cut by rows; biases are replicated.
    // e.g. "attn_q" from "blk.3.attn_q.weight"
    let after = name.strip_suffix(".weight")?.rsplit('.').next()?;
    let ne = cfg.n_embd;
    let qrow = cfg.n_head * cfg.layer_head_dim(l);
    let nff = cfg.layer_n_ff(l);
    match after {
        "attn_q" | "attn_k" | "attn_v" => Some((infr_vulkan::TpRole::Column, ne)),
        "ffn_gate" | "ffn_up" => Some((infr_vulkan::TpRole::Column, ne)),
        "attn_output" => Some((infr_vulkan::TpRole::Row, qrow)),
        "ffn_down" => Some((infr_vulkan::TpRole::Row, nff)),
        _ => None, // attn_norm/ffn_norm/q_norm/k_norm/biases → replicated
    }
}

/// Refuse what the TP lowering has no route for, before any device opens, naming the model
/// feature instead of failing in the lowering:
///
/// - q/k/v projection biases. Each rank computes only its band of the column-sharded projection,
///   and there is no sharded `Op::AddBias` to add the matching band of a replicated bias (the
///   lowering refuses an elementwise op on a sharded tensor).
/// - An attention temperature. The lowering has no arm for `Op::AttnTemp`, which the graph holds
///   only past the temperature's floor scale, so a run would otherwise fail partway.
pub fn tp_guard(cfg: &Config) -> AResult<()> {
    if cfg.attn_temp_scale != 0.0 {
        return Err(anyhow!(
            "INFR_TENSOR_PARALLEL does not support an attention temperature \
             (attention.temperature_scale, e.g. Ministral 3): its lowering has no sharded \
             attention temperature — run this model on one device"
        ));
    }
    if cfg.qkv_bias {
        return Err(anyhow!(
            "INFR_TENSOR_PARALLEL does not support attention q/k/v projection biases \
             (attn_q/attn_k/attn_v.bias, e.g. qwen2): sharding their projections needs a sharded \
             bias add — run this model on one device or with INFR_PIPELINE"
        ));
    }
    Ok(())
}

/// Column slice: rank `r` of `world` takes the contiguous output-row band
/// `[r·out_f/W, (r+1)·out_f/W)` of a row-major `[out_f, in_f]` tensor. Quant-block-safe: blocks
/// tile along `in_f` (within a row), so a whole-row band never cuts a block.
fn tp_slice_column(
    bytes: &[u8],
    dt: DType,
    in_f: usize,
    r: usize,
    world: usize,
) -> AResult<Vec<u8>> {
    let (be, bb) = infr_gguf::block_layout(dt);
    if !in_f.is_multiple_of(be) {
        return Err(anyhow!(
            "tp column slice: in_f={in_f} not a multiple of block {be}"
        ));
    }
    let row_bytes = (in_f / be) * bb;
    if !bytes.len().is_multiple_of(row_bytes) {
        return Err(anyhow!(
            "tp column slice: {} bytes not a multiple of row {row_bytes}",
            bytes.len()
        ));
    }
    let out_f = bytes.len() / row_bytes;
    if !out_f.is_multiple_of(world) {
        return Err(anyhow!(
            "tp column slice: out_f={out_f} not divisible by world {world}"
        ));
    }
    let rows = out_f / world;
    let start = r * rows * row_bytes;
    Ok(bytes[start..start + rows * row_bytes].to_vec())
}

/// Row slice: rank `r` takes the input-column band `[r·in_f/W, (r+1)·in_f/W)` of every one of the
/// `out_f` rows and re-packs them contiguously into a `[out_f, in_f/W]` tensor. Needs `in_f/W`
/// block-aligned so each per-row band is a whole number of quant blocks.
fn tp_slice_row(bytes: &[u8], dt: DType, in_f: usize, r: usize, world: usize) -> AResult<Vec<u8>> {
    let (be, bb) = infr_gguf::block_layout(dt);
    if !in_f.is_multiple_of(be * world) {
        return Err(anyhow!(
            "tp row slice: in_f={in_f} not divisible by world·block ({world}·{be}) — the input-column \
             split must land on quant-block boundaries"
        ));
    }
    let row_bytes = (in_f / be) * bb;
    if !bytes.len().is_multiple_of(row_bytes) {
        return Err(anyhow!(
            "tp row slice: {} bytes not a multiple of row {row_bytes}",
            bytes.len()
        ));
    }
    let out_f = bytes.len() / row_bytes;
    let band_bytes = ((in_f / world) / be) * bb;
    let col_off = r * band_bytes;
    let mut out = Vec::with_capacity(out_f * band_bytes);
    for row in 0..out_f {
        let s = row * row_bytes + col_off;
        out.extend_from_slice(&bytes[s..s + band_bytes]);
    }
    Ok(out)
}

/// A device-aware [`BindWeight`] for tensor parallelism: q/k/v/gate/up are COLUMN-sliced (output
/// rows), attn_output/ffn_down are ROW-sliced (input columns) and each rank uploads only its slice;
/// norms/biases/embeddings/lm_head are REPLICATED to every rank. Each slice is padded to u32
/// alignment and uploaded to its rank's device, returned as an `infr_vulkan::TpBuffer` carrying the
/// device role the TP lowering reads.
fn tensor_parallel_binder<'a>(
    tp: &'a infr_vulkan::TensorParallelBackend,
    g: &'a Gguf,
    cfg: &'a Config,
) -> Box<BindWeight<'a>> {
    let world = tp.world();
    Box::new(move |name: &str, tb: WBytes, dt: DType, numel: usize| {
        // lm_head / embedding tables (issue #77) are read only by dispatch-chunked ops, so they may
        // legitimately exceed the u32 element cap — mirror the resident/EP binders and exempt them
        // (they are replicated below, never sharded, so the whole-tensor cap would wrongly reject a
        // large/quantized-vocab lm_head that runs fine single-device/EP).
        if !chunk_covered_dense_tensor(name) {
            check_bda_element_cap(name, "tensor", numel)?;
        }
        if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
            let (rank_in, rank_out) = match tp_weight_role(name, cfg) {
                Some((infr_vulkan::TpRole::Column, _)) => (in_f, out_f / world),
                Some((infr_vulkan::TpRole::Row, _)) => (in_f / world, out_f),
                _ => (in_f, out_f),
            };
            check_bda_dense_chunk_cap(
                name,
                dt,
                rank_in,
                rank_out,
                &tp.rank(0).cfg().kernels.vulkan,
            )?;
        }
        match tp_weight_role(name, cfg) {
            Some((role, in_f)) => {
                // Every rank's slice is cut from the whole tensor, so this binder needs the bytes
                // themselves — materialize once for all `world` cuts, not per rank.
                let tb = tb.materialize();
                let mut bufs = Vec::with_capacity(world);
                for r in 0..world {
                    let slice = match role {
                        infr_vulkan::TpRole::Column => tp_slice_column(&tb, dt, in_f, r, world)?,
                        infr_vulkan::TpRole::Row => tp_slice_row(&tb, dt, in_f, r, world)?,
                        infr_vulkan::TpRole::Replicated => tb.to_vec(),
                    };
                    let padded = infr_vulkan::linear::pad_to_u32_align(&slice);
                    let buf = tp
                        .rank(r)
                        .alloc_uninit(padded.len(), BufferUsage::Weights)
                        .map_err(|e| anyhow!("{e}"))?;
                    tp.rank(r)
                        .upload(buf.as_ref(), &padded)
                        .map_err(|e| anyhow!("{e}"))?;
                    bufs.push(buf);
                }
                Ok((infr_vulkan::TpBuffer::weight(role, bufs), dt))
            }
            None => {
                // Replicated: the full padded tensor on every rank.
                let bytes = tb.materialize();
                let padded = infr_vulkan::linear::pad_to_u32_align(&bytes);
                let mut bufs = Vec::with_capacity(world);
                for r in 0..world {
                    let buf = tp
                        .rank(r)
                        .alloc_uninit(padded.len(), BufferUsage::Weights)
                        .map_err(|e| anyhow!("{e}"))?;
                    tp.rank(r)
                        .upload(buf.as_ref(), &padded)
                        .map_err(|e| anyhow!("{e}"))?;
                    bufs.push(buf);
                }
                Ok((infr_vulkan::TpBuffer::replica(bufs), dt))
            }
        }
    })
}

/// Multi-GPU TENSOR-PARALLEL (dense) generation — each transformer layer's weight matrices are
/// SHARDED across the `devices` (column-parallel q/k/v/gate/up, row-parallel o/down), each device
/// computes its shard and the partials are all-reduced (P2P dma-buf) per attention + per FFN. The
/// output equals the single-device forward to reduction-order tolerance. Dense attention models
/// only.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn generate_dense_vulkan_tp(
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
    dense_multi_gpu_guard(cfg, "INFR_TENSOR_PARALLEL")?;
    tp_guard(cfg)?;
    crate::seam::runner::refuse_unimplemented_arch_on(cfg, "vulkan")?;
    let backends = open_vulkan_devices(devices, ec)?;
    let names = backends
        .iter()
        .map(|b| {
            use infr_core::backend::Backend;
            b.capabilities().name
        })
        .collect::<Vec<_>>();
    // `multi.tp_p2p` (`INFR_TP_P2P`): P2P unless turned off.
    let use_p2p = ec.multi.tp_p2p;
    let tp =
        infr_vulkan::TensorParallelBackend::new(backends, cfg.n_head, cfg.n_kv, cfg.n_ff, use_p2p)
            .map_err(|e| anyhow!("{e}"))?;
    tracing::info!(
        "tensor-parallel: {}-way weight split (n_head={}, n_kv={}, n_ff={}):",
        devices.len(),
        cfg.n_head,
        cfg.n_kv,
        cfg.n_ff
    );
    for (di, &idx) in devices.iter().enumerate() {
        tracing::info!(
            "  Vulkan{idx} ({}): rank {di} — {}/{} heads, {}/{} kv-heads, {}/{} ffn per matrix",
            names[di],
            cfg.n_head / devices.len(),
            cfg.n_head,
            cfg.n_kv / devices.len(),
            cfg.n_kv,
            cfg.n_ff / devices.len(),
            cfg.n_ff,
        );
    }
    let bind = tensor_parallel_binder(&tp, g, cfg);
    run_dense_oneshot(
        &tp, &*bind, g, cfg, ec, token_embd, ple, prompt, max_new, on_token,
    )
}
