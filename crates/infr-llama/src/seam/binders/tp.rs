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
/// Column-parallel (sliced by output rows): q/k/v/attn_sinks/gate/up. Row-parallel (sliced by
/// input columns): attn_output / ffn_down.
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
        "attn_q" | "attn_k" | "attn_v" | "attn_qkv" => Some((infr_vulkan::TpRole::Column, ne)),
        "attn_sinks" => Some((infr_vulkan::TpRole::Column, 1)),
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
pub fn tp_guard(cfg: &Config) -> AResult<()> {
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

/// Column slice of a fused multi-part weight (`[A || B || ...]` stacked along output rows): rank
/// `r` of `world` takes `[A_r || B_r || ...]` by column-slicing EACH component independently and
/// concatenating the rank's slices. Refuses cleanly if any component's row count is not divisible
/// by `world`.
fn tp_slice_column_parts(
    parts: &[&[u8]],
    dt: DType,
    in_f: usize,
    r: usize,
    world: usize,
) -> AResult<Vec<u8>> {
    if parts.is_empty() {
        return Err(anyhow!("tp column slice: empty fused weight"));
    }
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(total / world);
    for part in parts {
        let slice = tp_slice_column(part, dt, in_f, r, world)?;
        out.extend_from_slice(&slice);
    }
    Ok(out)
}

/// For a flat buffer (`WBytes::Mmap` or `WBytes::Owned`) that carries a fused QKV or fused Gate+Up
/// weight (on-disk `attn_qkv.weight`, or a fused group rewritten at load by NEOX permute /
/// dequant), return the component row counts `[qrow, kvrow, kvrow]` or `[nff, nff]`. Returns
/// `Ok(None)` for an unfused single projection.
fn fused_flat_component_rows(
    name: &str,
    cfg: &Config,
    out_f: usize,
) -> AResult<Option<Vec<usize>>> {
    let Some(l) = name
        .strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|s| s.parse::<usize>().ok())
    else {
        return Ok(None);
    };
    let Some(after) = name
        .strip_suffix(".weight")
        .and_then(|s| s.rsplit('.').next())
    else {
        return Ok(None);
    };
    let hd = cfg.layer_head_dim(l);
    let qrow = cfg.layer_n_head(l) * hd;
    let kvrow = cfg.layer_n_kv(l) * hd;
    let nff = cfg.layer_n_ff(l);
    match after {
        "attn_qkv" => {
            let expected = qrow + 2 * kvrow;
            if out_f != expected {
                return Err(anyhow!(
                    "tp column slice: {name} has out_f={out_f}, expected fused qkv rows {expected} \
                     ({qrow} + 2*{kvrow})"
                ));
            }
            Ok(Some(vec![qrow, kvrow, kvrow]))
        }
        "attn_q" if !cfg.attn_out_gate && out_f == qrow + 2 * kvrow => {
            Ok(Some(vec![qrow, kvrow, kvrow]))
        }
        "ffn_gate" if out_f == 2 * nff => Ok(Some(vec![nff, nff])),
        _ => Ok(None),
    }
}

/// Column-slice `tb` for rank `r` of `world`. A fused `WBytes::Concat` is sliced per component
/// without materializing the full concatenated buffer; a flat fused buffer is split at its
/// component row boundaries first so each component is still sliced independently.
fn tp_slice_column_wbytes(
    name: &str,
    tb: &WBytes,
    dt: DType,
    in_f: usize,
    cfg: &Config,
    r: usize,
    world: usize,
) -> AResult<Vec<u8>> {
    match tb {
        WBytes::Concat(parts) => {
            let slices: Vec<&[u8]> = parts.iter().map(|p| p.as_ref()).collect();
            tp_slice_column_parts(&slices, dt, in_f, r, world)
        }
        WBytes::Mmap(bytes) => tp_slice_column_flat(name, bytes.as_ref(), dt, in_f, cfg, r, world),
        WBytes::Owned(bytes) => {
            tp_slice_column_flat(name, bytes.as_slice(), dt, in_f, cfg, r, world)
        }
    }
}

fn tp_slice_column_flat(
    name: &str,
    bytes: &[u8],
    dt: DType,
    in_f: usize,
    cfg: &Config,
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
    if let Some(comp_rows) = fused_flat_component_rows(name, cfg, out_f)? {
        let mut parts = Vec::with_capacity(comp_rows.len());
        let mut off = 0usize;
        for rows in comp_rows {
            let len = rows * row_bytes;
            parts.push(&bytes[off..off + len]);
            off += len;
        }
        debug_assert_eq!(off, bytes.len());
        return tp_slice_column_parts(&parts, dt, in_f, r, world);
    }
    tp_slice_column(bytes, dt, in_f, r, world)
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

/// A device-aware [`BindWeight`] for tensor parallelism: q/k/v/attn_sinks/gate/up are
/// COLUMN-sliced (output rows / heads), attn_output/ffn_down are ROW-sliced (input columns) and
/// each rank uploads only its slice; norms/biases/embeddings/lm_head are REPLICATED to every rank.
/// Each slice is padded to u32 alignment and uploaded to its rank's device, returned as an
/// `infr_vulkan::TpBuffer` carrying the device role the TP lowering reads.
pub fn tensor_parallel_binder<'a>(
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
                // Row-parallel / replicated weights need a contiguous slice; column-parallel
                // slices `WBytes::Concat` per component without materializing the full buffer.
                let materialized = (role != infr_vulkan::TpRole::Column).then(|| tb.materialize());
                let mut bufs = Vec::with_capacity(world);
                for r in 0..world {
                    let slice = match role {
                        infr_vulkan::TpRole::Column => {
                            tp_slice_column_wbytes(name, &tb, dt, in_f, cfg, r, world)?
                        }
                        infr_vulkan::TpRole::Row => tp_slice_row(
                            materialized.as_deref().expect("materialized for Row"),
                            dt,
                            in_f,
                            r,
                            world,
                        )?,
                        infr_vulkan::TpRole::Replicated => materialized
                            .as_deref()
                            .expect("materialized for Replicated")
                            .to_vec(),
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

/// Open a multi-GPU [`infr_vulkan::TensorParallelBackend`] for `devices`, checking dense-model
/// and TP guards and logging the rank split. Shared by [`generate_dense_vulkan_tp`] and
/// [`crate::SeamModel::bench_vulkan_multi`].
pub fn open_tp_backend(
    devices: &[usize],
    cfg: &Config,
    ec: &EngineConfig,
) -> AResult<infr_vulkan::TensorParallelBackend> {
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
    Ok(tp)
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
    let tp = open_tp_backend(devices, cfg, ec)?;
    let bind = tensor_parallel_binder(&tp, g, cfg);
    run_dense_oneshot(
        &tp, &*bind, g, cfg, ec, token_embd, ple, prompt, max_new, on_token,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};

    fn test_cfg(ne: usize, n_head: usize, n_kv: usize, head_dim: usize, n_ff: usize) -> Config {
        Config {
            n_embd: ne,
            n_head,
            n_kv,
            head_dim,
            n_ff,
            n_layer: 1,
            ..Default::default()
        }
    }

    fn rows_f32_vals(rows: &[f32], in_f: usize) -> Vec<f32> {
        rows.iter()
            .flat_map(|&tag| std::iter::repeat_n(tag, in_f))
            .collect()
    }

    fn rows_f32(rows: &[f32], in_f: usize) -> Vec<u8> {
        rows_f32_vals(rows, in_f)
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    }

    #[test]
    fn concat_qkv_column_sharding_slices_each_component_independently() {
        let ne = 4usize;
        // 4 Q rows (tags 1..=4), 2 K rows (tags 11..=12), 2 V rows (tags 21..=22)
        let q_rows = [1.0, 2.0, 3.0, 4.0];
        let k_rows = [11.0, 12.0];
        let v_rows = [21.0, 22.0];
        let q_bytes = rows_f32(&q_rows, ne);
        let k_bytes = rows_f32(&k_rows, ne);
        let v_bytes = rows_f32(&v_rows, ne);

        let fixture = TempGguf::write(
            "tp-concat-qkv",
            &SyntheticModel {
                meta: vec![],
                tensors: vec![
                    TensorSpec::new(
                        "blk.0.attn_q.weight",
                        vec![ne, 4],
                        Fill::Exact(rows_f32_vals(&q_rows, ne)),
                    ),
                    TensorSpec::new(
                        "blk.0.attn_k.weight",
                        vec![ne, 2],
                        Fill::Exact(rows_f32_vals(&k_rows, ne)),
                    ),
                    TensorSpec::new(
                        "blk.0.attn_v.weight",
                        vec![ne, 2],
                        Fill::Exact(rows_f32_vals(&v_rows, ne)),
                    ),
                ],
            },
        );
        let g = Gguf::open(fixture.path()).expect("open fixture");
        let tb = WBytes::Concat(vec![
            g.tensor_bytes_arc("blk.0.attn_q.weight").expect("q"),
            g.tensor_bytes_arc("blk.0.attn_k.weight").expect("k"),
            g.tensor_bytes_arc("blk.0.attn_v.weight").expect("v"),
        ]);
        let cfg = test_cfg(ne, 2, 1, 2, 4);

        let r0 = tp_slice_column_wbytes("blk.0.attn_q.weight", &tb, DType::F32, ne, &cfg, 0, 2)
            .expect("rank 0");
        let r1 = tp_slice_column_wbytes("blk.0.attn_q.weight", &tb, DType::F32, ne, &cfg, 1, 2)
            .expect("rank 1");

        // Rank 0 must get [q_0 || k_0 || v_0] = rows [1, 2, 11, 21]
        // Rank 1 must get [q_1 || k_1 || v_1] = rows [3, 4, 12, 22]
        let want_r0 = rows_f32(&[1.0, 2.0, 11.0, 21.0], ne);
        let want_r1 = rows_f32(&[3.0, 4.0, 12.0, 22.0], ne);
        assert_eq!(r0, want_r0);
        assert_eq!(r1, want_r1);

        // Explicitly verify this is NOT a naive flat split of [q || k || v] (which would give
        // rank 0 all of Q [1, 2, 3, 4] and rank 1 all of K+V [11, 12, 21, 22]).
        assert_ne!(r0, q_bytes);
        let mut kv_bytes = k_bytes.clone();
        kv_bytes.extend_from_slice(&v_bytes);
        assert_ne!(r1, kv_bytes);

        // Flat owned/on-disk fused QKV (`attn_qkv.weight` and permuted fused `attn_q.weight`)
        // must produce the exact same per-component slices.
        let mut flat = q_bytes;
        flat.extend_from_slice(&k_bytes);
        flat.extend_from_slice(&v_bytes);
        for name in ["blk.0.attn_qkv.weight", "blk.0.attn_q.weight"] {
            assert_eq!(
                tp_weight_role(name, &cfg),
                Some((infr_vulkan::TpRole::Column, ne))
            );
            let owned = WBytes::Owned(flat.clone());
            assert_eq!(
                tp_slice_column_wbytes(name, &owned, DType::F32, ne, &cfg, 0, 2).expect("r0"),
                want_r0,
                "{name} r0"
            );
            assert_eq!(
                tp_slice_column_wbytes(name, &owned, DType::F32, ne, &cfg, 1, 2).expect("r1"),
                want_r1,
                "{name} r1"
            );
        }
    }

    #[test]
    fn concat_gate_up_column_sharding_slices_each_component_independently() {
        let ne = 4usize;
        let gate_rows = [1.0, 2.0, 3.0, 4.0];
        let up_rows = [10.0, 20.0, 30.0, 40.0];
        let gate_bytes = rows_f32(&gate_rows, ne);
        let up_bytes = rows_f32(&up_rows, ne);

        let fixture = TempGguf::write(
            "tp-concat-gu",
            &SyntheticModel {
                meta: vec![],
                tensors: vec![
                    TensorSpec::new(
                        "blk.0.ffn_gate.weight",
                        vec![ne, 4],
                        Fill::Exact(rows_f32_vals(&gate_rows, ne)),
                    ),
                    TensorSpec::new(
                        "blk.0.ffn_up.weight",
                        vec![ne, 4],
                        Fill::Exact(rows_f32_vals(&up_rows, ne)),
                    ),
                ],
            },
        );
        let g = Gguf::open(fixture.path()).expect("open fixture");
        let tb = WBytes::Concat(vec![
            g.tensor_bytes_arc("blk.0.ffn_gate.weight").expect("gate"),
            g.tensor_bytes_arc("blk.0.ffn_up.weight").expect("up"),
        ]);
        let cfg = test_cfg(ne, 2, 2, 2, 4);

        let r0 = tp_slice_column_wbytes("blk.0.ffn_gate.weight", &tb, DType::F32, ne, &cfg, 0, 2)
            .expect("rank 0");
        let r1 = tp_slice_column_wbytes("blk.0.ffn_gate.weight", &tb, DType::F32, ne, &cfg, 1, 2)
            .expect("rank 1");

        // Rank 0 gets [gate_0 || up_0], rank 1 gets [gate_1 || up_1].
        let want_r0 = rows_f32(&[1.0, 2.0, 10.0, 20.0], ne);
        let want_r1 = rows_f32(&[3.0, 4.0, 30.0, 40.0], ne);
        assert_eq!(r0, want_r0);
        assert_eq!(r1, want_r1);
        assert_ne!(r0, gate_bytes);
        assert_ne!(r1, up_bytes);
    }

    #[test]
    fn concat_column_sharding_refuses_component_rows_not_divisible_by_world() {
        let ne = 4usize;
        // Total rows = 4 + 3 + 3 = 10 (divisible by 2), but K and V have 3 rows each (not
        // divisible by 2) — must be refused cleanly.
        let q = rows_f32(&[1.0, 2.0, 3.0, 4.0], ne);
        let k = rows_f32(&[11.0, 12.0, 13.0], ne);
        let v = rows_f32(&[21.0, 22.0, 23.0], ne);
        let err = tp_slice_column_parts(&[&q, &k, &v], DType::F32, ne, 0, 2)
            .expect_err("component with 3 rows must be refused for world=2");
        let msg = err.to_string();
        assert!(msg.contains("out_f=3"), "unexpected error: {msg}");
        assert!(
            msg.contains("not divisible by world 2"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn attn_sinks_column_sharding_splits_heads_across_ranks() {
        let cfg = test_cfg(8, 4, 2, 2, 16);
        assert_eq!(
            tp_weight_role("blk.0.attn_sinks.weight", &cfg),
            Some((infr_vulkan::TpRole::Column, 1))
        );
        let sinks = [1.5f32, -2.0, 3.25, 0.5];
        let bytes: Vec<u8> = sinks.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tb = WBytes::Owned(bytes);

        let r0 = tp_slice_column_wbytes("blk.0.attn_sinks.weight", &tb, DType::F32, 1, &cfg, 0, 2)
            .expect("rank 0 sinks");
        let r1 = tp_slice_column_wbytes("blk.0.attn_sinks.weight", &tb, DType::F32, 1, &cfg, 1, 2)
            .expect("rank 1 sinks");
        let want_r0: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let want_r1: Vec<u8> = [3.25f32, 0.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(r0, want_r0);
        assert_eq!(r1, want_r1);
    }
}
