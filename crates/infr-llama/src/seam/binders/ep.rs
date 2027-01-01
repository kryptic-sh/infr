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
/// expert alongside the expert banks so each rank indexes its local band `0..count`. The router
/// bias (`ffn_gate_inp.bias`) is intentionally excluded: routing runs over the full `n_expert` on
/// every rank, so it stays replicated.
fn is_expert_bias_bank(name: &str) -> bool {
    name.ends_with("ffn_gate_exps.bias")
        || name.ends_with("ffn_up_exps.bias")
        || name.ends_with("ffn_down_exps.bias")
}

/// Weights read by `Op::MoeFfn` on every rank (including MoE-only offload ranks in primary-offload
/// mode) to run replicated global top-k routing over all `n_expert` experts.
fn is_router_weight(name: &str) -> bool {
    name.ends_with("ffn_gate_inp.weight")
        || name.ends_with("ffn_gate_inp.bias")
        || name.ends_with("exp_probs_b.bias")
        || name.ends_with(".exp_probs_b")
        || name == "exp_probs_b"
        || name.ends_with("exp_probs_b_vl.bias")
}

/// Maximum compute-unit count at which an integrated MoE offload rank triggers a low-CU guardrail
/// warning (`1..=4` CUs: small display iGPUs where CPU AVX-512/VNNI paged offload may outperform
/// DDR5 iGPU compute; `0` means unreported and does not warn).
const LOW_CU_OFFLOAD_THRESHOLD: u32 = 4;

/// Whether `open_ep_backend` should automatically enable primary-offload mode:
/// `expert_parallel_split == Auto`, at least 2 devices, rank 0 is discrete, and ranks `1..` are
/// integrated (UMA iGPU).
fn should_auto_primary_offload(
    split: &infr_core::config::ExpertParallelSplit,
    is_discrete: &[bool],
) -> bool {
    matches!(split, infr_core::config::ExpertParallelSplit::Auto)
        && is_discrete.len() >= 2
        && is_discrete[0]
        && is_discrete[1..].iter().all(|&d| !d)
}

/// Return a warning message when primary-offload EP targets any integrated offload rank (`1..`)
/// whose reported compute units are in `1..=LOW_CU_OFFLOAD_THRESHOLD`. Non-primary-offload
/// (symmetric) EP, discrete offload ranks, `compute_units == 0` (unreported), and GPUs with
/// `> LOW_CU_OFFLOAD_THRESHOLD` CUs return `None`.
fn low_cu_offload_warning(primary_offload: bool, ranks: &[(&str, u32, bool)]) -> Option<String> {
    if !primary_offload || ranks.len() < 2 {
        return None;
    }
    let low: Vec<(&str, u32)> = ranks[1..]
        .iter()
        .filter_map(|&(name, cu, integrated)| {
            (integrated && cu > 0 && cu <= LOW_CU_OFFLOAD_THRESHOLD).then_some((name, cu))
        })
        .collect();
    if low.is_empty() {
        return None;
    }
    let list = low
        .iter()
        .map(|(name, cu)| format!("{name} ({cu} CU{})", if *cu == 1 { "" } else { "s" }))
        .collect::<Vec<_>>()
        .join(", ");
    let (noun, verb) = if low.len() == 1 {
        ("GPU", "has")
    } else {
        ("GPUs", "have")
    };
    Some(format!(
        "expert-parallel [primary-offload]: offload {noun} {list} {verb} <= \
         {LOW_CU_OFFLOAD_THRESHOLD} compute units; CPU AVX-512/VNNI paged offload may be faster \
         on DDR5 (honoring explicit configuration)"
    ))
}

/// Compute the per-rank byte ranges `[start * stride .. (start + count) * stride)` for a stacked
/// expert weight, `.scale`, or `.bias` bank across `bands`.
fn expert_band_byte_ranges(
    total_bytes: usize,
    n_expert: usize,
    bands: &[(usize, usize)],
    name: &str,
) -> AResult<Vec<std::ops::Range<usize>>> {
    if n_expert == 0 {
        return Err(anyhow!("ep: n_expert must be >= 1 for '{name}'"));
    }
    if !total_bytes.is_multiple_of(n_expert) {
        return Err(anyhow!(
            "ep: expert bank '{name}' {total_bytes} bytes not divisible by n_expert={n_expert}"
        ));
    }
    let total_covered =
        infr_vulkan::validate_ep_bands(bands, bands.len()).map_err(|e| anyhow!("{e}"))?;
    if total_covered != n_expert {
        return Err(anyhow!(
            "ep: band total {total_covered} does not match n_expert={n_expert} for '{name}'"
        ));
    }
    let stride_bytes = total_bytes / n_expert;
    Ok(bands
        .iter()
        .map(|&(start, count)| (start * stride_bytes)..((start + count) * stride_bytes))
        .collect())
}

/// Convert explicit per-rank counts into contiguous `(start, count)` bands covering `0..sum`.
fn counts_to_bands(counts: &[usize]) -> Vec<(usize, usize)> {
    let mut bands = Vec::with_capacity(counts.len());
    let mut start = 0usize;
    for &count in counts {
        bands.push((start, count));
        start += count;
    }
    bands
}

/// Apportion `total` experts across `weights.len()` ranks proportionally to `weights`,
/// guaranteeing every rank receives at least 1 expert (requires `total >= weights.len()` and
/// `!weights.is_empty()`).
fn distribute_proportionally(total: usize, weights: &[u64]) -> Vec<usize> {
    let n = weights.len();
    debug_assert!(n > 0 && total >= n);
    let eff: Vec<u64> = if weights.iter().all(|&w| w == 0) {
        vec![1u64; n]
    } else {
        weights.to_vec()
    };
    let sum_w: u128 = eff.iter().map(|&w| u128::from(w)).sum();
    let mut counts = vec![0usize; n];
    let mut rems: Vec<(u128, usize)> = Vec::with_capacity(n);
    let mut assigned = 0usize;
    for (i, &w) in eff.iter().enumerate() {
        let num = (total as u128) * u128::from(w);
        let q = (num / sum_w) as usize;
        let r = num % sum_w;
        counts[i] = q;
        assigned += q;
        rems.push((r, i));
    }
    // Largest-remainder tie-break favors lower rank indices.
    rems.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &(_, idx) in rems.iter().take(total - assigned) {
        counts[idx] += 1;
    }
    // Enforce >= 1 expert per rank by borrowing from the rank with the largest allocation.
    for i in 0..n {
        if counts[i] == 0 {
            let donor = counts
                .iter()
                .enumerate()
                .max_by(|(ai, ac), (bi, bc)| ac.cmp(bc).then_with(|| bi.cmp(ai)))
                .map(|(idx, _)| idx)
                .expect("total >= n guarantees a donor with count > 1");
            counts[donor] -= 1;
            counts[i] = 1;
        }
    }
    counts
}

/// Pure planner for `multi.expert_parallel_split = "auto"`:
/// - On heterogeneous worlds (discrete + integrated GPUs), fills discrete GPU(s) first up to each
///   device's usable headroom (`free_vram_bytes[r].saturating_sub(dense_and_kv_bytes) /
///   per_expert_bytes`). When the discrete ranks' combined headroom covers every expert, the whole
///   `n_expert` is split proportionally across the discrete ranks and every integrated rank gets a
///   `0`-expert band (the caller drops those ranks from the world). Otherwise the remaining overflow
///   experts spill to the integrated/UMA ranks, with every rank owning at least 1 expert.
/// - On homogeneous worlds (all discrete or all integrated), splits proportionally to usable free
///   VRAM after reserving `dense_and_kv_bytes`, guaranteeing every rank owns at least 1 expert.
/// - `n_expert < world` is refused up front (every rank of the planner's input world can own an
///   expert), so an integrated rank only ends up with 0 experts on a heterogeneous world the
///   discrete ranks fully cover.
pub fn plan_auto_ep_bands(
    n_expert: usize,
    free_vram_bytes: &[u64],
    is_discrete: &[bool],
    dense_and_kv_bytes: u64,
    per_expert_bytes: u64,
) -> AResult<Vec<(usize, usize)>> {
    let world = free_vram_bytes.len();
    if world == 0 {
        return Err(anyhow!("ep auto-split: needs at least one device"));
    }
    if is_discrete.len() != world {
        return Err(anyhow!(
            "ep auto-split: free_vram_bytes ({world}) and is_discrete ({}) length mismatch",
            is_discrete.len()
        ));
    }
    if n_expert < world {
        return Err(anyhow!(
            "ep auto-split: n_expert={n_expert} is smaller than world={world} (each rank must \
             own at least 1 expert)"
        ));
    }
    if world == 1 {
        return Ok(vec![(0, n_expert)]);
    }

    let usable: Vec<u64> = free_vram_bytes
        .iter()
        .map(|&v| v.saturating_sub(dense_and_kv_bytes))
        .collect();

    let discrete_ranks: Vec<usize> = (0..world).filter(|&r| is_discrete[r]).collect();
    let igpu_ranks: Vec<usize> = (0..world).filter(|&r| !is_discrete[r]).collect();

    let counts = if !discrete_ranks.is_empty() && !igpu_ranks.is_empty() && per_expert_bytes > 0 {
        let mut counts = vec![0usize; world];
        // Each discrete rank keeps at least one expert even when its headroom underflows, matching
        // the spill path below; the sum is the discrete ranks' uncapped headroom in experts.
        let discrete_headroom = discrete_ranks
            .iter()
            .map(|&r| (usable[r] / per_expert_bytes).max(1))
            .fold(0u64, u64::saturating_add);
        if discrete_headroom >= n_expert as u64 {
            // The discrete ranks cover every expert: plan them alone and leave each integrated rank
            // with 0 experts so the caller drops it from the world entirely (keeping a slow
            // cross-driver/UMA rank in the all-reduce costs far more than its handful of experts).
            let weights: Vec<u64> = discrete_ranks.iter().map(|&r| usable[r]).collect();
            let discrete_assigned = distribute_proportionally(n_expert, &weights);
            for (&r, c) in discrete_ranks.iter().zip(discrete_assigned) {
                counts[r] = c;
            }
            counts
        } else {
            let max_discrete_total = n_expert - igpu_ranks.len();
            let discrete_caps: Vec<usize> = discrete_ranks
                .iter()
                .map(|&r| {
                    ((usable[r] / per_expert_bytes).min(max_discrete_total as u64) as usize).max(1)
                })
                .collect();
            let discrete_cap_sum: usize = discrete_caps
                .iter()
                .copied()
                .fold(0usize, usize::saturating_add);

            let discrete_assigned = if discrete_cap_sum <= max_discrete_total {
                discrete_caps
            } else {
                let weights: Vec<u64> = discrete_ranks.iter().map(|&r| usable[r]).collect();
                distribute_proportionally(max_discrete_total, &weights)
            };
            let mut discrete_total = 0usize;
            for (&r, c) in discrete_ranks.iter().zip(discrete_assigned) {
                counts[r] = c;
                discrete_total += c;
            }

            let overflow = n_expert - discrete_total;
            let igpu_weights: Vec<u64> = igpu_ranks.iter().map(|&r| usable[r]).collect();
            let igpu_assigned = distribute_proportionally(overflow, &igpu_weights);
            for (&r, c) in igpu_ranks.iter().zip(igpu_assigned) {
                counts[r] = c;
            }
            counts
        }
    } else {
        distribute_proportionally(n_expert, &usable)
    };

    Ok(counts_to_bands(&counts))
}

/// Drop the ranks an auto plan left with 0 experts. Returns the surviving bands and the original
/// rank indices they belong to (parallel to the bands), so the caller drops the same ranks from its
/// device list: a 0-expert rank must leave the world, not sit in it as a participant (the EP
/// transport is built over every listed rank). Dropping a zero-count band leaves the rest contiguous
/// over `0..n_expert`, and an all-nonzero plan keeps every rank.
fn drop_empty_auto_ranks(bands: &[(usize, usize)]) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut kept_bands = Vec::with_capacity(bands.len());
    let mut kept_indices = Vec::with_capacity(bands.len());
    for (i, &band) in bands.iter().enumerate() {
        if band.1 > 0 {
            kept_bands.push(band);
            kept_indices.push(i);
        }
    }
    (kept_bands, kept_indices)
}

/// Keep only the items whose rank index appears in `kept` (ascending original indices).
fn retain_ranks<T>(items: Vec<T>, kept: &[usize]) -> Vec<T> {
    items
        .into_iter()
        .enumerate()
        .filter_map(|(i, item)| kept.contains(&i).then_some(item))
        .collect()
}

/// The ranks of an EP world that survive an auto plan: every per-rank list filtered to the same
/// `kept` indices, in the same rank order.
struct EpWorld<T> {
    backends: Vec<T>,
    devices: Vec<usize>,
    caps_summary: Vec<(String, u32, bool)>,
    /// Derived from the surviving `caps_summary` (`integrated == false`), so it is what
    /// `should_auto_primary_offload` and the per-rank log lines see.
    is_discrete: Vec<bool>,
}

/// Filter every per-rank list of the EP world to `kept`, dropping the ranks an auto plan left with
/// 0 experts from the backends, devices, caps and the `is_discrete` mask alike. With nothing to
/// drop (`kept` covers every rank) every list comes back unchanged.
fn keep_ep_ranks<T>(
    backends: Vec<T>,
    devices: Vec<usize>,
    caps_summary: Vec<(String, u32, bool)>,
    kept: &[usize],
) -> EpWorld<T> {
    let caps_summary = retain_ranks(caps_summary, kept);
    let is_discrete = caps_summary
        .iter()
        .map(|&(_, _, integrated)| !integrated)
        .collect();
    EpWorld {
        backends: retain_ranks(backends, kept),
        devices: retain_ranks(devices, kept),
        caps_summary,
        is_discrete,
    }
}

/// A device-aware [`BindWeight`] for Expert Parallelism: the stacked expert banks
/// (`ffn_{gate,up,down}_exps`), their per-expert `.scale` tables, and their per-expert `.bias`
/// tables are split by EXPERT — rank `r` of `world` gets its contiguous band `[start, start+count)`
/// from `ep.bands()` (each per-expert slice is `nbytes/n_expert`, block-aligned, so a whole-band
/// cut never splits a quant block) and uploads ONLY that band. In symmetric mode, every other
/// weight (router, router bias, attention, attention sinks, norms, embeddings, the LM head) is
/// replicated to every rank; in primary-offload mode (`ep.is_primary_offload()`), only router
/// weights (`ffn_gate_inp.weight`, `ffn_gate_inp.bias`, `exp_probs_b*`) are replicated across
/// ranks while dense, attention, norm, embedding, and LM-head weights upload solely to rank 0
/// (`infr_vulkan::EpBuffer::primary_only`). Each slice/replica is padded to u32 alignment and
/// uploaded to its owning rank(s), returned as an `infr_vulkan::EpBuffer`.
pub fn expert_parallel_binder<'a>(
    ep: &'a infr_vulkan::ExpertParallelBackend,
    g: &'a Gguf,
    cfg: &'a Config,
) -> Box<BindWeight<'a>> {
    let world = ep.world();
    let n_expert = cfg.moe.as_ref().map_or(0, |m| m.n_expert).max(1);
    Box::new(move |name: &str, tb: WBytes, dt: DType, numel: usize| {
        if is_expert_bank(name) || is_expert_scale_bank(name) || is_expert_bias_bank(name) {
            // Split the bank by expert according to `ep.bands()`. The stacked bank is `n_expert`
            // contiguous per-expert slices (the arena kernels index `arena + expert·stride`), so
            // band `[start, start+count)` is a contiguous byte range and its per-expert element
            // cap is `numel/n_expert`.
            let ranges = expert_band_byte_ranges(tb.len(), n_expert, ep.bands(), name)?;
            check_bda_element_cap(name, "per-expert slice", numel / n_expert)?;
            // Each rank uploads its own band of the bank, so the bytes are needed here.
            let tb = tb.materialize();
            let mut bufs = Vec::with_capacity(world);
            for (r, range) in ranges.into_iter().enumerate() {
                let slice = &tb[range];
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
            if ep.is_primary_offload() && !is_router_weight(name) {
                // Primary-offload mode: dense, attention, norm, embedding, and LM-head weights
                // execute solely on rank 0, so upload only to rank 0.
                let buf = ep
                    .rank(0)
                    .alloc_uninit(padded.len(), BufferUsage::Weights)
                    .map_err(|e| anyhow!("{e}"))?;
                ep.rank(0)
                    .upload(buf.as_ref(), &padded)
                    .map_err(|e| anyhow!("{e}"))?;
                Ok((infr_vulkan::EpBuffer::primary_only(buf), dt))
            } else {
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

/// Open a multi-GPU [`infr_vulkan::ExpertParallelBackend`] for `devices`, checking EP guards,
/// resolving `multi.expert_parallel_split`, and logging the expert band split. Shared by
/// [`generate_moe_vulkan_ep`], [`crate::SeamModel::vulkan_multi_session`], and
/// [`crate::SeamModel::bench_vulkan_multi`].
pub fn open_ep_backend(
    devices: &[usize],
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
) -> AResult<infr_vulkan::ExpertParallelBackend> {
    let moe = expert_parallel_guard(cfg)?;
    let backends = open_vulkan_devices(devices, ec)?;
    let caps_summary: Vec<(String, u32, bool)> = backends
        .iter()
        .map(|b| {
            use infr_core::backend::Backend;
            let caps = b.capabilities();
            (caps.name, caps.compute_units, caps.integrated)
        })
        .collect();
    let is_discrete: Vec<bool> = caps_summary
        .iter()
        .map(|&(_, _, integrated)| !integrated)
        .collect();
    let (bands, kept_ranks) = match &ec.multi.expert_parallel_split {
        infr_core::config::ExpertParallelSplit::Equal => (
            infr_vulkan::equal_ep_bands(moe.n_expert, backends.len())
                .map_err(|e| anyhow!("{e}"))?,
            (0..backends.len()).collect(),
        ),
        infr_core::config::ExpertParallelSplit::Counts(counts) => {
            if counts.len() != backends.len() {
                return Err(anyhow!(
                    "ep: multi.expert_parallel_split has {} counts ({counts:?}) for {} devices",
                    counts.len(),
                    backends.len()
                ));
            }
            if let Some(bad) = counts.iter().position(|&c| c == 0) {
                return Err(anyhow!(
                    "ep: multi.expert_parallel_split rank {bad} count must be >= 1"
                ));
            }
            let sum = counts
                .iter()
                .try_fold(0usize, |acc, &c| acc.checked_add(c))
                .ok_or_else(|| {
                    anyhow!(
                        "ep: multi.expert_parallel_split counts {counts:?} overflow total expert \
                         count"
                    )
                })?;
            if sum != moe.n_expert {
                return Err(anyhow!(
                    "ep: multi.expert_parallel_split counts {counts:?} sum to {sum}, expected \
                     n_expert={}",
                    moe.n_expert
                ));
            }
            (counts_to_bands(counts), (0..backends.len()).collect())
        }
        infr_core::config::ExpertParallelSplit::Auto => {
            let free_vram: Vec<u64> = backends.iter().map(|b| b.vram().alloc_room()).collect();
            let fp = crate::weights::weight_footprint_for_backend(g, &backends[0]);
            let per_expert_bytes = fp.expert / (moe.n_expert.max(1) as u64);
            let want_ctx = crate::chat::cfg_ctx(ec, cfg.n_ctx_train)
                .unwrap_or_else(|| cfg.n_ctx_train.min(4096));
            let (kv_bytes, act_bytes) =
                moe_kv_and_act_at(cfg, ec, want_ctx, ubatch_rows(ec), KvAlign::NONE);
            let dense_and_kv_bytes = fp
                .dense
                .saturating_add(kv_bytes)
                .saturating_add(act_bytes)
                .saturating_add(backends[0].vram().post_kv_reserve);
            let planned = plan_auto_ep_bands(
                moe.n_expert,
                &free_vram,
                &is_discrete,
                dense_and_kv_bytes,
                per_expert_bytes,
            )?;
            let (bands, kept) = drop_empty_auto_ranks(&planned);
            if kept.len() < planned.len() {
                let dropped: Vec<String> = (0..planned.len())
                    .filter(|i| !kept.contains(i))
                    .map(|i| format!("Vulkan{}", devices[i]))
                    .collect();
                tracing::info!(
                    "ep auto-split: discrete ranks cover all {} experts; dropping {} from the world",
                    moe.n_expert,
                    dropped.join(", ")
                );
            }
            (bands, kept)
        }
    };
    // A rank an auto plan gave 0 experts leaves the world: the EP transport is built over every
    // listed rank, so keeping it in `backends` would still route its all-reduce through the
    // cross-driver host bounce.
    let EpWorld {
        backends,
        devices,
        caps_summary,
        is_discrete,
    } = keep_ep_ranks(backends, devices.to_vec(), caps_summary, &kept_ranks);
    // `multi.ep_p2p` (`INFR_EP_P2P`): P2P unless turned off.
    let use_p2p = ec.multi.ep_p2p;
    let primary_offload =
        should_auto_primary_offload(&ec.multi.expert_parallel_split, &is_discrete);
    let ep = if primary_offload {
        infr_vulkan::ExpertParallelBackend::new_primary_offload(backends, bands, use_p2p)
    } else {
        infr_vulkan::ExpertParallelBackend::new_with_bands(backends, bands, use_p2p)
    }
    .map_err(|e| anyhow!("{e}"))?;
    let counts: Vec<usize> = ep.bands().iter().map(|&(_, c)| c).collect();
    let mode_tag = if ep.is_primary_offload() {
        " [primary-offload]"
    } else {
        ""
    };
    tracing::info!(
        "expert-parallel{mode_tag}: {}-way expert split ({} experts, {} used/token → bands {:?}):",
        devices.len(),
        moe.n_expert,
        moe.n_used,
        counts,
    );
    for (di, (&idx, &(start, count))) in devices.iter().zip(ep.bands()).enumerate() {
        let role = if ep.is_primary_offload() {
            if di == 0 {
                " [primary]"
            } else {
                " [MoE offload]"
            }
        } else {
            ""
        };
        tracing::info!(
            "  Vulkan{idx} ({}): rank {di}{role} — experts [{}..{}) ({count} of {})",
            caps_summary[di].0,
            start,
            start + count,
            moe.n_expert,
        );
    }
    let rank_info: Vec<(&str, u32, bool)> = caps_summary
        .iter()
        .map(|(name, cu, integrated)| (name.as_str(), *cu, *integrated))
        .collect();
    if let Some(warning) = low_cu_offload_warning(ep.is_primary_offload(), &rank_info) {
        tracing::warn!("{warning}");
    }
    Ok(ep)
}

/// Multi-GPU EXPERT-PARALLEL (MoE) generation — the model's experts are split across the `devices`
/// (equally or by `multi.expert_parallel_split`), the router + attention + norms run replicated on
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
    let ep = open_ep_backend(devices, g, cfg, ec)?;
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

    #[test]
    fn asymmetric_band_byte_ranges_slice_weights_scales_and_biases_at_exact_offsets() {
        let bands = vec![(0usize, 6usize), (6, 2)];
        // Stacked expert weight bank: 8 experts × 64 bytes = 512 bytes.
        let w_ranges = expert_band_byte_ranges(512, 8, &bands, "blk.0.ffn_gate_exps.weight")
            .expect("weight bank ranges");
        assert_eq!(w_ranges, vec![0..384, 384..512]);
        // Per-expert `.scale` bank: 8 experts × 4 bytes (f32) = 32 bytes.
        let s_ranges = expert_band_byte_ranges(32, 8, &bands, "blk.0.ffn_down_exps.scale")
            .expect("scale bank ranges");
        assert_eq!(s_ranges, vec![0..24, 24..32]);
        // Per-expert `.bias` bank: 8 experts × 16 bytes = 128 bytes.
        let b_ranges = expert_band_byte_ranges(128, 8, &bands, "blk.0.ffn_up_exps.bias")
            .expect("bias bank ranges");
        assert_eq!(b_ranges, vec![0..96, 96..128]);
        // Rejects non-divisible byte length or mismatched band sum.
        assert!(expert_band_byte_ranges(510, 8, &bands, "blk.0.ffn_gate_exps.weight").is_err());
        assert!(expert_band_byte_ranges(512, 8, &[(0, 5), (5, 2)], "w").is_err());
    }

    #[test]
    fn auto_ep_bands_fills_discrete_gpu_first_and_spills_overflow_to_igpu() {
        let gib = 1024u64 * 1024 * 1024;
        // dGPU has 16 GiB free, iGPU has 48 GiB UMA; dense+KV = 4 GiB -> dGPU usable = 12 GiB.
        // At 0.5 GiB per expert, 24 experts fit on dGPU and the remaining 8 spill to iGPU.
        let bands = plan_auto_ep_bands(32, &[16 * gib, 48 * gib], &[true, false], 4 * gib, gib / 2)
            .expect("dgpu + igpu auto plan");
        assert_eq!(bands, vec![(0, 24), (24, 8)]);
    }

    #[test]
    fn auto_ep_bands_gives_igpu_no_experts_when_discrete_headroom_covers_all() {
        let gib = 1024u64 * 1024 * 1024;
        // dGPU can fit all 32 experts easily, so the iGPU stays out of the plan with 0 experts.
        let bands = plan_auto_ep_bands(32, &[48 * gib, 48 * gib], &[true, false], 4 * gib, gib / 2)
            .expect("dgpu huge vram auto plan");
        assert_eq!(bands, vec![(0, 32), (32, 0)]);

        // dGPU has almost no headroom after dense+KV, so the overflow spills and every rank owns
        // at least 1 expert.
        let bands = plan_auto_ep_bands(32, &[4 * gib, 48 * gib], &[true, false], 4 * gib, gib / 2)
            .expect("dgpu tight vram auto plan");
        assert_eq!(bands, vec![(0, 1), (1, 31)]);
    }

    #[test]
    fn auto_ep_bands_leaves_a_cross_driver_igpu_out_when_two_discrete_cards_cover_them() {
        let gib = 1024u64 * 1024 * 1024;
        // #245: two 16 GiB discrete cards plus a UMA iGPU, 128 experts at 0.125 GiB each.
        // The discrete cards' headroom (2 × 96) covers all 128 experts, so the iGPU gets 0.
        let bands = plan_auto_ep_bands(
            128,
            &[16 * gib, 16 * gib, 32 * gib],
            &[true, true, false],
            4 * gib,
            gib / 8,
        )
        .expect("two discrete + igpu auto plan");
        assert_eq!(bands, vec![(0, 64), (64, 64), (128, 0)]);
    }

    #[test]
    fn auto_ep_bands_keeps_the_remaining_band_contiguous_when_the_igpu_is_first() {
        let gib = 1024u64 * 1024 * 1024;
        // Integrated rank first: dropping its empty band leaves the discrete rank's band at 0.
        let bands = plan_auto_ep_bands(16, &[32 * gib, 16 * gib], &[false, true], 4 * gib, gib / 2)
            .expect("igpu first auto plan");
        assert_eq!(bands, vec![(0, 0), (0, 16)]);
        let (kept_bands, kept_indices) = drop_empty_auto_ranks(&bands);
        assert_eq!(kept_indices, vec![1]);
        assert_eq!(kept_bands, vec![(0, 16)]);
    }

    #[test]
    fn auto_ep_bands_handles_u64_max_vram_without_overflow() {
        let bands = plan_auto_ep_bands(
            32,
            &[u64::MAX, u64::MAX, u64::MAX],
            &[true, true, false],
            0,
            1,
        )
        .expect("u64::MAX VRAM with tiny per_expert_bytes must not overflow");
        assert_eq!(bands, vec![(0, 16), (16, 16), (32, 0)]);
    }

    #[test]
    fn drop_empty_auto_ranks_removes_only_zero_count_ranks_and_keeps_bands_contiguous() {
        // No zero counts: every rank is kept, in order.
        let all = vec![(0usize, 4usize), (4, 4), (8, 8)];
        let (bands, kept) = drop_empty_auto_ranks(&all);
        assert_eq!(bands, all);
        assert_eq!(kept, vec![0, 1, 2]);

        // A middle zero band leaves the survivors covering 0..n_expert contiguously.
        let middle = vec![(0, 5), (5, 0), (5, 7)];
        let (bands, kept) = drop_empty_auto_ranks(&middle);
        assert_eq!(bands, vec![(0, 5), (5, 7)]);
        assert_eq!(kept, vec![0, 2]);
        assert_eq!(bands.first().map(|&(s, _)| s), Some(0));
        assert_eq!(bands.last(), Some(&(5, 7)));
        assert_eq!(bands.iter().map(|&(_, c)| c).sum::<usize>(), 12);

        // A leading zero band leaves the next band starting at 0.
        let leading = vec![(0, 0), (0, 9)];
        let (bands, kept) = drop_empty_auto_ranks(&leading);
        assert_eq!(bands, vec![(0, 9)]);
        assert_eq!(kept, vec![1]);

        // The parallel payload filter drops the same rank indices.
        assert_eq!(
            retain_ranks(vec!["igpu", "dgpu0", "dgpu1"], &[1, 2]),
            vec!["dgpu0", "dgpu1"]
        );
        assert_eq!(retain_ranks(vec![0usize, 1, 2], &[0, 1, 2]), vec![0, 1, 2]);
    }

    #[test]
    fn keep_ep_ranks_drops_the_same_rank_from_every_world_list() {
        let caps = |name: &str, cu: u32, integrated: bool| (name.to_string(), cu, integrated);
        let three_ranks = || {
            (
                vec!["dgpu0", "igpu", "dgpu1"],
                vec![0usize, 1, 2],
                vec![
                    caps("Arc A770 (1)", 512, false),
                    caps("Radeon Vega", 2, true),
                    caps("Arc A770 (2)", 512, false),
                ],
            )
        };

        // Dropping the integrated rank removes it from all four lists, survivors in rank order.
        let (backends, devices, caps_summary) = three_ranks();
        let kept = drop_empty_auto_ranks(&[(0, 64), (64, 0), (64, 64)]).1;
        assert_eq!(kept, vec![0, 2]);
        let dropped = keep_ep_ranks(backends, devices, caps_summary, &kept);
        assert_eq!(dropped.backends, vec!["dgpu0", "dgpu1"]);
        assert_eq!(dropped.devices, vec![0, 2]);
        assert_eq!(
            dropped.caps_summary,
            vec![
                caps("Arc A770 (1)", 512, false),
                caps("Arc A770 (2)", 512, false),
            ]
        );
        assert_eq!(dropped.is_discrete, vec![true, true]);

        // The derived mask is what `should_auto_primary_offload` sees: keeping [discrete, igpu]
        // enables primary-offload, and the drop leaving [discrete] alone does not.
        let pair = || {
            (
                vec!["dgpu0", "igpu"],
                vec![0usize, 1],
                vec![
                    caps("Arc A770 (1)", 512, false),
                    caps("Radeon Vega", 2, true),
                ],
            )
        };
        let (backends, devices, caps_summary) = pair();
        let full = keep_ep_ranks(backends, devices, caps_summary, &[0, 1]);
        assert_eq!(full.is_discrete, vec![true, false]);
        assert!(should_auto_primary_offload(
            &infr_core::config::ExpertParallelSplit::Auto,
            &full.is_discrete,
        ));
        let (backends, devices, caps_summary) = pair();
        let discrete_only = keep_ep_ranks(backends, devices, caps_summary, &[0]);
        assert_eq!(discrete_only.is_discrete, vec![true]);
        assert!(!should_auto_primary_offload(
            &infr_core::config::ExpertParallelSplit::Auto,
            &discrete_only.is_discrete,
        ));

        // No drop at all leaves every list unchanged.
        let (backends, devices, caps_summary) = three_ranks();
        let unchanged = keep_ep_ranks(backends, devices, caps_summary, &[0, 1, 2]);
        assert_eq!(unchanged.backends, vec!["dgpu0", "igpu", "dgpu1"]);
        assert_eq!(unchanged.devices, vec![0, 1, 2]);
        assert_eq!(unchanged.caps_summary, three_ranks().2);
        assert_eq!(unchanged.is_discrete, vec![true, false, true]);
    }

    #[test]
    fn auto_ep_bands_splits_proportionally_for_same_class_gpus() {
        let gib = 1024u64 * 1024 * 1024;
        // Two equal-VRAM discrete GPUs -> exact equal split.
        let eq = plan_auto_ep_bands(8, &[24 * gib, 24 * gib], &[true, true], 4 * gib, gib / 2)
            .expect("equal discrete auto plan");
        assert_eq!(eq, vec![(0, 4), (4, 4)]);

        // Two unequal-VRAM discrete GPUs: usable [16 GiB, 8 GiB] (2:1) on 12 experts -> [8, 4].
        let prop = plan_auto_ep_bands(12, &[20 * gib, 12 * gib], &[true, true], 4 * gib, gib / 2)
            .expect("proportional discrete auto plan");
        assert_eq!(prop, vec![(0, 8), (8, 4)]);

        // Non-divisible n_expert = 7 on equal GPUs -> [4, 3].
        let odd = plan_auto_ep_bands(7, &[16 * gib, 16 * gib], &[true, true], 4 * gib, gib / 2)
            .expect("odd n_expert auto plan");
        assert_eq!(odd, vec![(0, 4), (4, 3)]);
    }

    #[test]
    fn auto_ep_bands_rejects_invalid_inputs() {
        assert!(plan_auto_ep_bands(8, &[], &[], 0, 1).is_err());
        assert!(plan_auto_ep_bands(8, &[100, 100], &[true], 0, 1).is_err());
        assert!(plan_auto_ep_bands(1, &[100, 100], &[true, false], 0, 1).is_err());
    }

    #[test]
    fn primary_offload_replicates_only_router_weights_and_keeps_dense_on_rank_0() {
        for name in [
            "blk.0.ffn_gate_inp.weight",
            "blk.2.ffn_gate_inp.bias",
            "blk.4.exp_probs_b.bias",
            "blk.1.exp_probs_b",
            "blk.3.exp_probs_b_vl.bias",
        ] {
            assert!(
                is_router_weight(name),
                "{name} must replicate to offload ranks for global routing"
            );
        }
        for name in [
            "token_embd.weight",
            "output.weight",
            "output_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.ffn_gate_inp.scale",
            "blk.0.ffn_gate_exps.weight",
        ] {
            assert!(
                !is_router_weight(name),
                "{name} must not replicate as a router weight"
            );
        }
    }

    #[test]
    fn auto_primary_offload_enables_only_for_auto_split_with_discrete_rank_0_and_igpu_offload() {
        use infr_core::config::ExpertParallelSplit;

        assert!(should_auto_primary_offload(
            &ExpertParallelSplit::Auto,
            &[true, false]
        ));
        assert!(should_auto_primary_offload(
            &ExpertParallelSplit::Auto,
            &[true, false, false]
        ));
        // Homogeneous dGPUs stay symmetric.
        assert!(!should_auto_primary_offload(
            &ExpertParallelSplit::Auto,
            &[true, true]
        ));
        // Integrated rank 0 does not enable primary-offload.
        assert!(!should_auto_primary_offload(
            &ExpertParallelSplit::Auto,
            &[false, true]
        ));
        // Single device has no offload ranks.
        assert!(!should_auto_primary_offload(
            &ExpertParallelSplit::Auto,
            &[true]
        ));
        // Non-Auto splits stay symmetric unless explicitly constructed with `new_primary_offload`.
        assert!(!should_auto_primary_offload(
            &ExpertParallelSplit::Equal,
            &[true, false]
        ));
        assert!(!should_auto_primary_offload(
            &ExpertParallelSplit::Counts(vec![6, 2]),
            &[true, false]
        ));
    }

    #[test]
    fn low_cu_offload_warning_gates_on_primary_offload_and_cu_threshold() {
        // cu == 2 integrated offload rank warns in primary-offload mode.
        let warn_2 = low_cu_offload_warning(
            true,
            &[("RX 7900 XTX", 96, false), ("Radeon Graphics", 2, true)],
        )
        .expect("2-CU integrated offload rank must warn");
        assert!(warn_2.contains("Radeon Graphics (2 CUs)"), "{warn_2}");
        assert!(warn_2.contains("<= 4 compute units"), "{warn_2}");
        assert!(warn_2.contains("AVX-512/VNNI"), "{warn_2}");

        // cu == 1 singular CU label.
        let warn_1 =
            low_cu_offload_warning(true, &[("RX 7900 XTX", 96, false), ("Tiny iGPU", 1, true)])
                .expect("1-CU integrated offload rank must warn");
        assert!(
            warn_1.contains("offload GPU Tiny iGPU (1 CU) has"),
            "{warn_1}"
        );

        // Boundary cu == 4 warns.
        let warn_4 =
            low_cu_offload_warning(true, &[("RX 7900 XTX", 96, false), ("Small APU", 4, true)])
                .expect("4-CU integrated offload rank must warn");
        assert!(
            warn_4.contains("offload GPU Small APU (4 CUs) has"),
            "{warn_4}"
        );

        // Multiple low-CU integrated offload ranks pluralize GPU/verb and join with ", ".
        let warn_multi = low_cu_offload_warning(
            true,
            &[
                ("RX 7900 XTX", 96, false),
                ("Radeon A", 2, true),
                ("Radeon B", 4, true),
            ],
        )
        .expect("multiple low-CU integrated offload ranks must warn");
        assert!(
            warn_multi.contains("offload GPUs Radeon A (2 CUs), Radeon B (4 CUs) have"),
            "{warn_multi}"
        );

        // Discrete offload rank with cu <= 4 does not warn.
        assert_eq!(
            low_cu_offload_warning(
                true,
                &[("RX 7900 XTX", 96, false), ("Small dGPU", 2, false)],
            ),
            None
        );

        // cu == 5 and cu == 12 do not warn.
        assert_eq!(
            low_cu_offload_warning(true, &[("RX 7900 XTX", 96, false), ("Mid APU", 5, true)],),
            None
        );
        assert_eq!(
            low_cu_offload_warning(
                true,
                &[("RX 7900 XTX", 96, false), ("Radeon 780M", 12, true)],
            ),
            None
        );

        // cu == 0 (unreported) must not emit a false warning.
        assert_eq!(
            low_cu_offload_warning(
                true,
                &[("RX 7900 XTX", 96, false), ("Unknown iGPU", 0, true)],
            ),
            None
        );

        // Non-primary-offload symmetric EP must not emit the offload warning.
        assert_eq!(
            low_cu_offload_warning(
                false,
                &[("RX 7900 XTX", 96, false), ("Radeon Graphics", 2, true)],
            ),
            None
        );
    }
}
