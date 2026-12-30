//! The weight binders, and what the GPU ones share.

use super::*;

#[cfg(not(target_os = "macos"))]
mod ep;
#[cfg(not(target_os = "macos"))]
mod moe;
#[cfg(not(target_os = "macos"))]
mod pipeline;
#[cfg(not(target_os = "macos"))]
mod tp;

#[cfg(not(target_os = "macos"))]
pub use ep::expert_parallel_devices;
#[cfg(all(test, not(target_os = "macos")))]
pub use ep::expert_parallel_guard;
#[cfg(not(target_os = "macos"))]
pub use ep::generate_moe_vulkan_ep;
#[cfg(not(target_os = "macos"))]
pub(super) use ep::{expert_parallel_binder, open_ep_backend};
#[cfg(all(test, not(target_os = "macos")))]
pub(super) use moe::DenseStreamParams;
#[cfg(all(test, not(target_os = "macos")))]
pub(super) use moe::decide_dense_residency;
#[cfg(all(test, not(target_os = "macos")))]
pub(super) use moe::decide_dense_stream_budget;
#[cfg(not(target_os = "macos"))]
pub use moe::vulkan_moe_binder;
#[cfg(not(target_os = "macos"))]
pub use pipeline::generate_dense_vulkan_pipeline;
#[cfg(not(target_os = "macos"))]
pub use pipeline::pipeline_devices;
#[cfg(not(target_os = "macos"))]
pub(super) use pipeline::{open_pipeline_backend, pipeline_binder};
#[cfg(not(target_os = "macos"))]
pub use tp::generate_dense_vulkan_tp;
#[cfg(not(target_os = "macos"))]
pub use tp::tensor_parallel_devices;
#[cfg(not(target_os = "macos"))]
pub(super) use tp::{open_tp_backend, tensor_parallel_binder};
#[cfg(all(test, not(target_os = "macos")))]
pub use tp::{tp_guard, tp_weight_role};

/// The CPU seam weight binder, hoisted so the CPU runner and every CPU `verify_*` entry share one
/// copy: map an mmap slice zero-copy; alloc+upload owned bytes (the combined gate+up concat — never
/// produced for CPU since `combined_gu` is false there, but stays correct if it ever is).
pub(super) fn cpu_upload_bind(be: &CpuBackend) -> Box<BindWeight<'_>> {
    cpu_bind_with(be, None, None)
}

/// The CPU binder. With a `store`, a weight whose bytes come straight off disk (no load-time
/// rewrite) and whose size class has a pool is registered and read on demand; everything else takes
/// the same paths as before.
pub fn cpu_bind_with<'a>(
    be: &'a CpuBackend,
    store: Option<std::sync::Arc<infr_cpu::paged::PagedWeights>>,
    n_expert: Option<usize>,
) -> Box<BindWeight<'a>> {
    Box::new(move |name, tb, dt, _n| {
        // `file_ranges` is `None` for bytes the loader REWROTE (the qwen2 q/k permute, the
        // BitNet dequant) and for a tensor `infr-gguf` built at load (a Hugging Face
        // directory's `rope_freqs`): neither is on disk, so neither can be re-read.
        if let Some(store) = &store
            && let Some(ranges) = tb.file_ranges()
        {
            // An expert bank goes to the per-expert pool when there is one, so that a pass
            // reads only its routed experts; a bank that pool declines is offered whole below.
            if let Some(n) = n_expert.filter(|_| is_expert_bank(name))
                && let Some(bank) = store
                    .register_experts(&ranges, n)
                    .map_err(|e| anyhow!("{e}"))?
            {
                let nbytes = ranges.iter().map(|(_, l)| l).sum();
                return Ok((be.paged_experts_weight(store.clone(), bank, nbytes), dt));
            }
            if let Some(id) = store.register(&ranges).map_err(|e| anyhow!("{e}"))? {
                let nbytes = ranges.iter().map(|(_, l)| l).sum();
                return Ok((be.paged_weight(store.clone(), id, nbytes), dt));
            }
        }
        cpu_bind_resident(be, tb, dt)
    })
}

/// The non-paged half of the CPU binder: map an mmap slice zero-copy, or materialize owned/fused
/// bytes into one host buffer.
fn cpu_bind_resident(be: &CpuBackend, tb: WBytes, dt: DType) -> AResult<(Box<dyn Buffer>, DType)> {
    match tb {
        WBytes::Mmap(tb) => Ok((be.map_weight(tb), dt)),
        // Owned bytes (a load-time rewrite) and a fused group both become one host buffer here.
        // The concat is materialized only on this arm — a binder that pages the group never
        // reaches it.
        other => {
            let v = other.materialize();
            let buf = be
                .alloc(v.len().max(1), BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(buf.as_ref(), &v).map_err(|e| anyhow!("{e}"))?;
            Ok((buf, dt))
        }
    }
}

/// The Metal seam weight binder (raw native-dtype upload; the backend dequantizes lazily), hoisted
/// so the Metal session runner and `verify_dense_metal_session` share one copy.
#[cfg(target_os = "macos")]
pub(super) fn metal_upload_bind(be: &infr_metal::MetalBackend) -> Box<BindWeight<'_>> {
    Box::new(move |_name, tb, dt, _n| {
        let buf = be
            .alloc(tb.len().max(1), BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(buf.as_ref(), &tb.materialize())
            .map_err(|e| anyhow!("{e}"))?;
        Ok((buf, dt))
    })
}

/// The binder of a WARM call: every weight is already bound, so asking it for one is a broken
/// invariant, reported by name.
#[cfg(not(target_os = "macos"))]
pub(super) fn warm_binder<'a>() -> Box<BindWeight<'a>> {
    Box::new(|name: &str, _tb, _dt, _n| Err(anyhow!("warm session must not re-bind {name}")))
}

/// One resident-BDA / streamed-arena addressing unit's ELEMENT-count cap (the invariant's element
/// half; see `infr_vulkan`'s `BdaWeightArena` doc and `BDA_ADDRESSING_UNIT_MAX`). In-kernel element
/// indices are u32, so an addressing unit — one dense tensor, or one per-expert slice of a stacked
/// bank — must stay under 2^32 ELEMENTS. This is the binding limit for sub-byte / low-bpw quants
/// (Q2_K etc.), where 4 Gi elements is only ~1.3 GiB of bytes and so trips well before the 4 GiB
/// BYTE cap `bda_weight_alloc` enforces. Load-time guard: reject LOUDLY here (shape+dtype are
/// known) instead of letting a u32 index wrap into coherent-but-wrong reads in-shader. Enforced
/// today by model reality (no single tensor / expert slice is anywhere near 4 Gi elements); a model
/// that crossed it would need a wider in-kernel addressing scheme, not just a bigger allocation.
#[cfg(not(target_os = "macos"))]
pub(super) const BDA_ELEMENT_UNIT_MAX: usize = 1 << 32;

#[cfg(not(target_os = "macos"))]
pub(super) fn check_bda_element_cap(name: &str, unit: &str, elems: usize) -> AResult<()> {
    if elems as u64 >= BDA_ELEMENT_UNIT_MAX as u64 {
        return Err(anyhow!(
            "weight tensor {name}: {unit} has {elems} elements, at/above the u32 addressing unit \
             cap (2^32) — in-kernel element indices are u32 and would wrap; this needs a wider \
             addressing scheme, not a bigger allocation"
        ));
    }
    Ok(())
}

/// The dense weights whose ONLY GPU consumers are the chunk-covered dispatches (issue #77): the
/// output projection's decode GEMV and `Op::EmbedGather`, both of which split a `>= 2^32`-element
/// tensor into output-row chunks at dispatch time (`infr_vulkan`'s `dispatch_gemv_chunked` /
/// `embed_gather`, u64 per-row base). These may exceed the u32 ELEMENT cap; every OTHER dense
/// tensor keeps the loud whole-tensor `check_bda_element_cap`, and the 4 GiB BYTE cap in
/// `bda_weight_alloc` still bounds the single contiguous allocation for ALL of them (so an
/// over-cap table must be low-bpw enough to fit — a quantized frontier 256k-vocab lm_head).
/// `output.weight` = the untied lm_head; `token_embd.weight` = the input embedding (and the TIED
/// lm_head, read by both `Op::EmbedGather` and the lm_head `Op::Linear`);
/// `per_layer_token_embd.weight` = gemma4-E2B's per-layer gather table.
#[cfg(not(target_os = "macos"))]
pub(super) fn chunk_covered_dense_tensor(name: &str) -> bool {
    matches!(
        name,
        "output.weight" | "token_embd.weight" | "per_layer_token_embd.weight"
    )
}

/// Extract `(in_f, out_f)` for a dense weight from its GGUF tensor shape and total uploaded
/// element count `numel` (which may span a fused group such as QKV or gate+up). Returns `None`
/// for 1-D tensors (norms/biases/scales) and 3-D expert banks, while folding 3-D DeepSeek V4
/// `attn_output_a.weight` (`[rows, o_lora_rank, o_group_count]`, mirroring
/// `wshape::check_weight_shape`) to `(rows, numel / rows)`.
#[cfg(not(target_os = "macos"))]
pub(super) fn dense_shape_dims(
    cfg: &Config,
    name: &str,
    dtype: DType,
    shape: &[usize],
    numel: usize,
) -> Option<(usize, usize)> {
    let in_f = if dtype == DType::Exl3 {
        let real = wshape::expected_weight_shape(cfg, name)?;
        if real.len() != 2 {
            return None;
        }
        real[0]
    } else if shape.len() == 2
        || (cfg.deepseek4 && name.ends_with(".attn_output_a.weight") && shape.len() == 3)
    {
        shape[0]
    } else {
        return None;
    };
    if in_f == 0 || !numel.is_multiple_of(in_f) {
        return None;
    }
    Some((in_f, numel / in_f))
}

/// Look up the `(in_f, out_f)` dimensions of a dense weight `name` from the GGUF tensor directory.
#[cfg(not(target_os = "macos"))]
fn dense_weight_dims(g: &Gguf, cfg: &Config, name: &str, numel: usize) -> Option<(usize, usize)> {
    let info = g.tensors().iter().find(|t| t.name == name)?;
    dense_shape_dims(cfg, name, info.dtype, &info.shape, numel)
}

/// Load-time check beside `bda_weight_alloc` / `check_bda_element_cap`: if a 2-D dense weight
/// breaches an active BDA chunk cap (`kernels.vulkan.bda_chunk_elems` / `bda_chunk_bytes`), verify
/// that the cap can split it along `out_f` into aligned row chunks. Refuses a too-small cap cleanly
/// at load time with an error naming the config key and minimum required value instead of panicking
/// later at record time. Covers every dense weight (not only LM head and embedding tables).
#[cfg(not(target_os = "macos"))]
pub(super) fn check_bda_dense_chunk_cap(
    name: &str,
    dtype: DType,
    in_f: usize,
    out_f: usize,
    vk: &infr_core::config::VulkanCfg,
) -> AResult<()> {
    if dtype == DType::Exl3 || in_f == 0 || out_f == 0 {
        return Ok(());
    }
    infr_vulkan::check_bda_chunk_cap(name, dtype, in_f, out_f, vk).map_err(|e| anyhow!("{e}"))
}

/// Open one Vulkan backend per physical device index (the shared front of every multi-GPU
/// `generate_*` wrapper). Errors name the failing `VulkanN`.
///
/// Every backend gets the SAME `Arc<Config>`: there are no per-device configs, and the multi-GPU
/// paths all read one process environment.
#[cfg(not(target_os = "macos"))]
fn open_vulkan_devices(
    devices: &[usize],
    ec: &EngineConfig,
) -> AResult<Vec<infr_vulkan::VulkanBackend>> {
    let cfg = std::sync::Arc::new(ec.clone());
    devices
        .iter()
        .map(|&idx| {
            infr_vulkan::VulkanBackend::new_on_with(idx, cfg.clone())
                .map_err(|e| anyhow!("vulkan init (Vulkan{idx}): {e}"))
        })
        .collect()
}

/// The arch guards the DENSE multi-GPU paths (pipeline, tensor-parallel) share: they cover
/// dense-attention Qwen3/Llama/Gemma only, rejecting MoE / qwen35 DeltaNet / gemma-E2B /
/// diffusion-gemma with a clear per-flag message (`label` = the env var). Expert parallelism has
/// its own guard (it REQUIRES MoE).
#[cfg(not(target_os = "macos"))]
pub(super) fn dense_multi_gpu_guard(cfg: &Config, label: &str) -> AResult<()> {
    // Ahead of the MoE refusal, whose advice (expert parallelism) refuses gpt-oss too.
    if cfg.gpt_oss {
        return Err(anyhow!(
            "{label} does not support gpt-oss: its biases and attention sinks have no multi-GPU \
             route"
        ));
    }
    if cfg.moe.is_some() {
        return Err(anyhow!(
            "{label} supports dense models only; this is an MoE model — use INFR_EXPERT_PARALLEL"
        ));
    }
    if cfg.has_recurrent_state() || cfg.falcon_h1 {
        return Err(anyhow!(
            "{label} does not support recurrent-state layers (qwen35 DeltaNet, LFM short \
             convolution, Falcon-H1 Mamba-2); their placement is a separate slice"
        ));
    }
    if cfg.n_embd_per_layer > 0 {
        return Err(anyhow!(
            "{label} does not support gemma E2B per-layer embeddings"
        ));
    }
    if cfg.diffusion_gemma {
        return Err(anyhow!("{label} does not support diffusion-gemma"));
    }
    Ok(())
}

/// Drive `generate_dense_backend` as a ONE-SHOT (single conversation, no slot pool): fresh `None`
/// state, a KV capacity and reply budget from [`run_one_shot`](super::run_one_shot), and the
/// eight trailing hooks (constraint / verify / verify_ids / logits_out / h_out / denoise_req /
/// req) all unused. The shared tail of the multi-GPU `generate_*` wrappers, run inside
/// [`backend_chunk_scope`] so the prefill chunk is sized for `be`'s devices.
#[cfg(not(target_os = "macos"))]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub(super) fn run_dense_oneshot(
    be: &dyn Backend,
    bind: &BindWeight<'_>,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
) -> AResult<(Vec<u32>, GenStats)> {
    let _chunk = backend_chunk_scope(be, cfg);
    super::run_one_shot(
        cfg,
        ec,
        prompt.len(),
        max_new,
        |max_new, want_ctx, state| {
            generate_dense_backend(
                be,
                bind,
                g,
                cfg,
                ec,
                token_embd,
                ple,
                prompt,
                max_new,
                on_token,
                state,
                want_ctx,
                ForwardJob::default(),
            )
        },
    )
}

/// The Vulkan binder the one-shot verify forwards and MTP Vulkan paths share: check the BDA chunk
/// cap on dense weights, pad each weight to a 4-byte multiple, and upload it.
#[cfg(not(target_os = "macos"))]
pub fn vulkan_upload_bind<'a>(
    vk: &'a infr_vulkan::VulkanBackend,
    g: &'a Gguf,
    cfg: &'a Config,
) -> Box<BindWeight<'a>> {
    Box::new(move |name, tb, dt, numel| {
        if let Some((in_f, out_f)) = dense_weight_dims(g, cfg, name, numel) {
            check_bda_dense_chunk_cap(name, dt, in_f, out_f, &vk.cfg().kernels.vulkan)?;
        }
        if let WBytes::Mmap(ref tb_mmap) = tb
            && let Some(buf) = vk
                .import_weight(std::sync::Arc::new(tb_mmap.clone()))
                .map_err(|e| anyhow!("{e}"))?
        {
            return Ok((buf, dt));
        }
        let bytes = tb.materialize();
        let padded = infr_vulkan::linear::pad_to_u32_align(&bytes);
        let buf = vk
            .alloc(padded.len(), BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        vk.upload(buf.as_ref(), &padded)
            .map_err(|e| anyhow!("{e}"))?;
        Ok((buf, dt))
    })
}
