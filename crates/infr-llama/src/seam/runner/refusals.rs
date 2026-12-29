//! The DeepSeek V4 files the runner refuses by name rather than run into wrong numbers.
use crate::Config;
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::Backend;

/// Refuse a configuration whose graph dimensions cannot execute cleanly (`qwen4exp` PLE width
/// mismatch).
pub fn refuse_unimplemented_arch(c: &Config) -> AResult<()> {
    if let Some(ple) = c.qwen4_ple.as_ref()
        && c.qwen4exp
        && ple.head_count * ple.head_dim != c.n_embd
    {
        return Err(anyhow!(
            "arch=qwen4exp PLE width ({} * {} = {}) does not match embedding_length ({})",
            ple.head_count,
            ple.head_dim,
            ple.head_count * ple.head_dim,
            c.n_embd
        ));
    }
    if c.glm5_next {
        if c.hc_mult == 0 || c.hc_mult > infr_core::graph::HYPER_CONNECT_MAX_MULT as usize {
            return Err(anyhow!(
                "arch=glm5-next: glm5-next.hyper_connection.count = {} is outside 1..={}",
                c.hc_mult,
                infr_core::graph::HYPER_CONNECT_MAX_MULT,
            ));
        }
        if c.hc_sinkhorn_iters == 0 {
            return Err(anyhow!(
                "arch=glm5-next: glm5-next.hyper_connection.sinkhorn_iterations = 0 is invalid"
            ));
        }
    }
    Ok(())
}

fn check_backend_support(be_name: &str, allow_metal: bool, arch: &str) -> AResult<()> {
    let ok = matches!(be_name, "cpu" | "vulkan") || (allow_metal && be_name == "metal");
    if ok {
        return Ok(());
    }
    let scope = if allow_metal {
        "CPU, Vulkan, and Metal only"
    } else {
        "CPU and Vulkan only"
    };
    Err(anyhow!(
        "arch={arch} on the {be_name} backend is not yet implemented ({scope})"
    ))
}

/// Refuse an architecture on backends where it is not yet implemented (`step35` runs on CPU,
/// Vulkan, and EP and is refused on Metal; `qwen2vl`, `paddleocr`, `qwen3vl` / `qwen3vlmoe`,
/// `qwen3tts`, `hunyuan_vl`, `moshi`, `cohere2`, `lfm2`, `nomic-bert`, `llama-embed`, `dream`,
/// `llada`, `eagle3`, and `gemma4-assistant` run on CPU, Vulkan, and Metal and are refused on EP;
/// `deepseek2-ocr`, `deepseek41`, `qwen4exp`, `qwen3next`, `mistral-large4`, `hy_v4`,
/// `hy_v4_flash`, `kimi-linear`, `kimi-k3`, `kimi-k31`, `minimax-m3`, `glm5-next`, `nemotron_h` /
/// `nemotron_h_moe`, `lfm2moe`, `falcon-h1`, `granitehybrid`, `plamo2`, `cohere2moe`,
/// `bailingmoe2`, `bailingmoe3`, `dots1`, `dots3note`, `minicpm5_moe`, `afmoe`, `mellum`,
/// `apertus`, `gemma3n`, `llada-moe`, `pockettts`, `zonos3`, `kokoro`, `dflash`, `nomic-bert-moe`,
/// `modern-bert`, `jina-bert-v2`, `jina-bert-v3`, `gemma-embedding`, and `gemma-embedding2` run
/// on CPU and Vulkan and are refused on Metal and EP).
pub fn refuse_unimplemented_arch_on(c: &Config, be_name: &str) -> AResult<()> {
    if c.kokoro {
        check_backend_support(be_name, false, crate::arch::KOKORO)?;
    }
    if c.moshi {
        check_backend_support(be_name, true, crate::arch::MOSHI)?;
    } else if c.pockettts {
        check_backend_support(be_name, false, crate::arch::POCKETTTS)?;
    }
    if c.qwen2vl {
        check_backend_support(be_name, true, crate::arch::QWEN2VL)?;
    } else if c.paddleocr {
        check_backend_support(be_name, true, crate::arch::PADDLEOCR)?;
    } else if c.deepseek2_ocr {
        check_backend_support(be_name, false, crate::arch::DEEPSEEK2_OCR)?;
    }
    if c.zonos3 {
        check_backend_support(be_name, false, crate::arch::ZONOS3)?;
    }
    if c.qwen3tts {
        check_backend_support(be_name, true, crate::arch::QWEN3TTS)?;
    } else if c.qwen3vl {
        let arch = if c.moe.is_some() {
            crate::arch::QWEN3VLMOE
        } else {
            crate::arch::QWEN3VL
        };
        check_backend_support(be_name, true, arch)?;
    }
    if c.hunyuan_vl {
        check_backend_support(be_name, true, crate::arch::HUNYUAN_VL)?;
    }
    if c.is_speculative_drafter() {
        let (arch, allow_metal) = if c.eagle3 {
            (crate::arch::EAGLE3, true)
        } else if c.dflash {
            (crate::arch::DFLASH, false)
        } else {
            (crate::arch::GEMMA4_ASSISTANT, true)
        };
        check_backend_support(be_name, allow_metal, arch)?;
    }
    if c.is_embedding_only() && !c.kokoro {
        let (arch, allow_metal) = if c.modern_bert {
            (crate::arch::MODERN_BERT, false)
        } else if c.jina_bert_v2 {
            (crate::arch::JINA_BERT_V2, false)
        } else if c.jina_bert_v3 {
            (crate::arch::JINA_BERT_V3, false)
        } else if c.nomic_bert_moe {
            (crate::arch::NOMIC_BERT_MOE, false)
        } else if c.nomic_bert {
            (crate::arch::NOMIC_BERT, true)
        } else if c.gemma_embedding2 {
            (crate::arch::GEMMA_EMBEDDING2, false)
        } else if c.gemma_embedding {
            (crate::arch::GEMMA_EMBEDDING, false)
        } else {
            (crate::arch::LLAMA_EMBED, true)
        };
        check_backend_support(be_name, allow_metal, arch)?;
    }
    if c.is_text_diffusion() {
        let (arch, allow_metal) = if c.llada_moe {
            (crate::arch::LLADA_MOE, false)
        } else if c.llada {
            (crate::arch::LLADA, true)
        } else {
            (crate::arch::DREAM, true)
        };
        check_backend_support(be_name, allow_metal, arch)?;
    }
    if c.gemma3n && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::GEMMA3N
        ));
    }
    if c.lfm2 {
        let (arch, allow_metal) = if c.moe.is_some() {
            (crate::arch::LFM2MOE, false)
        } else {
            (crate::arch::LFM2, true)
        };
        check_backend_support(be_name, allow_metal, arch)?;
    }
    if c.falcon_h1 && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::FALCON_H1
        ));
    }
    if c.granite_hybrid && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::GRANITE_HYBRID
        ));
    }
    if c.plamo2 && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::PLAMO2
        ));
    }
    if c.cohere2 {
        let (arch, allow_metal) = if c.moe.is_some() {
            (crate::arch::COHERE2MOE, false)
        } else {
            (crate::arch::COHERE2, true)
        };
        check_backend_support(be_name, allow_metal, arch)?;
    }
    if c.bailingmoe2 && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::BAILINGMOE2
        ));
    }
    if c.bailingmoe3 && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::BAILINGMOE3
        ));
    }
    if c.dots1 && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::DOTS1
        ));
    }
    if c.dots3note && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::DOTS3NOTE
        ));
    }
    if c.minicpm5_moe && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::MINICPM5_MOE
        ));
    }
    if c.afmoe && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::AFMOE
        ));
    }
    if c.mellum && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::MELLUM
        ));
    }
    if c.apertus && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            crate::arch::APERTUS
        ));
    }
    if c.deepseek41 && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch=deepseek41 on the {be_name} backend is not yet implemented (CPU and Vulkan only)"
        ));
    }
    if c.qwen4exp && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch=qwen4exp on the {be_name} backend is not yet implemented (CPU and Vulkan only)"
        ));
    }
    if c.qwen3next && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch=qwen3next on the {be_name} backend is not yet implemented (CPU and Vulkan only)"
        ));
    }
    if c.step35 && be_name == "metal" {
        return Err(anyhow!(
            "arch=step35 on the {be_name} backend is not yet implemented (Metal lacks PostAct clamp)"
        ));
    }
    if c.hy_v4 && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch=hy_v4 on the {be_name} backend is not yet implemented (CPU and Vulkan only)"
        ));
    }
    if c.hy_v4_flash && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch=hy_v4_flash on the {be_name} backend is not yet implemented (CPU and Vulkan only)"
        ));
    }
    if c.mistral_large4 && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch=mistral-large4 on the {be_name} backend is not yet implemented (CPU and Vulkan only)"
        ));
    }
    if c.nemotron_h && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch=nemotron_h on the {be_name} backend is not yet implemented (CPU and Vulkan only)"
        ));
    }
    if c.kimi_linear && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch=kimi-linear on the {be_name} backend is not yet implemented (CPU and Vulkan only)"
        ));
    }
    if c.minimax_m3 && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch=minimax-m3 on the {be_name} backend is not yet implemented (CPU and Vulkan only)"
        ));
    }
    if c.glm5_next && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch=glm5-next on the {be_name} backend is not yet implemented (CPU and Vulkan only)"
        ));
    }
    if c.kimi_k3 && !matches!(be_name, "cpu" | "vulkan") {
        return Err(anyhow!(
            "arch={} on the {be_name} backend is not yet implemented (CPU and Vulkan only)",
            if c.kimi_k31 { "kimi-k31" } else { "kimi-k3" }
        ));
    }
    refuse_unimplemented_arch(c)
}

/// Refuse a compressed layer on a backend other than the CPU. Runs before the weight upload.
pub(super) fn refuse_dsv4_compressed_on_gpu(be: &dyn Backend, c: &Config) -> AResult<()> {
    // DeepSeek V4's compressed tiers on a GPU backend. Their graph (`Op::GatherRows`,
    // `Op::CompressPool`, the compressor ring persisted through `Op::Copy` into an f32 Input, the
    // two-segment `Op::Attention`) is checked against llama.cpp on the CPU interpreter only; no GPU
    // backend has run it. Refused before the weight upload and the cache
    // allocation, unlike the tier refusals of [`refuse_dsv4_shapes`], which run after the upload
    // on purpose so that every tensor of a V4 file is validated first; this one does not depend on
    // the tensors.
    if c.deepseek4
        && !c.deepseek41
        && be.name() != "cpu"
        && let Some(l) = (0..c.n_layer).find(|&l| c.layer_compress_ratio(l) != 0)
    {
        return Err(anyhow!(
            "arch=deepseek4 (DeepSeek V4) layer {l} has compress_ratio {}: the compressed \
                 tiers run on the CPU backend only so far, and this is the {} backend. Select the \
                 CPU backend with `--dev cpu`, `INFR_DEV=cpu`, or `dev = \"cpu\"` under \
                 `[device]` in the config file. See docs/models/deepseek-v4.md § \"Status\".",
            c.layer_compress_ratio(l),
            be.name()
        ));
    }
    Ok(())
}

/// Refuse the shapes the emit assumes away. Runs after the weight upload.
pub(super) fn refuse_dsv4_shapes(c: &Config, nh: usize) -> AResult<()> {
    // DeepSeek V4: every tier emits (hyper-connections, MQA attention with sinks and the grouped
    // output projection, the HCA and CSA compressors with the CSA tier's lightning indexer and the
    // two-segment attention, MoE with the per-layer SwiGLU clamp under EITHER routing — the router
    // bias, or the `ffn_gate_tid2eid` hash table); a compressed layer on a GPU is refused by
    // [`refuse_dsv4_compressed_on_gpu`]. What is left below is the shape facts the emit assumes,
    // refused by name rather than run into plausible wrong numbers. Placed after the weight upload
    // on purpose, exactly as the deepseek32 slice was: a `deepseek4` GGUF still gets every tensor
    // it declares validated end to end. See docs/models/deepseek-v4.md § "The compressed tiers in
    // the emit".
    if c.deepseek4 {
        // The lightning indexer of a ratio-4 layer ropes the same `rope_dim` tail of its heads as
        // every other head of the layer (`build_lid_top_k`'s `n_rot()`), so its key must be at
        // least that wide. `Config::from_gguf` refuses a narrower one, so this only guards a
        // `Config` built in code.
        let compressed_indexer_layer = if c.deepseek41 {
            (0..c.n_layer).find(|&l| c.layer_compress_ratio(l) != 0)
        } else {
            (0..c.n_layer).find(|&l| c.layer_compress_ratio(l) == 4)
        };
        if let Some(l) = compressed_indexer_layer
            && c.indexer_head_size < c.rope_dim
        {
            return Err(anyhow!(
                "arch={} layer {l} has compress_ratio {}, but the lightning indexer's \
                 attention.indexer.key_length {} is narrower than rope.dimension_count {}, \
                 the tail every head of a compressed layer ropes.",
                if c.deepseek41 {
                    "deepseek41"
                } else {
                    "deepseek4"
                },
                c.layer_compress_ratio(l),
                c.indexer_head_size,
                c.rope_dim,
            ));
        }
        // Hash-routed layers: `Op::GatherI32` reads the token's row of `ffn_gate_tid2eid` and
        // `Op::MoeFfn::expert_ids` runs those experts. Its `[n_used, vocab]` shape is pinned in
        // `wshape.rs` during `wload`; a hash-routed dense layer never enters `upload_moe`,
        // so refuse it here.
        for l in (0..c.n_layer).filter(|&l| c.is_hash_moe_layer(l)) {
            if !c.is_moe_layer(l) {
                return Err(anyhow!(
                    "arch=deepseek4 (DeepSeek V4) layer {l} is hash-routed but is not a MoE layer, \
                     so its `blk.{l}.ffn_gate_tid2eid` selection has no expert bank to select from"
                ));
            }
        }
        // The hyper-connection shape every backend's fixed-size per-token scratch is built for.
        // `Op::HyperConnectMix` asserts both on the host; catching them here names the GGUF key.
        if c.hc_mult == 0 || c.hc_mult > infr_core::graph::HYPER_CONNECT_MAX_MULT as usize {
            return Err(anyhow!(
                "arch=deepseek4: deepseek4.hyper_connection.count = {} is outside 1..={} — every \
                 backend holds a token's whole hc x hc Sinkhorn matrix in a fixed-size array.",
                c.hc_mult,
                infr_core::graph::HYPER_CONNECT_MAX_MULT,
            ));
        }
        if c.hc_sinkhorn_iters == 0 {
            return Err(anyhow!(
                "arch=deepseek4: deepseek4.hyper_connection.sinkhorn_iterations = 0 — the \
                 reference's loop still runs one normalisation over `src` at 0, a shape no config \
                 asks for and one no backend here reproduces."
            ));
        }
        // The `[nope | rope]` head split the three rope sites slice out.
        if c.rope_dim > c.head_dim {
            return Err(anyhow!(
                "arch=deepseek4: rope.dimension_count {} exceeds attention.key_length {} — V4's \
                 head is [nope | rope] with the rotated dims LAST, so the rope width cannot exceed \
                 the head.",
                c.rope_dim,
                c.head_dim,
            ));
        }
        // The grouped output projection's two divisibility facts, both of which would otherwise
        // surface as a wrong `w_off` rather than an error.
        if c.o_group_count == 0 || !(nh * c.head_dim).is_multiple_of(c.o_group_count) {
            return Err(anyhow!(
                "arch=deepseek4: attention.output_group_count {} must divide n_head*key_length {}",
                c.o_group_count,
                nh * c.head_dim,
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::refuse_unimplemented_arch_on;
    use crate::Config;

    #[test]
    fn step35_allows_cpu_and_vulkan_and_refuses_metal() {
        let cfg = Config {
            step35: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "expert_parallel").is_ok());
        let err = refuse_unimplemented_arch_on(&cfg, "metal")
            .expect_err("Metal must refuse step35")
            .to_string();
        assert!(err.contains("step35") && err.contains("metal"), "{err}");
    }

    #[test]
    fn qwen3next_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            qwen3next: true,
            ..Config::default()
        };
        for be in ["cpu", "vulkan"] {
            assert!(refuse_unimplemented_arch_on(&cfg, be).is_ok(), "{be}");
        }
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal and ep must refuse qwen3next")
                .to_string();
            assert!(
                err.contains("qwen3next") && err.contains("not yet implemented"),
                "{be}: {err}"
            );
        }
    }

    #[test]
    fn mistral_large4_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            mistral_large4: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse mistral-large4")
                .to_string();
            assert!(
                err.contains("mistral-large4") && err.contains("CPU and Vulkan only"),
                "{be}: {err}"
            );
        }
    }

    #[test]
    fn nemotron_h_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            nemotron_h: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse nemotron_h")
                .to_string();
            assert!(
                err.contains("nemotron_h") && err.contains("CPU and Vulkan only"),
                "{be}: {err}"
            );
        }
    }

    #[test]
    fn minimax_m3_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            minimax_m3: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse minimax-m3")
                .to_string();
            assert!(
                err.contains("minimax-m3") && err.contains("CPU and Vulkan only"),
                "{be}: {err}"
            );
        }
    }

    #[test]
    fn hy_v4_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            hy_v4: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse hy_v4")
                .to_string();
            assert!(
                err.contains("hy_v4") && err.contains("CPU and Vulkan only"),
                "{be}: {err}"
            );
        }
    }

    #[test]
    fn hy_v4_flash_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            hy_v4_flash: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse hy_v4_flash")
                .to_string();
            assert!(
                err.contains("hy_v4_flash") && err.contains("CPU and Vulkan only"),
                "{be}: {err}"
            );
        }
    }

    #[test]
    fn kimi_linear_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            kimi_linear: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse kimi-linear")
                .to_string();
            assert!(
                err.contains("kimi-linear") && err.contains("CPU and Vulkan only"),
                "{be}: {err}"
            );
        }
    }

    #[test]
    fn glm5_next_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            glm5_next: true,
            hc_mult: 4,
            hc_sinkhorn_iters: 4,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse glm5-next")
                .to_string();
            assert!(
                err.contains("glm5-next") && err.contains("CPU and Vulkan only"),
                "{be}: {err}"
            );
        }
    }

    #[test]
    fn kimi_k3_and_kimi_k31_allow_cpu_and_vulkan_and_refuse_metal_and_ep() {
        for (name, k31) in [("kimi-k3", false), ("kimi-k31", true)] {
            let cfg = Config {
                kimi_k3: true,
                kimi_k31: k31,
                ..Config::default()
            };
            assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
            assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
            for be in ["metal", "expert_parallel"] {
                let err = refuse_unimplemented_arch_on(&cfg, be)
                    .expect_err("metal/EP backend must refuse kimi-k3/kimi-k31")
                    .to_string();
                assert!(
                    err.contains(name) && err.contains("CPU and Vulkan only"),
                    "{be}: {err}"
                );
            }
        }
    }

    #[test]
    fn lfm2_allows_metal_and_lfm2moe_refuses_metal_and_ep() {
        for (name, moe, allow_metal) in [
            ("lfm2", None, true),
            (
                "lfm2moe",
                Some(crate::MoeConfig {
                    n_expert: 4,
                    n_used: 2,
                    n_ff_exp: 16,
                    scale: 1.0,
                    gating: infr_core::graph::MoeGating::Softmax,
                    norm_w: true,
                    weight_before: false,
                    n_expert_groups: 0,
                    n_expert_groups_used: 0,
                }),
                false,
            ),
        ] {
            let cfg = Config {
                lfm2: true,
                moe,
                ..Config::default()
            };
            assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok(), "{name}");
            assert!(
                refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok(),
                "{name}"
            );
            if allow_metal {
                assert!(
                    refuse_unimplemented_arch_on(&cfg, "metal").is_ok(),
                    "{name}"
                );
            } else {
                let err = refuse_unimplemented_arch_on(&cfg, "metal")
                    .expect_err("metal must refuse lfm2moe")
                    .to_string();
                assert!(
                    err.contains(name) && err.contains("CPU and Vulkan only"),
                    "{name} on metal: {err}"
                );
            }
            let err = refuse_unimplemented_arch_on(&cfg, "expert_parallel")
                .expect_err("EP backend must refuse lfm2/lfm2moe")
                .to_string();
            assert!(
                err.contains(name) && err.contains("not yet implemented"),
                "{name} on expert_parallel: {err}"
            );
        }
    }

    #[test]
    fn qwen4exp_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            qwen4exp: true,
            ..Config::default()
        };
        for be in ["cpu", "vulkan"] {
            assert!(refuse_unimplemented_arch_on(&cfg, be).is_ok(), "{be}");
        }
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal and ep must refuse qwen4exp")
                .to_string();
            assert!(
                err.contains("qwen4exp") && err.contains("CPU and Vulkan only"),
                "{be}: {err}"
            );
        }
    }

    #[test]
    fn deepseek41_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            deepseek4: true,
            deepseek41: true,
            ..Config::default()
        };
        for be in ["cpu", "vulkan"] {
            assert!(refuse_unimplemented_arch_on(&cfg, be).is_ok(), "{be}");
        }
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal and ep must refuse deepseek41")
                .to_string();
            assert!(
                err.contains("deepseek41") && err.contains("CPU and Vulkan only"),
                "{be}: {err}"
            );
        }
    }

    #[test]
    fn falcon_h1_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            falcon_h1: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse falcon-h1")
                .to_string();
            assert!(
                err.contains("falcon-h1") && err.contains("CPU and Vulkan only"),
                "unexpected refusal for {be}: {err}"
            );
        }
    }

    #[test]
    fn granite_hybrid_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            granite_hybrid: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse granitehybrid")
                .to_string();
            assert!(
                err.contains("granitehybrid") && err.contains("CPU and Vulkan only"),
                "unexpected refusal for {be}: {err}"
            );
        }
    }

    #[test]
    fn plamo2_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            plamo2: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse plamo2")
                .to_string();
            assert!(
                err.contains("plamo2") && err.contains("CPU and Vulkan only"),
                "unexpected refusal for {be}: {err}"
            );
        }
    }

    #[test]
    fn cohere2_allows_metal_and_cohere2moe_refuses_metal_and_ep() {
        for (name, moe, allow_metal) in [
            ("cohere2", None, true),
            (
                "cohere2moe",
                Some(crate::MoeConfig {
                    n_expert: 4,
                    n_used: 2,
                    n_ff_exp: 16,
                    scale: 1.0,
                    gating: infr_core::graph::MoeGating::Sigmoid,
                    norm_w: false,
                    weight_before: false,
                    n_expert_groups: 0,
                    n_expert_groups_used: 0,
                }),
                false,
            ),
        ] {
            let cfg = Config {
                cohere2: true,
                moe,
                ..Config::default()
            };
            assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok(), "{name}");
            assert!(
                refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok(),
                "{name}"
            );
            if allow_metal {
                assert!(
                    refuse_unimplemented_arch_on(&cfg, "metal").is_ok(),
                    "{name}"
                );
            } else {
                let err = refuse_unimplemented_arch_on(&cfg, "metal")
                    .expect_err("metal must refuse cohere2moe")
                    .to_string();
                assert!(
                    err.contains(name) && err.contains("CPU and Vulkan only"),
                    "{name} on metal: {err}"
                );
            }
            let err = refuse_unimplemented_arch_on(&cfg, "expert_parallel")
                .expect_err("EP backend must refuse cohere2/cohere2moe")
                .to_string();
            assert!(
                err.contains(name) && err.contains("not yet implemented"),
                "{name} on expert_parallel: {err}"
            );
        }
    }

    #[test]
    fn bailingmoe2_and_dots1_allow_cpu_and_vulkan_and_refuse_metal_and_ep() {
        for (name, bailingmoe2, dots1) in [("bailingmoe2", true, false), ("dots1", false, true)] {
            let cfg = Config {
                bailingmoe2,
                dots1,
                ..Config::default()
            };
            assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok(), "{name}");
            assert!(
                refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok(),
                "{name}"
            );
            for be in ["metal", "expert_parallel"] {
                let err = refuse_unimplemented_arch_on(&cfg, be)
                    .expect_err("metal/EP backend must refuse bailingmoe2/dots1")
                    .to_string();
                assert!(
                    err.contains(name) && err.contains("CPU and Vulkan only"),
                    "{name} on {be}: {err}"
                );
            }
        }
    }

    #[test]
    fn minicpm5_moe_and_afmoe_allow_cpu_and_vulkan_and_refuse_metal_and_ep() {
        for (name, minicpm5_moe, afmoe) in [("minicpm5_moe", true, false), ("afmoe", false, true)] {
            let cfg = Config {
                minicpm5_moe,
                afmoe,
                ..Config::default()
            };
            assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok(), "{name}");
            assert!(
                refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok(),
                "{name}"
            );
            for be in ["metal", "expert_parallel"] {
                let err = refuse_unimplemented_arch_on(&cfg, be)
                    .expect_err("metal/EP backend must refuse minicpm5_moe/afmoe")
                    .to_string();
                assert!(
                    err.contains(name) && err.contains("CPU and Vulkan only"),
                    "{name} on {be}: {err}"
                );
            }
        }
    }

    #[test]
    fn mellum_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            mellum: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse mellum")
                .to_string();
            assert!(
                err.contains("mellum") && err.contains("CPU and Vulkan only"),
                "mellum on {be}: {err}"
            );
        }
    }

    #[test]
    fn bailingmoe3_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            bailingmoe3: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse bailingmoe3")
                .to_string();
            assert!(
                err.contains("bailingmoe3") && err.contains("CPU and Vulkan only"),
                "bailingmoe3 on {be}: {err}"
            );
        }
    }

    #[test]
    fn dots3note_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            dots3note: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse dots3note")
                .to_string();
            assert!(
                err.contains("dots3note") && err.contains("CPU and Vulkan only"),
                "dots3note on {be}: {err}"
            );
        }
    }

    #[test]
    fn gemma3n_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            gemma3n: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse gemma3n")
                .to_string();
            assert!(
                err.contains("gemma3n") && err.contains("CPU and Vulkan only"),
                "gemma3n on {be}: {err}"
            );
        }
    }

    #[test]
    fn apertus_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            apertus: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse apertus")
                .to_string();
            assert!(
                err.contains("apertus") && err.contains("CPU and Vulkan only"),
                "apertus on {be}: {err}"
            );
        }
    }

    #[test]
    fn nomic_bert_allows_metal_and_other_berts_refuse_metal_and_ep() {
        for (cfg, name, allow_metal) in [
            (
                Config {
                    nomic_bert: true,
                    ..Config::default()
                },
                "nomic-bert",
                true,
            ),
            (
                Config {
                    nomic_bert: true,
                    nomic_bert_moe: true,
                    ..Config::default()
                },
                "nomic-bert-moe",
                false,
            ),
            (
                Config {
                    modern_bert: true,
                    ..Config::default()
                },
                "modern-bert",
                false,
            ),
            (
                Config {
                    jina_bert_v2: true,
                    ..Config::default()
                },
                "jina-bert-v2",
                false,
            ),
            (
                Config {
                    jina_bert_v3: true,
                    ..Config::default()
                },
                "jina-bert-v3",
                false,
            ),
        ] {
            assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok(), "{name}");
            assert!(
                refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok(),
                "{name}"
            );
            if allow_metal {
                assert!(
                    refuse_unimplemented_arch_on(&cfg, "metal").is_ok(),
                    "{name}"
                );
            } else {
                let err = refuse_unimplemented_arch_on(&cfg, "metal")
                    .expect_err("metal backend must refuse encoder")
                    .to_string();
                assert!(
                    err.contains(name) && err.contains("CPU and Vulkan only"),
                    "{name} on metal: {err}"
                );
            }
            let err = refuse_unimplemented_arch_on(&cfg, "expert_parallel")
                .expect_err("EP backend must refuse encoder")
                .to_string();
            assert!(
                err.contains(name) && err.contains("not yet implemented"),
                "{name} on expert_parallel: {err}"
            );
        }
    }

    #[test]
    fn llama_embed_allows_metal_and_gemma_embed_refuses_metal_and_ep() {
        for (mut cfg, name, allow_metal) in [
            (
                Config {
                    gemma_embedding: true,
                    ..Config::default()
                },
                "gemma-embedding",
                false,
            ),
            (
                Config {
                    gemma_embedding2: true,
                    ..Config::default()
                },
                "gemma-embedding2",
                false,
            ),
            (
                Config {
                    llama_embed: true,
                    ..Config::default()
                },
                "llama-embed",
                true,
            ),
        ] {
            cfg.n_layer = 1;
            assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok(), "{name}");
            assert!(
                refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok(),
                "{name}"
            );
            if allow_metal {
                assert!(
                    refuse_unimplemented_arch_on(&cfg, "metal").is_ok(),
                    "{name}"
                );
            } else {
                let err = refuse_unimplemented_arch_on(&cfg, "metal")
                    .expect_err("metal backend must refuse gemma encoder")
                    .to_string();
                assert!(
                    err.contains(name) && err.contains("CPU and Vulkan only"),
                    "{name} on metal: {err}"
                );
            }
            let err = refuse_unimplemented_arch_on(&cfg, "expert_parallel")
                .expect_err("EP backend must refuse encoder")
                .to_string();
            assert!(
                err.contains(name) && err.contains("not yet implemented"),
                "{name} on expert_parallel: {err}"
            );
        }
    }

    #[test]
    fn dream_and_llada_allow_metal_and_llada_moe_refuses_metal_and_ep() {
        for (cfg, name, allow_metal) in [
            (
                Config {
                    dream: true,
                    ..Config::default()
                },
                "dream",
                true,
            ),
            (
                Config {
                    llada: true,
                    ..Config::default()
                },
                "llada",
                true,
            ),
            (
                Config {
                    llada_moe: true,
                    ..Config::default()
                },
                "llada-moe",
                false,
            ),
        ] {
            assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok(), "{name}");
            assert!(
                refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok(),
                "{name}"
            );
            if allow_metal {
                assert!(
                    refuse_unimplemented_arch_on(&cfg, "metal").is_ok(),
                    "{name}"
                );
            } else {
                let err = refuse_unimplemented_arch_on(&cfg, "metal")
                    .expect_err("metal backend must refuse llada-moe")
                    .to_string();
                assert!(
                    err.contains(name) && err.contains("CPU and Vulkan only"),
                    "{name} on metal: {err}"
                );
            }
            let err = refuse_unimplemented_arch_on(&cfg, "expert_parallel")
                .expect_err("EP backend must refuse text diffusion")
                .to_string();
            assert!(
                err.contains(name) && err.contains("not yet implemented"),
                "{name} on expert_parallel: {err}"
            );
        }
    }

    #[test]
    fn eagle3_and_gemma4_assistant_allow_metal_and_dflash_refuses_metal_and_ep() {
        for (cfg, name, allow_metal) in [
            (
                Config {
                    eagle3: true,
                    ..Config::default()
                },
                "eagle3",
                true,
            ),
            (
                Config {
                    dflash: true,
                    ..Config::default()
                },
                "dflash",
                false,
            ),
            (
                Config {
                    gemma4_assistant: true,
                    ..Config::default()
                },
                "gemma4-assistant",
                true,
            ),
        ] {
            assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok(), "{name}");
            assert!(
                refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok(),
                "{name}"
            );
            if allow_metal {
                assert!(
                    refuse_unimplemented_arch_on(&cfg, "metal").is_ok(),
                    "{name}"
                );
            } else {
                let err = refuse_unimplemented_arch_on(&cfg, "metal")
                    .expect_err("metal backend must refuse dflash")
                    .to_string();
                assert!(
                    err.contains(name) && err.contains("CPU and Vulkan only"),
                    "{name} on metal: {err}"
                );
            }
            let err = refuse_unimplemented_arch_on(&cfg, "expert_parallel")
                .expect_err("EP backend must refuse speculative drafter")
                .to_string();
            assert!(
                err.contains(name) && err.contains("not yet implemented"),
                "{name} on expert_parallel: {err}"
            );
        }
    }

    #[test]
    fn qwen2vl_and_paddleocr_allow_metal_and_deepseek2_ocr_refuses_metal_and_ep() {
        for (cfg, name, allow_metal) in [
            (
                Config {
                    qwen2vl: true,
                    ..Config::default()
                },
                "qwen2vl",
                true,
            ),
            (
                Config {
                    paddleocr: true,
                    ..Config::default()
                },
                "paddleocr",
                true,
            ),
            (
                Config {
                    deepseek2_ocr: true,
                    ..Config::default()
                },
                "deepseek2-ocr",
                false,
            ),
        ] {
            assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok(), "{name}");
            assert!(
                refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok(),
                "{name}"
            );
            if allow_metal {
                assert!(
                    refuse_unimplemented_arch_on(&cfg, "metal").is_ok(),
                    "{name}"
                );
            } else {
                let err = refuse_unimplemented_arch_on(&cfg, "metal")
                    .expect_err("metal backend must refuse deepseek2-ocr")
                    .to_string();
                assert!(
                    err.contains(name)
                        && err.contains("CPU and Vulkan only")
                        && err.contains("metal"),
                    "{name} on metal: {err}"
                );
            }
            let err = refuse_unimplemented_arch_on(&cfg, "expert_parallel")
                .expect_err("EP backend must refuse VLM/OCR arch")
                .to_string();
            assert!(
                err.contains(name)
                    && err.contains("not yet implemented")
                    && err.contains("expert_parallel"),
                "{name} on expert_parallel: {err}"
            );
        }
    }

    #[test]
    fn qwen3vl_and_qwen3vlmoe_allow_cpu_vulkan_metal_and_refuse_ep() {
        for (name, moe) in [
            ("qwen3vl", None),
            (
                "qwen3vlmoe",
                Some(crate::MoeConfig {
                    n_expert: 4,
                    n_used: 2,
                    n_ff_exp: 16,
                    scale: 1.0,
                    gating: infr_core::graph::MoeGating::Softmax,
                    norm_w: true,
                    weight_before: false,
                    n_expert_groups: 0,
                    n_expert_groups_used: 0,
                }),
            ),
        ] {
            let cfg = Config {
                qwen3vl: true,
                moe,
                ..Config::default()
            };
            for be in ["cpu", "vulkan", "metal"] {
                assert!(
                    refuse_unimplemented_arch_on(&cfg, be).is_ok(),
                    "{name} on {be}"
                );
            }
            let err = refuse_unimplemented_arch_on(&cfg, "expert_parallel")
                .expect_err("EP backend must refuse qwen3vl/qwen3vlmoe")
                .to_string();
            assert!(
                err.contains(name)
                    && err.contains("CPU, Vulkan, and Metal only")
                    && err.contains("expert_parallel"),
                "{name} on expert_parallel: {err}"
            );
        }
    }

    #[test]
    fn moshi_allows_metal_and_pockettts_refuses_metal_and_ep() {
        for (cfg, name, allow_metal) in [
            (
                Config {
                    moshi: true,
                    ..Config::default()
                },
                "moshi",
                true,
            ),
            (
                Config {
                    pockettts: true,
                    ..Config::default()
                },
                "pockettts",
                false,
            ),
        ] {
            for be in ["cpu", "vulkan"] {
                assert!(
                    refuse_unimplemented_arch_on(&cfg, be).is_ok(),
                    "{name} on {be}"
                );
            }
            if allow_metal {
                assert!(
                    refuse_unimplemented_arch_on(&cfg, "metal").is_ok(),
                    "{name} on metal"
                );
            } else {
                let err = refuse_unimplemented_arch_on(&cfg, "metal")
                    .expect_err("metal backend must refuse pockettts")
                    .to_string();
                assert!(
                    err.contains(name)
                        && err.contains("CPU and Vulkan only")
                        && err.contains("metal"),
                    "{name} on metal: {err}"
                );
            }
            let err = refuse_unimplemented_arch_on(&cfg, "expert_parallel")
                .expect_err("EP backend must refuse audio arch")
                .to_string();
            assert!(
                err.contains(name)
                    && err.contains("not yet implemented")
                    && err.contains("expert_parallel"),
                "{name} on expert_parallel: {err}"
            );
        }
    }

    #[test]
    fn qwen3tts_and_hunyuan_vl_allow_cpu_vulkan_metal_and_refuse_ep() {
        for (name, cfg) in [
            (
                "qwen3tts",
                Config {
                    qwen3vl: true,
                    qwen3tts: true,
                    ..Config::default()
                },
            ),
            (
                "hunyuan_vl",
                Config {
                    hunyuan_vl: true,
                    ..Config::default()
                },
            ),
        ] {
            for be in ["cpu", "vulkan", "metal"] {
                assert!(
                    refuse_unimplemented_arch_on(&cfg, be).is_ok(),
                    "{name} on {be}"
                );
            }
            let err = refuse_unimplemented_arch_on(&cfg, "expert_parallel")
                .expect_err("EP backend must refuse qwen3tts/hunyuan_vl")
                .to_string();
            assert!(
                err.contains(name)
                    && err.contains("CPU, Vulkan, and Metal only")
                    && err.contains("expert_parallel"),
                "{name} on expert_parallel: {err}"
            );
        }
    }

    #[test]
    fn zonos3_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            zonos3: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse zonos3")
                .to_string();
            assert!(
                err.contains("zonos3") && err.contains("CPU and Vulkan only") && err.contains(be),
                "zonos3 on {be}: {err}"
            );
        }
    }

    #[test]
    fn kokoro_allows_cpu_and_vulkan_and_refuses_metal_and_ep() {
        let cfg = Config {
            kokoro: true,
            ..Config::default()
        };
        assert!(refuse_unimplemented_arch_on(&cfg, "cpu").is_ok());
        assert!(refuse_unimplemented_arch_on(&cfg, "vulkan").is_ok());
        for be in ["metal", "expert_parallel"] {
            let err = refuse_unimplemented_arch_on(&cfg, be)
                .expect_err("metal/EP backend must refuse kokoro")
                .to_string();
            assert!(
                err.contains("kokoro") && err.contains("CPU and Vulkan only") && err.contains(be),
                "kokoro on {be}: {err}"
            );
        }
    }
}
