use super::*;
use Activation::{Gelu, GeluErf, ReluSquared, Silu, SwigluOai};
use std::path::PathBuf;

/// A file in the temp directory holding `bytes`, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!("infr-peek-{name}-{}", std::process::id()));
        std::fs::write(&path, bytes).expect("write the scratch file");
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Calls `check` with a damaged file and with one that is not there: neither is "some other kind
/// of model".
fn with_unopenable(tag: &str, check: impl Fn(&std::path::Path)) {
    let damaged = Scratch::new(tag, b"GGUF");
    check(&damaged.0);
    check(&damaged.0.with_extension("missing"));
}

/// The message names the file, so a warning made of it says which one.
fn assert_names(error: &infr_gguf::Error, path: &std::path::Path) {
    let why = error.to_string();
    assert!(why.contains(&path.display().to_string()), "{why}");
}

#[test]
fn sampling_header_reports_a_file_it_cannot_open() {
    with_unopenable("sampling", |path| {
        assert_names(&sampling_header(path).expect_err("unopenable"), path);
    });
}

#[test]
fn has_mtp_head_reports_a_file_it_cannot_open() {
    with_unopenable("mtp", |path| {
        assert_names(
            &crate::mtp::has_mtp_head(path).expect_err("unopenable"),
            path,
        );
    });
}

/// A file infr does not read answers "no" to each peek; loading it says why.
#[test]
fn a_header_peek_passes_over_a_file_infr_does_not_read() {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(99u32.to_le_bytes());
    bytes.extend([0; 16]);
    let unread = Scratch::new("version", &bytes);
    let header = sampling_header(&unread.0).expect("passes");
    assert_eq!(header.arch, None);
    assert_eq!(header.declared, DeclaredSampling::default());
    assert!(header.unapplied.is_empty());
    assert!(!crate::mtp::has_mtp_head(&unread.0).expect("passes"));
}

/// Every architecture in [`ALL`] has the gated-FFN activation stated here, and no other string
/// has one.
#[test]
fn every_architecture_states_its_ffn_activation() {
    let stated = [
        (LLAMA, Silu),
        (MISTRAL3, Silu),
        (LLAMA4, Silu),
        (QWEN2, Silu),
        (QWEN3, Silu),
        (QWEN3_MOE, Silu),
        (QWEN3VL, Silu),
        (QWEN3VLMOE, Silu),
        (QWEN3TTS, Silu),
        (GEMMA3, Gelu),
        (GEMMA3N, Gelu),
        (GEMMA4, Gelu),
        (DIFFUSION_GEMMA, Gelu),
        (BITNET, Silu),
        (BITNET_B158, ReluSquared),
        (DEEPSEEK, Silu),
        (DEEPSEEK2, Silu),
        (MISTRAL4, Silu),
        (DEEPSEEK32, Silu),
        (DEEPSEEK4, Silu),
        (DEEPSEEK41, Silu),
        (QWEN35, Silu),
        (QWEN35_MOE, Silu),
        (QWEN3NEXT, Silu),
        (QWEN4EXP, Silu),
        (SMOLLM3, Silu),
        (ERNIE4_5, Silu),
        (ERNIE4_5_MOE, Silu),
        (LFM2, Silu),
        (LFM2MOE, Silu),
        (LFM3, Silu),
        (GPT_OSS, SwigluOai),
        (MINIMAX_M2, Silu),
        (MINIMAX_M3, SwigluOai),
        (SEED_OSS, Silu),
        (HUNYUAN_DENSE, Silu),
        (HUNYUAN_MOE, Silu),
        (HUNYUAN_VL, Silu),
        (HY_V3, Silu),
        (HY_V4, Silu),
        (HY_V4_FLASH, Silu),
        (MIMO2, Silu),
        (STEP35, Silu),
        (GLM_DSA, Silu),
        (GLM5_NEXT, Silu),
        (MISTRAL_LARGE4, Silu),
        (NEMOTRON_H, ReluSquared),
        (NEMOTRON_H_MOE, ReluSquared),
        (FALCON_H1, Silu),
        (GRANITE_HYBRID, Silu),
        (PLAMO2, Silu),
        (COHERE2, Silu),
        (COHERE2MOE, Silu),
        (BAILINGMOE2, Silu),
        (BAILINGMOE3, Silu),
        (DOTS1, Silu),
        (DOTS3NOTE, Silu),
        (MINICPM5_MOE, Silu),
        (AFMOE, Silu),
        (MELLUM, Silu),
        (APERTUS, Silu),
        (NOMIC_BERT, Silu),
        (NOMIC_BERT_MOE, Gelu),
        (GEMMA_EMBEDDING, Gelu),
        (GEMMA_EMBEDDING2, Gelu),
        (LLAMA_EMBED, Silu),
        (MODERN_BERT, GeluErf),
        (JINA_BERT_V2, Gelu),
        (JINA_BERT_V3, Gelu),
        (DREAM, Silu),
        (LLADA, Silu),
        (LLADA_MOE, Silu),
        (KIMI_LINEAR, Silu),
        (
            KIMI_K3,
            Activation::Situ {
                beta: 1.0,
                linear_beta: 0.0,
            },
        ),
        (
            KIMI_K31,
            Activation::Situ {
                beta: 1.0,
                linear_beta: 0.0,
            },
        ),
        (EAGLE3, Silu),
        (DFLASH, Silu),
        (GEMMA4_ASSISTANT, Gelu),
        (QWEN2VL, Silu),
        (PADDLEOCR, Silu),
        (DEEPSEEK2_OCR, Silu),
        (MOSHI, Silu),
        (POCKETTTS, Gelu),
        (ZONOS3, Silu),
        (KOKORO, Gelu),
    ];
    assert_eq!(stated.map(|(arch, _)| arch).as_slice(), ALL);
    for (arch, act) in stated {
        assert_eq!(ffn_activation(arch), Some(act), "{arch}");
    }
    assert_eq!(ffn_activation("mamba"), None);
}
