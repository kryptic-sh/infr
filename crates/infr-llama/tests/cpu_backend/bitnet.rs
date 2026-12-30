//! BitNet b1.58.

use super::*;

// ─── Microsoft's BitNet b1.58 (bitnet-b1.58: llama skeleton + SubLN, ternary weights) ──────────
//
// `general.architecture == "bitnet-b1.58"` (see `arch::BITNET_B158`): the llama decoder (RMSNorm,
// NEOX rope, no qk-norm, no attention bias, tied lm_head) with SubLN's two extra RMSNorms
// (`Config::sub_norm`) and a gated squared-ReLU FFN. The reference is Hugging Face transformers'
// BitNet (`fixtures/bitnet_b158_transformers.txt`, see `scripts/bitnet_reference.py`). Plain
// `bitnet` and its TQ2_0 weights have no real-model test.

/// The reference logits; its header says what made them and how to regenerate it.
const REFERENCE: &str = include_str!("../fixtures/bitnet_b158_transformers.txt");

/// infr against `published` (8-bit per-token absmax input rounding), over the fixture's ids. The
/// measured agreement and what SiLU in place of squared ReLU scores are in `docs/models/bitnet.md`.
const MIN_COSINE: f64 = 0.997;
const MAX_DIFFERENCE: f32 = 0.55;

/// Vulkan against the CPU over the whole vocabulary, at every prompt; the measured figures are in
/// `docs/models/bitnet.md`. Wider than the pre-ActQuant float-input bounds because 120 per-layer
/// 8-bit `round_ties_even` boundaries amplify upstream 1-ULP differences by a full quantization
/// step (`±amax/127`); `Op::ActQuant` itself is bit-identical between CPU and Vulkan.
#[cfg(not(target_os = "macos"))]
const GPU_MIN_COSINE: f64 = 0.997;
#[cfg(not(target_os = "macos"))]
const GPU_MAX_DIFFERENCE: f32 = 0.70;

/// One prompt of [`REFERENCE`] and the reference's logits of the sampled vocabulary ids.
struct Prompt {
    ids: Vec<u32>,
    logits: Vec<Logit>,
}

struct Logit {
    id: usize,
    /// As the published model computes it (with per-token 8-bit absmax input rounding).
    published: f32,
    /// Without the published model's 8-bit rounding of linear inputs.
    #[expect(
        dead_code,
        reason = "fixture column retained for comparison against pre-ActQuant runs"
    )]
    float_inputs: f32,
}

fn reference() -> Vec<Prompt> {
    let mut prompts: Vec<Prompt> = Vec::new();
    for line in REFERENCE.lines().filter(|l| !l.starts_with('#')) {
        if let Some(ids) = line.strip_prefix("prompt ") {
            let ids = ids.split(' ').map(|t| t.parse().expect("token id"));
            prompts.push(Prompt {
                ids: ids.collect(),
                logits: Vec::new(),
            });
        } else {
            let mut fields = line.split(' ');
            let mut field = || fields.next().expect("`id published float_inputs`");
            prompts
                .last_mut()
                .expect("a prompt line")
                .logits
                .push(Logit {
                    id: field().parse().expect("vocabulary id"),
                    published: field().parse().expect("logit"),
                    float_inputs: field().parse().expect("logit"),
                });
        }
    }
    let lens: Vec<usize> = prompts.iter().map(|p| p.ids.len()).collect();
    assert_eq!(lens, [6, 64, 512], "the fixture's prompts");
    prompts
}

/// The largest absolute difference of two rows of logits.
fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "rows of different lengths");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, infr_testkit::nan_max)
}

#[test]
fn a_nan_logit_makes_the_bitnet_difference_nan() {
    let want = [1.0f32, -2.0, 3.0];
    assert_eq!(largest_difference(&want, &want), 0.0);
    for got in infr_testkit::nan_plants(&want) {
        assert!(largest_difference(&got, &want).is_nan(), "{got:?}");
        assert!(largest_difference(&want, &got).is_nan(), "{got:?}");
    }
}

fn bitnet_b1_58_2b() -> Option<PathBuf> {
    find_gguf("microsoft/bitnet-b1.58-2B-4T-gguf", "ggml-model-i2_s.gguf")
}

/// `Config::from_gguf` on Microsoft's file: SubLN, the NEOX row-permute and the squared-ReLU FFN,
/// and none of the qk-norm / qkv-bias / gemma / moe / qwen35 gates.
#[test]
#[ignore = "needs bitnet-b1.58-2B-4T in the HF cache"]
fn cpu_bitnet_config_sets_sub_norm_and_neox_rope() {
    let path = need_model!(bitnet_b1_58_2b(), "bitnet-b1.58-2B-4T");
    let g = infr_gguf::Gguf::open(&path).expect("open bitnet gguf");
    assert_eq!(
        g.metadata().str("general.architecture"),
        Some("bitnet-b1.58"),
        "fixture is not Microsoft's BitNet GGUF"
    );
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    assert_eq!(cfg.ffn_act, Some(infr_core::Activation::ReluSquared));
    assert!(cfg.sub_norm, "bitnet must set Config::sub_norm (SubLN)");
    assert!(
        cfg.permute_qk_neox,
        "bitnet uses NEOX rope (like qwen2) — must permute q/k rows at load"
    );
    assert!(!cfg.qk_norm, "bitnet has no learned q/k-norm");
    assert!(!cfg.qkv_bias, "bitnet has no attention bias");
    assert!(!cfg.gemma && !cfg.gemma4, "bitnet is not a gemma variant");
    assert!(!cfg.qwen35, "bitnet is not qwen35");
    assert!(cfg.moe.is_none(), "bitnet is a dense (non-MoE) model");
    // Confirmed from the GGUF metadata.
    assert_eq!(cfg.n_layer, 30);
    assert_eq!(cfg.n_head, 20);
    assert_eq!(cfg.n_kv, 5);
    assert_eq!(cfg.head_dim, 128);
    assert_eq!(cfg.n_ff, 6912);
    assert_eq!(cfg.n_embd, 2560);
    assert_eq!(cfg.vocab, 128256);
}

/// The CPU backend's last-position logits against transformers' at each of the fixture's prompts,
/// and the published model's top token. The first prompt is "The capital of France is".
#[test]
#[ignore = "needs bitnet-b1.58-2B-4T in the HF cache"]
fn cpu_bitnet_prefill_matches_transformers() {
    let path = need_model!(bitnet_b1_58_2b(), "bitnet-b1.58-2B-4T");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    for (i, prompt) in reference().iter().enumerate() {
        let n = prompt.ids.len();
        let last = model.prefill_logits_cpu(&prompt.ids).expect("cpu prefill");
        assert_eq!(last.len(), model.config().vocab, "logits shape");
        assert!(
            last.iter().all(|v| v.is_finite()),
            "non-finite logit in the bitnet prefill output at {n} tokens"
        );
        let got: Vec<f32> = prompt.logits.iter().map(|l| last[l.id]).collect();
        let want: Vec<f32> = prompt.logits.iter().map(|l| l.published).collect();
        let cos = cosine(&got, &want);
        let worst = largest_difference(&got, &want);
        eprintln!("bitnet at {n} tokens: cosine {cos}, largest difference {worst}");
        assert!(cos >= MIN_COSINE, "at {n} tokens: cosine {cos}");
        assert!(
            worst <= MAX_DIFFERENCE,
            "at {n} tokens: largest difference {worst}"
        );
        // The fixture holds the reference's largest logits, so the largest it holds is the
        // reference's top token.
        let published = prompt
            .logits
            .iter()
            .max_by(|a, b| a.published.total_cmp(&b.published))
            .expect("the prompt's logits")
            .id;
        let top = top_k(&last, 1)[0].0;
        assert_eq!(top, published, "top token at {n} tokens");
        if i == 0 {
            let decoded = model.decode(&[top as u32]).expect("decode");
            assert_eq!(decoded, " Paris");
        }
    }
}

/// bitnet's causal prompt prefill through the Vulkan seam vs the CPU oracle, at each of the
/// fixture's prompts. Bit-identical isn't expected (CPU f32 vs Vulkan f16), so this locks the #1
/// next token, a tight whole-vocab cosine and the largest logit difference.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_bitnet() {
    let path = need_model!(bitnet_b1_58_2b(), "bitnet-b1.58-2B-4T");
    need_resident_room!(path, "bitnet-b1.58-2B-4T");
    need_resident_vram!(path, "bitnet-b1.58-2B-4T");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    for (i, prompt) in reference().into_iter().enumerate() {
        let n = prompt.ids.len();
        if i > 0 {
            settle_freed_vram(None);
        }
        let cpu_last = model.prefill_logits_cpu(&prompt.ids).expect("cpu prefill");
        let gpu_last = model
            .prefill_logits_vulkan(&prompt.ids)
            .expect("vulkan prefill");
        assert!(
            gpu_last.iter().all(|v| v.is_finite()),
            "non-finite logit in the Vulkan bitnet prefill output at {n} tokens"
        );
        let (cpu_top, gpu_top) = (top_k(&cpu_last, 5), top_k(&gpu_last, 5));
        eprintln!("cpu top-5: {cpu_top:?}\nvulkan top-5: {gpu_top:?}");
        assert_eq!(
            cpu_top[0].0, gpu_top[0].0,
            "CPU/Vulkan top token diverged at {n} tokens: cpu={:?} vulkan={:?}",
            cpu_top[0], gpu_top[0]
        );
        let cos = cosine(&cpu_last, &gpu_last);
        let worst = largest_difference(&cpu_last, &gpu_last);
        eprintln!("cpu/vulkan at {n} tokens: cosine {cos}, largest difference {worst}");
        assert!(
            cos >= GPU_MIN_COSINE,
            "CPU/Vulkan last-row logits diverged at {n} tokens: cosine={cos}"
        );
        assert!(
            worst <= GPU_MAX_DIFFERENCE,
            "CPU/Vulkan last-row logits diverged at {n} tokens: largest difference {worst}"
        );
    }
}
