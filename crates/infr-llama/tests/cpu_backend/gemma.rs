//! Gemma 3 and Gemma 4 goldens and Vulkan seam parity.

use super::*;

/// gemma3 (SWA + dual-rope + GeGLU + sandwich norms, hd=256) through the Vulkan seam.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_gemma3() {
    let path = need_model!(gemma3_1b(), "gemma-3-1b");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is the capital of France? Answer briefly.", 16);
}

/// gemma3 Q2_K — unsloth's Q2_K here is a MIXED quant whose ffn up/gate and attn_q are IQ4_NL
/// (down/o/kv are Q3_K, embeddings Q2_K/Q5_0): the only in-tree model file exercising the IQ4_NL
/// warp-GEMM family (native_gemm_warp_iq4nl_{,n128,sk,ag,n128_ag,sk_ag}) and the word-parallel
/// IQ4_NL `dqblk` in the decode GEMV end-to-end.
///
/// NOT the strict token-for-token compare: at 2-bit this 1B model near-ties its greedy argmax
/// within a handful of tokens on every prompt tried ("Paris"+"."-vs-"\n", "One"+","-vs-" ") and
/// the f16-GPU/f32-CPU split forks it into an equally-coherent alternative — verified forking
/// IDENTICALLY on the pre-IQ4_NL-warp tree, so it's the model, not the kernels. A real dequant
/// or GEMM bug corrupts the context and diverges immediately; assert a substantial common prefix
/// instead.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_gemma3_q2k_iq4nl() {
    let path = need_model!(gemma3_1b_q2k(), "gemma-3-1b Q2_K");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let rendered = model
        .render_chat("Count from one to five, digits only.")
        .expect("render chat");
    let mut cpu_txt = String::new();
    model
        // REFERENCE oracle — see `seam_vulkan_matches_cpu`'s doc: at Q2_K the production CPU
        // kernels' int8-activation error is what moves tokens, not the GPU.
        .generate_cpu_reference(&rendered, 16, None, |p| cpu_txt.push_str(p))
        .expect("cpu gen");
    let gpu_txt = model
        .generate_dense_vulkan(&rendered, 16)
        .expect("vulkan seam gen");
    let (ct, gt) = (cpu_txt.trim(), gpu_txt.trim());
    let common = ct
        .char_indices()
        .zip(gt.chars())
        .take_while(|((_, a), b)| a == b)
        .count();
    assert!(
        common >= 16,
        "gemma3 Q2_K (IQ4_NL) seam diverged from the CPU oracle too early \
         (common prefix {common} chars):\ncpu: {ct:?}\ngpu: {gt:?}"
    );
}

/// gemma4 (heterogeneous head dims 256/512, V-norm, freq_factors, softcap) through the Vulkan seam.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_gemma4() {
    let path = need_model!(gemma4_12b(), "gemma-4-12b");
    need_resident_room!(path, "gemma-4-12b");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is 2+2? Answer briefly.", 12);
}

/// gemma4 E2B (per-layer embeddings, KV/FFN sharing) through the Vulkan seam (per-token prefill —
fn gemma4_e2b() -> Option<PathBuf> {
    find_gguf("unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-Q4_K_M.gguf")
}

// Captured + verified coherent (gemma4 E2B: per-layer input embeds + KV sharing): "The capital of
// France is **Paris**.", a brave-knight story ("Sir Kaelan … kingdom of Eldoria …").
const GEMMA4_E2B_GOLDEN: &[(&str, usize, u64)] = &[
    (
        "The capital of France is",
        32,
        0x689e792098786962, // channel-thought reasoning ("…Analyze the Request… factual question")
    ),
    (
        "Tell me a short story about a brave knight.",
        48,
        0x8909237b9419d782, // channel-thought reasoning (story planning process)
    ),
];

/// gemma4-E2B (per-layer token embeddings) through the Vulkan seam.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_gemma4_e2b() {
    let path = need_model!(gemma4_e2b(), "gemma-4-E2B");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is 2+2? Answer briefly.", 12);
}

/// A STREAMED gemma4-E2B keeps the chunk-major order, and a GATE is what makes it — not a panic.
///
/// E2B's layer stack reads `per_layer_inp`, which the graph PROLOGUE builds, so a layer span
/// starting past layer 0 would read an unbound tensor; `build_graph` asserts exactly that. E2B does
/// take the batched-prefill path, so once a streamed model defaulted to layer-major that assert
/// became reachable: `infr bench <e2b> --set paging.cache=200m` panicked with "gemma4-E2B cannot
/// start a layer span past layer 0". `seam::layer_major_prefill` now refuses the architecture and
/// warns.
///
/// The assertion is token identity against the resident run, so this fails both if the gate is
/// removed (panic) and if some later span-capable E2B path returns different tokens.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_streamed_e2b_stays_chunk_major() {
    let path = need_model!(gemma4_e2b(), "gemma-4-E2B");
    let mut _tlk = test_serial_lock();
    let n = 8usize;

    let model = model_default(&path);
    // Several chunks: only a multi-chunk prefill builds more than one span at all.
    let long = "Explain in detail how a transformer processes a sequence of tokens. ".repeat(8);
    let rendered = model.render_chat(&long).expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");
    let pin_chunk = |c: &mut infr_llama::EngineConfig| {
        c.device.ubatch = Some(64);
        c.device.ubatch_specified = true;
    };

    let mut resident_ids = Vec::new();
    model_cfg(&path, pin_chunk)
        .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
        .expect("resident gpu gen");

    // Small enough to force the streaming path, where `layer_major` defaults ON for every other
    // architecture — which is the case that used to panic here.
    let mut streamed_ids = Vec::new();
    model_cfg(&path, |c| {
        pin_chunk(c);
        c.paging.cache = Some(infr_core::SizeSpec::Bytes(200 * 1024 * 1024));
    })
    .generate_vulkan_ids(&prompt_ids, n, |id| streamed_ids.push(id))
    .expect("streamed e2b gpu gen must not panic on a layer span");

    assert_eq!(
        streamed_ids, resident_ids,
        "streamed E2B diverged from the all-resident GPU run"
    );
}

// ─── Gemma 3 (dense) ────────────────────────────────────────────────────────────

#[cfg(not(target_os = "macos"))]
fn gemma3_1b_q2k() -> Option<PathBuf> {
    find_gguf("unsloth/gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q2_K.gguf")
}

// Captured + verified coherent: "The capital of France is Paris. 😊", a brave-knight short story
// ("The rain in Silverwood always tasted of regret"). Re-blessed: dense Q5_0 Linear
// onto the int8 kernel, then the attention-SIMD reassociation, then the Q8_0 sub-256-in_f fix
// (gemma3-1b's 1152-dim projections are Q8_0, whose CPU dot previously TRUNCATED to 1024 elems —
// see vec_dot_q8_0 routing). The corrected output is token-identical to the Vulkan backend
// (independent int8 impl), so this bless fixes a wrong golden, not a precision drift.
//
// Re-blessed 2026-11-17 when one-row Q5_0 Linear (gemma3-1b's attn_q/attn_k/ffn_gate/ffn_up) moved
// from an f32 dot onto the int8 kernel prefill already ran (docs/internals/cpu-activations.md,
// "Q5_0 at one row: int8 activations over f32"): every decode step and the prompt's last token
// changed rounding, and the knight story's text with them; the France case kept its hash. Both
// halves were computed on the same Ryzen 9 9950X3D, natively on Windows and under WSL (Ubuntu
// 26.04) for the other half, and came out equal. The Ubuntu CI runner is the final word on that
// half: an exact-token golden may not reproduce across CPU microarchitectures.
//
// Re-blessed the same day for `infr_core::math` (correctly rounded transcendentals in place of
// the C runtime's): the knight story's text changed, the France case kept its hash; identical
// natively on Windows and under WSL.
// Re-blessed 2026-11-18 for the int8 activation split (`docs/internals/cpu-activations.md`): the knight story's
// stated tone changed ("melancholic and thoughtful" became "melancholic but ultimately hopeful"); identical
// natively on Windows and under WSL.
// Re-blessed 2026-12-30 after 7c4801733 (split outlier 32-element activation blocks in
// `quantize_q8_32`, which gemma3-1b's Q5_0 and 1152-dim Q8_0 projections take): the knight story's
// 48-token opening stayed coherent ("The rain in Silverwood always tasted of regret. It clung to
// the cobblestones, mirroring the greyness"); the France case kept its hash.
const GEMMA3_GOLDEN: &[(&str, usize, u64)] = &[
    ("The capital of France is", 32, 0xe5a37ab078db3a2c),
    (
        "Tell me a short story about a brave knight.",
        48,
        0xbb892cd6b92fd322,
    ),
];

/// CPU-only: Gemma 3 (sandwich norms, GeGLU, dual-RoPE, SWA) golden-hash lock.
#[test]
fn cpu_golden_gemma3() {
    let path = need_model!(gemma3_1b(), "gemma-3-1b");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, GEMMA3_GOLDEN);
}

/// CPU-only: Gemma 4 E2B golden-hash lock.
#[test]
#[ignore = "needs gemma-4-E2B in the HF cache"]
fn cpu_golden_gemma4_e2b() {
    let path = need_model!(gemma4_e2b(), "gemma-4-E2B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, GEMMA4_E2B_GOLDEN);
}

// ─── Gemma 4 12b (dense) ────────────────────────────────────────────────────────

#[cfg(not(target_os = "macos"))]
fn gemma4_12b() -> Option<PathBuf> {
    find_gguf("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf")
}
