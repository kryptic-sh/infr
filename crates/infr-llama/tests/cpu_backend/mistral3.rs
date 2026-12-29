//! Ministral 3 (`mistral3`): the real Q4_K_M file on the CPU and Vulkan.

use super::*;

fn ministral3_3b() -> Option<PathBuf> {
    find_gguf(
        "unsloth/Ministral-3-3B-Instruct-2512-GGUF",
        "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
    )
}

/// The real Ministral 3 3B Q4_K_M file loads on the CPU with its YaRN and query-temperature
/// metadata, and generates coherent text through its own chat template.
#[test]
#[ignore = "needs unsloth/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M in the HF cache"]
fn cpu_mistral3_loads_and_generates() {
    let path = need_model!(ministral3_3b(), "Ministral 3 3B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let cfg = model.config();
    assert_eq!(cfg.n_layer, 26);
    assert_eq!((cfg.n_head, cfg.n_kv, cfg.head_dim), (32, 8, 128));
    assert_eq!(cfg.vocab, 131_072);
    assert!(
        (cfg.attn_temp_scale - 0.1).abs() < 1e-6,
        "temperature scale {}",
        cfg.attn_temp_scale
    );
    assert_eq!(cfg.attn_temp_floor_scale, 16_384);
    assert!(cfg.rope_scaling_yarn);
    assert_eq!(cfg.rope_scaling_factor, 16.0);
    assert_eq!(cfg.rope_scaling_orig_ctx, 16_384);
    assert_eq!(cfg.rope_yarn_log_mul, 1.0);
    assert!(cfg.rope_freq_factors);
    assert_eq!(cfg.faithful_ctx_limit(), None);
    assert_eq!(cfg.eos, Some(2));
    assert!(cfg.eos_ids.contains(&2), "eos_ids {:?}", cfg.eos_ids);

    let rendered = model
        .render_chat("The capital of France is")
        .expect("render chat");
    let mut out = String::new();
    let stats = model
        .generate_cpu(&rendered, 8, None, |piece| out.push_str(piece))
        .expect("cpu generate");
    println!("Ministral 3 3B CPU: {out:?}");
    assert!(!out.trim().is_empty(), "empty generation");
    assert!(!is_degenerate(&out), "degenerate generation: {out:?}");
    assert!(stats.n_gen > 0);
}

/// Ministral 3 3B on Vulkan agrees with the CPU reference token-for-token.
///
/// The prompt is below the original context (16384), so this checks the llama block and YaRN on
/// the real file; the query temperature past the floor is covered by the synthetic `mistral3`
/// Vulkan cases in `synthetic_deepseek2`.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_mistral3() {
    let path = need_model!(ministral3_3b(), "Ministral 3 3B");
    let mut _tlk = test_serial_lock();
    need_resident_room!(path, "Ministral 3 3B");
    seam_vulkan_matches_cpu(&path, "Count from one to five, digits only.", 16);
}
