//! Llama 4 Scout.

use super::*;

// ─── Llama 4 Scout (llama4: sigmoid top-1 MoE + plain shared expert + iRoPE) ───────
//
// `general.architecture == "llama4"` (see `arch::LLAMA4`). 48 layers, 16 experts / top-1, sigmoid
// gating (no top-k renorm), weight-before-FFN, a PLAIN (ungated) shared expert summed in, and
// iRoPE: every 4th layer is NoPE (rope skipped, global attention) while rope layers apply a
// weightless per-head L2-norm to Q/K after rope. Chunked masking + attn-temperature scaling are
// no-ops below the 8192 chunk size (untestable on CPU for a 109B model — see `arch::LLAMA4`).

fn llama4_scout() -> Option<PathBuf> {
    find_gguf(
        "unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF",
        "Llama-4-Scout-17B-16E-Instruct-Q2_K.gguf",
    )
}

/// llama4 config parses as expected (MoE present, top-1, plain shared expert, iRoPE + L2-norm on).
#[test]
#[ignore = "needs Llama-4-Scout in the HF cache"]
fn cpu_llama4_config_carries_its_moe_and_rope_options() {
    let path = need_model!(llama4_scout(), "Llama-4-Scout");
    let model = model_default(&path);
    let cfg = model.config();
    assert!(cfg.llama4);
    let moe = cfg.moe.expect("llama4 has an MoE config");
    assert_eq!(moe.n_expert, 16);
    assert_eq!(moe.n_used, 1);
    assert!(matches!(moe.gating, infr_core::graph::MoeGating::Sigmoid));
    assert!(!moe.norm_w, "llama4 does not renormalize top-k weights");
    assert!(
        moe.weight_before,
        "llama4 applies the weight before the FFN"
    );
    assert!(cfg.shexp_ff > 0, "llama4 has a shared expert");
    assert!(
        !cfg.shexp_gated,
        "llama4's shared expert is summed in plain"
    );
    assert_eq!(cfg.moe_interleave_step, 1, "Scout is MoE on every layer");
    assert_eq!(cfg.no_rope_step, 4, "iRoPE NoPE every 4th layer");
    assert!(
        cfg.kq_l2norm,
        "Scout (16E) applies the post-rope Q/K L2-norm"
    );
    assert!(
        cfg.is_nope_layer(3) && !cfg.is_nope_layer(0),
        "layer 3 is NoPE"
    );
}

/// llama4 CPU greedy generation, token-identical to the `llama-completion` oracle.
///
/// Oracle (same Q2_K GGUF, CPU, greedy):
///   `llama-completion -m <gguf> -p "The capital of France is" -n 24 -c 512 --no-conversation \
///        -ngl 0 --temp 0`
/// Both tokenize the prompt to `[200000, 954, 7963, 323, 11698, 373]` (BOS + 5), and the first 19
/// GENERATED tokens are byte-identical:
///   `13796 26 589 7963 323 19584 373 20589 26 589 7963 323 26049 373 30827 26 589 7963 323`
///   (" Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of").
/// They then split at index 19 on the 4th country of an OPEN-ENDED list — infr `31154` (" Spain")
/// vs llama.cpp `15462` (" Australia") — a Q2_K (2-bit) near-tie broken by CPU f32 reassociation
/// (the "precision, not a bug" class every CPU golden here notes). The 19-token match exercises all
/// 48 layers, every NoPE/rope-pattern boundary, the weightless post-rope L2-norm, and the
/// sigmoid-top-1-weight-before-FFN MoE + plain shared expert on every step. `INFR_L4_PROMPT`
/// overrides the prompt, `INFR_L4_N` the token count, and `INFR_L4_BOS=0` drops the BOS token.
/// Slow (109B on CPU) — few tokens.
#[test]
#[ignore = "needs Llama-4-Scout in the HF cache"]
fn cpu_llama4_scout_greedy() {
    let path = need_model!(llama4_scout(), "Llama-4-Scout");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let prompt =
        std::env::var("INFR_L4_PROMPT").unwrap_or_else(|_| "The capital of France is".to_string());
    let n: usize = std::env::var("INFR_L4_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let mut ids = model.encode(&prompt).expect("encode");
    let bos = infr_testkit::switch("INFR_L4_BOS", std::env::var_os("INFR_L4_BOS")) != Some(false);
    if bos {
        // llama.cpp adds BOS by default; Scout's BOS is `<|begin_of_text|>` (200000).
        ids.insert(0, 200000);
    }
    println!("prompt ({} tok): {ids:?}", ids.len());
    let mut generated = Vec::new();
    let out = model
        .generate_cpu_ids(&ids, n, |id| generated.push(id))
        .expect("cpu generate");
    println!("generated ids: {out:?}");
    println!("captured  ids: {generated:?}");
    println!("text: {:?}", model.decode(&out).expect("decode"));
    // Token-identity lock against the llama-completion oracle: the deterministic 19-token prefix
    // (before the open-ended country-list near-tie) must match exactly, on the default prompt.
    if prompt == "The capital of France is" && bos {
        const ORACLE_PREFIX: &[u32] = &[
            13796, 26, 589, 7963, 323, 19584, 373, 20589, 26, 589, 7963, 323, 26049, 373, 30827,
            26, 589, 7963, 323,
        ];
        assert!(
            out.len() >= ORACLE_PREFIX.len() && out[..ORACLE_PREFIX.len()] == *ORACLE_PREFIX,
            "llama4 greedy diverged from the llama-completion oracle within the deterministic \
             prefix\n  got: {:?}\n  want prefix: {ORACLE_PREFIX:?}",
            &out[..ORACLE_PREFIX.len().min(out.len())],
        );
    }
    assert!(!out.is_empty());
    assert!(out.iter().all(|&t| (t as usize) < model.config().vocab));
}

/// Vulkan seam, GPU-resident: Scout's 37 GB Q2_K expert banks don't fit a 24 GB card, so this
/// exercises the paged executor split end to end (real weights, real eviction, real host
/// readback/upload cadence — not a synthetic bank) and locks it against the SAME oracle prefix
/// `cpu_llama4_scout_greedy` checks. llama4's gate/up/down banks are each uniformly Q2_K/Q2_K/Q3_K
/// across every layer (verified — unlike the UD quants
/// `gpu_seam_paged_moe_matches_resident_and_cpu` documents, whose mixed down role spans two arena
/// pools), so this is the classic one-pool-per-role split-bank shape.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_paged_moe_matches_scout_oracle() {
    let path = need_model!(llama4_scout(), "Llama-4-Scout");
    // Paged, not resident, but on a unified device the automatic placement fills the device heap
    // from the same RAM, and the decode reads through the mapping of the whole file. Nothing has
    // measured that cost, so it is held to the resident price rather than assumed cheaper.
    need_resident_room!(path, "Llama-4-Scout (paged by automatic placement)");
    let mut _tlk = test_serial_lock();
    let model = model_cfg(&path, |c| c.paging.stats = true);
    let mut ids = model.encode("The capital of France is").expect("encode");
    ids.insert(0, 200000); // Scout's BOS (<|begin_of_text|>), matching cpu_llama4_scout_greedy
    let n = 24usize;
    let mut generated = Vec::new();
    let out = model
        .generate_vulkan_ids(&ids, n, |id| generated.push(id))
        .expect("vulkan seam generate (paged MoE)");
    println!("scout paged-GPU generated ids: {out:?}");
    println!(
        "scout paged-GPU text: {:?}",
        model.decode(&out).expect("decode")
    );
    const ORACLE_PREFIX: &[u32] = &[
        13796, 26, 589, 7963, 323, 19584, 373, 20589, 26, 589, 7963, 323, 26049, 373, 30827, 26,
        589, 7963, 323,
    ];
    assert!(
        out.len() >= ORACLE_PREFIX.len() && out[..ORACLE_PREFIX.len()] == *ORACLE_PREFIX,
        "llama4 paged-GPU greedy diverged from the CPU oracle within the deterministic prefix\n  \
         got: {:?}\n  want prefix: {ORACLE_PREFIX:?}",
        &out[..ORACLE_PREFIX.len().min(out.len())],
    );
}
