//! Qwen3.5 and Qwen3.6-MoE (gated DeltaNet).

use super::*;

// ─── Qwen3.5 / Qwen3-Next (gated DeltaNet) ──────────────────────────────────────

// Captured + verified coherent (qwen35 / Qwen3-Next: gated-DeltaNet + gated full-attention): "The
// capital of France is **Paris**. It is the largest city …", a knight story ("Elara … Aethelgard").
// Renders with thinking ON (the infr-wide default; INFR_THINK=0 turns it off).
// Re-blessed 2026-11-18 for the int8 activation split (`docs/internals/cpu-activations.md`): the knight
// case's first line changed ("that could lead to" became "that leads to"); identical natively on
// Windows and under WSL.
const QWEN35_GOLDEN: &[(&str, usize, u64)] = &[
    (
        "The capital of France is",
        32,
        0x01829861302f0b8a, // prefilled-think reasoning ("Thinking Process… capital of France")
    ),
    (
        "Tell me a short story about a brave knight.",
        48,
        0x18a492d3e79d00a9, // prefilled-think reasoning (story planning process)
    ),
];

/// CPU-only: qwen35 / Qwen3-Next golden-hash lock (gated-DeltaNet recurrence + conv + gated full
/// attention), through the UNIFIED shared-transformer path (`SeamModel::generate_cpu`, i.e.
/// `seam::generate_dense_cpu` with the `MixerW::DeltaNet` branch) — the same runner every other
/// arch's `cpu_golden_*` test locks. The `cpu-goldens` CI jobs download the model, so it
/// runs by default and self-skips where the GGUF is absent.
#[test]
fn cpu_golden_qwen35() {
    let path = need_model!(qwen35_08b(), "Qwen3.5-0.8B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, QWEN35_GOLDEN);
}

// ─── qwen35 on the UNIFIED shared-transformer path ─────────────────────────────────
//
// `Config::from_gguf` accepts `arch == "qwen35"` and `seam`'s layer loop has a `MixerW::DeltaNet`
// branch (see `docs/models/qwen35.md`) — so `SeamModel::load` on a qwen35 GGUF drives the SAME shared
// runner every other arch uses, and production routing (`infr run`/`serve`/`bench` in infr-cli)
// sends qwen35 through this path unconditionally.

/// qwen35's gated-DeltaNet recurrent state is an APPEND-ONLY summary — it can't rewind to an
/// arbitrary shared prefix the way a real KV cache can (see docs/models/qwen35.md and the no-rewind rule
/// in `seam::generate_dense_backend`). On the unified Vulkan session (`vulkan_session` /
/// `generate_vulkan_session`, the seam twin of `gpu_seam_kv_reuse_matches_fresh`):
///   (a) a prompt that EXACTLY EXTENDS the previous turn's fed sequence continues the recurrent
///       state — suffix-only prefill (`n_prompt` shrinks), output identical to a fresh full prefill.
///   (b) a prompt that does NOT extend it (a divergent turn) must fall back to a FULL re-prefill —
///       `n_prompt` equal to what a brand-new session prefills for the same prompt (proving the
///       state was zero-reset, not silently reused from a wrong point).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn unified_qwen35_session_no_rewind() {
    let path = need_model!(qwen35_08b(), "Qwen3.5-0.8B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "Qwen3.5-0.8B");
    // fixed-length turns, no early EOS stop
    let model = model_cfg(&path, |c| c.sampling.ignore_eos = true);
    let mut sess = model.vulkan_session(512).expect("session");

    let p1 = "The quick brown fox jumps over the lazy dog. The capital of France is";
    let mut t1 = String::new();
    let s1 = model
        .generate_vulkan_session(&mut sess, p1, 8, None, |p| t1.push_str(p))
        .expect("turn 1");
    assert!(s1.n_prompt > 0);

    // (a) EXTENDS turn 1 — suffix-only prefill, must match a fresh full prefill exactly.
    let p2 = format!("{p1}{t1} And the capital of Germany is");
    let mut t2 = String::new();
    let s2 = model
        .generate_vulkan_session(&mut sess, &p2, 8, None, |p| t2.push_str(p))
        .expect("turn 2 (extend)");
    assert!(
        s2.n_prompt < s1.n_prompt,
        "turn 2 prefilled {} tokens — session reuse (extend) didn't kick in",
        s2.n_prompt
    );

    // (b) does NOT extend turn 2 (divergent subject) — the recurrent state can't rewind, so this
    // must be a FULL re-prefill: n_prompt must equal what a BRAND-NEW session prefills (its first
    // call always fully prefills, on every arch), not some smaller partial-prefix reuse.
    let p3 = "Completely different subject entirely: photosynthesis converts";
    let mut t3 = String::new();
    let s3 = model
        .generate_vulkan_session(&mut sess, p3, 8, None, |p| t3.push_str(p))
        .expect("turn 3 (divergent)");
    // The fresh runs are compared on their text and prompt counts alone, so the session's backend
    // is freed before they open theirs: on a small card the two do not fit side by side.
    drop(sess);
    settle_freed_vram(None);

    let fresh2 = model.generate_dense_vulkan(&p2, 8).expect("fresh turn 2");
    assert_eq!(
        t2.trim(),
        fresh2.trim(),
        "extend-session output diverged from a fresh full prefill"
    );
    settle_freed_vram(None);
    let mut fresh_sess = model.vulkan_session(512).expect("fresh session");
    let mut tf3 = String::new();
    let sf3 = model
        .generate_vulkan_session(&mut fresh_sess, p3, 8, None, |p| tf3.push_str(p))
        .expect("fresh turn 3");
    assert_eq!(
        t3.trim(),
        tf3.trim(),
        "post-reset generation diverged from a fresh prefill"
    );
    assert_eq!(
        s3.n_prompt, sf3.n_prompt,
        "divergent turn didn't fully re-prefill (no-rewind rule violated): got {} vs fresh {}",
        s3.n_prompt, sf3.n_prompt
    );
}

// ─── Qwen3.6 MoE (qwen35moe: gated-DeltaNet hybrid + routed MoE FFN + Qwen2-MoE-style shared
// expert on EVERY layer) ──────────────────────────────────────────────────────────────────────
//
// `general.architecture == "qwen35moe"` — the routed-expert sibling of dense `qwen35` (see
// `docs/models/qwen35.md` + `arch::QWEN35_MOE`'s doc). 256 experts / 8 used / 512-wide, plus a
// Qwen2-MoE-style shared expert (`ffn_*_shexp`, sigmoid-gated via `ffn_gate_inp_shexp`) — both on
// EVERY layer (DeltaNet and full-attention alike, confirmed against the actual GGUF tensor list
// and llama.cpp's `qwen35moe.cpp::build_layer_ffn`). UD-Q4_K_M chosen over the smaller UD-IQ*
// quants because the routed/shared expert banks there are Q4_K/Q5_K/Q8_0 — id-native quant
// formats the Vulkan `Op::MoeFfn` id-indexed kernel supports (`native_id_kernel_name`); the
// smaller IQ2_S/IQ3_S UD quants aren't (`vulkan adapter: MoeFfn expert banks need an id-native
// quant format`), a pre-existing Vulkan MoE-kernel gap unrelated to this arch's wiring.

fn qwen35moe_35b_a3b() -> Option<PathBuf> {
    find_gguf(
        "unsloth/Qwen3.6-35B-A3B-GGUF",
        "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
    )
}

/// CPU-only: qwen35moe's causal prompt prefill (routed MoE + shared expert FFN on every layer)
/// produces finite logits over a short prompt, and the config parses as expected (MoE present,
/// shared-expert width present, still gated through the `qwen35` DeltaNet/rope/attn-out-gate
/// fields dense qwen35 uses).
#[test]
#[ignore = "needs Qwen3.6-35B-A3B in the HF cache"]
fn cpu_qwen35moe_prefill_finite() {
    let path = need_model!(qwen35moe_35b_a3b(), "Qwen3.6-35B-A3B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let cfg = model.config();
    assert!(
        cfg.qwen35,
        "qwen35moe must set Config::qwen35 (shared skeleton)"
    );
    let mc = cfg.moe.expect("qwen35moe must populate Config::moe");
    assert_eq!(mc.n_expert, 256);
    assert_eq!(mc.n_used, 8);
    assert_eq!(mc.n_ff_exp, 512);
    assert_eq!(cfg.shexp_ff, 512, "shared-expert width not parsed");
    let tokens = model
        .encode("What is the capital of France? Answer briefly.")
        .expect("encode");
    assert!(!tokens.is_empty(), "empty prompt");
    let vocab = cfg.vocab;
    let t0 = std::time::Instant::now();
    let last_row = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    eprintln!(
        "cpu_qwen35moe_prefill_finite: {} tokens, prefill {:.1}s",
        tokens.len(),
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(last_row.len(), vocab, "logits shape");
    assert!(
        last_row.iter().all(|v| v.is_finite()),
        "non-finite logit in the prefill output"
    );
    println!("top-5 last-row tokens: {:?}", top_k(&last_row, 5));
}

/// qwen35moe's causal prompt prefill through the Vulkan seam vs the CPU oracle — a top-8-of-256
/// MoE router (plus the shared expert) is a discrete-selection step, so this follows the
/// diffusion-gemma precedent (`gpu_seam_matches_cpu_diffusion_gemma`'s doc) rather than a strict
/// token/logit compare: top-5 overlap (either side's #1 token appears in the other's top-5) AND a
/// cosine floor on the whole-vocab last-row logits, NOT bit-identical (CPU f32 vs Vulkan f16-native
/// routing legitimately flips near-tie expert selection).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_qwen35moe() {
    let path = need_model!(qwen35moe_35b_a3b(), "Qwen3.6-35B-A3B");
    need_resident_room!(path, "Qwen3.6-35B-A3B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let tokens = model
        .encode("What is the capital of France? Answer briefly.")
        .expect("encode");
    let vocab = model.config().vocab;
    let cpu_last = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    let gpu_last = model
        .prefill_logits_vulkan(&tokens)
        .expect("vulkan prefill");
    assert_eq!(cpu_last.len(), vocab, "cpu logits shape");
    assert_eq!(gpu_last.len(), vocab, "gpu logits shape");
    assert!(
        gpu_last.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan prefill output"
    );
    let (cpu_top, gpu_top) = (top_k(&cpu_last, 20), top_k(&gpu_last, 20));
    println!("cpu    top-5: {:?}", &cpu_top[..5]);
    println!("vulkan top-5: {:?}", &gpu_top[..5]);
    assert!(
        cpu_top[..5].iter().any(|&(id, _)| id == gpu_top[0].0)
            || gpu_top[..5].iter().any(|&(id, _)| id == cpu_top[0].0),
        "CPU/Vulkan top tokens don't even overlap in each other's top-5: cpu={:?} vulkan={:?}",
        cpu_top[0],
        gpu_top[0]
    );
    let cos = cosine(&cpu_last, &gpu_last);
    println!("cpu/vulkan whole-vocab cosine similarity: {cos}");
    assert!(
        cos > 0.5,
        "CPU/Vulkan last-row logits diverged too far: cosine={cos}"
    );
}

/// Dense qwen35 (no expert tensors) must still take the plain dense-FFN path — the `Config::moe`/
/// `shexp_ff` additions for qwen35moe must NOT leak onto its dense sibling.
#[test]
#[ignore = "needs Qwen3.5-0.8B in the HF cache"]
fn cpu_qwen35_dense_unaffected_by_moe_fields() {
    let path = need_model!(qwen35_08b(), "Qwen3.5-0.8B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let cfg = model.config();
    assert!(cfg.qwen35);
    assert!(cfg.moe.is_none(), "dense qwen35 must not get an MoE config");
    assert_eq!(
        cfg.shexp_ff, 0,
        "dense qwen35 must not get a shared-expert width"
    );
}
