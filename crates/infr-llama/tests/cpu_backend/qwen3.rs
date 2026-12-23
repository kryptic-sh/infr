//! Qwen3 and Qwen2.5: CPU goldens, per-quant goldens and the Vulkan seam against the CPU.

use super::*;

// ─── Qwen2.5-0.5B (dense, BIASED q/k/v) ───────────────────────────────────────────
// Qwen2/2.5 add a learned bias to the q/k/v projections (Qwen3 dropped them) — the new `AddBias`
// seam op. The 0.5B-Instruct also ties its output embedding, so this exercises the tied lm-head
// path too. Gated: needs a Qwen2.5 GGUF in the HF cache, or `INFR_TEST_QWEN2=/path/to.gguf`.
fn qwen2_05b() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_QWEN2") {
        return Some(PathBuf::from(p));
    }
    // `unsloth/Qwen2.5-0.5B-Instruct-GGUF` does not exist (the HF API 401s on it). The cache
    // held the model all along under Qwen's own org with a lower-case filename, and this
    // helper still could not see it — so every Qwen2.5 test self-skipped forever.
    find_gguf(
        "Qwen--Qwen2.5-0.5B-Instruct-GGUF",
        "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    )
}

/// Qwen2.5 through the Vulkan seam must match the CPU oracle token-for-token — validates the QKV
/// bias (`AddBias`) end to end on prefill + decode + record-once replay, plus tied embeddings.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_qwen2() {
    let path = need_model!(qwen2_05b(), "Qwen2.5-0.5B-Instruct");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is the capital of France? Answer briefly.", 16);
}

// Captured + verified coherent (chat-templated, Qwen3 thinks then answers): "…France's capital is
// Paris", a simple-terms computer explanation, an ocean paragraph. One hash per case on every
// platform: the CPU's transcendental functions are `infr_core::math`'s, not the C runtime's, so
// Windows and Linux compute the same bits (re-blessed 2026-11-17, identical natively on Windows
// and under WSL; before that the last two cases had a Windows and a Linux hash).
// Re-blessed 2026-11-18 for the int8 activation split (`docs/internals/cpu-activations.md`): the France and ocean
// cases changed wording ("I need to make sure I recall" became "Let me think. I know that"); identical
// natively on Windows and under WSL.
const QWEN3_GOLDEN: &[(&str, usize, u64)] = &[
    ("The capital of France is", 32, 0x9e2c6fdd3c0e685c),
    (
        "Explain how a computer works in simple terms.",
        48,
        0xcf56ba8c4bb5c455,
    ),
    (
        "Write a short paragraph about the ocean.",
        48,
        0x4633cde866aac685,
    ),
];

/// CPU-only: the deterministic Qwen3 output (short + long) must match its golden hash.
#[test]
fn cpu_golden_qwen3() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, QWEN3_GOLDEN);
}

/// A reply cut off inside a multi-byte character keeps those bytes as U+FFFD when the request
/// asks for the tail flushed, and drops them otherwise. `logit_bias` forces the one greedy token to
/// id 160, `ä` in the byte-level alphabet: the single byte `E4`, the lead of a three-byte sequence
/// that never completes.
#[test]
fn cpu_reply_ending_mid_character_flushes_its_tail_on_request() {
    /// `ä` in Qwen3's vocabulary (`tokenizer.ggml.tokens[160]`), the byte `0xE4`.
    const LEAD_BYTE_TOKEN: u32 = 160;
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let reply = |flush: bool| {
        let req = infr_llama::sampling::RequestCtx::new(infr_llama::sampling::RequestSampling {
            temp: Some(0.0),
            logit_bias: vec![(LEAD_BYTE_TOKEN, 100.0)],
            ..Default::default()
        })
        .with_tail_flush(flush);
        let mut out = String::new();
        let stats = model
            .generate_cpu("The capital of France is", 1, Some(&req), |p| {
                out.push_str(p)
            })
            .expect("generate");
        assert_eq!(stats.n_gen, 1, "the bias must force one token: {stats:?}");
        out
    };
    assert_eq!(reply(true), "\u{FFFD}");
    assert_eq!(reply(false), "");
}

/// IQ4_XS (non-linear 4-bit codebook quant: 4-bit codes index KV_IQ4NL → signed int8, per-32 scale)
/// through the Vulkan seam vs the CPU oracle. The GPU IQ4_XS decode/prefill runs the word-parallel
/// `dqblk` (whole-u32 code loads + hoisted codebook gather) and — on ≥48M/≥8M weights (none on this
/// 0.6B model; its lm_head is tied Q6_K) — the codebook-gather-then-dp4a int8 mmv. This 0.6B's IQ4_XS
/// projections are all small, so it exercises the `dqblk` path; the assertion guards that the decode
/// stays bit-faithful (token-for-token with the f32 CPU reference).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_qwen3_iq4xs() {
    let path = need_model!(qwen3_quant("IQ4_XS"), "Qwen3-0.6B-IQ4_XS");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is the capital of France? Answer briefly.", 16);
}

/// Q2_K (2-bit quants + 4-bit sub-block scale/min + super-block d/dmin) through the Vulkan seam vs
/// the CPU oracle. unsloth's Q2_K is a MIXED quant — the down/o/kv projections are Q3_K and the
/// gate_up/q projections are Q2_K — so this exercises BOTH the Q2_K and Q3_K native-block prefill
/// GEMMs, including Q3_K's A_GLOBAL / split-K warptile variants (added so Q3_K stops running the
/// plain n128 tile at ~9.6 TF; see native_gemm_warp_q3k_{ag,n128_ag,sk_ag}). Both decode paths use
/// the word-parallel `dqblk`; the A_GLOBAL/split-K variants are bit-identical to the f32 staging
/// path (same dqblk, same MMA order), so this guards that the added pipelines stay token-faithful
/// to the f32 CPU reference.
///
/// HISTORY: this test failed for a long stretch, and the GPU was NOT at fault. The oracle was the
/// production CPU path, which quantizes activations to int8 (~4e-3 relative error, measured
/// 4.5e-3 for Q2_K against the host decode) while the Vulkan f32 dequant GEMV sits at ~1e-7. At
/// 2 bits that gap flips a greedy token. The oracle is now `CpuBackend::reference` (weights
/// decoded to f32, f32 dot), against which the Vulkan seam matches token-for-token.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_qwen3_q2k() {
    let path = need_model!(qwen3_quant("Q2_K"), "Qwen3-0.6B-Q2_K");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is the capital of France? Answer briefly.", 16);
}

/// int8 cooperative-matrix (WMMA) prefill GEMM measurement kernel (`gemm.i8_coopmat_q8`, Q8_0 only
/// — see `crates/infr-vulkan/shaders/native_gemm_i8cm_q8_0.comp`): the Vulkan seam must still match
/// the f32 CPU oracle token-for-token with the toggle on, proving the new per-Q8_0-block WMMA-dot +
/// shared-store scale epilogue is numerically equivalent to the production f16-coopmat dequant path
/// (and to the dp4a mmq reference it mirrors). Self-skips without a Q8_0 GGUF or a GPU with
/// `caps.i8_coopmat` (the toggle is a no-op on hardware/driver that doesn't detect the config — see
/// `Capabilities::i8_coopmat`'s doc — so this test would otherwise silently run the default f16
/// path and prove nothing).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_qwen3_q8_0_i8coopmat() {
    let path = need_model!(qwen3_quant("Q8_0"), "Qwen3-0.6B-Q8_0");
    // The GPU tests stay serialized against each other; the KNOB is a config value.
    let _tlk = test_serial_lock();
    seam_vulkan_matches_cpu_cfg(
        &path,
        "What is the capital of France? Answer briefly.",
        16,
        |c| c.kernels.vulkan.tune.pin("gemm.i8_coopmat_q8", "true"),
    );
}

/// BF16 (float-weight) seam parity: a bf16 model runs on the seam with its projection weights
/// converted to f16 (the matmul_proj / f16-GEMM prefill path) while the norm weights stay f32 (the
/// rmsnorm/qk_norm kernels read f32). Must match the CPU reference oracle token-for-token — proving
/// the float-weight GPU path is correct, not just fast.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_bf16_matches_cpu() {
    let snap = match qwen3_06b() {
        Some(p) => p.parent().unwrap().to_path_buf(),
        None => return,
    };
    let path = snap.join("Qwen3-0.6B-BF16.gguf");
    if !path.exists() {
        eprintln!("skip: no BF16 model");
        return;
    }
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let prompt = model
        .render_chat("What is the capital of France? Answer in one word.")
        .expect("render chat");
    let mut cpu_txt = String::new();
    model
        .generate_cpu(&prompt, 16, None, |p| cpu_txt.push_str(p))
        .expect("cpu gen");
    let gpu_txt = model.generate_dense_vulkan(&prompt, 16).expect("seam gen");
    assert_eq!(
        cpu_txt.trim(),
        gpu_txt.trim(),
        "bf16 seam (f16 projections) diverged from the CPU oracle"
    );
}

// CPU quant coverage: the SAME prompt through every available quantization of Qwen3-0.6B — legacy
// round (Q4_0), k-quants (Q2_K/Q4_K/Q5_K/Q6_K), high-bit (Q8_0), i-quant codebook (IQ4_XS), and float
// (BF16). Each exercises a different dequant/dot path; the per-quant golden hash is locked.
// Missing quants are skipped, except a row marked required (below). Refresh with `INFR_BLESS=1`.
// Re-blessed 2026-11-18 for the int8 activation split (`docs/internals/cpu-activations.md`): Q4_K_M changed
// with `QWEN3_GOLDEN`'s France case, identical natively on Windows and under WSL.
// Every row re-checked 2026-11-19 with all eight files cached, identical natively on Windows and
// under WSL: Q5_K_M, Q6_K and Q8_0 were stale (their files had not been cached at the earlier
// re-blesses) and changed; the other five kept their values. Six of the eight name Paris within
// their 32 tokens; Q6_K stops at "...Let me think. France's capital", and Q2_K opens with a
// doubled `<think>`, repeats the question and never answers. Q5_K_M and BF16 give the same text.
//
// The last field marks a row CI must run: CI's golden job (`INFR_TEST_REQUIRE_MODELS`) downloads
// only `Qwen3-0.6B-Q4_K_M.gguf`, so with that variable set a skipped Q4_K_M row fails, and the
// others may skip.
const QWEN3_QUANT_GOLDEN: &[(&str, usize, u64, bool)] = &[
    ("IQ4_XS", 32, 0xd028ff03b524cb28, false),
    ("Q2_K", 32, 0x6442c2818c12ca56, false),
    ("Q4_0", 32, 0x88221dcfca820246, false),
    ("Q4_K_M", 32, 0x9e2c6fdd3c0e685c, true),
    ("Q5_K_M", 32, 0xb68f96c3aa8d22fe, false),
    ("Q6_K", 32, 0x48871156fbdd0a4c, false),
    ("Q8_0", 32, 0x925b523a6f67356b, false),
    ("BF16", 32, 0xb68f96c3aa8d22fe, false),
];

/// The [`QWEN3_QUANT_GOLDEN`] row for `quant`: the prompt through that quantization of
/// Qwen3-0.6B on the CPU gives the row's golden hash.
fn cpu_golden_qwen3_quant(quant: &str) {
    let mut _tlk = test_serial_lock();
    let &(_, n, want, required) = QWEN3_QUANT_GOLDEN
        .iter()
        .find(|r| r.0 == quant)
        .unwrap_or_else(|| panic!("no golden row {quant}"));
    let bless = std::env::var("INFR_BLESS").is_ok();
    let require = std::env::var_os("INFR_TEST_REQUIRE_MODELS").is_some();
    let prompt = "The capital of France is";
    // A row whose file is not cached is skipped, not failed, unless it is required and
    // `INFR_TEST_REQUIRE_MODELS` is set. The skip line below shows only with `--nocapture` (a
    // passing test's output is hidden), so it is for a person running the test by hand; the
    // required row is what CI enforces.
    let Some(path) = qwen3_quant(quant) else {
        assert!(
            !(require && required),
            "Qwen3-0.6B {quant} is not in the HF cache, and INFR_TEST_REQUIRE_MODELS requires it"
        );
        eprintln!("qwen3 quant golden {quant}: skipped (not in the HF cache)");
        return;
    };
    let model = model_default(&path);
    let out = cpu_gen(&model, prompt, n);
    let h = fnv1a(&out);
    if bless {
        println!("    ({quant:?}, {n}, 0x{h:016x}, {required}),  // {out:?}");
    } else {
        assert_eq!(h, want, "quant {quant} golden changed\n  out: {out:?}");
    }
}

/// One test per [`QWEN3_QUANT_GOLDEN`] row, so the quants run in parallel;
/// `QWEN3_QUANT_TESTS` lists the rows they cover.
macro_rules! qwen3_quant_tests {
    ($($test:ident => $quant:literal,)*) => {
        $(
            #[doc = concat!("[`cpu_golden_qwen3_quant`] on the ", $quant, " row.")]
            #[test]
            fn $test() {
                cpu_golden_qwen3_quant($quant);
            }
        )*
        const QWEN3_QUANT_TESTS: &[&str] = &[$($quant),*];
    };
}

qwen3_quant_tests! {
    cpu_golden_qwen3_quant_iq4_xs => "IQ4_XS",
    cpu_golden_qwen3_quant_q2_k => "Q2_K",
    cpu_golden_qwen3_quant_q4_0 => "Q4_0",
    cpu_golden_qwen3_quant_q4_k_m => "Q4_K_M",
    cpu_golden_qwen3_quant_q5_k_m => "Q5_K_M",
    cpu_golden_qwen3_quant_q6_k => "Q6_K",
    cpu_golden_qwen3_quant_q8_0 => "Q8_0",
    cpu_golden_qwen3_quant_bf16 => "BF16",
}

/// Every [`QWEN3_QUANT_GOLDEN`] row has exactly one test above, so a row added to the table
/// cannot go unchecked.
#[test]
fn every_qwen3_quant_golden_has_one_test() {
    let rows: Vec<&str> = QWEN3_QUANT_GOLDEN.iter().map(|r| r.0).collect();
    assert_eq!(QWEN3_QUANT_TESTS, rows);
}

/// The record-once decode replay is the fast decode path, and nothing about the output shows
/// whether it was taken: since the runner asks the backend after compiling (B157) rather than
/// trusting its own gate, a backend answer that turned "no" for a model that replays would cost a
/// several-fold decode slowdown with every parity test still green. Qwen3 replays: one recording
/// serves its whole decode, where a plan compiled per token would record once per token.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_qwen3_decode_replays_from_one_recording() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let (recordings, n_gen) = vulkan_decode_recordings(&path);
    assert!(n_gen > 1, "too few tokens decoded to tell the paths apart");
    assert_eq!(
        recordings, 1,
        "Qwen3-0.6B decoded {n_gen} tokens without the one record-once replay"
    );
}
