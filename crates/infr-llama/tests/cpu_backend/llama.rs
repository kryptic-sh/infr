//! The llama block: Llama 3.2 and SmolLM3.

use super::*;

// ─── Llama (plain interleaved RoPE, no qk-norm) ────────────────────────────────

/// llama (no qk-norm: standalone INTERLEAVED RoPE — llama.cpp's ROPE_TYPE_NORM — through the
/// f16-out Rope shape, fused KV write, and the rope_f16_dyn record-once replay).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_llama() {
    let path = need_model!(llama32_1b(), "Llama-3.2-1B");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "Count from one to five, digits only.", 16);
}

// ─── SmolLM3 (the llama block, rope skipped on every 4th layer) ──────────────────

/// `prompt` as a SmolLM3 chat turn that renders the same on every day. The template's default
/// system block stamps `strftime_now`'s date into the prompt, so a golden over `render_chat`
/// would change at midnight; its `/system_override` system message replaces that block with the
/// message's own text, and `/no_think` picks the non-reasoning generation prompt.
fn smollm3_render(model: &infr_llama::SeamModel, prompt: &str) -> String {
    model
        .render_chat_messages(&[
            (
                "system",
                "You are a helpful AI assistant named SmolLM, trained by Hugging Face.                  /system_override /no_think",
            ),
            ("user", prompt),
        ])
        .expect("render chat")
}

// Captured + verified coherent: "The capital of France is Paris. Paris is a city known for its rich
// history, art, fashion, and cuisine. …", and an ocean paragraph ("The ocean is a vast and
// mysterious world, teeming with life …"). Re-blessed 2026-11-18 for the int8 activation split
// (`docs/internals/cpu-activations.md`): the France case used to end the turn after "Paris."; the ocean case
// kept its hash. Identical natively on Windows and under WSL.
//
// Against llama.cpp on the same prompt ids, measured before that re-bless: the ocean case matched
// for all 32 tokens. The France case matched for 7 and then sat on a near tie between end-of-turn
// and " Paris": llama.cpp's prefill of that prefix ranks end-of-turn first, while its
// token-by-token decode ranks " Paris" first, which is what `llama-completion` prints ("Paris.
// Paris is a city …"). The measured margins are in docs/testing/gpu-tolerance.md ("SmolLM3's
// France case at a near tie in llama.cpp"). Since the re-bless infr's France text starts the same
// way as llama.cpp's decode.
const SMOLLM3_GOLDEN: &[(&str, usize, u64)] = &[
    ("The capital of France is", 32, 0x96c3bb546e0336bf),
    (
        "Write a short paragraph about the ocean.",
        32,
        0x44563169e114b778,
    ),
];

/// CPU-only: SmolLM3 golden-hash lock — the llama graph with rope skipped on the NoPE layers
/// (`Config::is_nope_layer`). How its greedy output compares with llama.cpp's is on
/// [`SMOLLM3_GOLDEN`].
#[test]
#[ignore = "needs SmolLM3-3B in the HF cache"]
fn cpu_golden_smollm3() {
    let path = need_model!(smollm3_3b(), "SmolLM3-3B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let rendered = smollm3_render(&model, "");
    assert!(
        !rendered.contains("Today Date"),
        "the override must drop the dated system block:
{rendered}"
    );
    check_golden_with(&model, |p| smollm3_render(&model, p), SMOLLM3_GOLDEN);
}

/// SmolLM3's NoPE layers write their K unroped, through the same `Op::Copy` path as llama4's;
/// the Vulkan seam must still match the CPU oracle token-for-token.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_smollm3() {
    let path = need_model!(smollm3_3b(), "SmolLM3-3B");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "Write a short paragraph about the ocean.", 32);
}

/// SmolLM3's NoPE layers write their f16 K through `store_f16_f16_dyn`, so its decode records
/// once and replays across steps.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_smollm3_decode_replays() {
    let path = need_model!(smollm3_3b(), "SmolLM3-3B");
    let mut _tlk = test_serial_lock();
    let (recordings, refusal) = vulkan_decode_recordings(&path);
    assert_eq!(
        recordings, 1,
        "SmolLM3-3B must record-once replay its NoPE layers (refusal: {refusal:?})"
    );
}
