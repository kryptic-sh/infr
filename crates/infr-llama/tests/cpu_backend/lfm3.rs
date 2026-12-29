//! LFM3: short convolution and windowed attention.

use super::*;

// ─── LFM3 (short-convolution layers between gated, windowed attention layers) ────────

// Captured + verified coherent; both render with thinking on (the template's default), so the
// text is the model's reasoning. How infr's output compares with llama.cpp's is in
// the retired LFM3 plan in git history.
// Re-blessed 2026-11-18 for the int8 activation split (`docs/internals/cpu-activations.md`): both cases' reasoning
// changed wording from the first clause, same answers; identical
// natively on Windows and under WSL.
const LFM3_GOLDEN: &[(&str, usize, u64)] = &[
    ("The capital of France is", 32, 0x8d3a3dd9844d239f),
    (
        "Tell me a short story about a lighthouse keeper.",
        32,
        0x5fd5b5d01bc889bf,
    ),
];

/// CPU-only: LFM3 1.7B golden-hash lock — the gated short convolution with its carried history,
/// the head-gated attention on window and full layers, and the sandwich norms.
#[test]
#[ignore = "needs LFM3-1.7B in the HF cache"]
fn cpu_golden_lfm3() {
    let path = need_model!(lfm3_17b(), "LFM3-1.7B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, LFM3_GOLDEN);
}

/// LFM3's decode is one record-once replay: the short convolution and the head gate carry no
/// position, so nothing in its graph forces a per-token plan.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_lfm3_decode_replays_from_one_recording() {
    let path = need_model!(lfm3_17b(), "LFM3-1.7B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "LFM3-1.7B");
    let (recordings, n_gen) = vulkan_decode_recordings(&path);
    assert!(n_gen > 1, "too few tokens decoded to tell the paths apart");
    assert_eq!(
        recordings, 1,
        "LFM3 decoded {n_gen} tokens without the one record-once replay"
    );
}

/// An LFM3 session whose first turn is longer than the sliding-window ring (`window + ubatch`
/// rows), so the window layers' ring has wrapped when the second turn extends it: the extension
/// reuses the short-convolution history and the ring together, prefills only the suffix, and
/// generates what a fresh full prefill generates. On the F16 file: at Q4_K_M the integrated GPU's
/// fresh prefill picks " does" over " marbles" at the third token where its own session, the
/// 7900 XTX and both CPU paths pick " marbles" — a near tie, not a reuse fault (the same device's
/// F16 prefill is within 0.0054 of llama.cpp's on a 1092-token prompt; see the retired LFM3 plan in git history).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_lfm3_session_extends_past_the_window() {
    let path = need_model!(lfm3_17b_f16(), "LFM3-1.7B F16");
    let mut _tlk = test_serial_lock();
    // The chunk is pinned so the ring the session allocates (`window + chunk` rows) is known here,
    // at the integrated-GPU floor: a pinned chunk overrides that device's smaller default, and a
    // 1024-row chunk there hung this test past an hour.
    const UBATCH: usize = 128;
    const CTX: usize = 4096;
    let model = model_cfg(&path, |c| {
        c.sampling.ignore_eos = true;
        c.device.ubatch = Some(UBATCH);
    });
    let colours = ["red", "green", "blue", "yellow", "white", "black", "orange"];
    let facts: String = (0..180)
        .map(|i| {
            format!(
                "Box {i} is {} and holds {} marbles. ",
                colours[i % 7],
                i * 7 % 50
            )
        })
        .collect();
    let p1 = format!("{facts}How many marbles does box 3 hold?");
    let mut sess = model.vulkan_session(CTX).expect("session");
    let mut t1 = String::new();
    let s1 = model
        .generate_vulkan_session(&mut sess, &p1, 8, None, |p| t1.push_str(p))
        .expect("turn 1");
    let vk = infr_vulkan::VulkanBackend::new().expect("vulkan init");
    let ring_rows = infr_llama::seam::window_ring_rows(
        model.config(),
        CTX,
        UBATCH,
        infr_core::backend::Backend::kv_row_align(&vk),
    )
    .expect("LFM3 has window layers");
    drop(vk);
    assert!(
        ring_rows < CTX,
        "the window layers must ring at this context"
    );
    assert!(
        s1.n_prompt > ring_rows,
        "turn 1 prefilled {} tokens, too few to wrap the {ring_rows}-row window ring",
        s1.n_prompt
    );
    let p2 = format!("{p1}{t1} And how many does box 10 hold?");
    let mut t2 = String::new();
    let s2 = model
        .generate_vulkan_session(&mut sess, &p2, 8, None, |p| t2.push_str(p))
        .expect("turn 2");
    assert!(
        s2.n_prompt < 64,
        "turn 2 prefilled {} tokens: the session did not extend turn 1",
        s2.n_prompt
    );
    // A snapshot resume also prefills only a short suffix, but it restarts at turn 1's prefill
    // boundary or before it; only the extend path keeps the tokens turn 1 generated.
    let boundary = s1.n_cached + s1.n_prompt;
    assert!(
        s2.n_cached > boundary,
        "turn 2 reused {} tokens, not past turn 1's {boundary}-token prefill boundary: it resumed \
         from the snapshot instead of extending",
        s2.n_cached
    );
    // The fresh run takes device memory of its own, which a small card does not have beside the
    // session's.
    drop(sess);
    settle_freed_vram(None);
    let fresh = model.generate_dense_vulkan(&p2, 8).expect("fresh turn 2");
    assert_eq!(
        t2.trim(),
        fresh.trim(),
        "extending past the window ring diverged from a fresh full prefill"
    );
}
