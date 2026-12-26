//! The Metal seam tests (macOS only).

use super::*;

/// Speculative decoding must emit EXACTLY the target-only greedy stream, end to end. The
/// contract is structural — every committed token is either checked against or produced by a
/// verify-forward argmax — but the verify forward runs the batched f16 GEMM/cmm path while
/// target-only decode uses the exact-f32 GEMV, so a near-tie logit could in principle split
/// them; this test pins the equivalence on a real generation. Self-spec (draft == target)
/// keeps it to one model download; the accept/commit machinery is identical to a small-draft
/// pair (the driver never knows the models are the same file).
#[cfg(target_os = "macos")]
#[test]
fn metal_spec_decode_matches_target_only_greedy() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let target = model_default(&path);
    let draft = model_default(&path);
    let prompt = target
        .render_chat("Write a short paragraph about the ocean.")
        .expect("render chat");

    let mut plain = String::new();
    {
        let mut sess = target.metal_session(1024).expect("target-only session");
        target
            .generate_metal_session(&mut sess, &prompt, 64, None, |p| plain.push_str(p))
            .expect("target-only greedy");
    }

    let mut spec = String::new();
    {
        let mut ts = target.metal_session(1024).expect("spec target session");
        let mut ds = draft.metal_session(1024).expect("spec draft session");
        target
            .generate_metal_spec(&mut ts, &draft, &mut ds, &prompt, 64, 6, None, |p| {
                spec.push_str(p)
            })
            .expect("spec decode");
    }

    assert_eq!(
        spec, plain,
        "speculative stream diverged from target-only greedy"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn metal_decode_chain_matches_per_token_greedy() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let per = model_cfg(&path, |c| c.spec.decode_chain = 1);
    let prompt = per
        .render_chat("Explain why the sky is blue in two sentences.")
        .expect("render chat");

    let mut per_token = String::new();
    per.generate_metal(&prompt, 32, None, |p| per_token.push_str(p))
        .expect("per-token greedy");

    let chain = model_cfg(&path, |c| c.spec.decode_chain = 8);
    let mut chained = String::new();
    chain
        .generate_metal(&prompt, 32, None, |p| chained.push_str(p))
        .expect("chained greedy");

    assert_eq!(chained, per_token, "chained Metal decode diverged");
}

#[cfg(target_os = "macos")]
#[test]
fn metal_decode_chain_matches_per_token_sampling() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    // The SAME seeded sampler on both runs — the whole point is that the chained replay draws
    // the identical xorshift stream the per-token path does.
    let sampling = |c: &mut infr_llama::EngineConfig, chain: usize| {
        c.sampling.temp = 0.7;
        c.sampling.top_k = 20;
        c.sampling.top_p = 0.95;
        c.sampling.seed = Some(47);
        c.spec.decode_chain = chain;
    };
    let per = model_cfg(&path, |c| sampling(c, 1));
    let prompt = per
        .render_chat("Explain why the sky is blue in two sentences.")
        .expect("render chat");

    let mut per_token = String::new();
    per.generate_metal(&prompt, 32, None, |p| per_token.push_str(p))
        .expect("per-token sampling");

    let chain = model_cfg(&path, |c| sampling(c, 8));
    let mut chained = String::new();
    chain
        .generate_metal(&prompt, 32, None, |p| chained.push_str(p))
        .expect("chained sampling");

    assert_eq!(chained, per_token, "chained Metal sampling diverged");
}

/// Metal twin of [`gpu_seam_multi_slot_prefix_sharing`]: the same interleaved-conversation
/// contract through `DenseMetalSession`'s slot pool — fork shares the one weight upload
/// (Arc), seeding is the backend-generic `copy_buffer`, and every slot switch re-records the
/// decode replay tape (its fingerprint covers the bound KV/IO buffer addresses).
#[cfg(target_os = "macos")]
#[test]
fn metal_seam_multi_slot_prefix_sharing() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let mut sess = model.metal_session(512).expect("session");

    let sys = "You are a terse geography assistant. Answer in one word only, no punctuation, \
               no explanations, never refuse, always answer with just the single word asked for. ";
    let pa = format!("{sys}The capital of France is");
    let pb = format!("{sys}The capital of Germany is");

    let mut ta = String::new();
    let sa = model
        .generate_metal_session(&mut sess, &pa, 8, None, |p| ta.push_str(p))
        .expect("conv A");
    assert!(sa.n_prompt > 0);

    // Conversation B: different question, same system prefix → new slot seeded from A's.
    let mut tb = String::new();
    let sb = model
        .generate_metal_session(&mut sess, &pb, 8, None, |p| tb.push_str(p))
        .expect("conv B");
    let mut fresh_b = String::new();
    model
        .generate_metal(&pb, 8, None, |p| fresh_b.push_str(p))
        .expect("fresh B");
    assert_eq!(
        tb.trim(),
        fresh_b.trim(),
        "seeded-slot generation diverged from a fresh full prefill"
    );
    // The shared prefix must NOT have been re-prefilled (only B's short suffix).
    assert!(
        sb.n_prompt < sa.n_prompt / 2,
        "conv B prefilled {} tokens (conv A: {}) — prefix seeding didn't kick in",
        sb.n_prompt,
        sa.n_prompt
    );

    // Conversation A continues — its slot must still be intact (suffix-only prefill again).
    let pa2 = format!("{pa}{ta} And the capital of Spain is");
    let mut ta2 = String::new();
    let sa2 = model
        .generate_metal_session(&mut sess, &pa2, 8, None, |p| ta2.push_str(p))
        .expect("conv A turn 2");
    let mut fresh_a2 = String::new();
    model
        .generate_metal(&pa2, 8, None, |p| fresh_a2.push_str(p))
        .expect("fresh A2");
    assert_eq!(
        ta2.trim(),
        fresh_a2.trim(),
        "conv A slot was clobbered by B"
    );
    assert!(
        sa2.n_prompt < sa.n_prompt / 2,
        "conv A turn 2 prefilled {} tokens — its slot was evicted",
        sa2.n_prompt
    );
}

/// Plain Llama RoPE must produce the same multi-token continuation through Metal's default decode
/// replay and its forced-static path. This specifically guards against replaying token 0's baked
/// RoPE position on later decode steps; static Metal is the same-precision oracle.
#[cfg(target_os = "macos")]
#[test]
fn metal_llama_replay_matches_static() {
    let path = need_model!(llama32_1b(), "Llama-3.2-1B");
    let prompt = model_default(&path)
        .render_chat("Count from one to five, digits only.")
        .expect("render chat");

    // `kernels.vulkan.replay` is the SEAM's half of `INFR_SEAM_REPLAY` (the Vulkan
    // adapter reads the same knob) — the
    // runner's replay gate takes it off the model's config, so the mode is a per-model value.
    let run_metal = |static_decode: bool| {
        let model = model_cfg(&path, |c| c.kernels.vulkan.replay = !static_decode);
        let mut out = String::new();
        model
            .generate_metal(&prompt, 16, None, |p| out.push_str(p))
            .expect("metal generation");
        out
    };

    let replay = run_metal(false);
    let statc = run_metal(true);
    assert_eq!(
        replay, statc,
        "Metal replay diverged from static Llama decode"
    );
}

/// A fixed instant (2026-11-19 12:00:00 UTC; the same instant as `PROMPT_TIME` in
/// `cpu_act_quant.rs`, another test crate) for `render_chat_at`, so chat templates that stamp
/// `strftime_now`'s date into their system block (Llama-3.x's `Today Date:` line) render the same
/// prompt every day.
fn fixed_chat_time() -> std::time::SystemTime {
    std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_795_089_600)
}

/// The audit's pooled Metal scratch buffers must remain coherent when attention repeatedly reuses
/// them across layers and tokens. Exercise the coupled-Q8 q-cast and the decoupled-KV dequant
/// prepasses on a prompt wide enough to enter prefill attention before continuing through decode.
///
/// Every pair's greedy reply must equal the REFERENCE CPU backend's with an f16 KV cache, for the
/// reason in [`seam_vulkan_matches_cpu`]'s doc. The KV formats round differently, so an exact match
/// needs a prompt whose reply has no near tie: a changed prompt or date can fail here without a
/// defect (`docs/backlog/metal-kv-q8-near-tie.md`).
#[cfg(target_os = "macos")]
#[test]
fn metal_kv_scratch_paths_are_coherent() {
    let path = need_model!(llama32_1b(), "Llama-3.2-1B");
    let mut _tlk = test_serial_lock();
    let prompt =
        "Explain how a CPU instruction pipeline works and list its common hazards. ".repeat(6);
    let cpu_model = model_cfg(&path, |c| kv_types(c, "f16", "f16"));
    let rendered = cpu_model
        .render_chat_at(&prompt, Some(fixed_chat_time()))
        .expect("render chat");
    let mut expected = String::new();
    cpu_model
        .generate_cpu_reference(&rendered, 16, None, |p| expected.push_str(p))
        .expect("cpu reference generation");
    for (k, v) in [
        ("q8_0", "q8_0"),
        ("f16", "q4_1"),
        ("f16", "q5_0"),
        ("f16", "q5_1"),
        ("bf16", "bf16"),
        ("f16", "turbo2"),
        ("f16", "turbo3"),
        ("f16", "turbo4"),
    ] {
        let model = model_cfg(&path, |c| kv_types(c, k, v));
        let mut out = String::new();
        model
            .generate_metal(&rendered, 16, None, |p| out.push_str(p))
            .expect("metal generation");
        assert!(
            !out.trim().is_empty(),
            "Metal K={k} V={v} produced no output"
        );
        assert!(
            !is_degenerate(&out),
            "Metal K={k} V={v} output degenerate: {:?}",
            out.chars().take(64).collect::<String>()
        );
        assert_eq!(
            out, expected,
            "Metal K={k} V={v} differs from the CPU reference with K=f16 V=f16:\n  \
             CPU:   {expected:?}\n  Metal: {out:?}"
        );
    }
}
