//! MTP (multi-token prediction) speculative decoding.

use super::*;

// ─── MTP (multi-token prediction) speculative decoding (issue #33) ──────────────────────────
//
// See docs/models/mtp.md. These tests cover how `Config` parses `{arch}.nextn_predict_layers` into `Config` (splitting the
// GGUF's `block_count` into trunk + head), how the head's own tensors load and shape-check, and the
// `h`-tap primitive the head needs — LOADING, not drafting.

fn qwen35_4b_mtp() -> Option<PathBuf> {
    find_gguf("unsloth--Qwen3.5-4B-MTP-GGUF", "Qwen3.5-4B-UD-Q4_K_XL.gguf")
}

/// The 4B MTP GGUF's `qwen35.block_count=33` INCLUDES the head layer
/// (`qwen35.nextn_predict_layers=1`) — `Config::from_gguf` must split it into a 32-layer TRUNK +
/// `n_layer_nextn=1` (today, before this phase, the trunk layer loop would misclassify `blk.32` as
/// a gated-DeltaNet layer and fail on missing `ssm_*` tensors — see `Config::n_layer_nextn`'s doc).
/// `mtp::load_mtp_head` must then find every required head tensor and correctly report the three
/// optional `nextn.*` fallback tensors ABSENT — this shipped GGUF's live path is 100% fallback to
/// the main model's `token_embd`/`output`/`output_norm` (see `docs/models/mtp.md`'s confirmed dump).
#[test]
#[ignore = "needs Qwen3.5-4B-MTP in the HF cache"]
fn mtp_gguf_loads() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf on the MTP GGUF");
    assert_eq!(cfg.n_layer, 32, "trunk n_layer must exclude the MTP head");
    assert_eq!(cfg.n_layer_nextn, 1, "qwen35.nextn_predict_layers=1");

    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");
    assert_eq!(
        head.il, 32,
        "the head sits immediately after the 32-layer trunk"
    );
    println!("MTP head tensors (blk.{}):", head.il);
    println!("  attn_norm              {:?}", head.attn_norm.shape);
    println!("  attn_q (interleaved q+gate) {:?}", head.attn_q.shape);
    println!("  attn_k                 {:?}", head.attn_k.shape);
    println!("  attn_v                 {:?}", head.attn_v.shape);
    println!("  attn_q_norm            {:?}", head.attn_q_norm.shape);
    println!("  attn_k_norm            {:?}", head.attn_k_norm.shape);
    println!("  attn_output            {:?}", head.attn_output.shape);
    println!(
        "  post_attention_norm    {:?}",
        head.post_attention_norm.shape
    );
    println!("  ffn_gate               {:?}", head.ffn_gate.shape);
    println!("  ffn_up                 {:?}", head.ffn_up.shape);
    println!("  ffn_down               {:?}", head.ffn_down.shape);
    println!("  nextn.eh_proj          {:?}", head.eh_proj.shape);
    println!("  nextn.enorm            {:?}", head.enorm.shape);
    println!("  nextn.hnorm            {:?}", head.hnorm.shape);
    println!(
        "  nextn.embed_tokens     {:?} (fallback: main tok_embd)",
        head.embed_tokens.as_ref().map(|t| &t.shape)
    );
    println!(
        "  nextn.shared_head_head {:?} (fallback: main lm_head)",
        head.shared_head_head.as_ref().map(|t| &t.shape)
    );
    println!(
        "  nextn.shared_head_norm {:?} (fallback: main output_norm)",
        head.shared_head_norm.as_ref().map(|t| &t.shape)
    );

    // Confirmed dump (docs/models/mtp.md): the shipped GGUF omits `embed_tokens`/`shared_head_head` (so
    // those fall back to the main model's `token_embd`/tied lm_head) but DOES ship its own
    // `shared_head_norm` (unlike the other two, this one is NOT a fallback in this GGUF).
    assert!(head.embed_tokens.is_none(), "confirmed absent in this GGUF");
    assert!(
        head.shared_head_head.is_none(),
        "confirmed absent in this GGUF"
    );
    assert!(
        head.shared_head_norm.is_some(),
        "confirmed PRESENT in this GGUF (docs/models/mtp.md)"
    );
}

/// The 0.8B (nextn-free) GGUF has no `nextn_predict_layers` key — `Config::from_gguf` must parse
/// it exactly as before this phase (`n_layer_nextn=0`, `n_layer` unchanged). Run alongside this:
/// `timeout 600 cargo test --release -p infr-llama --test cpu_backend unified_qwen35 -- --nocapture`
/// proves the TRUNK FORWARD itself (not just `Config` parsing) is byte-for-byte untouched.
#[test]
#[ignore = "needs Qwen3.5-0.8B in the HF cache"]
fn qwen35_trunk_unaffected() {
    let path = need_model!(qwen35_08b(), "Qwen3.5-0.8B");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    assert_eq!(cfg.n_layer_nextn, 0, "0.8B has no MTP head");
    assert_eq!(
        cfg.n_layer, 24,
        "trunk layer count must be unaffected by the nextn parsing"
    );
}

/// The h-tap (`SeamModel::prefill_logits_and_h_cpu`, issue #33's primitive for the head): the captured
/// `h` row must be EXACTLY the lm_head's input for the SAME forward's logits row — i.e.
/// `lm_head(h) == logits` for qwen35 (a plain tied/untied GEMV, no softcap — `Config::final_softcap`
/// is 0 for every qwen35 model, unlike gemma). Host-recomputes the GEMV from the same dequantized
/// weight the graph used, in the same f32 precision, so this should match near bit-exactly.
#[test]
#[ignore = "needs Qwen3.5-0.8B in the HF cache"]
fn h_tap_matches_lm_head() {
    let path = need_model!(qwen35_08b(), "Qwen3.5-0.8B");
    let model = model_default(&path);
    let tokens = model.encode("The capital of France is").expect("encode");

    let (logits, h) = model
        .prefill_logits_and_h_cpu(&tokens)
        .expect("prefill_logits_and_h_cpu");
    let cfg = model.config();
    assert_eq!(h.len(), cfg.n_embd, "h is one row: [n_embd]");
    assert_eq!(logits.len(), cfg.vocab, "logits is one row: [vocab]");

    // Host lm_head: the SAME tensor the runner's `wload` picks (`output.weight`, or — tied — the
    // quantized `token_embd.weight`), fully dequantized here (vs the graph's lazy per-row dequant)
    // — same math, different (irrelevant) dequant call site.
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let lm_name = if g.tensors().iter().any(|t| t.name == "output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let info = g
        .tensors()
        .iter()
        .find(|t| t.name == lm_name)
        .expect("lm_head tensor")
        .clone();
    let bytes = g.tensor_bytes(lm_name).expect("lm_head bytes");
    let w = infr_gguf::dequant::dequant_block(info.dtype, bytes).expect("dequant lm_head");
    let ne = cfg.n_embd;
    let vocab = cfg.vocab;
    assert_eq!(w.len(), ne * vocab, "lm_head dequant length");

    let mut host_logits = vec![0f32; vocab];
    for (v, out) in host_logits.iter_mut().enumerate() {
        let row = &w[v * ne..v * ne + ne];
        *out = row.iter().zip(&h).map(|(&wv, &hv)| wv * hv).sum();
    }
    let max_abs = logits
        .iter()
        .zip(&host_logits)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    let max_val = logits.iter().fold(1e-6f32, |m, &v| m.max(v.abs()));
    let rel = max_abs / max_val;
    // token_embd here is Q6_K: the graph's `Op::Linear` runs a quantized-activation integer dot
    // (q8 x q6_k) while this test's host GEMV runs a plain f32 dot over the fully dequantized
    // weight — the two paths agree to quantization tolerance, not bit-exactly.
    println!(
        "h_tap_matches_lm_head: max|graph-host|={max_abs:.6} (logit magnitude ~{max_val:.3}, rel={rel:.6})"
    );
    // 2% relative tolerance: the graph quantizes its OWN activation (q8) before the integer
    // Q6_K dot, while this host GEMV stays f32 throughout — a different (not buggy) arithmetic
    // path; measured ~1.1% on this model (see the printed `rel` above). A truly bit-exact check
    // would need to replicate the q8-activation Q6_K dot kernel host-side, which is out of scope
    // for a Phase 1 wiring check — the point here is "no missing/extra op between `h` and
    // `logits`", not quant-kernel bit-parity (that's covered elsewhere by the CPU/GPU goldens).
    assert!(
        rel < 0.02,
        "lm_head(h) diverged from the graph's logits: max abs diff {max_abs} (rel {rel})"
    );
}

// ─── MTP: the head forward + the draft loop (issue #33) ─────────────────────────────────────
//
// See docs/models/mtp.md. The head has its own 1-layer forward + the catch_up/draft driver
// primitives (`crate::mtp`) — these tests drive the ACTUAL 4B MTP GGUF's head, not just load it.

/// Prime a fresh [`infr_llama::mtp::MtpHeadSession`] over `prompt_tokens`: prefill the TRUNK on the
/// CPU backend (capturing `h` for every prompt row via the VERIFY h-tap), then `catch_up` the
/// head over the whole prompt in one call. Returns the session plus `(last_token, pending_h)` —
/// `draft`'s starting point (`docs/models/mtp.md`'s `process()`/`pending_h` handoff).
fn prime_head<'a>(
    model: &'a infr_llama::SeamModel,
    head: &infr_llama::mtp::MtpHeadWeights,
    cpu_be: &'a infr_cpu::CpuBackend,
    g: &infr_gguf::Gguf,
    max_ctx: usize,
    prompt_tokens: &[u32],
) -> (infr_llama::mtp::MtpHeadSession<'a>, u32, Vec<f32>) {
    let (_logits, h_rows) = model
        .verify_logits_and_h_cpu(prompt_tokens)
        .expect("verify_logits_and_h_cpu");
    let ne = model.config().n_embd;
    assert_eq!(h_rows.len(), prompt_tokens.len() * ne, "h per prompt row");

    let mut sess = infr_llama::mtp::MtpHeadSession::new_cpu(
        cpu_be,
        g,
        model.config(),
        model.engine_cfg(),
        head,
        model.token_embd().unwrap(),
        max_ctx,
    )
    .expect("MtpHeadSession::new_cpu");

    // docs/models/mtp.md's process(): the head decodes the SAME tokens with `h` shifted right by one
    // (`embd[i] = h_tgt[i-1]`); row 0 has no predecessor in a fresh session, so it's paired with a
    // zero `pending_h` (`speculative.cpp`'s `pending_h` starts zero-initialized — see
    // `common_speculative_impl_draft_mtp`'s ctor, `pending_h.assign(n_seq, vector<float>(n_embd,
    // 0.0f))` — there IS no earlier target row to have produced a real one).
    let mut shifted_h = vec![0f32; prompt_tokens.len() * ne];
    if prompt_tokens.len() > 1 {
        shifted_h[ne..].copy_from_slice(&h_rows[..(prompt_tokens.len() - 1) * ne]);
    }
    infr_llama::mtp::catch_up(&mut sess, prompt_tokens, &shifted_h, 0).expect("catch_up");

    let id_last = *prompt_tokens.last().expect("nonempty prompt");
    let pending_h = h_rows[(prompt_tokens.len() - 1) * ne..].to_vec();
    (sess, id_last, pending_h)
}

/// The head forward, end to end, on the real 4B MTP GGUF: prefill a short prompt on the TRUNK
/// (capturing `h` via the Phase-1 tap), `catch_up` the head over it, then `draft` 6 tokens
/// (`--spec-draft-n-max 6`, matching `docs/models/mtp.md`'s oracle run). Asserts every logits row is
/// finite (no NaN/Inf — the eh_proj concat layout is exactly the kind of bug that would show up as
/// garbage here) and prints the drafted ids + top-1 probabilities.
#[test]
#[ignore = "needs Qwen3.5-4B-MTP in the HF cache"]
fn mtp_head_forward_finite() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");
    let model = model_default(&path);

    let prompt_tokens = model.encode("The capital of France is").expect("encode");
    let cpu_be = infr_cpu::CpuBackend::new();
    let n_max = 6usize;
    let max_ctx = prompt_tokens.len() + n_max + 4;
    let (mut sess, id_last, pending_h) =
        prime_head(&model, &head, &cpu_be, &g, max_ctx, &prompt_tokens);

    let drafted = infr_llama::mtp::draft(
        &mut sess,
        id_last,
        &pending_h,
        prompt_tokens.len(),
        infr_llama::mtp::DEFAULT_P_MIN,
        n_max,
    )
    .expect("draft");

    println!(
        "mtp_head_forward_finite: drafted {} token(s):",
        drafted.len()
    );
    for (i, &(id, p)) in drafted.iter().enumerate() {
        println!("  [{i}] id={id} p={p:.4}");
    }
    assert!(
        !drafted.is_empty(),
        "p_min=0.0 should always draft n_max tokens"
    );
    assert_eq!(drafted.len(), n_max, "p_min=0.0 never stops the loop early");
    for &(id, p) in &drafted {
        assert!(
            p.is_finite() && (0.0..=1.0).contains(&p),
            "top1 prob out of range: {p}"
        );
        assert!((id as usize) < cfg.vocab, "drafted id out of vocab range");
    }
}

/// CPU/Vulkan parity: the SAME trunk-captured `h` (CPU, per `mtp_head_forward_finite`'s doc — only
/// the HEAD differs between the two calls below) drafted through the head on both backends must
/// produce the IDENTICAL token sequence (dense head, no MoE/routing noise to legitimately diverge
/// on — unlike the CPU/GPU generation goldens elsewhere in this test crate, which tolerate
/// divergence).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn mtp_head_cpu_vulkan_parity() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");
    let model = model_default(&path);

    let prompt_tokens = model.encode("The capital of France is").expect("encode");
    let n_max = 6usize;
    let max_ctx = prompt_tokens.len() + n_max + 4;

    let cpu_be = infr_cpu::CpuBackend::new();
    let (mut cpu_sess, id_last, pending_h) =
        prime_head(&model, &head, &cpu_be, &g, max_ctx, &prompt_tokens);
    let cpu_drafted = infr_llama::mtp::draft(
        &mut cpu_sess,
        id_last,
        &pending_h,
        prompt_tokens.len(),
        infr_llama::mtp::DEFAULT_P_MIN,
        n_max,
    )
    .expect("cpu draft");

    let vk = infr_vulkan::VulkanBackend::new().expect("vulkan init");
    let mut vk_sess = infr_llama::mtp::MtpHeadSession::new_vulkan(
        &vk,
        &g,
        model.config(),
        model.engine_cfg(),
        &head,
        model.token_embd().unwrap(),
        max_ctx,
    )
    .expect("MtpHeadSession::new_vulkan");
    let ne = model.config().n_embd;
    let mut shifted_h = vec![0f32; prompt_tokens.len() * ne];
    if prompt_tokens.len() > 1 {
        let (_logits, h_rows) = model
            .verify_logits_and_h_cpu(&prompt_tokens)
            .expect("verify_logits_and_h_cpu");
        shifted_h[ne..].copy_from_slice(&h_rows[..(prompt_tokens.len() - 1) * ne]);
    }
    infr_llama::mtp::catch_up(&mut vk_sess, &prompt_tokens, &shifted_h, 0).expect("vk catch_up");
    let vk_drafted = infr_llama::mtp::draft(
        &mut vk_sess,
        id_last,
        &pending_h,
        prompt_tokens.len(),
        infr_llama::mtp::DEFAULT_P_MIN,
        n_max,
    )
    .expect("vk draft");

    let cpu_ids: Vec<u32> = cpu_drafted.iter().map(|&(id, _)| id).collect();
    let vk_ids: Vec<u32> = vk_drafted.iter().map(|&(id, _)| id).collect();
    println!("mtp_head_cpu_vulkan_parity: cpu={cpu_ids:?} vulkan={vk_ids:?}");
    assert_eq!(cpu_ids, vk_ids, "CPU/Vulkan MTP head drafts diverged");
}

/// Regression: the fused on-device `draft_chain` (one submit for all `n_max` steps) MUST draft the
/// EXACT same token ids as the per-step `draft()` from an identical primed state. Both run on
/// Vulkan and use the same GPU `Op::ArgmaxProb`; the only difference is graph structure, so any
/// divergence is a chain-graph bug. Guards the `decode_eligible` fix: the unrolled chain's
/// all-`rows==1` attentions used to (wrongly) qualify for record-once decode replay, which drives
/// every pos-dependent op from ONE shared params position — collapsing all `n_max` steps onto the
/// same KV row / RoPE angle / kv_len and corrupting every step past the first. Fuzzes several
/// realistic primed states (each prompt row's trunk-`h` as `pending_h`, varied `id_last`).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn mtp_draft_chain_matches_per_step() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");
    let model = model_default(&path);
    let ne = cfg.n_embd;
    let n_max = 6usize;

    let prompt_tokens = model.encode("The capital of France is").expect("encode");
    let p = prompt_tokens.len();
    let max_ctx = p + n_max + 4;

    let vk = infr_vulkan::VulkanBackend::new().expect("vulkan init");
    let mut sess = infr_llama::mtp::MtpHeadSession::new_vulkan(
        &vk,
        &g,
        model.config(),
        model.engine_cfg(),
        &head,
        model.token_embd().unwrap(),
        max_ctx,
    )
    .expect("MtpHeadSession::new_vulkan");
    assert!(sess.can_draft_chain(), "vulkan should support draft_chain");

    let (_logits0, h_rows0) = model
        .verify_logits_and_h_cpu(&prompt_tokens)
        .expect("verify_logits_and_h_cpu");
    let mut shifted_h = vec![0f32; p * ne];
    if p > 1 {
        shifted_h[ne..].copy_from_slice(&h_rows0[..(p - 1) * ne]);
    }
    infr_llama::mtp::catch_up(&mut sess, &prompt_tokens, &shifted_h, 0).expect("catch_up");

    for r in 0..p {
        let h_r = h_rows0[r * ne..(r + 1) * ne].to_vec();
        for &tok in &[prompt_tokens[r], (r as u32 * 997 + 13) % cfg.vocab as u32] {
            let per_step: Vec<u32> = infr_llama::mtp::draft(
                &mut sess,
                tok,
                &h_r,
                p,
                infr_llama::mtp::DEFAULT_P_MIN,
                n_max,
            )
            .expect("draft")
            .iter()
            .map(|&(id, _)| id)
            .collect();
            let chained = sess.draft_chain(tok, &h_r, p, n_max).expect("draft_chain");
            assert_eq!(
                per_step, chained,
                "draft_chain diverged from per-step draft (tok={tok}, row={r})"
            );
        }
    }
}

/// Oracle-invariant fallback (`docs/models/mtp.md`'s validation ladder — capturing the oracle's OWN
/// verbose drafted-token trace proved impractical: llama.cpp's `SPC_DBG`/`SPC_TRC` macros gate on
/// `common_log`'s verbosity, not a dedicated spec-debug env var, and piping a live CPU generation's
/// stderr for a handful of draft steps is a lot of process-control machinery for what this simpler
/// check already covers): feed the head's drafted tokens through the TRUNK's OWN greedy decode and
/// measure how often the trunk's argmax agrees with what the head drafted — the PER-STEP acceptance
/// probability `alpha` a real spec-verify pass would see (stops at the first mismatch, like a real
/// verify). For `n_max=6` and i.i.d. per-step acceptance `alpha`, expected tokens/cycle is `(1 -
/// alpha^7) / (1 - alpha)`; solving that for the oracle's captured 2.0x (`docs/models/mtp.md`) gives
/// `alpha ≈ 0.5`, not a flat 60-80% — this test reports the measured per-prompt rate (averaged over
/// a couple of short prompts to dilute single-prompt noise) against that ~0.5 reference rather than
/// hard-gating on a specific number (still a coarse sanity check, not a benchmark).
#[test]
#[ignore = "needs Qwen3.5-4B-MTP in the HF cache"]
fn mtp_head_trunk_acceptance_rate() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");
    let model = model_default(&path);
    let cpu_be = infr_cpu::CpuBackend::new();
    let n_max = 6usize;
    let vocab = cfg.vocab;

    let mut total_accepted = 0usize;
    let mut total_drafted = 0usize;
    for prompt in [
        "The capital of France is",
        "Tell me a short story about a brave knight.",
    ] {
        let prompt_tokens = model.encode(prompt).expect("encode");
        let max_ctx = prompt_tokens.len() + n_max + 4;
        let (mut sess, id_last, pending_h) =
            prime_head(&model, &head, &cpu_be, &g, max_ctx, &prompt_tokens);

        let drafted = infr_llama::mtp::draft(
            &mut sess,
            id_last,
            &pending_h,
            prompt_tokens.len(),
            infr_llama::mtp::DEFAULT_P_MIN,
            n_max,
        )
        .expect("draft");
        let draft_ids: Vec<u32> = drafted.iter().map(|&(id, _)| id).collect();

        // Trunk greedy-verify over [prompt | draft_ids]: row i's logits are the trunk's
        // distribution AFTER consuming prompt_tokens ++ draft_ids[..i] — i.e. exactly what the
        // trunk would have sampled in place of draft_ids[i] had it decoded token-by-token (the
        // spec-verify invariant).
        let mut full = prompt_tokens.clone();
        full.extend_from_slice(&draft_ids);
        let (verify_logits, _h) = model
            .verify_logits_and_h_cpu(&full)
            .expect("verify_logits_and_h_cpu over prompt+draft");
        let p = prompt_tokens.len();

        let mut accepted = 0usize;
        for (i, &draft_id) in draft_ids.iter().enumerate() {
            // Row `p - 1 + i` is the trunk's distribution for predicting position `p + i` — i.e.
            // the token that FOLLOWS `full[..p+i]`, which is exactly `draft_ids[i]` when accepted.
            let row = &verify_logits[(p - 1 + i) * vocab..(p + i) * vocab];
            let (argmax, _) =
                row.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                        if v > bv {
                            (i, v)
                        } else {
                            (bi, bv)
                        }
                    });
            let ok = argmax as u32 == draft_id;
            println!(
                "  {prompt:?} step {i}: drafted={draft_id} trunk_argmax={argmax} {}",
                if ok { "ACCEPT" } else { "reject" }
            );
            if ok {
                accepted += 1;
            } else {
                break; // spec-verify stops at the first mismatch — can't evaluate the rest as-is
            }
        }
        println!(
            "  {prompt:?}: {accepted}/{} accepted this cycle",
            draft_ids.len()
        );
        total_accepted += accepted;
        total_drafted += draft_ids.len();
    }
    let rate = total_accepted as f64 / total_drafted.max(1) as f64;
    println!(
        "mtp_head_trunk_acceptance_rate: {total_accepted}/{total_drafted} accepted overall \
         ({rate:.2}) — oracle's 2.0x implies a per-step rate around ~0.5 (see this test's doc)"
    );
}

// ─── MTP: the self-speculative generation loop (issue #33) ──────────────────────────────────────
//
// See docs/models/mtp.md. The generation loop wires the head into a full generation loop (`crate::mtp::
// generate_mtp_spec_vulkan`) on the production Vulkan seam — these tests drive THAT loop, not the
// head primitives directly (the head tests above already cover those in isolation).

/// **The hard bar**: self-speculative MTP decoding must be output-IDENTICAL to plain
/// target-only greedy decoding on the SAME (real, production) Vulkan seam — the spec ≡
/// target-greedy invariant `docs/models/mtp.md`'s own oracle run holds ("byte-identical output"). No
/// tolerance, no golden hash — a real string equality on a real generation. If this fails, the
/// accept/commit/KV logic is wrong (see `crate::mtp::generate_mtp_spec_vulkan`'s doc on the
/// KV-overwrite/no-rewind semantics it relies on) — debug that, don't relax this assertion.
///
/// **IGNORED while MTP is PARKED** (`infr_llama::mtp::mtp_enabled` — the master kill-switch, and
/// the full rationale). Short version: the int8-activation decode kernels every fast dtype now uses
/// carry per-token rounding noise, and MTP's verify batch vs the plain-decode chain it must match
/// are computed at different sequence positions with different KV state — enough to flip a
/// close-margin greedy argmax, so this assertion fails. NOT a bit-identity bug
/// (`mmv_row1_bit_identical` passes) and NOT an accuracy cliff (all 13 `gpu_seam_matches_cpu_*`
/// pass). The assertion itself is CORRECT and is deliberately left intact, not relaxed: re-enabling
/// MTP means making this pass again (accuracy mitigation — e.g. re-verify in f32 when the top-2
/// logit margin is tight), not weakening it. Run with `--ignored` to see the current failure.
#[test]
#[ignore = "MTP parked: int8 decode noise flips a close-margin greedy token (see mtp::mtp_enabled)"]
fn mtp_spec_matches_target_only_greedy() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let prompt = model
        .render_chat("Tell me a short story about a brave knight.")
        .expect("render chat");
    let max_new = 64usize;

    let mut plain = String::new();
    {
        let mut sess = model
            .vulkan_session(prompt.len() + max_new + 64)
            .expect("target-only session");
        model
            .generate_vulkan_session(&mut sess, &prompt, max_new, None, |p| plain.push_str(p))
            .expect("target-only greedy");
    }

    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");

    let mut spec = String::new();
    infr_llama::mtp::generate_mtp_spec_vulkan(&model, &head, &prompt, max_new, None, |p| {
        spec.push_str(p)
    })
    .expect("mtp spec decode");

    assert_eq!(
        spec, plain,
        "MTP self-speculative stream diverged from target-only greedy"
    );
}

/// Acceptance-rate report over a longer generation, 2-3 prompts (`INFR_PROF_STAGES=1` also prints a
/// per-cycle breakdown to stderr — run this test with `-- --nocapture` and that env var set to see
/// it). Not gated on a specific number (`mtp_head_trunk_acceptance_rate` already sanity-checks the
/// head's own per-step rate against the oracle's implied ~0.5) — this just surfaces the aggregate
/// alpha the full loop achieves so it's visible in normal test output.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn mtp_spec_acceptance_stats() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");

    for user in [
        "Tell me a short story about a brave knight.",
        "What is the capital of France?",
        "Explain how photosynthesis works in two sentences.",
    ] {
        let prompt = model.render_chat(user).expect("render chat");
        let mut out = String::new();
        let stats =
            infr_llama::mtp::generate_mtp_spec_vulkan(&model, &head, &prompt, 128, None, |p| {
                out.push_str(p)
            })
            .expect("mtp spec decode");
        println!(
            "mtp_spec_acceptance_stats: {user:?} -> {} tokens in {:.2}s prompt + {:.2}s decode",
            stats.n_gen, stats.prompt_secs, stats.decode_secs
        );
    }
}
