//! `deepseek32` (V3.2): the lightning indexer on the CPU.

use super::*;

// ─── deepseek32 (V3.2) ───────────────────────────────────────────────────────────
//
// Stage 3. There is no V3.2 GGUF anywhere — the model is 671B — so this is the only place the arch
// is exercised at all: `Config::from_gguf`'s `deepseek32` branch, `wload`'s five extra per-layer
// tensors, and the lightning indexer's emit arm, all driven off a real file through the real seam.

/// The blessed value of [`synthetic_deepseek32_indexer_selection_is_locked`] — see that test for
/// what it does and does not prove.
///
/// Re-blessed 2026-08-12, when the doubled MLA residual was removed from `MixerW::Mla` — the emit
/// pushed its own `hidden += sub` and then fell through to the shared post-mixer one, so every
/// layer ran `x + 2·Wo·attn`. That is upstream of the indexer on every layer but the first (its
/// queries and keys are both projections of the attn-normed residual), so the selected key set was
/// blessed off a wrong residual stream. `docs/models/deepseek.md` § Stage 2 records the fix and the
/// llama.cpp-oracle numbers behind it.
///
/// Re-blessed 2026-11-25, when deepseek32's YaRN attention factor took the reference's own rule
/// (`config::yarn_mscale_ratio`). The fixture declares V2-Lite's multiplier `L`, and
/// `llama-context.cpp`'s `mscale = mscale_all_dims` special case applies to `LLM_ARCH_DEEPSEEK2`
/// only: the old values were blessed under that `deepseek2` rule (rope magnitude 1, score scale
/// from `get_mscale(f, L)`), the new ones under deepseek32's (magnitude
/// `get_mscale(f, 1) / get_mscale(f, L)`, score scale from `get_mscale(f, 1)`).
/// `synthetic_deepseek32_yarn_rule_matches_the_reference` checks that rule against the formula.
#[rustfmt::skip]
const GOLDEN_DS32_TOPK5: [f32; 64] = [
    1.5307678, 0.05498229, -0.23287037, -3.0614324,
    -1.2109104, 0.47288695, -0.72883505, -0.9374795,
    0.3698898, 0.5519588, 1.9441997, -0.47557783,
    -0.53684807, -1.716015, -0.059505038, 0.49732724,
    1.2705402, 1.6521858, 0.21998231, -1.1757166,
    0.62528974, -1.674165, -0.18168652, 0.5950237,
    -2.112706, -1.0566213, 0.8070792, -0.36124665,
    0.5057566, -1.4730296, 0.21873015, 0.5567526,
    -0.39121675, 1.3978524, 0.044012412, 1.3416146,
    0.63064986, 0.5527649, -1.1742871, 0.1410883,
    -0.58230364, 0.9851058, -0.22624849, -0.27751318,
    0.52736294, 0.056262612, 0.8925078, 0.90824944,
    -0.26945868, 0.5959414, 0.6791754, 2.2842422,
    -0.3421495, 1.0795772, 2.2031047, -0.4541933,
    1.2699249, 1.4044219, 1.7401822, -0.058567047,
    -0.8061923, -0.16286373, 0.6237036, 1.2303762,
];

/// The five per-layer tensor names V3.2 adds, as they appear on disk (`llama-arch.cpp`'s
/// `LLM_TENSOR_INDEXER_*` format strings).
const INDEXER_TENSORS: [&str; 5] = [
    "indexer.k_norm.weight",
    "indexer.k_norm.bias",
    "indexer.proj.weight",
    "indexer.attn_k.weight",
    "indexer.attn_q_b.weight",
];

/// Every gate boolean and every derived dim of a `deepseek32` config, including where the
/// `deepseek2`-only gates land. `deepseek2` is TRUE here on purpose: MLA, the one-compressed-row KV
/// geometry, the group-limited MoE and the dense-lead threshold are all shared verbatim, so they
/// read one flag. `deepseek32` gates only what V3.2 adds.
#[test]
fn synthetic_deepseek32_config_gates() {
    let d = ds32_dims();
    let ix = ds32_indexer();
    let tmp = TempGguf::write("ds32-config", &deepseek32_model());
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");

    assert!(cfg.deepseek32, "deepseek32 gate");
    assert!(
        cfg.deepseek2,
        "deepseek32 must ALSO set deepseek2 — that flag is what gates MLA, the compressed KV row, \
         the MoE shape and the dense-lead threshold, all of which V3.2 shares verbatim"
    );
    assert!(!cfg.deepseek, "the V1 gate must stay false");
    assert!(
        !cfg.is_lite,
        "V3.2 has no lite variant — the LoRA query path is the only one it has"
    );
    assert!(!cfg.qk_norm, "no learned q/k-norm");
    assert!(!cfg.qkv_bias, "no attention biases");
    assert!(!cfg.permute_qk_neox);
    assert!(!cfg.sub_norm);
    assert!(!cfg.llama4);
    assert!(!cfg.qwen35);
    assert!(!cfg.gemma && !cfg.gemma4);
    assert!(!cfg.shexp_gated, "DeepSeek's shared expert is summed plain");

    // Indexer hparams, and the LayerNorm epsilon that is NOT the RMSNorm one.
    assert_eq!(cfg.indexer_n_head, ix.n_head);
    assert_eq!(cfg.indexer_head_size, ix.head_size);
    assert_eq!(cfg.indexer_top_k, ix.top_k);
    assert_eq!(cfg.norm_eps, 1e-6, "deepseek32.cpp hardcodes f_norm_eps");
    assert_eq!(cfg.rms_eps, d.rms_eps, "f_norm_rms_eps comes off the GGUF");
    assert_ne!(
        cfg.norm_eps, cfg.rms_eps,
        "the indexer's LayerNorm epsilon and the RMSNorm epsilon are separate hparams"
    );

    // MLA geometry, derived by the same code deepseek2 uses.
    assert_eq!(cfg.n_layer, d.n_layer);
    assert_eq!(cfg.vocab, d.vocab);
    assert_eq!(cfg.n_kv, 1, "MLA caches one key head for every query head");
    assert_eq!(cfg.head_dim, d.key_length_mla);
    assert_eq!(cfg.head_k_mla, d.qk_nope());
    assert_eq!(cfg.v_head_dim, d.value_length_mla);
    assert_eq!(cfg.kv_lora_rank, d.kv_lora_rank);
    assert_eq!(cfg.qk_rope_dim, d.qk_rope_dim);
    assert_eq!(cfg.q_lora_rank, d.q_lora_rank);
    assert_eq!(cfg.key_length, d.key_length_mla);

    // MoE, dense lead, YaRN — every one of them a `deepseek2` code path.
    assert_eq!(cfg.n_layer_dense_lead, d.n_dense_lead);
    assert!(!cfg.is_moe_layer(0), "layer 0 is the dense lead");
    assert!(cfg.is_moe_layer(1) && cfg.is_moe_layer(2));
    assert_eq!(cfg.shexp_ff, d.shexp_ff());
    assert!(cfg.rope_scaling_yarn);
    assert!((cfg.rope_yarn_log_mul - 0.707).abs() < 1e-4);
    let moe = cfg.moe.expect("deepseek32 is a MoE arch");
    assert_eq!(moe.gating, infr_core::graph::MoeGating::Sigmoid);
    assert_eq!(moe.n_expert_groups, N_GROUPS as u32);
    assert_eq!(moe.n_expert_groups_used, N_GROUPS_USED as u32);

    // And the flag really is arch-keyed: the deepseek2 twin leaves every V3.2 field at zero.
    let tmp2 = TempGguf::write("ds2-not-32", &grouped_model());
    let g2 = infr_gguf::Gguf::open(tmp2.path()).expect("open synthetic GGUF");
    let cfg2 = infr_llama::Config::from_gguf(&g2).expect("Config::from_gguf");
    assert!(cfg2.deepseek2 && !cfg2.deepseek32);
    assert_eq!(
        (
            cfg2.indexer_n_head,
            cfg2.indexer_head_size,
            cfg2.indexer_top_k
        ),
        (0, 0, 0)
    );
    assert_eq!(cfg2.norm_eps, 0.0, "deepseek2 emits no LayerNorm");
}

/// **The weight loader consumes all five indexer tensors, on every layer.**
///
/// A complete model prefills to finite logits, which is only possible once `wload` has walked every
/// layer without complaint. Remove any ONE of the five from any layer and the SAME run stops
/// earlier, inside `wload`, naming the tensor it wanted — so a loader that quietly ignored these
/// files' extra tensors would fail this test on all ten of its cases.
#[test]
fn synthetic_deepseek32_load_consumes_every_indexer_tensor() {
    let complete = cpu_logits("ds32-complete", &deepseek32_model());
    assert!(
        complete.iter().all(|v| v.is_finite()),
        "a complete deepseek32 model must load and run, got: {complete:?}"
    );

    // Layer 0 is the DENSE-lead layer and layer 2 is a MoE layer: the indexer is unconditional, so
    // both must demand all five.
    for l in [0usize, 2] {
        for suffix in INDEXER_TENSORS {
            let name = format!("blk.{l}.{suffix}");
            let err = prefill_err(
                &format!("ds32-no-{}-{l}", suffix.replace('.', "-")),
                &without_tensor(deepseek32_model(), &name),
            );
            println!("deepseek32 without {name}: {err}");
            assert!(
                err.contains(&format!("tensor not found: {name}")),
                "removing {name} must fail the weight load naming it, got: {err}"
            );
        }
    }
}

/// A misnamed tensor is the same failure as a missing one, and this is the case that would catch a
/// loader asking for llama.cpp's ENUM name (`indexer_k_norm`) instead of the on-disk one
/// (`indexer.k_norm`). Renaming is remove-plus-add, so the file stays otherwise complete.
#[test]
fn synthetic_deepseek32_misnamed_indexer_tensor_is_refused() {
    let mut m = deepseek32_model();
    let ix = ds32_indexer();
    m = without_tensor(m, "blk.1.indexer.proj.weight");
    m.tensors.push(TensorSpec::new(
        "blk.1.indexer_proj.weight",
        vec![ds32_dims().n_embd, ix.n_head],
        Fill::Rand(0.25),
    ));
    let err = prefill_err("ds32-misnamed", &m);
    println!("deepseek32 with a misnamed indexer.proj: {err}");
    assert!(
        err.contains("tensor not found: blk.1.indexer.proj.weight"),
        "a misnamed indexer tensor must be refused, got: {err}"
    );
}

/// **MLA is mandatory.** `deepseek32.cpp::load_arch_tensors` opens with
/// `if (!hparams.is_mla()) throw "DEEPSEEK32 architecture requires MLA"`, and `is_mla()` is exactly
/// "both MLA head-length keys are non-zero". There is no unabsorbed fallback for V3.2 at all.
#[test]
fn synthetic_deepseek32_requires_mla() {
    for key in ["attention.key_length_mla", "attention.value_length_mla"] {
        let full = format!("deepseek32.{key}");
        let err = config_err(
            &format!("ds32-no-{}", key.replace('.', "-")),
            &without_meta(deepseek32_model(), &full),
        );
        println!("deepseek32 without {full}: {err}");
        assert_eq!(
            err,
            format!("deepseek32 architecture requires MLA: {full} is missing or zero")
        );
    }
}

/// The keys `deepseek32.cpp` reads UNCONDITIONALLY where `deepseek2.cpp` tolerates their absence.
/// Both defaults would be silently wrong here: a missing `q_lora_rank` would read as the lite
/// variant V3.2 does not have, and a missing `expert_gating_func` would route softmax where V3.2 is
/// sigmoid.
#[test]
fn synthetic_deepseek32_mandatory_keys_are_required() {
    for key in [
        "attention.q_lora_rank",
        "expert_gating_func",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
    ] {
        let full = format!("deepseek32.{key}");
        let err = config_err(
            &format!("ds32-nokey-{}", key.replace('.', "-")),
            &without_meta(deepseek32_model(), &full),
        );
        println!("deepseek32 without {full}: {err}");
        assert!(
            err.contains(&full),
            "a deepseek32 GGUF without {full} must be refused naming it, got: {err}"
        );
    }
}

/// **NextN/MTP blocks are split off and skipped**, which is what `deepseek32.cpp` does with its
/// `i >= n_layer` → `TENSOR_SKIP` arm. `block_count` counts them, so the trunk is the difference;
/// the fixture carries no `blk.3` tensors at all and must still load, proving nothing walks them.
#[test]
fn synthetic_deepseek32_nextn_blocks_are_skipped() {
    let d = Ds2Dims {
        n_layer_nextn: 1,
        ..ds32_dims()
    };
    let m = mla_model(infr_llama::arch::DEEPSEEK32, &d, Some(&ds32_indexer()));
    assert!(
        !m.tensors.iter().any(|t| t.name.starts_with("blk.3.")),
        "the fixture must carry no NextN-block tensors — that is what makes the skip observable"
    );
    let tmp = TempGguf::write("ds32-nextn", &m);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    assert_eq!(cfg.n_layer_nextn, 1);
    assert_eq!(cfg.n_layer, d.n_layer, "the trunk excludes the NextN block");

    let logits = cpu_logits("ds32-nextn-load", &m);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "the NextN fixture must load fully and run the trunk, got: {logits:?}"
    );
}

/// **The whole V3.2 model runs**: MLA plus the lightning indexer on every layer (its own LayerNorm,
/// its NEOX rope, its second KV cache, its top-k, and the score mask that feeds `Op::Mla`), a
/// dense-lead layer and two group-routed MoE layers, end to end on the CPU reference backend.
#[test]
fn synthetic_deepseek32_cpu_prefill_is_finite() {
    let logits = cpu_logits("ds32-finite", &deepseek32_model());
    assert_eq!(logits.len(), 64, "logits are [vocab]");
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite logit in the synthetic deepseek32 CPU prefill: {logits:?}"
    );
    assert!(rms(&logits) > 1e-3, "logits are degenerate: {logits:?}");
}

/// **`top_k >= kv_len` reproduces the unrestricted answer, EXACTLY.** This is the property that
/// makes the mask faithful: with every key selected the mask is all-zero, `score + 0.0` is exact,
/// and the run must therefore be bit-identical to the same model with no indexer at all.
///
/// Bit-identity holds on the CPU because its `Op::Mla` arm adds the mask as a SEPARATE statement,
/// which Rust does not contract. The Vulkan twin
/// (`gpu_synthetic_deepseek32_top_k_paths_execute`) can only assert it to ~1 ULP, for a reason
/// spelled out there.
///
/// It is also the check that the indexer perturbs NOTHING else — not the KV geometry it shares a
/// buffer with, not the residual stream, not the MoE routing. A single non-zero digit here means
/// some part of the indexer is leaking into the attention path. Both files sit at
/// [`at_v32_multiplier`], where the two arch strings' YaRN rules agree.
#[test]
fn synthetic_deepseek32_full_top_k_matches_no_indexer_at_all() {
    let full = cpu_logits(
        "ds32-topk-full",
        &at_v32_multiplier(
            deepseek32_model_top_k(UNRESTRICTED_TOP_K),
            infr_llama::arch::DEEPSEEK32,
        ),
    );
    let none = cpu_logits(
        "ds32-no-indexer",
        &at_v32_multiplier(
            deepseek32_without_indexer_model(),
            infr_llama::arch::DEEPSEEK2,
        ),
    );
    let d = max_abs_diff(&full, &none);
    println!("cpu deepseek32 top_k>=kv_len vs no indexer: max|Δ| = {d:e}");
    assert_eq!(
        d, 0.0,
        "an all-selected top-k must add an all-zero mask and leave the attention untouched"
    );
}

/// **The indexer actually RESTRICTS attention.** Same weights, same prompt, same everything — only
/// `attention.indexer.top_k` moves, from "keep every key" to "keep 5 of 8". The 8-token prompt's
/// last row has 8 causally-eligible keys and may see only 5 of them, so the outputs cannot agree
/// unless the mask never reached the MLA kernel.
///
/// A test that passed with the mask absent would be testing nothing, which is why this asserts
/// against the [`UNRESTRICTED_TOP_K`] run rather than against "is finite".
#[test]
fn synthetic_deepseek32_top_k_restricts_attention() {
    let restricted = cpu_logits("ds32-topk-5", &deepseek32_model());
    let full = cpu_logits(
        "ds32-topk-full-b",
        &deepseek32_model_top_k(UNRESTRICTED_TOP_K),
    );
    assert_routing_differs(
        "cpu deepseek32 top_k=5 vs top_k>=kv_len",
        &restricted,
        &full,
    );
}

/// The two `top_k` fixtures differ in exactly one metadata u32 — the premise the case above rests
/// on. Without this, "restricted vs full differ" could be true for some reason that has nothing to
/// do with the top-k.
#[test]
fn synthetic_deepseek32_top_k_variants_differ_only_in_top_k() {
    let (a, b) = (
        deepseek32_model(),
        deepseek32_model_top_k(UNRESTRICTED_TOP_K),
    );
    assert_eq!(
        weights_of(&a),
        weights_of(&b),
        "the two top_k variants must share every weight"
    );
    let diff: Vec<_> = a
        .meta
        .iter()
        .zip(&b.meta)
        .filter(|(x, y)| x != y)
        .map(|(x, _)| x.0.clone())
        .collect();
    assert_eq!(diff, vec!["deepseek32.attention.indexer.top_k".to_string()]);

    // And the no-indexer reference is the deepseek32 model minus exactly the indexer.
    let (ix, no_ix) = (deepseek32_model(), deepseek32_without_indexer_model());
    let extra: Vec<String> = ix
        .tensors
        .iter()
        .map(|t| t.name.clone())
        .filter(|n| !no_ix.tensors.iter().any(|t| &t.name == n))
        .collect();
    assert_eq!(extra.len(), INDEXER_TENSORS.len() * ds32_dims().n_layer);
    for (n, v) in weights_of(&no_ix) {
        let (_, w) = weights_of(&ix)
            .into_iter()
            .find(|(m, _)| *m == n)
            .expect("shared tensor");
        assert_eq!(w, v, "{n} must be identical across the two");
    }
}

/// **Regression lock on the indexer's SELECTION.** The restricted run's logits are a sharp function
/// of *which* 5 keys the indexer picked, and that pick depends on every detail of the indexer's
/// arithmetic: its LayerNorm (mean-centred, with bias), its NEOX rope pairing where the MLA rope
/// beside it is NORM, and the `[rope | nope]` head order that is the opposite of the MLA head's.
/// None of those has a cheap independent oracle — llama.cpp cannot run a 671B model here, and a
/// from-scratch host reference for this fixture would be a second implementation of the model.
///
/// So this is a LOCK, not a proof: the numbers were blessed from this implementation, and what they
/// buy is that any later change to the indexer's arithmetic is visible instead of silent. Each of
/// those three details was individually shown to move it (`docs/models/deepseek.md` § Stage 3).
///
/// The tolerance is deliberately relative and loose: a different rope pairing or head order changes
/// the selected key set, which moves the logits by a real fraction of their own scale, while
/// cross-machine float noise (SIMD width, reduction order) is many orders below it.
#[test]
fn synthetic_deepseek32_indexer_selection_is_locked() {
    /// `cpu_logits("ds32-topk-5", &deepseek32_model())`, blessed 2026-08-10,
    /// re-blessed 2026-08-12 and 2026-11-25 — see [`GOLDEN_DS32_TOPK5`].
    const GOLDEN: [f32; 64] = GOLDEN_DS32_TOPK5;
    let got = cpu_logits("ds32-lock", &deepseek32_model());
    let d = max_abs_diff(&got, &GOLDEN);
    let scale = rms(&GOLDEN);
    println!("deepseek32 selection lock: max|Δ| = {d:e}  (logit rms {scale:e})\n  got = {got:?}");
    assert!(
        d < 1e-4 * scale,
        "the synthetic deepseek32 logits moved (max|Δ| = {d:e}, logit rms {scale:e}) — the \
         lightning indexer selected a different key set. If that was intended, say why in \
         docs/models/deepseek.md before re-blessing; do not re-bless to make this green.\n  got  = \
         {got:?}\n  want = {GOLDEN:?}"
    );
}

/// The premise the load tests rest on: the deepseek32 fixture IS the deepseek2 one plus the
/// indexer. If the two builders drifted, "removing an indexer tensor breaks the load" could pass
/// for a reason that has nothing to do with the indexer.
#[test]
fn synthetic_deepseek32_is_deepseek2_plus_the_indexer() {
    let d = ds32_dims();
    let ds2 = mla_model(infr_llama::arch::DEEPSEEK2, &d, None);
    let ds32 = deepseek32_model();

    let extra: Vec<String> = ds32
        .tensors
        .iter()
        .map(|t| t.name.clone())
        .filter(|n| !ds2.tensors.iter().any(|t| &t.name == n))
        .collect();
    let mut want: Vec<String> = Vec::new();
    for l in 0..d.n_layer {
        for suffix in INDEXER_TENSORS {
            want.push(format!("blk.{l}.{suffix}"));
        }
    }
    assert_eq!(
        extra, want,
        "deepseek32 must add exactly the five indexer tensors, on every layer"
    );

    let strip = |m: &SyntheticModel| -> Vec<(String, Meta)> {
        m.meta
            .iter()
            .filter(|(k, _)| !k.contains("indexer"))
            .map(|(k, v)| (k.replacen("deepseek32.", "deepseek2.", 1), v.clone()))
            .collect()
    };
    assert_eq!(
        strip(&ds32),
        strip(&ds2)
            .into_iter()
            .map(|(k, v)| if k == "general.architecture" {
                (k, Meta::Str("deepseek32".to_string()))
            } else {
                (k, v)
            })
            .collect::<Vec<_>>(),
        "apart from the arch string and the three indexer keys, the two models' metadata is equal"
    );
}
