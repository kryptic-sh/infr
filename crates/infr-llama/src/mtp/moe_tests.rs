//! `qwen35moe` MTP head tests: the synthetic MoE fixture, its tensor loading, its MoE FFN graph
//! and the greedy identity of the whole draft/verify loop on that trunk.

use super::tests::{load_tiny_mtp, synth_values, tiny_qwen35_mtp_model};
use super::{MtpHeadSession, generate_mtp_spec_cpu_timed, load_mtp_head};
#[cfg(vulkan_backend)]
use infr_core::backend::Backend;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use std::sync::Arc;

/// Tiny synthetic `qwen35moe` with the same one-DeltaNet-trunk-layer + MTP-head shape
/// [`tiny_qwen35_mtp_model`] builds, its two layers' dense SWiGLU FFNs replaced by a routed bank
/// and a gated shared expert (`qwen35moe`'s FFN, `seam/runner/ffn.rs`'s `emit_moe`).
fn tiny_qwen35moe_mtp_model() -> SyntheticModel {
    let mut model = tiny_qwen35_mtp_model(false);
    make_qwen35moe(&mut model);
    model
}

/// Rewrite a dense `qwen35` synthetic model into its `qwen35moe` sibling the way
/// `runner_tests/merged.rs`'s `make_moe` does: the arch key and metadata prefix, the expert
/// hyperparameters, and each layer's FFN tensors swapped for the router, the stacked per-expert
/// banks and the shared expert. The MTP head layer (`blk.{n_layer}`) takes the same FFN the trunk
/// layers do — that is what a `qwen35moe` MTP head carries.
fn make_qwen35moe(model: &mut SyntheticModel) {
    const EXPERTS: usize = 4;
    const USED: usize = 2;
    const EXPERT_FF: usize = 32;
    for (key, value) in &mut model.meta {
        if key == "general.architecture" {
            *value = Meta::Str("qwen35moe".into());
        } else if let Some(rest) = key.strip_prefix("qwen35.") {
            *key = format!("qwen35moe.{rest}");
        }
    }
    for (key, value) in [
        ("expert_count", EXPERTS),
        ("expert_used_count", USED),
        ("expert_feed_forward_length", EXPERT_FF),
        ("expert_shared_feed_forward_length", EXPERT_FF),
    ] {
        model
            .meta
            .push((format!("qwen35moe.{key}"), Meta::U32(value as u32)));
    }
    let ne = model
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .expect("token_embd.weight")
        .shape[0];
    let mut layers: Vec<usize> = model
        .tensors
        .iter()
        .filter(|t| t.name.ends_with(".ffn_gate.weight"))
        .filter_map(|t| t.name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok())
        .collect();
    layers.sort_unstable();
    layers.dedup();
    assert!(
        !layers.is_empty(),
        "a qwen35 synthetic model has a dense FFN to replace"
    );
    model.tensors.retain(|t| {
        ![".ffn_gate.", ".ffn_up.", ".ffn_down."]
            .iter()
            .any(|kind| t.name.contains(kind))
    });
    for l in layers {
        for (i, (kind, shape)) in [
            ("ffn_gate_inp", vec![ne, EXPERTS]),
            ("ffn_gate_exps", vec![ne, EXPERT_FF, EXPERTS]),
            ("ffn_up_exps", vec![ne, EXPERT_FF, EXPERTS]),
            ("ffn_down_exps", vec![EXPERT_FF, ne, EXPERTS]),
            ("ffn_gate_inp_shexp", vec![ne]),
            ("ffn_gate_shexp", vec![ne, EXPERT_FF]),
            ("ffn_up_shexp", vec![ne, EXPERT_FF]),
            ("ffn_down_shexp", vec![EXPERT_FF, ne]),
        ]
        .into_iter()
        .enumerate()
        {
            let values = synth_values(shape.iter().product(), (l * 16 + i + 1) as u64, 0.0);
            model.tensors.push(TensorSpec::new(
                format!("blk.{l}.{kind}.weight"),
                shape,
                Fill::Exact(values),
            ));
        }
    }
}

fn load_tiny_qwen35moe_mtp(tag: &str) -> (TempGguf, crate::SeamModel, super::MtpHeadWeights) {
    let tmp = TempGguf::write(tag, &tiny_qwen35moe_mtp_model());
    let mut ec = crate::EngineConfig::default();
    ec.sampling.temp = 0.0;
    ec.sampling.ignore_eos = true;
    let model = crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec))
        .expect("load synthetic qwen35moe MTP SeamModel");
    let head = load_mtp_head(model.gguf(), model.config()).expect("load synthetic MoE MTP head");
    (tmp, model, head)
}

// ─── qwen35moe: the MoE MTP head ──────────────────────────────────────────────────────────────

/// `load_mtp_head` takes a `qwen35moe` head's MoE FFN — its router, its stacked per-expert banks
/// and its gated shared expert, each shape-checked against `seam::wshape` — and refuses a head
/// missing one of them or carrying a mis-shaped one, naming it.
#[test]
fn a_qwen35moe_mtp_head_loads_its_moe_ffn_and_refuses_a_malformed_one() {
    let tmp = TempGguf::write("mtp-moe-load", &tiny_qwen35moe_mtp_model());
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open GGUF");
    let cfg = crate::Config::from_gguf(&g).expect("parse config");
    assert!(
        cfg.moe.is_some() && cfg.shexp_ff > 0 && cfg.shexp_gated && cfg.qwen35_moe,
        "the fixture must be a qwen35moe model with a gated shared expert (shexp_ff={})",
        cfg.shexp_ff
    );
    let mc = cfg.moe.expect("MoeConfig");
    let head = load_mtp_head(&g, &cfg).expect("a qwen35moe MTP head loads");
    assert_eq!(head.il, cfg.n_layer, "the head sits after the trunk");
    let super::MtpFfnWeights::Moe {
        router,
        gate_exps,
        up_exps,
        down_exps,
        shared,
    } = &head.ffn
    else {
        panic!("a qwen35moe head's FFN is the MoE one");
    };
    let p = |s: &str| format!("blk.{}.{s}", cfg.n_layer);
    assert_eq!(router.name, p("ffn_gate_inp.weight"));
    assert_eq!(router.shape, vec![cfg.n_embd, mc.n_expert]);
    assert_eq!(gate_exps.name, p("ffn_gate_exps.weight"));
    assert_eq!(gate_exps.shape, vec![cfg.n_embd, mc.n_ff_exp, mc.n_expert]);
    assert_eq!(up_exps.name, p("ffn_up_exps.weight"));
    assert_eq!(up_exps.shape, vec![cfg.n_embd, mc.n_ff_exp, mc.n_expert]);
    assert_eq!(down_exps.name, p("ffn_down_exps.weight"));
    assert_eq!(down_exps.shape, vec![mc.n_ff_exp, cfg.n_embd, mc.n_expert]);
    let shared = shared.as_ref().expect("the shared expert");
    let gate_inp = shared.gate_inp.as_ref().expect("a gated shared expert");
    assert_eq!(gate_inp.name, p("ffn_gate_inp_shexp.weight"));
    assert_eq!(gate_inp.shape, vec![cfg.n_embd]);
    assert_eq!(shared.gate.shape, vec![cfg.n_embd, cfg.shexp_ff]);
    assert_eq!(shared.up.shape, vec![cfg.n_embd, cfg.shexp_ff]);
    assert_eq!(shared.down.shape, vec![cfg.shexp_ff, cfg.n_embd]);

    // A head without its router is refused, naming the tensor it wanted.
    let mut missing = tiny_qwen35moe_mtp_model();
    missing
        .tensors
        .retain(|t| t.name != "blk.1.ffn_gate_inp.weight");
    let tmp = TempGguf::write("mtp-moe-missing", &missing);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open GGUF");
    let cfg = crate::Config::from_gguf(&g).expect("parse config");
    let err = load_mtp_head(&g, &cfg)
        .err()
        .expect("a head without its router must be refused")
        .to_string();
    assert!(
        err.contains("missing tensor blk.1.ffn_gate_inp.weight"),
        "{err}"
    );

    // A mis-shaped expert bank or shared-expert tensor is refused, naming it and both shapes.
    for name in ["blk.1.ffn_down_exps.weight", "blk.1.ffn_down_shexp.weight"] {
        let mut bad = tiny_qwen35moe_mtp_model();
        let t = bad
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("{name} in the fixture"));
        t.shape[0] += 1;
        t.fill = Fill::Exact(vec![0.0; t.shape.iter().product()]);
        let tmp = TempGguf::write("mtp-moe-shape", &bad);
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open GGUF");
        let cfg = crate::Config::from_gguf(&g).expect("parse config");
        let err = load_mtp_head(&g, &cfg)
            .err()
            .unwrap_or_else(|| panic!("mis-shaped {name} must be refused"))
            .to_string();
        assert!(
            err.contains(&format!("weight {name} has shape")) && err.contains("metadata implies"),
            "{err}"
        );
    }

    // A fused gate+up bank, the router's scalar `.scale` or a per-expert `.scale` at the head
    // layer is refused by name: the head's `Op::MoeFfn` runs the separate banks the trunk does,
    // with none of those.
    for (name, shape) in [
        (
            "blk.1.ffn_gate_up_exps.weight",
            vec![cfg.n_embd, 2 * mc.n_ff_exp, mc.n_expert],
        ),
        ("blk.1.ffn_gate_inp.scale", vec![1]),
        ("blk.1.ffn_down_exps.scale", vec![mc.n_expert]),
    ] {
        let mut extra = tiny_qwen35moe_mtp_model();
        extra.tensors.push(TensorSpec::new(
            name,
            shape.clone(),
            Fill::Exact(vec![1.0; shape.iter().product()]),
        ));
        let tmp = TempGguf::write("mtp-moe-refused", &extra);
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open GGUF");
        let cfg = crate::Config::from_gguf(&g).expect("parse config");
        let err = load_mtp_head(&g, &cfg)
            .err()
            .unwrap_or_else(|| panic!("{name} at the head must be refused"))
            .to_string();
        assert!(err.contains(name) && err.contains("not supported"), "{err}");
    }
}

/// The `qwen35moe` head's graph carries the MoE FFN — one `Op::MoeFfn` over the routed bank and
/// one gated `Op::MoeSharedExpertAdd` for the shared expert — where the dense `qwen35` head's
/// carries the plain SwiGLU triple, and a forward over the MoE head's own KV yields finite logits
/// and a finite `h_mtp` (a NaN or a zeroed FFN would still let the trunk-greedy stream match).
#[test]
fn a_qwen35moe_mtp_head_graph_runs_the_moe_ffn_and_is_finite_on_cpu() {
    use infr_core::graph::{Activation, MoeGating, Op};
    use infr_core::tensor::DType;

    let (_tmp, model, head) = load_tiny_qwen35moe_mtp("mtp-moe-graph");
    let cfg = model.config();
    let mc = cfg.moe.expect("MoeConfig");
    let wspecs = vec![(DType::F32, 32); super::weights::head_weight_count(cfg)];
    let (g, _h) = super::build_mtp_graph(cfg, &wspecs, 16, 1, 0, false, true);
    let moe: Vec<_> = g
        .ops
        .iter()
        .filter_map(|op| match op {
            Op::MoeFfn {
                n_expert,
                n_used,
                n_ff_exp,
                ne,
                gating,
                norm_w,
                act,
                fused_gate_up,
                ungated,
                exp_probs_b,
                expert_ids,
                weight_before,
                ..
            } => Some((
                *n_expert,
                *n_used,
                *n_ff_exp,
                *ne,
                *gating,
                *norm_w,
                *act,
                *fused_gate_up,
                *ungated,
                exp_probs_b.is_some(),
                expert_ids.is_some(),
                *weight_before,
            )),
            _ => None,
        })
        .collect();
    assert_eq!(moe.len(), 1, "one routed expert bank per head step");
    assert_eq!(
        moe[0],
        (
            mc.n_expert as u32,
            mc.n_used as u32,
            mc.n_ff_exp as u32,
            cfg.n_embd as u32,
            mc.gating,
            mc.norm_w,
            Activation::Silu,
            false,
            false,
            false,
            false,
            mc.weight_before,
        ),
        "the head's MoeFfn must carry qwen35moe's routing and shape"
    );
    assert_eq!(mc.gating, MoeGating::Softmax, "qwen35moe routes by softmax");
    let shexp_adds = g
        .ops
        .iter()
        .filter(|op| matches!(op, Op::MoeSharedExpertAdd { gate: Some(_), .. }))
        .count();
    assert_eq!(
        shexp_adds, 1,
        "the gated shared expert is summed with the routed output"
    );
    // The dense head is the dense FFN: no MoE op at all.
    let (_dense_tmp, dense_model, _dense_head) = load_tiny_mtp("mtp-dense-graph", false);
    let dense_cfg = dense_model.config();
    let dense_wspecs = vec![(DType::F32, 32); super::weights::head_weight_count(dense_cfg)];
    let (dg, _) = super::build_mtp_graph(dense_cfg, &dense_wspecs, 16, 1, 0, false, true);
    assert!(
        !dg.ops
            .iter()
            .any(|op| matches!(op, Op::MoeFfn { .. } | Op::MoeSharedExpertAdd { .. })),
        "a dense qwen35 head must stay dense"
    );

    // The forward itself: finite, non-zero logits and a finite `h_mtp` row from the CPU reference,
    // and each MoE branch moves them — zeroing the routed down-projection, the shared expert's, or
    // the per-token sigmoid gate logit changes the logits, so none of the three is a no-op in the
    // head's forward.
    let logits = moe_head_logits("mtp-moe-full", &tiny_qwen35moe_mtp_model());
    assert_eq!(logits.len(), cfg.vocab);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "MoE head logits must be finite: {logits:?}"
    );
    assert!(
        logits.iter().any(|&v| v != 0.0),
        "MoE head logits must not be all zero: {logits:?}"
    );
    for what in [
        "blk.1.ffn_down_exps.weight",
        "blk.1.ffn_down_shexp.weight",
        "blk.1.ffn_gate_inp_shexp.weight",
    ] {
        let mut zeroed = tiny_qwen35moe_mtp_model();
        let t = zeroed
            .tensors
            .iter_mut()
            .find(|t| t.name == what)
            .unwrap_or_else(|| panic!("{what} in the fixture"));
        t.fill = Fill::Exact(vec![0.0; t.shape.iter().product()]);
        let got = moe_head_logits("mtp-moe-zeroed", &zeroed);
        assert!(
            got.iter().all(|v| v.is_finite()),
            "zeroed {what}: logits must stay finite: {got:?}"
        );
        let moved = logits
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            moved > 1e-4,
            "zeroing {what} left the head's logits unchanged (max diff {moved})"
        );
    }

    // The scalar `h_mtp` output on its own: finite and non-zero too.
    let ne = cfg.n_embd;
    let cpu = infr_cpu::CpuBackend::new();
    let mut sess = MtpHeadSession::new_cpu(
        &cpu,
        model.gguf(),
        cfg,
        model.engine_cfg(),
        &head,
        model.token_embd().expect("token_embd"),
        8,
    )
    .expect("head session");
    let h = vec![0.25f32; ne];
    let (_logits, h_mtp) = sess.forward(&[3], &h, 0, true).expect("MoE head forward");
    assert_eq!(h_mtp.len(), ne);
    assert!(
        h_mtp.iter().all(|v| v.is_finite()),
        "MoE head h_mtp must be finite: {h_mtp:?}"
    );
    assert!(
        h_mtp.iter().any(|&v| v != 0.0),
        "MoE head h_mtp must not be all zero: {h_mtp:?}"
    );
}

/// The first logits row the CPU reference head forward produces for `model` — one token at
/// position 0 over a fixed `h` row.
fn moe_head_logits(tag: &str, model: &SyntheticModel) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    let mut ec = crate::EngineConfig::default();
    ec.sampling.temp = 0.0;
    let m = crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec))
        .expect("load synthetic qwen35moe model");
    let cfg = m.config();
    let head = load_mtp_head(m.gguf(), cfg).expect("load MoE MTP head");
    let cpu = infr_cpu::CpuBackend::new();
    let mut sess = MtpHeadSession::new_cpu(
        &cpu,
        m.gguf(),
        cfg,
        m.engine_cfg(),
        &head,
        m.token_embd().expect("token_embd"),
        8,
    )
    .expect("head session");
    let h = vec![0.25f32; cfg.n_embd];
    sess.forward(&[3], &h, 0, true).expect("MoE head forward").0
}

/// A `qwen35moe` trunk keeps MTP's greedy invariant — the self-speculative stream is the plain
/// target-only greedy stream, on the CPU reference and, when a Vulkan device is present, on
/// Vulkan too. The trunk's verify forward is the MoE one here (`Op::MoeFfn` at `rows = m`), and
/// the head drafts through its own MoE FFN, so this covers the whole draft/verify path for the
/// qwen35moe head. `total_drafted > 0` is what proves the draft half actually ran: a run that
/// somehow skipped drafting would still produce the same committed stream.
#[test]
fn mtp_on_a_qwen35moe_trunk_matches_target_only_greedy_cpu_and_vulkan() {
    let (_tmp, model, head) = load_tiny_qwen35moe_mtp("mtp-moe-greedy");
    let max_new = 12usize;

    let mut plain_cpu = String::new();
    model
        .generate_cpu("abc", max_new, None, |piece| plain_cpu.push_str(piece))
        .expect("plain cpu");
    assert!(
        !plain_cpu.is_empty(),
        "the plain reference generated nothing"
    );

    let mut spec_cpu = String::new();
    let (stats, timing) =
        generate_mtp_spec_cpu_timed(&model, &head, "abc", max_new, None, |piece| {
            spec_cpu.push_str(piece);
        })
        .expect("moe spec cpu");
    assert_eq!(
        spec_cpu, plain_cpu,
        "the qwen35moe MTP stream must match target-only greedy on CPU"
    );
    assert_eq!(stats.n_gen, max_new, "{stats:?}");
    assert!(
        timing.total_drafted > 0,
        "the MoE head must have drafted tokens: {timing:?}"
    );

    #[cfg(vulkan_backend)]
    if let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) {
        // The plain Vulkan reference first: the contract is spec ≡ target-greedy on the SAME
        // backend (a MoE trunk's Vulkan expert GEMM may round differently from the CPU's f32).
        let mut plain_vk = String::new();
        {
            let mut sess = model
                .vulkan_session(model.config().n_ctx_train.min(128))
                .expect("vulkan session");
            model
                .generate_vulkan_session(&mut sess, "abc", max_new, None, |piece| {
                    plain_vk.push_str(piece)
                })
                .expect("plain vulkan");
        }
        assert!(
            !plain_vk.is_empty(),
            "the plain Vulkan run generated nothing"
        );

        let mut spec_vk = String::new();
        let (vk_stats, vk_timing) =
            super::generate_mtp_spec_vulkan_timed(&model, &head, "abc", max_new, None, |piece| {
                spec_vk.push_str(piece)
            })
            .expect("moe spec vulkan");
        assert_eq!(
            spec_vk, plain_vk,
            "the qwen35moe MTP stream must match target-only greedy on Vulkan"
        );
        assert_eq!(vk_stats.n_gen, max_new, "{vk_stats:?}");
        assert!(
            vk_timing.total_drafted > 0,
            "the MoE head must have drafted tokens on Vulkan: {vk_timing:?} (vk={})",
            vk.name()
        );

        // The head itself on Vulkan: one forward over its own KV is finite and a draft proposes
        // in-vocabulary tokens with a real probability.
        let cfg = model.config();
        let ne = cfg.n_embd;
        let mut vk_sess = MtpHeadSession::new_vulkan(
            &vk,
            model.gguf(),
            cfg,
            model.engine_cfg(),
            &head,
            model.token_embd().expect("token_embd"),
            8,
        )
        .expect("vk head session");
        let h = vec![0.25f32; ne];
        let (logits, _) = vk_sess
            .forward(&[3], &h, 0, true)
            .expect("vk MoE head forward");
        assert!(
            logits.iter().all(|v| v.is_finite()) && logits.iter().any(|&v| v != 0.0),
            "vk MoE head logits must be finite and non-zero: {logits:?}"
        );
        let drafted = super::draft(&mut vk_sess, 3, &h, 1, super::DEFAULT_P_MIN, 3)
            .expect("vk MoE head draft");
        assert_eq!(drafted.len(), 3, "p_min=0.0 drafts the full n_max");
        for &(id, prob) in &drafted {
            assert!((id as usize) < cfg.vocab, "drafted id {id} out of vocab");
            assert!(
                prob.is_finite() && (0.0..=1.0).contains(&prob),
                "drafted prob {prob} out of range"
            );
            assert!(prob > 0.0, "a softmax top-1 probability is positive");
        }
    }
}

/// A verify batch is ONE `Op::MoeFfn` at `m` rows, and where the placement scope pins the model's
/// small-m expert row cap, a batch past it must be refused by name (not scheduled at that height —
/// that is the GPU hang the cap exists for). The fixture's expert widths (32) are not multiples of
/// the batched GEMM tile, so a Vulkan run of it takes the small-m path and pins the cap; the CPU
/// reference has no such cap and runs the same long prompt, still target-greedy identical.
#[test]
fn a_moe_verify_past_the_small_m_cap_is_refused_and_the_mtp_prime_is_not() {
    let cap = infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS;
    let (_tmp, model, head) = load_tiny_qwen35moe_mtp("mtp-moe-cap");
    // The MTP prime is plain generation's prefill, chunked under the cap, so a prompt past it
    // runs; one verify over the same prompt is one batch of `p` rows and does not.
    let prompt = "abc".repeat((cap + 8) / 3);
    let tokens = model.encode(&prompt).expect("encode");
    let rows = tokens.len();
    assert!(
        rows > cap,
        "the prompt must make a verify batch past the cap ({rows} rows, cap {cap})"
    );

    // CPU: no placement scope pins a cap, so the long prompt runs — and stays target-greedy
    // identical, which a refusal keyed on the config alone would have broken.
    let mut plain_cpu = String::new();
    model
        .generate_cpu(&prompt, 4, None, |piece| plain_cpu.push_str(piece))
        .expect("plain cpu");
    assert!(!plain_cpu.is_empty(), "the plain CPU run generated nothing");
    let mut spec_cpu = String::new();
    let (_stats, timing) = generate_mtp_spec_cpu_timed(&model, &head, &prompt, 4, None, |piece| {
        spec_cpu.push_str(piece);
    })
    .expect("the CPU MTP run over the cap must not be refused");
    assert_eq!(
        spec_cpu, plain_cpu,
        "the CPU stream over the cap must still match target-only greedy"
    );
    assert!(
        timing.total_drafted > 0,
        "the MoE head must have drafted tokens: {timing:?}"
    );

    // Vulkan: the small-m cap is pinned for this model's scope, so a verify of the same prompt is
    // refused by name, while the MTP run over it primes, drafts and stays target-greedy.
    #[cfg(vulkan_backend)]
    if let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) {
        let err = model
            .verify_logits_vulkan(&tokens)
            .expect_err("a verify batch past the small-m cap must be refused")
            .to_string();
        assert!(
            err.contains("capped at")
                && err.contains(&cap.to_string())
                && err.contains(&format!("{rows} rows"))
                && err.contains("docs/models/mtp.md"),
            "{err}"
        );

        let mut plain = Vec::new();
        model
            .generate_vulkan_ids(&tokens, 4, |id| plain.push(id))
            .expect("plain vulkan");
        let plain = model.decode(&plain).expect("decode");
        let mut spec = String::new();
        let (_s, t) = super::generate_mtp_spec_vulkan_timed(&model, &head, &prompt, 4, None, |p| {
            spec.push_str(p)
        })
        .expect("an MTP run past the cap must run");
        assert!(t.total_drafted > 0, "{t:?}");
        assert_eq!(spec, plain, "the Vulkan stream over the cap");

        let short = "abc".repeat(cap / 3);
        let short_rows = model.encode(&short).expect("encode").len() - 1;
        assert!(
            short_rows <= cap,
            "the short prompt must prime within the cap ({short_rows} rows)"
        );
        let mut got = String::new();
        let (_s, t) = super::generate_mtp_spec_vulkan_timed(&model, &head, &short, 2, None, |p| {
            got.push_str(p)
        })
        .expect("a prompt within the cap must run");
        assert!(t.total_drafted > 0, "{t:?}");
        assert!(!got.is_empty(), "the short Vulkan run generated nothing");
    }
}
