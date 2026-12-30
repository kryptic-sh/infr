//! The `mistral4` (Mistral Small 4) cases: the `deepseek2` graph under another arch prefix.

#[cfg(not(target_os = "macos"))]
use super::llama_cpp_oracle::load_kv;
#[cfg(not(target_os = "macos"))]
use super::vulkan::{Q8_EXPERTS_MAX_PROMPT, Q8_EXPERTS_MAX_REL};
use super::*;

/// The `mistral4` / `deepseek2` comparison dims: every MLA and MoE field the canonical deepseek2
/// fixture pins, plus `expert_shared_count = 2` so the shared-expert width is not the trivial
/// one-expert-equals-one-routed-expert default.
pub fn m4_dims() -> Ds2Dims {
    Ds2Dims {
        n_expert_shared: 2,
        ..ds2_dims(N_GROUPS, N_GROUPS_USED, Some(force_bias()))
    }
}

fn cfg_of(tag: &str, model: &SyntheticModel) -> infr_llama::Config {
    let tmp = TempGguf::write(tag, model);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
    infr_llama::Config::from_gguf(&g).expect("Config::from_gguf")
}

/// `m` (an [`mla_model`] of dims `d`) with every routed layer's `ffn_gate_exps` / `ffn_up_exps`
/// pair replaced by the one `ffn_gate_up_exps` bank llama.cpp's Mistral Small 4 converter writes:
/// per expert the gate rows, then the up rows, holding the same values.
pub fn with_fused_exps(mut m: SyntheticModel, d: &Ds2Dims) -> SyntheticModel {
    let take = |m: &mut SyntheticModel, name: &str| {
        let at = m.tensors.iter().position(|t| t.name == name)?;
        Some(m.tensors.remove(at).values())
    };
    let mut fused_layers = 0;
    for l in 0..d.n_layer {
        let Some(gate) = take(&mut m, &format!("blk.{l}.ffn_gate_exps.weight")) else {
            continue;
        };
        let up = take(&mut m, &format!("blk.{l}.ffn_up_exps.weight")).expect("an up bank");
        let expert = d.n_embd * d.n_ff_exp;
        let mut v = Vec::with_capacity(gate.len() + up.len());
        for (g, u) in gate.chunks(expert).zip(up.chunks(expert)) {
            v.extend_from_slice(g);
            v.extend_from_slice(u);
        }
        m.tensors.push(TensorSpec::new(
            format!("blk.{l}.ffn_gate_up_exps.weight"),
            vec![d.n_embd, 2 * d.n_ff_exp, d.n_expert],
            Fill::Exact(v),
        ));
        fused_layers += 1;
    }
    assert!(fused_layers > 0, "no split expert pair to fuse");
    m
}

/// The parsed configs differ only in the private arch-string gate for deepseek2's YaRN rule.
fn without_arch_rule(cfg: &infr_llama::Config) -> String {
    format!("{cfg:?}").replace("deepseek2_arch: true", "deepseek2_arch: false")
}

fn with_multiplier(model: SyntheticModel, arch: &str, multiplier: f32) -> SyntheticModel {
    with_meta(
        model,
        &format!("{arch}.rope.scaling.yarn_log_multiplier"),
        Meta::F32(multiplier),
    )
}

fn cpu_logits_and_ops(
    tag: &str,
    model: &SyntheticModel,
) -> (Vec<f32>, Vec<infr_cpu::op_tap::TappedOp>) {
    let tmp = TempGguf::write(tag, model);
    let loaded = load(&tmp);
    infr_cpu::op_tap::start();
    let logits = loaded.prefill_logits_cpu(PROMPT).expect("cpu prefill");
    let ops = infr_cpu::op_tap::take();
    (logits, ops)
}

/// A `mistral4` GGUF whose every metadata key uses the `mistral4.` prefix parses to the same
/// config as the same weights tagged `deepseek2`: MLA dims, YaRN, MoE routing, dense-lead and the
/// shared expert all read the shared `deepseek2` gates.
#[test]
fn synthetic_mistral4_config_parses_identically_to_deepseek2() {
    let d = m4_dims();
    let m4 = cfg_of(
        "m4-config",
        &mla_model(infr_llama::arch::MISTRAL4, &d, None),
    );
    let ds2 = cfg_of(
        "ds2-config",
        &mla_model(infr_llama::arch::DEEPSEEK2, &d, None),
    );

    assert!(m4.deepseek2, "mistral4 must set the shared deepseek2 gate");
    assert!(!m4.deepseek32, "mistral4 has no lightning indexer");
    assert!(!m4.deepseek, "the V1 gate must stay false");
    assert!(
        !m4.is_lite,
        "the canonical fixture exercises the LoRA MLA path"
    );
    assert_eq!(m4.ffn_act, Some(infr_core::graph::Activation::Silu));

    // MLA geometry, YaRN and MoE routing values are real, non-degenerate assertions on both.
    assert_eq!(m4.head_k_mla, d.qk_nope());
    assert_eq!(m4.v_head_dim, d.value_length_mla);
    assert_eq!(m4.kv_lora_rank, d.kv_lora_rank);
    assert_eq!(m4.key_length, d.key_length_mla);
    assert_eq!(m4.n_kv, 1);
    assert_eq!(m4.shexp_ff, d.shexp_ff());
    assert_eq!(d.n_expert_shared, 2);
    assert!(m4.rope_scaling_yarn);
    assert!((m4.rope_yarn_log_mul - 0.707).abs() < 1e-4);
    assert_eq!(m4.n_layer_dense_lead, d.n_dense_lead);
    assert!(!m4.is_moe_layer(0));
    assert!(m4.is_moe_layer(1) && m4.is_moe_layer(2));

    let moe = |cfg: &infr_llama::Config| {
        let m = cfg.moe.expect("mistral4/deepseek2 are MoE models");
        (
            m.n_expert,
            m.n_used,
            m.n_ff_exp,
            m.scale,
            m.gating,
            m.norm_w,
            m.weight_before,
            m.n_expert_groups,
            m.n_expert_groups_used,
        )
    };
    let (m4_moe, ds2_moe) = (moe(&m4), moe(&ds2));
    assert_eq!(
        m4_moe, ds2_moe,
        "mistral4 MoE routing differs from deepseek2"
    );
    assert_eq!((m4_moe.0, m4_moe.1), (N_EXPERT, N_USED));
    assert_eq!(
        (m4_moe.7, m4_moe.8),
        (N_GROUPS as u32, N_GROUPS_USED as u32)
    );
    assert_eq!(m4_moe.4, infr_core::graph::MoeGating::Sigmoid);
    assert!(m4_moe.5);

    // Every config field is equal but the private arch-string gate, which `without_arch_rule`
    // levels and `synthetic_mistral4_yarn_rule_matches_the_reference` covers.
    assert_eq!(
        without_arch_rule(&m4),
        without_arch_rule(&ds2),
        "mistral4 and deepseek2 configs differ beyond the arch-string YaRN gate"
    );
}

/// `llama_model_deepseek2::get_yarn_attn_factor` cancels `mscale` against `mscale_all_dims` only
/// when `arch == LLM_ARCH_DEEPSEEK2`, which `mistral4` is not: at the canonical fixture's
/// multiplier `mistral4` therefore takes the generic ratio that `deepseek32` takes, in both the
/// rope magnitude and the MLA score scale.
#[test]
fn synthetic_mistral4_yarn_rule_matches_the_reference() {
    let d = m4_dims();
    let m4 = cfg_of(
        "m4-yarn-rule",
        &mla_model(infr_llama::arch::MISTRAL4, &d, None),
    );
    let ds2 = cfg_of(
        "ds2-yarn-rule",
        &mla_model(infr_llama::arch::DEEPSEEK2, &d, None),
    );
    let get_mscale = |factor: f64, m: f64| {
        if factor <= 1.0 {
            1.0
        } else {
            0.1 * m * factor.ln() + 1.0
        }
    };
    let factor = f64::from(m4.rope_scaling_factor);
    let log_mul = f64::from(m4.rope_yarn_log_mul);
    let want = get_mscale(factor, 1.0) / get_mscale(factor, log_mul);
    let got = f64::from(m4.mla_rope_magnitude());
    println!("mistral4 YaRN magnitude = {got} (reference generic {want})");
    assert!(
        ((got - want) / want).abs() < 1e-6,
        "mistral4 must use the generic YaRN ratio: got {got}, want {want}"
    );
    assert!(
        want > 1.08,
        "the fixture multiplier must make the difference visible: {want}"
    );
    assert_eq!(
        ds2.mla_rope_magnitude(),
        1.0,
        "the deepseek2 arch string cancels mscale against mscale_all_dims"
    );
}

/// Same weights, same prompt, same metadata except the arch prefix and the YaRN multiplier pinned
/// to 1, where both arch rules agree. A file stores `0.1 * mscale_all_dim` (the converter writes
/// it so and the loader divides it back out), so a stored 0.1 is a multiplier of 1. A synthetic
/// `mistral4` GGUF then produces bit-identical logits and the same executed
/// `Op::Mla`/`Op::MulVec` sequence as the same file tagged `deepseek2`.
#[test]
fn synthetic_mistral4_cpu_matches_deepseek2() {
    use infr_cpu::op_tap::TappedOp;
    let d = m4_dims();
    let m4 = with_multiplier(
        mla_model(infr_llama::arch::MISTRAL4, &d, None),
        infr_llama::arch::MISTRAL4,
        0.1,
    );
    let ds2 = with_multiplier(
        mla_model(infr_llama::arch::DEEPSEEK2, &d, None),
        infr_llama::arch::DEEPSEEK2,
        0.1,
    );

    let (m4_logits, m4_ops) = cpu_logits_and_ops("m4-cpu-parity", &m4);
    let (ds2_logits, ds2_ops) = cpu_logits_and_ops("ds2-cpu-parity", &ds2);
    assert_eq!(m4_logits.len(), d.vocab, "logits are [vocab]");
    assert!(
        m4_logits.iter().all(|v| v.is_finite()),
        "non-finite logit in the synthetic mistral4 CPU prefill: {m4_logits:?}"
    );
    assert!(
        rms(&m4_logits) > 1e-3,
        "mistral4 logits are degenerate: {m4_logits:?}"
    );
    let delta = max_abs_diff(&m4_logits, &ds2_logits);
    println!("mistral4 vs deepseek2 CPU logits max|Δ| = {delta:e}");
    assert_eq!(
        delta, 0.0,
        "mistral4 logits differ from the same weights tagged deepseek2"
    );
    assert_eq!(
        m4_ops, ds2_ops,
        "mistral4 emitted a different executed-op sequence than deepseek2"
    );

    let mla = m4_ops
        .iter()
        .filter(|o| matches!(o, TappedOp::Mla { .. }))
        .count();
    assert!(
        mla >= d.n_layer,
        "the prefill ran only {mla} Mla ops over {} layers: {m4_ops:?}",
        d.n_layer
    );
    assert!(
        m4_ops.iter().all(|o| !matches!(o, TappedOp::MulVec { .. })),
        "a unit YaRN magnitude must emit no rope-gain MulVec: {m4_ops:?}"
    );
}

/// At the canonical (non-unit) multiplier the generic `mistral4` rule emits a per-layer query
/// gain (`Op::MulVec`) right before each `Op::Mla`, where `deepseek2`'s cancellation emits none;
/// this keeps the arch-string difference observable at the seam, not only in the config.
#[test]
fn synthetic_mistral4_yarn_gain_emits_where_deepseek2_cancels() {
    use infr_cpu::op_tap::TappedOp;
    let d = m4_dims();
    let m4_model = mla_model(infr_llama::arch::MISTRAL4, &d, None);
    let ds2_model = mla_model(infr_llama::arch::DEEPSEEK2, &d, None);
    let (m4_logits, m4_ops) = cpu_logits_and_ops("m4-yarn-gain", &m4_model);
    let (ds2_logits, ds2_ops) = cpu_logits_and_ops("ds2-yarn-cancel", &ds2_model);
    assert!(
        m4_logits.iter().all(|v| v.is_finite()),
        "non-finite mistral4 logit under the generic YaRN gain: {m4_logits:?}"
    );

    let count = |ops: &[TappedOp], is: fn(&TappedOp) -> bool| ops.iter().filter(|o| is(o)).count();
    let mla = count(&m4_ops, |o| matches!(o, TappedOp::Mla { .. }));
    let mul = count(&m4_ops, |o| matches!(o, TappedOp::MulVec { .. }));
    assert_eq!(
        mul, mla,
        "every mistral4 Mla layer must be preceded by one query rope gain"
    );
    assert_eq!(
        count(&ds2_ops, |o| matches!(o, TappedOp::MulVec { .. })),
        0,
        "deepseek2 cancels the multiplier and must emit no rope gain"
    );
    assert_moves(
        "mistral4 generic YaRN gain vs deepseek2 cancellation",
        &m4_logits,
        &ds2_logits,
        "the arch-string YaRN magnitude rule",
    );
}

/// A `mistral4` file with the fused `ffn_gate_up_exps` bank computes what the same values in the
/// split pair compute, and the order inside the bank matters: with up rows first it does not.
#[test]
fn synthetic_mistral4_fused_expert_bank_matches_the_split_pair() {
    let d = m4_dims();
    let split = mla_model(infr_llama::arch::MISTRAL4, &d, None);
    let fused = with_fused_exps(mla_model(infr_llama::arch::MISTRAL4, &d, None), &d);
    let cfg = cfg_of("m4-fused-config", &fused);
    let routed: Vec<usize> = (0..d.n_layer).filter(|&l| cfg.is_moe_layer(l)).collect();
    assert!(!routed.is_empty());
    for &l in &routed {
        assert!(cfg.is_fused_exps_layer(l), "layer {l} is not read as fused");
    }
    assert!(cfg.gate_up_experts_fused());
    assert!(!cfg_of("m4-split-config", &split).gate_up_experts_fused());

    let split_logits = cpu_logits("m4-split", &split);
    let fused_logits = cpu_logits("m4-fused", &fused);
    let delta = max_abs_diff(&split_logits, &fused_logits);
    println!("mistral4 fused vs split expert banks on the CPU: max|Δ| = {delta:e}");
    assert!(
        delta <= 1e-5,
        "the fused bank moved the logits by {delta} from the split pair"
    );

    let swapped = with_fused_exps(swap_gate_up(split), &d);
    assert_moves(
        "mistral4 fused bank with up rows first",
        &fused_logits,
        &cpu_logits("m4-swapped", &swapped),
        "the gate/up order inside the bank",
    );
}

/// `m` with the values of every layer's gate and up expert banks exchanged.
fn swap_gate_up(mut m: SyntheticModel) -> SyntheticModel {
    let values: std::collections::HashMap<String, Vec<f32>> = weights_of(&m).into_iter().collect();
    let mut n = 0;
    for t in m.tensors.iter_mut() {
        let other = if t.name.ends_with("ffn_gate_exps.weight") {
            t.name.replace("ffn_gate_exps", "ffn_up_exps")
        } else if t.name.ends_with("ffn_up_exps.weight") {
            t.name.replace("ffn_up_exps", "ffn_gate_exps")
        } else {
            continue;
        };
        t.fill = Fill::Exact(values[&other].clone());
        n += 1;
    }
    assert!(n > 0, "no expert bank was swapped");
    m
}

/// The fused-bank `mistral4` file prefills on Vulkan to the CPU's logits, at the f16 KV cache
/// Vulkan's MLA reads.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral4_fused_expert_bank_matches_the_cpu() {
    let _lk = gpu_serial_lock();
    let d = m4_dims();
    let model = with_fused_exps(mla_model(infr_llama::arch::MISTRAL4, &d, None), &d);
    let tmp = TempGguf::write("m4-fused-vk", &model);
    let loaded = load_kv(&tmp, "f16");
    let gpu = loaded
        .prefill_logits_vulkan(PROMPT)
        .expect("vulkan prefill");
    let cpu = loaded.prefill_logits_cpu(PROMPT).expect("cpu prefill");
    let dv = max_abs_diff(&gpu, &cpu);
    println!("mistral4 fused bank, vulkan vs cpu: max|Δ| = {dv:e}");
    assert!(dv < M4_VULKAN_MAX_ABS, "Vulkan misses the CPU by {dv}");
}

/// The bound on Vulkan's logits against the CPU's at the same f16 KV cache: the same arithmetic
/// and the same cache roundings, so only reassociation separates them.
#[cfg(not(target_os = "macos"))]
const M4_VULKAN_MAX_ABS: f32 = 2e-4;

/// A real file's fused bank is quantized: with `Q8_0` expert banks, Vulkan's prefill takes the
/// batched int8 expert GEMMs and every one of its rows is held to the CPU's, at
/// [`Q8_EXPERTS_MAX_REL`].
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral4_quantized_fused_bank_prefills_batched() {
    use infr_llama::seam::{ForcedOn, PrefillHead};
    let _lk = gpu_serial_lock();
    let d = m4_dims();
    let mut model = with_fused_exps(mla_model(infr_llama::arch::MISTRAL4, &d, None), &d);
    for bank in ["ffn_gate_up_exps.weight", "ffn_down_exps.weight"] {
        model = with_fill(model, bank, Fill::Quant(infr_core::tensor::DType::Q8_0));
    }
    let tmp = TempGguf::write("m4-fused-q8-vk", &model);
    let loaded = load(&tmp);
    let prompt = oracle_prompt(Q8_EXPERTS_MAX_PROMPT);
    let run = |on| {
        loaded
            .forced_logits(
                on,
                |_| {},
                &prompt,
                0,
                PrefillHead::All,
                None,
                |_, _| unreachable!("no decode step is run"),
            )
            .expect("forced run")
    };
    let gpu = run(ForcedOn::Vulkan);
    if !gpu.i8_dot {
        infr_testkit::note_skip(&"no packed int8 dot, so no batched expert GEMM");
        return;
    }
    assert!(
        gpu.kernels
            .iter()
            .any(|k| k.starts_with("native_gemm_mmq_q8_0_xp")),
        "the batched expert GEMM did not run: {:?}",
        gpu.kernels
    );
    let cpu = run(ForcedOn::Cpu);
    assert_eq!(gpu.prefill_rows, prompt.len() - 1, "no batched prefill");
    assert_eq!(gpu.positions, cpu.positions);
    let mut worst = 0f32;
    for (row, (g, c)) in gpu
        .logits
        .chunks(d.vocab)
        .zip(cpu.logits.chunks(d.vocab))
        .enumerate()
    {
        let rel = max_abs_diff(g, c) / rms(c);
        assert!(
            rel <= Q8_EXPERTS_MAX_REL,
            "row {row}: Vulkan misses the CPU by {rel:e} of the logit RMS (NaN: a non-finite logit)"
        );
        worst = worst.max(rel);
    }
    println!("mistral4 quantized fused bank: worst max|Δ| = {worst:e} of the logit RMS");
}

/// The fused bank pages as one `Role::Gate` pool: a session held to the pager's floor generates the
/// tokens the resident session does.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_mistral4_fused_expert_bank_pages() {
    let _lk = gpu_serial_lock();
    let d = m4_dims();
    let model = with_fused_exps(mla_model(infr_llama::arch::MISTRAL4, &d, None), &d);
    let tmp = TempGguf::write("m4-fused-paged-vk", &model);
    let generate = |cache: Option<u64>| {
        let mut cfg = env_cfg();
        cfg.sampling.temp = 0.0;
        cfg.sampling.ignore_eos = true;
        cfg.paging.cache = cache.map(infr_core::SizeSpec::Bytes);
        let loaded = load_with(&tmp, cfg);
        let mut session = loaded.vulkan_session(64).expect("session");
        let mut ids = Vec::new();
        loaded
            .generate_vulkan_session_ids(&mut session, PROMPT, 8, |id| ids.push(id))
            .expect("vulkan generate");
        (ids, session.paged_expert_layers())
    };
    let (resident, resident_paged) = generate(None);
    let (paged, paged_layers) = generate(Some(1));
    assert_eq!(resident_paged, 0, "the reference run paged");
    assert!(paged_layers > 0, "no expert layer was paged");
    assert_eq!(resident.len(), 8);
    assert_eq!(
        paged, resident,
        "the paged run diverged from the resident one"
    );
}
