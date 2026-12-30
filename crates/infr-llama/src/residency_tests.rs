use super::*;
use crate::seam::{ForcedOn, PrefillHead};
use crate::tolerance::PathClass;
use crate::tolerance::gate::{self, Case, Comparison, GateMode, Reference, argmax};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use std::sync::Arc;

/// Tiny 2-layer synthetic Llama model on a 64-token vocabulary for fast CPU residency tests.
fn tiny_llama(weights: Fill) -> SyntheticModel {
    const NE: usize = 64;
    const NFF: usize = 128;
    const N_HEAD: usize = 4;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 64;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("llama".to_string()),
        ),
        u("block_count", 2),
        u("context_length", 256),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("rope.dimension_count", HD),
        (k("rope.freq_base"), Meta::F32(1.0e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr(
                (0..VOCAB)
                    .map(|i| char::from(b'!' + i as u8).to_string())
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(0)),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            Meta::Bool(false),
        ),
    ];
    let w = |name: String, shape: Vec<usize>, amp: f32| match &weights {
        Fill::Quant(dt) => TensorSpec::new(name, shape, Fill::Quant(*dt)),
        _ => TensorSpec::new(name, shape, Fill::Rand(amp)),
    };
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(1.0)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        w("output.weight".into(), vec![NE, VOCAB], 0.5),
    ];
    for l in 0..2 {
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        tensors.push(TensorSpec::new(n("attn_norm"), vec![NE], Fill::Gain));
        tensors.push(TensorSpec::new(n("ffn_norm"), vec![NE], Fill::Gain));
        tensors.push(w(n("attn_q"), vec![NE, N_HEAD * HD], 0.3));
        tensors.push(w(n("attn_k"), vec![NE, N_KV * HD], 0.3));
        tensors.push(w(n("attn_v"), vec![NE, N_KV * HD], 0.3));
        tensors.push(w(n("attn_output"), vec![N_HEAD * HD, NE], 0.2));
        tensors.push(w(n("ffn_gate"), vec![NE, NFF], 0.2));
        tensors.push(w(n("ffn_up"), vec![NE, NFF], 0.2));
        tensors.push(w(n("ffn_down"), vec![NFF, NE], 0.1));
    }
    SyntheticModel { meta, tensors }
}

fn load_tiny(tag: &str, fill: Fill) -> (TempGguf, SeamModel) {
    let tmp = TempGguf::write(tag, &tiny_llama(fill));
    let model = SeamModel::load_with(tmp.path(), None, Arc::new(EngineConfig::default()))
        .expect("tiny synthetic model load");
    (tmp, model)
}

fn sample_prompts() -> Vec<Vec<u32>> {
    [8usize, 14, 22]
        .iter()
        .enumerate()
        .map(|(salt, &n)| {
            (0..n)
                .map(|i| ((i * 7 + 3 + salt * 11) % 64) as u32)
                .collect()
        })
        .collect()
}

#[test]
fn residency_mode_parses_known_values_and_refuses_others() {
    assert_eq!("off".parse::<ResidencyMode>(), Ok(ResidencyMode::Off));
    assert_eq!("on".parse::<ResidencyMode>(), Ok(ResidencyMode::On));
    assert_eq!("verify".parse::<ResidencyMode>(), Ok(ResidencyMode::Verify));
    assert_eq!(ResidencyMode::Off.to_string(), "off");
    assert_eq!(ResidencyMode::On.to_string(), "on");
    assert_eq!(ResidencyMode::Verify.to_string(), "verify");
    assert!("maybe".parse::<ResidencyMode>().is_err());
    assert!("".parse::<ResidencyMode>().is_err());
}

#[test]
fn reused_cpu_resident_matches_fresh_backend_bit_for_bit_across_prompts_and_configs() {
    let (_tmp, model) = load_tiny("residency-verify", Fill::Quant(infr_core::DType::Q8_0));
    let prompts = sample_prompts();
    let res = Residency::new(ResidencyMode::Verify);

    // Three prompts under config A (ubatch=5) on CpuReference: 1 load, 2 reuses, 0 evictions.
    for p in &prompts {
        model
            .forced_logits_with_residency(
                ForcedOn::CpuReference,
                |c| c.device.ubatch = Some(5),
                p,
                4,
                PrefillHead::All,
                None,
                Some(&res),
                |_, row| argmax(row),
            )
            .expect("verify mode must match fresh backend bit for bit");
    }
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 1,
            reuses: 2,
            evictions: 0,
        }
    );

    // Switch to config B (ubatch=11) on CpuReference: evicts A, loads B, then reuses B.
    for p in &prompts[..2] {
        model
            .forced_logits_with_residency(
                ForcedOn::CpuReference,
                |c| c.device.ubatch = Some(11),
                p,
                4,
                PrefillHead::All,
                None,
                Some(&res),
                |_, row| argmax(row),
            )
            .expect("verify mode on config B");
    }
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 3,
            evictions: 1,
        }
    );

    // Production CPU uses its own device slot alongside CpuReference (no eviction of CpuReference).
    for p in &prompts[..2] {
        model
            .forced_logits_with_residency(
                ForcedOn::Cpu,
                |c| c.device.ubatch = Some(5),
                p,
                4,
                PrefillHead::All,
                None,
                Some(&res),
                |_, row| argmax(row),
            )
            .expect("verify mode on production Cpu");
    }
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 3,
            reuses: 4,
            evictions: 1,
        }
    );
}

#[test]
fn lease_reuses_exact_same_bound_weights_allocation() {
    let (_tmp, model) = load_tiny("residency-ptr", Fill::Quant(infr_core::DType::Q8_0));
    let prompts = sample_prompts();
    let res = Residency::new(ResidencyMode::On);
    let ec = model.engine_config().clone();

    // First run populates BoundWeights inside the resident.
    model
        .forced_logits_with_residency(
            ForcedOn::CpuReference,
            |_| {},
            &prompts[0],
            2,
            PrefillHead::All,
            None,
            Some(&res),
            |_, row| argmax(row),
        )
        .expect("first run");

    let ptr1 = {
        let lease = res
            .lease(&model, ForcedOn::CpuReference, &ec, false)
            .expect("lease 1");
        lease.weights_addr().expect("bound weights present")
    };
    let ptr2 = {
        let lease = res
            .lease(&model, ForcedOn::CpuReference, &ec, false)
            .expect("lease 2");
        lease.weights_addr().expect("bound weights present")
    };
    assert_eq!(
        ptr1, ptr2,
        "consecutive leases on the same model/config must share the exact SeamWeights allocation"
    );
}

#[test]
fn off_mode_never_loads_or_reuses_residents() {
    let (_tmp, model) = load_tiny("residency-off", Fill::Rand(0.0));
    let prompts = sample_prompts();
    let res = Residency::new(ResidencyMode::Off);
    for p in &prompts[..2] {
        model
            .forced_logits_with_residency(
                ForcedOn::CpuReference,
                |_| {},
                p,
                2,
                PrefillHead::All,
                None,
                Some(&res),
                |_, row| argmax(row),
            )
            .expect("off mode run");
    }
    assert_eq!(res.stats(), ResidencyStats::default());
}

#[test]
fn distinct_model_instances_never_share_a_resident() {
    let (tmp, model_a) = load_tiny("residency-distinct", Fill::Rand(0.0));
    let model_b = SeamModel::load_with(tmp.path(), None, Arc::new(EngineConfig::default()))
        .expect("second load");
    assert_ne!(model_a.instance_id(), model_b.instance_id());

    let prompts = sample_prompts();
    let res = Residency::new(ResidencyMode::On);
    model_a
        .forced_logits_with_residency(
            ForcedOn::CpuReference,
            |_| {},
            &prompts[0],
            2,
            PrefillHead::All,
            None,
            Some(&res),
            |_, row| argmax(row),
        )
        .expect("model_a");
    model_b
        .forced_logits_with_residency(
            ForcedOn::CpuReference,
            |_| {},
            &prompts[0],
            2,
            PrefillHead::All,
            None,
            Some(&res),
            |_, row| argmax(row),
        )
        .expect("model_b");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 0,
            evictions: 1,
        }
    );
}

#[cfg(feature = "mutations")]
#[test]
fn planted_model_never_reuses_clean_models_resident() {
    let (_tmp, mut model) = load_tiny("residency-plant", Fill::Rand(0.0));
    let prompts = sample_prompts();
    let res = Residency::new(ResidencyMode::Verify);
    let id_before = model.instance_id();

    let clean = model
        .forced_logits_with_residency(
            ForcedOn::CpuReference,
            |_| {},
            &prompts[0],
            2,
            PrefillHead::All,
            None,
            Some(&res),
            |_, row| argmax(row),
        )
        .expect("clean run");

    model.plant(crate::mutation::Planted::AttnResidualDropped { layer: 0 });
    assert_ne!(
        model.instance_id(),
        id_before,
        "plant() must assign a fresh instance_id"
    );

    let planted = model
        .forced_logits_with_residency(
            ForcedOn::CpuReference,
            |_| {},
            &prompts[0],
            2,
            PrefillHead::All,
            None,
            Some(&res),
            |_, row| argmax(row),
        )
        .expect("planted run in Verify mode must match a fresh planted backend");

    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 0,
            evictions: 1,
        }
    );
    assert!(
        verify_forced(&clean, &planted).is_err(),
        "planted bug must produce different logits than the clean run"
    );
}

#[test]
fn gate_loop_order_shares_resident_across_prompts_with_identical_scores() {
    let (tmp, model_ref) = load_tiny("residency-gate", Fill::Rand(0.0));
    let model_test = SeamModel::load_with(tmp.path(), None, Arc::new(EngineConfig::default()))
        .expect("test model load");
    let prompts = sample_prompts();
    let make_case = |model: SeamModel| Case {
        model,
        prompts: prompts.clone(),
        batched_prefill: true,
        chains: false,
        decode_refusal: None,
        chat_prompt: None,
        tail: None,
        deep_emulate: false,
        emulated_prompts: gate::EmulatedPrompts::All,
        denoise: Vec::new(),
        emulated_only: false,
    };
    let ref_case = make_case(model_ref);
    let test_case = make_case(model_test);
    let reference = Reference::new(&ref_case).expect("reference");
    let cmp = Comparison {
        key: "synthetic-f32",
        table: "synthetic-f32",
        reference: &reference,
        test: &test_case,
        on: ForcedOn::CpuReference,
        emulated: false,
        gate_mode: GateMode::TableWithShadow,
    };
    let runs = [("gpu", PathClass::Float), ("gpu-ub32", PathClass::Float)];

    let mut order = Vec::new();
    let res = Residency::new(ResidencyMode::Verify);
    let eval_res = gate::evaluate_with_residency(
        &cmp,
        &runs,
        Some(&res),
        |pi, name, _, _| order.push((name.to_string(), pi)),
        &mut |_| {},
    )
    .expect("evaluation with residency");

    // Configurations outside, prompts inside: all 3 prompts of "gpu", then all 3 of "gpu-ub32".
    assert_eq!(
        order,
        vec![
            ("gpu".to_string(), 0),
            ("gpu".to_string(), 1),
            ("gpu".to_string(), 2),
            ("gpu-ub32".to_string(), 0),
            ("gpu-ub32".to_string(), 1),
            ("gpu-ub32".to_string(), 2),
        ]
    );
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 4,
            evictions: 1,
        }
    );

    let eval_plain =
        gate::evaluate_with(&cmp, &runs, |_, _, _, _| {}, &mut |_| {}).expect("plain evaluation");
    assert_eq!(eval_res.failures, eval_plain.failures);
    assert_eq!(eval_res.runs.len(), eval_plain.runs.len());
    for (a, b) in eval_res.runs.iter().zip(&eval_plain.runs) {
        assert_eq!(a.name, b.name);
        assert_eq!(
            a.prefill.as_ref().map(|p| p.kl.worst.value.to_bits()),
            b.prefill.as_ref().map(|p| p.kl.worst.value.to_bits())
        );
        assert_eq!(
            a.decode.as_ref().map(|d| d.kl.worst.value.to_bits()),
            b.decode.as_ref().map(|d| d.kl.worst.value.to_bits())
        );
    }
}

#[test]
fn verify_forced_catches_planted_logit_and_kernel_carry_over() {
    let (_tmp, model) = load_tiny("residency-verify-red", Fill::Rand(0.0));
    let prompts = sample_prompts();
    let baseline = model
        .forced_logits(
            ForcedOn::CpuReference,
            |_| {},
            &prompts[0],
            2,
            PrefillHead::All,
            None,
            |_, row| argmax(row),
        )
        .expect("baseline run");

    // Identical runs pass.
    verify_forced(&baseline, &baseline).expect("identical runs must pass");

    // 1-ULP logit bit flip must fail loudly.
    let mut flipped = baseline.clone();
    flipped.logits[0] = f32::from_bits(flipped.logits[0].to_bits() ^ 1);
    let err = verify_forced(&flipped, &baseline).expect_err("1-ULP flip must fail");
    assert!(
        err.to_string()
            .contains("first bit mismatch at row 0, col 0"),
        "{err:#}"
    );

    // Carried-over kernel from an earlier run in `resident.kernels` must fail loudly.
    let mut carried = baseline.clone();
    carried.kernels = vec!["matmul_q4_k", "stale_prev_kernel"];
    let mut fresh = baseline.clone();
    fresh.kernels = vec!["matmul_q4_k"];
    let err = verify_forced(&carried, &fresh).expect_err("carried-over kernel must fail");
    assert!(
        err.to_string()
            .contains("only in resident: [\"stale_prev_kernel\"]"),
        "{err:#}"
    );

    // Missing kernel in `resident.kernels` must also fail loudly.
    let err = verify_forced(&fresh, &carried).expect_err("missing kernel must fail");
    assert!(
        err.to_string()
            .contains("only in fresh: [\"stale_prev_kernel\"]"),
        "{err:#}"
    );
}

#[test]
fn clear_evicts_every_resident_and_counts_evictions() {
    let (_tmp, model) = load_tiny("residency-clear", Fill::Rand(0.0));
    let prompts = sample_prompts();
    let res = Residency::new(ResidencyMode::On);

    for on in [ForcedOn::CpuReference, ForcedOn::Cpu] {
        model
            .forced_logits_with_residency(
                on,
                |_| {},
                &prompts[0],
                2,
                PrefillHead::All,
                None,
                Some(&res),
                |_, row| argmax(row),
            )
            .expect("load resident");
    }
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 0,
            evictions: 0,
        }
    );

    res.clear();
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 0,
            evictions: 2,
        }
    );

    model
        .forced_logits_with_residency(
            ForcedOn::CpuReference,
            |_| {},
            &prompts[0],
            2,
            PrefillHead::All,
            None,
            Some(&res),
            |_, row| argmax(row),
        )
        .expect("reload after clear");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 3,
            reuses: 0,
            evictions: 2,
        }
    );
}
