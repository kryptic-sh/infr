use super::*;
use crate::seam::{ForcedOn, PrefillHead};
use crate::tolerance::PathClass;
use crate::tolerance::gate::{self, Case, Comparison, GateMode, Reference, argmax};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use std::sync::Arc;

/// Tiny 2-layer synthetic Llama model on a 64-token vocabulary for fast CPU residency tests.
fn tiny_llama(weights: Fill) -> SyntheticModel {
    tiny_llama_layers(weights, 2)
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

    // Switch to ubatch=11 on CpuReference: per-run knob reuses the existing resident (0 evictions).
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
            .expect("verify mode on ubatch=11");
    }
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 1,
            reuses: 4,
            evictions: 0,
        }
    );

    // Switch a construction-time knob (`kernels.qkv_fuse=false`) on CpuReference: evicts and reloads.
    for p in &prompts[..2] {
        model
            .forced_logits_with_residency(
                ForcedOn::CpuReference,
                |c| c.kernels.qkv_fuse = false,
                p,
                4,
                PrefillHead::All,
                None,
                Some(&res),
                |_, row| argmax(row),
            )
            .expect("verify mode on qkv_fuse=false");
    }
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 5,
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
            reuses: 6,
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
    // Both "gpu" and "gpu-ub32" share the construction-time key, so all 6 runs share 1 resident.
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 1,
            reuses: 5,
            evictions: 0,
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

#[test]
fn per_run_knobs_reuse_resident_and_match_fresh_backend_bit_for_bit() {
    let (_tmp, model) = load_tiny("residency-per-run", Fill::Quant(infr_core::DType::Q8_0));
    let prompts = sample_prompts();
    let res = Residency::new(ResidencyMode::Verify);
    let base_ec = model.engine_config().clone();

    // Baseline load.
    model
        .forced_logits_with_residency(
            ForcedOn::CpuReference,
            |_| {},
            &prompts[0],
            3,
            PrefillHead::All,
            None,
            Some(&res),
            |_, row| argmax(row),
        )
        .expect("baseline run");
    let ptr_base = {
        let lease = res
            .lease(&model, ForcedOn::CpuReference, &base_ec, false)
            .expect("baseline lease");
        lease.weights_addr().expect("bound weights present")
    };

    // Changing per-run knobs (ubatch, KV types, replay, gated_rmsnorm, decode_chain) must reuse
    // the resident and match a fresh backend bit for bit in Verify mode.
    let per_run_edits: [fn(&mut EngineConfig); 5] = [
        |c| {
            c.device.ubatch = Some(7);
            c.device.ubatch_specified = true;
        },
        |c| gate::kv_types(c, "q8_0", "q8_0"),
        |c| gate::kv_types(c, "f16", "q4_0"),
        |c| {
            c.kernels.vulkan.replay = false;
            c.kernels.gated_rmsnorm = false;
        },
        |c| {
            c.spec.decode_chain = 1;
            c.spec.gpu_argmax = false;
        },
    ];

    for edit in per_run_edits {
        model
            .forced_logits_with_residency(
                ForcedOn::CpuReference,
                edit,
                &prompts[1],
                3,
                PrefillHead::All,
                None,
                Some(&res),
                |_, row| argmax(row),
            )
            .expect("per-run knob edit must reuse resident and pass Verify mode");
    }

    let mut edited_ec = (*base_ec).clone();
    edited_ec.device.ubatch = Some(7);
    gate::kv_types(&mut edited_ec, "q8_0", "q8_0");
    edited_ec.kernels.vulkan.replay = false;
    let ptr_after = {
        let lease = res
            .lease(&model, ForcedOn::CpuReference, &Arc::new(edited_ec), false)
            .expect("reused lease");
        lease.weights_addr().expect("bound weights present")
    };

    assert_eq!(
        ptr_base, ptr_after,
        "per-run knob changes must keep the exact same BoundWeights allocation"
    );
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 1,
            // 2 direct lease() calls + 5 forced_logits_with_residency calls = 7 reuses.
            reuses: 7,
            evictions: 0,
        }
    );
}

#[test]
fn construction_time_knobs_evict_and_reload_resident() {
    let (_tmp, model) = load_tiny("residency-ctor", Fill::Quant(infr_core::DType::Q8_0));
    let prompts = sample_prompts();
    let res = Residency::new(ResidencyMode::Verify);

    model
        .forced_logits_with_residency(
            ForcedOn::Cpu,
            |_| {},
            &prompts[0],
            2,
            PrefillHead::All,
            None,
            Some(&res),
            |_, row| argmax(row),
        )
        .expect("baseline Cpu run");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 1,
            reuses: 0,
            evictions: 0,
        }
    );

    // Changing `kernels.qkv_fuse` changes bound weight layout -> must evict and reload.
    model
        .forced_logits_with_residency(
            ForcedOn::Cpu,
            |c| c.kernels.qkv_fuse = false,
            &prompts[0],
            2,
            PrefillHead::All,
            None,
            Some(&res),
            |_, row| argmax(row),
        )
        .expect("qkv_fuse=false run");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 0,
            evictions: 1,
        }
    );

    // Changing `kernels.cpu.fuse` on Cpu must also evict and reload.
    model
        .forced_logits_with_residency(
            ForcedOn::Cpu,
            |c| c.kernels.cpu.fuse = false,
            &prompts[0],
            2,
            PrefillHead::All,
            None,
            Some(&res),
            |_, row| argmax(row),
        )
        .expect("cpu.fuse=false run");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 3,
            reuses: 0,
            evictions: 2,
        }
    );
}

#[test]
fn vulkan_resident_key_splits_construction_time_from_per_run_knobs() {
    let (_tmp, model) = load_tiny("residency-vk-key", Fill::Rand(0.0));
    let base = EngineConfig::default();
    let key_of = |edit: &dyn Fn(&mut EngineConfig)| {
        let mut ec = base.clone();
        edit(&mut ec);
        ResidentKey::of(&model, ForcedOn::Vulkan, &ec, false)
    };
    let base_key = key_of(&|_| {});

    type ConfigEdit = fn(&mut EngineConfig);

    // 1. Every audited per-run / dispatch-time knob must produce the exact same Vulkan key.
    let per_run: [(&str, ConfigEdit); 17] = [
        ("device.ubatch", |c| {
            c.device.ubatch = Some(32);
            c.device.ubatch_specified = true;
        }),
        ("device.ctx", |c| {
            c.device.ctx = Some(infr_core::SizeSpec::Bytes(4096));
        }),
        ("kv.type_k/v", |c| gate::kv_types(c, "q8_0", "q4_0")),
        ("kv.overflow", |c| {
            c.kv.overflow = false;
            c.kv.overflow_specified = true;
            c.kv.overflow_vram_mib = Some(512);
        }),
        ("kernels.vulkan.replay", |c| c.kernels.vulkan.replay = false),
        ("kernels.vulkan.mmv", |c| c.kernels.vulkan.mmv = false),
        ("kernels.vulkan.mrow", |c| c.kernels.vulkan.mrow = false),
        ("kernels.vulkan.f8_prepack", |c| {
            c.kernels.vulkan.f8_prepack = true;
        }),
        ("kernels.vulkan.i8_row_scale", |c| {
            c.kernels.vulkan.i8_row_scale = true;
        }),
        ("kernels.vulkan.moe_sm_pool", |c| {
            c.kernels.vulkan.moe_sm_pool = false;
        }),
        ("kernels.vulkan.gpu_pos", |c| {
            c.kernels.vulkan.gpu_pos = false;
        }),
        ("kernels.vulkan.fuse_add", |c| {
            c.kernels.vulkan.fuse_add = false;
        }),
        ("kernels.vulkan.fuse_softcap", |c| {
            c.kernels.vulkan.fuse_softcap = false;
        }),
        ("kernels.vulkan.delta_strided", |c| {
            c.kernels.vulkan.delta_strided = true;
        }),
        ("kernels.vulkan.vram_guard", |c| {
            c.kernels.vulkan.vram_guard = false;
        }),
        ("kernels.gated_rmsnorm", |c| c.kernels.gated_rmsnorm = false),
        ("spec.decode_chain", |c| {
            c.spec.decode_chain = 1;
            c.sampling.temp = 0.7;
        }),
    ];
    for (name, edit) in per_run {
        assert_eq!(
            key_of(&edit),
            base_key,
            "per-run knob `{name}` must NOT change the Vulkan ResidentKey"
        );
    }

    // 2. Every construction-time / weight-bind-time knob must produce a distinct Vulkan key.
    let ctor_time: [(&str, ConfigEdit); 14] = [
        ("kernels.qkv_fuse", |c| c.kernels.qkv_fuse = false),
        ("kernels.vulkan.i8_dot", |c| c.kernels.vulkan.i8_dot = false),
        ("kernels.vulkan.coopmat", |c| {
            c.kernels.vulkan.coopmat = false;
        }),
        ("kernels.vulkan.f16", |c| c.kernels.vulkan.f16 = false),
        ("kernels.vulkan.tune", |c| {
            c.kernels.vulkan.tune.pin("gemm_i8cm_kq.enabled", "false");
        }),
        ("kernels.vulkan.tuning.rows", |c| {
            c.kernels.vulkan.tuning.rows = false;
        }),
        ("kernels.vulkan.force_wave64", |c| {
            c.kernels.vulkan.force_wave64 = true;
        }),
        ("kernels.vulkan.subgroup_width", |c| {
            c.kernels.vulkan.subgroup_width = Some(32);
        }),
        ("kernels.vulkan.push_desc", |c| {
            c.kernels.vulkan.push_desc = false;
        }),
        ("kernels.vulkan.pipeline_cache_disk", |c| {
            c.kernels.vulkan.pipeline_cache_disk = false;
        }),
        ("kernels.vulkan.max_vram", |c| {
            c.kernels.vulkan.max_vram = Some(infr_core::SizeSpec::Bytes(4 << 30));
        }),
        ("kernels.vulkan.bda_chunk_elems", |c| {
            c.kernels.vulkan.bda_chunk_elems = Some(1 << 20);
        }),
        ("device.gpu_wait_timeout_ms", |c| {
            c.device.gpu_wait_timeout_ms = Some(5_000);
        }),
        ("prof.vram", |c| c.prof.vram = true),
    ];
    for (name, edit) in ctor_time {
        assert_ne!(
            key_of(&edit),
            base_key,
            "construction-time knob `{name}` MUST change the Vulkan ResidentKey"
        );
    }

    // 3. The 12 gate configurations (`GPU_CONFIGS`) must collapse into exactly 3 Vulkan keys:
    //    default, float (`i8_dot=false` + float tune), and float-nocoopmat (`+ coopmat=false`).
    let group_key = |name: &str| {
        let cfg = gate::gpu_config(name).expect("known GPU_CONFIGS entry");
        key_of(&cfg.edit)
    };
    let k_default = group_key("gpu");
    for name in [
        "gpu",
        "gpu-ub32",
        "gpu-kv-q8",
        "gpu-kv-q4v",
        "gpu-kv-turbo3v",
    ] {
        assert_eq!(
            group_key(name),
            k_default,
            "{name} must share the default Vulkan ResidentKey"
        );
    }
    let k_float = group_key("gpu-float");
    for name in [
        "gpu-float",
        "gpu-float-ub32",
        "gpu-float-static",
        "gpu-kv-q8-float",
    ] {
        assert_eq!(
            group_key(name),
            k_float,
            "{name} must share the float Vulkan ResidentKey"
        );
    }
    let k_nocoop = group_key("gpu-float-nocoopmat");
    for name in [
        "gpu-float-nocoopmat",
        "gpu-float-nocoopmat-ub32",
        "gpu-float-nocoopmat-static",
    ] {
        assert_eq!(
            group_key(name),
            k_nocoop,
            "{name} must share the float-nocoopmat Vulkan ResidentKey"
        );
    }
    assert_ne!(k_default, k_float);
    assert_ne!(k_default, k_nocoop);
    assert_ne!(k_float, k_nocoop);
    assert_eq!(
        gate::GPU_CONFIGS.len(),
        5 + 4 + 3,
        "every GPU_CONFIGS entry must be accounted for in the 3 resident groups"
    );
}

fn tiny_llama_layers(weights: Fill, n_layers: usize) -> SyntheticModel {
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
        u("block_count", n_layers),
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
    for l in 0..n_layers {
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

fn run_cpu_ref(model: &SeamModel, prompt: &[u32], res: &Residency) -> Result<ForcedLogits> {
    model.forced_logits_with_residency(
        ForcedOn::CpuReference,
        |_| {},
        prompt,
        2,
        PrefillHead::All,
        None,
        Some(res),
        |_, row| argmax(row),
    )
}

#[test]
fn two_models_under_tight_budget_evict_unleased_resident_and_update_ledger() {
    let (tmp, model_a) = load_tiny("residency-tight-budget", Fill::Rand(0.0));
    let model_b = SeamModel::load_with(tmp.path(), None, Arc::new(EngineConfig::default()))
        .expect("model_b load");
    let prompts = sample_prompts();
    let charge = crate::weight_footprint(model_a.gguf()).total();
    assert!(charge > 0, "synthetic model must have a non-zero footprint");

    // Budget fits one model, not two.
    let res = Residency::with_device_budget(ResidencyMode::On, charge + charge / 2);
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger::default()
    );

    run_cpu_ref(&model_a, &prompts[0], &res).expect("model_a load");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 1,
            reuses: 0,
            evictions: 0,
        }
    );
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge,
            resident_count: 1,
            leased_count: 0,
        }
    );

    // Loading model B under the tight budget evicts unleased model A.
    run_cpu_ref(&model_b, &prompts[0], &res).expect("model_b load");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 0,
            evictions: 1,
        }
    );
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge,
            resident_count: 1,
            leased_count: 0,
        }
    );
}

#[test]
fn two_models_fitting_within_budget_co_reside_and_reuse_without_eviction() {
    let (tmp, model_a) = load_tiny("residency-co-reside", Fill::Quant(infr_core::DType::Q8_0));
    let model_b = SeamModel::load_with(tmp.path(), None, Arc::new(EngineConfig::default()))
        .expect("model_b load");
    let prompts = sample_prompts();
    let charge = crate::weight_footprint(model_a.gguf()).total();

    // Budget fits both models simultaneously.
    let res = Residency::with_device_budget(ResidencyMode::Verify, charge * 2);

    run_cpu_ref(&model_a, &prompts[0], &res).expect("model_a load");
    run_cpu_ref(&model_b, &prompts[0], &res).expect("model_b load");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 0,
            evictions: 0,
        }
    );
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge * 2,
            resident_count: 2,
            leased_count: 0,
        }
    );

    // Re-requesting A and B both hit reuse with bit-identical Verify results.
    run_cpu_ref(&model_a, &prompts[1], &res).expect("model_a reuse");
    run_cpu_ref(&model_b, &prompts[1], &res).expect("model_b reuse");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 2,
            evictions: 0,
        }
    );
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge * 2,
            resident_count: 2,
            leased_count: 0,
        }
    );

    // Explicit eviction clears both unleased residents.
    assert_eq!(res.evict_unleased(&DeviceKey::CpuReference), 2);
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger::default()
    );
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 2,
            evictions: 2,
        }
    );
}

#[test]
fn active_lease_protects_resident_from_eviction_and_refuses_when_only_leased_remain() {
    let (tmp, model_a) = load_tiny("residency-lease-protect", Fill::Rand(0.0));
    let model_b = SeamModel::load_with(tmp.path(), None, Arc::new(EngineConfig::default()))
        .expect("model_b load");
    let model_c = SeamModel::load_with(tmp.path(), None, Arc::new(EngineConfig::default()))
        .expect("model_c load");
    let prompts = sample_prompts();
    let charge = crate::weight_footprint(model_a.gguf()).total();
    let ec = model_a.engine_config().clone();

    // Budget fits two models at once.
    let res = Residency::with_device_budget(ResidencyMode::On, charge * 2);

    // Load A first (older LRU), then C (newer LRU).
    run_cpu_ref(&model_a, &prompts[0], &res).expect("model_a load");
    run_cpu_ref(&model_c, &prompts[0], &res).expect("model_c load");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 0,
            evictions: 0,
        }
    );

    // Hold a live lease on A: even though A was older than C, loading B must NOT evict A and
    // must evict unleased C instead.
    let lease_a = res
        .lease(&model_a, ForcedOn::CpuReference, &ec, false)
        .expect("lease_a");
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge * 2,
            resident_count: 2,
            leased_count: 1,
        }
    );

    run_cpu_ref(&model_b, &prompts[0], &res).expect("model_b evicts unleased C, not leased A");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 3,
            reuses: 1,
            evictions: 1,
        }
    );
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge * 2,
            resident_count: 2,
            leased_count: 1,
        }
    );

    // Lease B as well: now both slots on the device are leased.
    let lease_b = res
        .lease(&model_b, ForcedOn::CpuReference, &ec, false)
        .expect("lease_b");
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge * 2,
            resident_count: 2,
            leased_count: 2,
        }
    );

    // Requesting C while A and B are both leased must return a clear refusal error without
    // evicting either leased resident.
    let err = run_cpu_ref(&model_c, &prompts[0], &res)
        .expect_err("must refuse load when only leased residents remain");
    assert!(
        err.to_string().contains("active leases"),
        "expected refusal mentioning active leases, got: {err:#}"
    );
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 3,
            reuses: 2,
            evictions: 1,
        }
    );
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge * 2,
            resident_count: 2,
            leased_count: 2,
        }
    );

    // Dropping lease_a first and lease_b second makes A eligible for eviction again and older
    // than B in LRU order.
    drop(lease_a);
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge * 2,
            resident_count: 2,
            leased_count: 1,
        }
    );
    drop(lease_b);
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge * 2,
            resident_count: 2,
            leased_count: 0,
        }
    );

    // Loading C now evicts A (LRU), keeping B resident.
    run_cpu_ref(&model_c, &prompts[0], &res).expect("model_c evicts LRU A");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 4,
            reuses: 2,
            evictions: 2,
        }
    );

    // Confirm B is still resident (hits reuse without loading).
    run_cpu_ref(&model_b, &prompts[1], &res).expect("model_b still resident");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 4,
            reuses: 3,
            evictions: 2,
        }
    );
}

#[test]
fn dropping_lease_updates_lru_order_and_evict_unleased_preserves_leased() {
    let (tmp, model_a) = load_tiny("residency-lru-drop", Fill::Rand(0.0));
    let model_b = SeamModel::load_with(tmp.path(), None, Arc::new(EngineConfig::default()))
        .expect("model_b load");
    let model_c = SeamModel::load_with(tmp.path(), None, Arc::new(EngineConfig::default()))
        .expect("model_c load");
    let prompts = sample_prompts();
    let charge = crate::weight_footprint(model_a.gguf()).total();
    let ec = model_a.engine_config().clone();

    let res = Residency::with_max_residents_per_device(ResidencyMode::On, 2);

    // Load A, then C -> A is LRU, C is MRU.
    run_cpu_ref(&model_a, &prompts[0], &res).expect("model_a load");
    run_cpu_ref(&model_c, &prompts[0], &res).expect("model_c load");

    // Lease and drop A -> A becomes MRU, C becomes LRU.
    {
        let _lease_a = res
            .lease(&model_a, ForcedOn::CpuReference, &ec, false)
            .expect("lease_a");
    }

    // Loading B must evict C (now LRU), leaving A resident.
    run_cpu_ref(&model_b, &prompts[0], &res).expect("model_b load");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 3,
            reuses: 1,
            evictions: 1,
        }
    );

    // Hold a lease on A (proving A was kept!) and call evict_unleased: only B is evicted.
    let lease_a = res
        .lease(&model_a, ForcedOn::CpuReference, &ec, false)
        .expect("lease_a still resident");
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 3,
            reuses: 2,
            evictions: 1,
        }
    );
    assert_eq!(res.evict_unleased(&DeviceKey::CpuReference), 1);
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge,
            resident_count: 1,
            leased_count: 1,
        }
    );

    // Dropping lease_a makes A unleased and eligible for eviction.
    drop(lease_a);
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: charge,
            resident_count: 1,
            leased_count: 0,
        }
    );
    assert_eq!(res.evict_unleased(&DeviceKey::CpuReference), 1);
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger::default()
    );
}

#[test]
fn refused_load_never_evicts_unleased_residents_when_room_cannot_be_freed() {
    let (tmp_small, model_a) = load_tiny("residency-no-needless-evict-s", Fill::Rand(0.0));
    let model_c = SeamModel::load_with(tmp_small.path(), None, Arc::new(EngineConfig::default()))
        .expect("model_c load");
    let tmp_big = TempGguf::write(
        "residency-no-needless-evict-b",
        &tiny_llama_layers(Fill::Rand(0.0), 4),
    );
    let model_big = SeamModel::load_with(tmp_big.path(), None, Arc::new(EngineConfig::default()))
        .expect("model_big load");

    let prompts = sample_prompts();
    let small_charge = crate::weight_footprint(model_a.gguf()).total();
    let big_charge = crate::weight_footprint(model_big.gguf()).total();
    assert!(
        big_charge > small_charge && big_charge < small_charge * 2,
        "expected 1x < big ({big_charge}) < 2x ({})",
        small_charge * 2
    );

    // Budget fits two small models (or one big model alone), NOT one small + one big.
    let res = Residency::with_device_budget(ResidencyMode::On, small_charge * 2);
    let ec = model_a.engine_config().clone();

    run_cpu_ref(&model_a, &prompts[0], &res).expect("model_a load");
    run_cpu_ref(&model_c, &prompts[0], &res).expect("model_c load");

    // Hold a lease on A while C is unleased: even if C were evicted, A + big > budget, so loading
    // big must fail WITHOUT evicting C!
    let _lease_a = res
        .lease(&model_a, ForcedOn::CpuReference, &ec, false)
        .expect("lease_a");
    let err = run_cpu_ref(&model_big, &prompts[0], &res)
        .expect_err("big model cannot fit beside leased A");
    assert!(
        err.to_string().contains("active leases"),
        "expected lease-budget refusal, got: {err:#}"
    );
    assert_eq!(
        res.stats(),
        ResidencyStats {
            loads: 2,
            reuses: 1,
            evictions: 0,
        }
    );
    assert_eq!(
        res.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger {
            charged_bytes: small_charge * 2,
            resident_count: 2,
            leased_count: 1,
        }
    );

    // Model that exceeds the total per-device budget on its own is also refused cleanly.
    let tiny_budget = Residency::with_device_budget(ResidencyMode::On, small_charge - 1);
    let err = run_cpu_ref(&model_a, &prompts[0], &tiny_budget)
        .expect_err("model larger than device budget must be refused");
    assert!(
        err.to_string().contains("exceeding per-device budget"),
        "expected budget-exceeded refusal, got: {err:#}"
    );
    assert_eq!(tiny_budget.stats(), ResidencyStats::default());
    assert_eq!(
        tiny_budget.device_ledger(&DeviceKey::CpuReference),
        DeviceLedger::default()
    );
}
