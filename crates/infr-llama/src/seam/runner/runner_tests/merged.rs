//! A qwen35 file with its DeltaNet weights merged against the same file keeping them apart.

#[cfg(not(target_os = "macos"))]
use super::harness::with_vulkan_run;
use super::harness::{Q35_FIRST, Q35_NE, bits, fresh_logits, open_synthetic, qwen35_gguf};
use super::{Config, EngineConfig, Gguf};
#[cfg(not(target_os = "macos"))]
use crate::seam::stream_fit::{dense_stream_groups, dense_stream_pools, weight_upload_units};
use infr_core::{DType, WeightSource};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};

const ARCHS: [&str; 2] = ["qwen35", "qwen35moe"];
const EXPERTS: usize = 4;
const EXPERT_FF: usize = 32;

/// The harness's qwen35 (a DeltaNet layer, then a full-attention one) as `arch`, the weights
/// that can be merged stored in `dtype`.
fn split_model(arch: &str, dtype: DType) -> SyntheticModel {
    let mut model = qwen35_gguf(true);
    if arch == "qwen35moe" {
        make_moe(&mut model);
    }
    if dtype != DType::F32 {
        for t in &mut model.tensors {
            if ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"]
                .iter()
                .any(|kind| t.name == format!("blk.0.{kind}.weight"))
            {
                t.fill = Fill::Quant(dtype);
            }
        }
    }
    model
}

/// Turn the dense qwen35 into a qwen35moe: routed and shared experts for each layer's FFN.
fn make_moe(model: &mut SyntheticModel) {
    for (key, value) in &mut model.meta {
        if key == "general.architecture" {
            *value = Meta::Str("qwen35moe".into());
        } else if let Some(rest) = key.strip_prefix("qwen35.") {
            *key = format!("qwen35moe.{rest}");
        }
    }
    for (key, value) in [
        ("expert_count", EXPERTS),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", EXPERT_FF),
        ("expert_shared_feed_forward_length", EXPERT_FF),
    ] {
        model
            .meta
            .push((format!("qwen35moe.{key}"), Meta::U32(value as u32)));
    }
    model.tensors.retain(|t| {
        ![".ffn_gate.", ".ffn_up.", ".ffn_down."]
            .iter()
            .any(|kind| t.name.contains(kind))
    });
    for l in 0..2 {
        for (kind, shape) in [
            ("ffn_gate_inp", vec![Q35_NE, EXPERTS]),
            ("ffn_gate_exps", vec![Q35_NE, EXPERT_FF, EXPERTS]),
            ("ffn_up_exps", vec![Q35_NE, EXPERT_FF, EXPERTS]),
            ("ffn_down_exps", vec![EXPERT_FF, Q35_NE, EXPERTS]),
            ("ffn_gate_inp_shexp", vec![Q35_NE]),
            ("ffn_gate_shexp", vec![Q35_NE, EXPERT_FF]),
            ("ffn_up_shexp", vec![Q35_NE, EXPERT_FF]),
            ("ffn_down_shexp", vec![EXPERT_FF, Q35_NE]),
        ] {
            model.tensors.push(TensorSpec::new(
                format!("blk.{l}.{kind}.weight"),
                shape,
                Fill::Rand(0.3),
            ));
        }
    }
}

fn merged_model(arch: &str, dtype: DType) -> SyntheticModel {
    let mut model = split_model(arch, dtype);
    model.merge_rows(
        "blk.0.attn_qkv_gate.weight",
        ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"],
    );
    model.merge_rows(
        "blk.0.ssm_beta_alpha.weight",
        ["blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"],
    );
    model
}

/// The logits after a short prompt, run by the CPU backend over its own resident weights.
fn cpu_logits(g: &Gguf, cfg: &Config) -> Vec<f32> {
    let be = infr_cpu::CpuBackend::new();
    fresh_logits(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        g,
        cfg,
        &EngineConfig::default(),
        &[3, 1, 4, 1, 5, 9, 2, 6],
    )
}

#[test]
fn a_merged_qwen35_file_runs_as_the_split_one_does() {
    for arch in ARCHS {
        for dtype in [DType::F32, DType::Q8_0] {
            let what = format!("{arch} {dtype:?}");
            let (split, split_cfg) = open_synthetic("q35-split", &split_model(arch, dtype));
            let (merged, merged_cfg) = open_synthetic("q35-merged", &merged_model(arch, dtype));
            assert_eq!(merged.tensors().len(), split.tensors().len(), "{what}");
            for t in split.tensors() {
                assert_eq!(
                    merged.tensor_bytes(&t.name).expect("a split name"),
                    split.tensor_bytes(&t.name).unwrap(),
                    "{what} {}",
                    t.name
                );
            }
            let want = cpu_logits(&split, &split_cfg);
            assert!(want.iter().all(|v| v.is_finite()), "{what}: {want:?}");
            assert_eq!(
                bits(&cpu_logits(&merged, &merged_cfg)),
                bits(&want),
                "{what}"
            );
        }
    }
}

/// A part's range starts inside the merged tensor, off the file's alignment.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_merged_qwen35_file_runs_as_the_split_one_does_vulkan() {
    let ec = EngineConfig::default();
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(
        std::sync::Arc::new(ec.clone()),
    )) else {
        return;
    };
    for arch in ARCHS {
        for dtype in [DType::F32, DType::Q8_0] {
            let logits = |model: SyntheticModel| {
                let mut got = Vec::new();
                with_vulkan_run(
                    &vk,
                    "q35-merged-vulkan",
                    &model,
                    ec.clone(),
                    32,
                    |_| {},
                    |vk, run| {
                        run(vk, &Q35_FIRST, 1, &mut None, None, Some(&mut got));
                    },
                );
                got
            };
            let want = logits(split_model(arch, dtype));
            assert!(!want.is_empty(), "{arch} {dtype:?}: no logits");
            assert_eq!(
                bits(&logits(merged_model(arch, dtype))),
                bits(&want),
                "{arch} {dtype:?}"
            );
        }
    }
}

/// A weight the fits cannot find by name is priced as nothing, without an error.
#[cfg(not(target_os = "macos"))]
#[test]
fn a_merged_qwen35_file_is_priced_as_the_split_one_is() {
    for arch in ARCHS {
        for dtype in [DType::F32, DType::Q8_0] {
            let what = format!("{arch} {dtype:?}");
            let price = |model: &SyntheticModel| {
                let (g, cfg) = open_synthetic("q35-priced", model);
                let ec = EngineConfig::default();
                let footprint = crate::weights::weight_footprint(&g);
                let banks = crate::seam::moe_fit::moe_pool_blocks(&g, &cfg, cfg.n_layer);
                let fused = [false, true].map(|combined| {
                    let mode = infr_core::Exl3Weights::Refused;
                    let mut units = weight_upload_units(&g, &cfg, &ec, combined, mode);
                    units.sort_unstable();
                    let groups = dense_stream_groups(&g, &cfg, &ec, combined);
                    let streamed: Vec<(Vec<String>, usize)> =
                        groups.iter().map(|x| (x.comps.clone(), x.raw)).collect();
                    (units, streamed, dense_stream_pools(&groups))
                });
                (
                    footprint.total(),
                    footprint.streaming_total(1, 1),
                    banks,
                    fused,
                )
            };
            let split = price(&split_model(arch, dtype));
            assert!(split.0 > 0, "{what}: nothing priced");
            assert_eq!(price(&merged_model(arch, dtype)), split, "{what}");
        }
    }
}

/// llama.cpp applies a `.scale` beside a merged weight as it does beside the parts.
#[test]
fn a_scale_on_a_merged_weight_is_refused_by_name() {
    for arch in ARCHS {
        for name in ["blk.0.attn_qkv_gate.scale", "blk.0.ssm_beta_alpha.scale"] {
            let mut model = merged_model(arch, DType::F32);
            model
                .tensors
                .push(TensorSpec::new(name, vec![1], Fill::Rand(1.0)));
            let file = infr_testkit::gguf::TempGguf::write("q35-scale", &model);
            let g = Gguf::open(file.path()).expect("the loader takes a scale");
            let got = match Config::from_gguf(&g) {
                Ok(_) => panic!("{arch}: {name} was ignored"),
                Err(e) => e.to_string(),
            };
            assert!(
                got.contains(name) && got.contains("per-tensor weight scales"),
                "{arch}: {got}"
            );
        }
    }
}
