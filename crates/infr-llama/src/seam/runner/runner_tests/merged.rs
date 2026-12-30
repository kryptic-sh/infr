//! A qwen35 file with its DeltaNet weights merged against the same file keeping them apart.

#[cfg(not(target_os = "macos"))]
use super::harness::{Q35_FIRST, with_vulkan_run};
use super::harness::{Q35_NE, bits, fresh_logits, open_synthetic, qwen35_gguf};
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

/// A `.scale` beside a merged weight applies to both split parts just like equal `.scale` tensors
/// beside the separate split weights.
#[test]
fn a_scale_on_a_merged_weight_applies_like_split_parts() {
    for arch in ARCHS {
        for (merged_scale, split_scales, s) in [
            (
                "blk.0.attn_qkv_gate.scale",
                ["blk.0.attn_qkv.scale", "blk.0.attn_gate.scale"],
                1.35f32,
            ),
            (
                "blk.0.ssm_beta_alpha.scale",
                ["blk.0.ssm_beta.scale", "blk.0.ssm_alpha.scale"],
                0.75f32,
            ),
        ] {
            let mut m = merged_model(arch, DType::F32);
            m.tensors
                .push(TensorSpec::new(merged_scale, vec![1], Fill::Exact(vec![s])));
            let (mg, mcfg) = open_synthetic("q35-m-scale", &m);

            let mut sp = split_model(arch, DType::F32);
            for sn in split_scales {
                sp.tensors
                    .push(TensorSpec::new(sn, vec![1], Fill::Exact(vec![s])));
            }
            let (sg, scfg) = open_synthetic("q35-s-scale", &sp);

            let unscaled_model = split_model(arch, DType::F32);
            let (ug, ucfg) = open_synthetic("q35-u-scale", &unscaled_model);

            let got = cpu_logits(&mg, &mcfg);
            let want = cpu_logits(&sg, &scfg);
            let unscaled = cpu_logits(&ug, &ucfg);
            assert_eq!(bits(&got), bits(&want), "{arch} {merged_scale}");
            assert_ne!(
                bits(&got),
                bits(&unscaled),
                "{arch} {merged_scale}: scale had no effect"
            );
        }
    }
}

/// Dense Qwen3.5 DeltaNet (`attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`, `ssm_out` plus
/// full-attention and FFN projections) streams under a tight `paging.cache` budget (split and
/// merged) and matches the all-resident Vulkan logits bit-for-bit.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn qwen35_deltanet_vulkan_streams_under_tight_budget_and_matches_resident() {
    use infr_core::backend::Backend as _;
    let res_ec = EngineConfig::default();
    let Some(res_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(
        std::sync::Arc::new(res_ec.clone()),
    )) else {
        return;
    };
    let combined = res_vk.capabilities().combined_gu;
    let mut stream_ec = EngineConfig::default();
    stream_ec
        .kernels
        .vulkan
        .tune
        .pin("memory.placement", "device_local");
    stream_ec.paging.cache = Some(infr_core::SizeSpec::Bytes(64 * 1024));
    stream_ec.paging.dram = Some(infr_core::SizeSpec::Bytes(0));

    for (tag, model) in [
        ("q35-stream-f32", split_model("qwen35", DType::F32)),
        ("q35-stream-q8", split_model("qwen35", DType::Q8_0)),
        ("q35-stream-merged-q8", merged_model("qwen35", DType::Q8_0)),
    ] {
        let mut want = Vec::new();
        with_vulkan_run(
            &res_vk,
            &format!("{tag}-res"),
            &model,
            res_ec.clone(),
            32,
            |_| {},
            |vk, run| {
                run(vk, &Q35_FIRST, 1, &mut None, None, Some(&mut want));
                assert!(vk.dense_pager_totals().is_none());
            },
        );
        let stream_vk =
            infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(stream_ec.clone()))
                .expect("streamed vulkan device");
        let (g, cfg) = open_synthetic(&format!("{tag}-groups"), &model);
        let expected_groups = dense_stream_groups(&g, &cfg, &stream_ec, combined).len();
        let mut got = Vec::new();
        with_vulkan_run(
            &stream_vk,
            &format!("{tag}-st"),
            &model,
            stream_ec.clone(),
            32,
            |_| {},
            |vk, run| {
                run(vk, &Q35_FIRST, 1, &mut None, None, Some(&mut got));
                let totals = vk
                    .dense_pager_totals()
                    .expect("qwen35 streamed run must install dense pager");
                assert_eq!(totals.groups, expected_groups, "{tag}: streamed groups");
                assert!(
                    totals.vram.evictions > 0,
                    "{tag}: tight budget must evict ({totals:?})"
                );
            },
        );
        assert_eq!(
            bits(&got),
            bits(&want),
            "{tag}: streamed logits diverged from resident"
        );
    }
}
