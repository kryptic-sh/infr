//! The routed-expert bank scan and which expert arm a backend serves them from.

use super::*;
use infr_core::graph::Activation;
use infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS;

/// A `Config` of `n_embd` rows and one routed layer of `n_ff_exp` per expert.
fn moe_model(n_embd: usize, n_ff_exp: usize) -> Config {
    Config {
        n_layer: 1,
        n_embd,
        moe: Some(crate::MoeConfig {
            n_expert: 16,
            n_used: 2,
            n_ff_exp,
            scale: 1.0,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        }),
        ffn_act: Some(Activation::Silu),
        ..Default::default()
    }
}

/// A synthetic GGUF holding exactly the `(name, dtype)` expert banks given, each a square
/// `[256, 256]` tensor (one `Q4_K` block row and up).
fn banks_gguf(
    tag: &str,
    specs: &[(&str, DType)],
) -> (infr_testkit::gguf::TempGguf, infr_gguf::Gguf) {
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
    let tensors = specs
        .iter()
        .map(|&(name, dt)| TensorSpec::new(name, vec![256, 256], Fill::Quant(dt)))
        .collect();
    let tmp = TempGguf::write(
        tag,
        &SyntheticModel {
            meta: Vec::new(),
            tensors,
        },
    );
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open the synthetic expert banks");
    (tmp, g)
}

/// The bank scan resolves each routed layer's gate, up and down banks the way the weight upload
/// declares them: split layers keep their own three banks (as mixed UD quant files ship them), a
/// dual-FFN (fused) layer's gate is its one `ffn_gate_up_exps` bank, an ungated layer's gate is its
/// `ffn_up_exps` bank, and a bank the file does not carry (or a model with no routed layer) leaves
/// no facts to answer with.
#[test]
fn the_bank_scan_resolves_split_fused_and_ungated_layers() {
    let split = moe_model(256, 256);
    let (_tmp, g) = banks_gguf(
        "banks-split",
        &[
            ("blk.0.ffn_gate_exps.weight", DType::Q4K),
            ("blk.0.ffn_up_exps.weight", DType::Q6K),
            ("blk.0.ffn_down_exps.weight", DType::Q8_0),
        ],
    );
    assert_eq!(
        moe_layer_banks(&split, &g),
        Some(vec![MoeLayerBanks {
            gate: DType::Q4K,
            up: DType::Q6K,
            down: DType::Q8_0,
            fused: false,
            ungated: false,
        }])
    );
    // One bank short and the model has no facts: the missing bank is not silently skipped.
    for missing in [
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
    ] {
        let kept: Vec<(&str, DType)> = [
            ("blk.0.ffn_gate_exps.weight", DType::Q4K),
            ("blk.0.ffn_up_exps.weight", DType::Q4K),
            ("blk.0.ffn_down_exps.weight", DType::Q4K),
        ]
        .into_iter()
        .filter(|&(name, _)| name != missing)
        .collect();
        let (_tmp, g) = banks_gguf("banks-short", &kept);
        assert_eq!(moe_layer_banks(&split, &g), None, "without {missing}");
    }

    // A dual-FFN arch's gate and up are its one fused bank.
    let fused = Config {
        gemma4_moe: true,
        ..moe_model(256, 128)
    };
    let (_tmp, g) = banks_gguf(
        "banks-fused",
        &[
            ("blk.0.ffn_gate_up_exps.weight", DType::Q4K),
            ("blk.0.ffn_down_exps.weight", DType::Q6K),
        ],
    );
    assert_eq!(
        moe_layer_banks(&fused, &g),
        Some(vec![MoeLayerBanks {
            gate: DType::Q4K,
            up: DType::Q4K,
            down: DType::Q6K,
            fused: true,
            ungated: false,
        }])
    );

    // granitehybrid's routed experts run without a gate bank where the file ships none.
    let ungated = Config {
        granite_hybrid: true,
        ..moe_model(256, 256)
    };
    let (_tmp, g) = banks_gguf(
        "banks-ungated",
        &[
            ("blk.0.ffn_up_exps.weight", DType::Q4K),
            ("blk.0.ffn_down_exps.weight", DType::Q6K),
        ],
    );
    assert_eq!(
        moe_layer_banks(&ungated, &g),
        Some(vec![MoeLayerBanks {
            gate: DType::Q4K,
            up: DType::Q4K,
            down: DType::Q6K,
            fused: false,
            ungated: true,
        }])
    );

    // A confirmed dense config has no routed layer to answer for.
    let dense = Config {
        n_layer: 1,
        n_embd: 256,
        ..Default::default()
    };
    let (_tmp, g) = banks_gguf("banks-dense", &[("blk.0.ffn_down_exps.weight", DType::Q4K)]);
    assert_eq!(moe_layer_banks(&dense, &g), None);
}

/// A device without the packed int8 dot serves its chunks from the batched fp32 K-quant expert
/// GEMM where the backend says that arm covers the model, so no prefill chunk cap applies; without
/// that arm — or with the `moe.int8_experts` switch off and no fp32 arm either — only the small-m
/// path serves the chunks and the cap holds, as does a model whose expert widths the batched GEMMs
/// cannot cover whatever arm the device would take.
#[test]
fn a_non_int8_dot_device_with_the_batched_kq_fma_arm_gets_no_chunk_cap() {
    use infr_core::backend::MoeExpertGemm;
    let cfg = moe_model(256, 256);
    let (_tmp, g) = moe_bank_gguf("cap-kq-fma", 1);
    let unset = EngineConfig::default();
    let explicit = EngineConfig {
        device: infr_core::config::DeviceCfg {
            ubatch: Some(512),
            ubatch_specified: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let default_rows = {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        super::ubatch_rows(&unset)
    };
    assert!(
        default_rows > MOE_SMALL_M_CHUNK_MAX_ROWS,
        "the default chunk is already under the cap, so this checks nothing"
    );

    // The reporter's device: no int8 dot, a tuning layer, and the batched fp32 arm on.
    let kq_fma = RoomOnly::vulkan(1 << 30)
        .with_i8_dot(false)
        .with_moe_experts(Some(true))
        .with_kq_fma(Some(true));
    assert_eq!(moe_expert_arm(&cfg, &g, &kq_fma), MoeExpertArm::Batched);
    assert_eq!(moe_small_m_chunk_cap(&cfg, MoeExpertArm::Batched), None);
    // The backend was asked once per routed layer, about the model's own facts.
    assert_eq!(
        *kq_fma.kq_fma_asked.lock().expect("not poisoned"),
        vec![MoeExpertGemm {
            gate_dtype: DType::Q4K,
            up_dtype: DType::Q4K,
            down_dtype: DType::Q4K,
            act: Activation::Silu,
            fused_gate_up: false,
            ungated: false,
            ne: cfg.n_embd,
            nff: 256,
            rows: MOE_SMALL_M_CHUNK_MAX_ROWS,
        }]
    );
    // So the session's pins leave the chunk alone: the default, and an explicit `device.ubatch`.
    let pins = PlacementPins::for_model(&kq_fma.capabilities(), &cfg, MoeExpertArm::Batched);
    let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
    assert_eq!(super::ubatch_rows(&unset), default_rows);
    assert_eq!(super::ubatch_rows(&explicit), 512);
    drop(_scope);

    // The same device with the fp32 arm off, or a backend with no tuning layer at all, serves only
    // the small-m path: the cap holds.
    for be in [
        RoomOnly::vulkan(1 << 30)
            .with_i8_dot(false)
            .with_moe_experts(Some(true))
            .with_kq_fma(Some(false)),
        RoomOnly::vulkan(1 << 30)
            .with_i8_dot(false)
            .with_moe_experts(Some(true)),
        RoomOnly::vulkan(1 << 30)
            .with_i8_dot(false)
            .with_moe_experts(Some(false))
            .with_kq_fma(Some(false)),
    ] {
        assert_eq!(moe_expert_arm(&cfg, &g, &be), MoeExpertArm::SmallM);
        assert_eq!(
            moe_small_m_chunk_cap(&cfg, MoeExpertArm::SmallM),
            Some(MOE_SMALL_M_CHUNK_MAX_ROWS)
        );
        let pins = PlacementPins::for_model(&be.capabilities(), &cfg, MoeExpertArm::SmallM);
        let _scope = PlacementScope::enter(std::sync::Arc::new(pins));
        assert_eq!(super::ubatch_rows(&unset), MOE_SMALL_M_CHUNK_MAX_ROWS);
        assert_eq!(super::ubatch_rows(&explicit), MOE_SMALL_M_CHUNK_MAX_ROWS);
    }

    // `moe.int8_experts` off is no longer by itself a cap where the fp32 arm covers the model.
    let int8_off = RoomOnly::vulkan(1 << 30)
        .with_i8_dot(false)
        .with_moe_experts(Some(false))
        .with_kq_fma(Some(true));
    assert_eq!(moe_expert_arm(&cfg, &g, &int8_off), MoeExpertArm::Batched);

    // Expert widths the batched expert GEMMs cannot cover cap the model whatever arm the device
    // would otherwise take.
    let bad_widths = moe_model(256, 32);
    assert_eq!(
        moe_small_m_chunk_cap(&bad_widths, moe_expert_arm(&bad_widths, &g, &kq_fma)),
        Some(MOE_SMALL_M_CHUNK_MAX_ROWS)
    );
}

/// A device WITH the packed int8 dot keeps today's behaviour: the int8 expert GEMM covers its
/// chunks (so no cap, and the fp32 question is not even asked), and `moe.int8_experts` off still
/// caps it unless the batched fp32 arm covers the model.
#[test]
fn an_int8_dot_device_keeps_its_arm_and_chunk_cap() {
    let cfg = moe_model(256, 256);
    let (_tmp, g) = moe_bank_gguf("cap-int8-dot", 1);

    let dot = RoomOnly::vulkan(1 << 30)
        .with_i8_dot(true)
        .with_moe_experts(Some(true))
        .with_kq_fma(Some(false));
    assert_eq!(moe_expert_arm(&cfg, &g, &dot), MoeExpertArm::Batched);
    assert_eq!(moe_small_m_chunk_cap(&cfg, MoeExpertArm::Batched), None);
    assert!(
        dot.kq_fma_asked.lock().expect("not poisoned").is_empty(),
        "the int8 arm covers the model, so nothing asks about the fp32 arm"
    );

    // `moe.int8_experts` off on the dot device: capped where no fp32 arm covers the model…
    let off = RoomOnly::vulkan(1 << 30)
        .with_i8_dot(true)
        .with_moe_experts(Some(false))
        .with_kq_fma(Some(false));
    assert_eq!(moe_expert_arm(&cfg, &g, &off), MoeExpertArm::SmallM);
    assert_eq!(
        moe_small_m_chunk_cap(&cfg, MoeExpertArm::SmallM),
        Some(MOE_SMALL_M_CHUNK_MAX_ROWS)
    );
    // …and uncapped where the batched fp32 arm does cover it.
    let off_kq = RoomOnly::vulkan(1 << 30)
        .with_i8_dot(true)
        .with_moe_experts(Some(false))
        .with_kq_fma(Some(true));
    assert_eq!(moe_expert_arm(&cfg, &g, &off_kq), MoeExpertArm::Batched);
    assert_eq!(moe_small_m_chunk_cap(&cfg, MoeExpertArm::Batched), None);
}

/// A model with no FFN activation configured, or a backend with no tuning layer, has no fp32 arm
/// to claim: the arm is the small-m path.
#[test]
fn a_backend_with_no_tuning_layer_serves_no_kq_fma_arm() {
    let cfg = moe_model(256, 256);
    let (_tmp, g) = moe_bank_gguf("cap-no-tuning", 1);
    // The CPU has no tuning layer: `moe_experts_kq_fma` answers `None`, read as "no such arm".
    assert!(!moe_experts_run_kq_fma(
        &cfg,
        &g,
        &infr_cpu::CpuBackend::new()
    ));
    let no_act = Config {
        ffn_act: None,
        ..moe_model(256, 256)
    };
    let kq_fma = RoomOnly::vulkan(1 << 30)
        .with_i8_dot(false)
        .with_kq_fma(Some(true));
    assert!(!moe_experts_run_kq_fma(&no_act, &g, &kq_fma));
    assert!(
        kq_fma.kq_fma_asked.lock().expect("not poisoned").is_empty(),
        "an unset activation leaves nothing to ask about"
    );
}
