//! The speculative verify forward: which architectures it takes and which batch heights.

use super::EngineConfig;
use super::harness::open_synthetic;
use super::weight_scales::qwen3moe_model;
use crate::seam::TokenEmbd;
use infr_core::DType;

/// A MoE target that is not `qwen35moe` is refused by speculative verify, by name: only the
/// `qwen35moe` trunk's verify path is built and tested (`docs/models/mtp.md`), so every other MoE
/// arch keeps the refusal the guard used to give all of them.
#[test]
fn a_moe_target_other_than_qwen35moe_is_refused_by_speculative_verify() {
    let (g, cfg) = open_synthetic("verify-moe-refused", &qwen3moe_model(DType::F32));
    assert!(
        cfg.moe.is_some() && !cfg.qwen35_moe,
        "the fixture must be a MoE model of another arch"
    );
    let ec = std::sync::Arc::new(EngineConfig::default());
    let embd = std::sync::OnceLock::new();
    let tok_embd = TokenEmbd::new(&embd, &g, &cfg);
    let err = crate::seam::verify_rows_cpu_with_h(&g, &cfg, &ec, tok_embd, None, &[1, 2, 3])
        .expect_err("a non-qwen35moe MoE target must be refused by verify")
        .to_string();
    assert!(
        err.contains("MoE models other than qwen35moe are not supported"),
        "{err}"
    );
}
