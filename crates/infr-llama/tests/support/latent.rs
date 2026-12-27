//! The synthetic latent-attention model of the tolerance gate (`forced.rs`, its parent).

use super::mla_fixture::{Ds2Dims, mla_model};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel};

/// The synthetic latent-attention model's key, and its name in the tolerance table.
pub const SYNTHETIC_MLA: &str = "synthetic-mla";

/// A `deepseek2` with GLM-4.7-Flash's latent attention widths, rope and absorbed `Q8_0`
/// matrices, small in everything else. As in GLM's file, the first layer's FFN is dense and the
/// rest route: a `deepseek2` with no routed layer takes no batched prefill, and neither does one
/// whose expert banks are f32, so the banks are `Q8_0`, which has the batched kernels, and the
/// prefill rows are scored.
pub fn synthetic_mla() -> SyntheticModel {
    let dims = Ds2Dims {
        n_layer: 2,
        n_layer_nextn: 0,
        rms_eps: 1e-5,
        n_dense_lead: 1,
        n_embd: 64,
        n_head: 20,
        n_ff: 64,
        vocab: 64,
        q_lora_rank: 64,
        kv_lora_rank: 512,
        qk_rope_dim: 64,
        key_length_mla: 256,
        value_length_mla: 256,
        n_expert: 4,
        n_used: 2,
        n_ff_exp: 32,
        n_expert_shared: 1,
        n_groups: 1,
        n_groups_used: 1,
        exp_probs_b: None,
    };
    let mut model = mla_model(infr_llama::arch::DEEPSEEK2, &dims, None);
    // GLM declares no rope scaling.
    model
        .meta
        .retain(|(k, _)| !k.starts_with("deepseek2.rope.scaling."));
    let freq_base = model
        .meta
        .iter_mut()
        .find(|(k, _)| k == "deepseek2.rope.freq_base")
        .expect("freq_base");
    freq_base.1 = Meta::F32(1_000_000.0);
    for t in &mut model.tensors {
        let quantized = [".attn_k_b.weight", ".attn_v_b.weight", "_exps.weight"];
        if quantized.iter().any(|s| t.name.ends_with(s)) {
            t.fill = Fill::Quant(infr_core::DType::Q8_0);
        }
    }
    model
}
