//! The routed-expert banks of an MoE model, and which expert arm serves them.

use crate::Config;
use infr_core::DType;
use infr_core::WeightSource;
use infr_core::backend::{Backend, MoeExpertGemm};
use infr_gguf::Gguf;

use super::placement::moe_experts_run_int8;

/// One routed layer's expert banks: the dtypes of the gate, up and down banks its `Op::MoeFfn`
/// reads, and whether `FfnW::Moe` declares the layer fused or ungated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeLayerBanks {
    /// `ffn_gate_exps` (`ffn_up_exps` on an `ungated` layer, whose gate bank it aliases).
    pub gate: DType,
    /// `ffn_up_exps` (`ffn_gate_up_exps` on a `fused` layer, whose one bank holds both).
    pub up: DType,
    /// `ffn_down_exps`.
    pub down: DType,
    /// Gate and up are the one fused `ffn_gate_up_exps` bank (`FfnW::Moe::fused_gate_up`).
    pub fused: bool,
    /// No gate bank: the up bank runs alone (`FfnW::Moe::ungated`).
    pub ungated: bool,
}

/// Whether routed layer `il` runs no gate bank (`Op::MoeFfn::ungated`): nemotron_h_moe's and
/// nomic_bert_moe's ungated expert FFN, and granitehybrid's where the file ships no
/// `ffn_gate_exps.weight`.
pub fn moe_layer_ungated(cfg: &Config, g: &Gguf, il: usize) -> bool {
    cfg.moe.is_some()
        && cfg.is_moe_layer(il)
        && (cfg.nemotron_h
            || cfg.nomic_bert_moe
            || (cfg.granite_hybrid && !tensor_present(g, il, "ffn_gate_exps.weight")))
}

/// Whether `g` carries `blk.{il}.{role}`.
fn tensor_present(g: &Gguf, il: usize, role: &str) -> bool {
    let name = format!("blk.{il}.{role}");
    g.tensors().iter().any(|t| t.name == name)
}

/// The dtype of `blk.{il}.{role}`, or `None` when the file does not carry it.
fn tensor_dtype(g: &Gguf, il: usize, role: &str) -> Option<DType> {
    let name = format!("blk.{il}.{role}");
    g.tensors().iter().find(|t| t.name == name).map(|t| t.dtype)
}

/// Every routed layer of `cfg` in `g`, in layer order: the banks each layer's `Op::MoeFfn` reads,
/// resolved the way the runner's weight upload declares them (`upload_moe`: a fused bank holds
/// gate and up together, an ungated layer's gate is its up bank). `None` when `cfg` has no routed
/// layer — `all` over an empty list is `true`, and the layer filter can be empty on a file whose
/// metadata disagrees with itself (`leading_dense_block_count >= block_count`, an interleave step
/// past the last layer) — or when the file lacks a bank one of them reads.
pub fn moe_layer_banks(cfg: &Config, g: &Gguf) -> Option<Vec<MoeLayerBanks>> {
    let layers: Vec<usize> = (0..cfg.n_layer).filter(|&l| cfg.is_moe_layer(l)).collect();
    if layers.is_empty() {
        return None;
    }
    layers
        .into_iter()
        .map(|l| {
            let ungated = moe_layer_ungated(cfg, g, l);
            let fused = cfg.dual_moe() || cfg.is_fused_exps_layer(l);
            let (gate, up) = if fused {
                let dt = tensor_dtype(g, l, "ffn_gate_up_exps.weight")?;
                (dt, dt)
            } else if ungated {
                let dt = tensor_dtype(g, l, "ffn_up_exps.weight")?;
                (dt, dt)
            } else {
                (
                    tensor_dtype(g, l, "ffn_gate_exps.weight")?,
                    tensor_dtype(g, l, "ffn_up_exps.weight")?,
                )
            };
            Some(MoeLayerBanks {
                gate,
                up,
                down: tensor_dtype(g, l, "ffn_down_exps.weight")?,
                fused,
                ungated,
            })
        })
        .collect()
}

/// Which expert arm serves an MoE model's `Op::MoeFfn`s on a backend at a chunk height past the
/// small-m path's measured range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeExpertArm {
    /// A batched expert GEMM covers every routed layer, so a chunk of any height runs from it.
    Batched,
    /// Only the small-m expert path serves the routed layers; the prefill chunk is capped to the
    /// height that path was measured at.
    SmallM,
}

/// Which expert arm serves the routed layers of `cfg` (loaded from `g`) on `be`: the batched packed
/// int8 expert GEMM where the device and tuning offer it (`moe_experts_run_int8`), else the
/// backend's batched fp32 K-quant expert GEMM where it serves every routed layer
/// ([`moe_experts_run_kq_fma`]), else the small-m path. A device with no accelerated int8 dot
/// serves its chunks from the fp32 arm, so it is that arm — not `i8_dot` alone — that decides
/// whether the small-m cap applies.
pub fn moe_expert_arm(cfg: &Config, g: &Gguf, be: &dyn Backend) -> MoeExpertArm {
    if moe_experts_run_int8(be) || moe_experts_run_kq_fma(cfg, g, be) {
        MoeExpertArm::Batched
    } else {
        MoeExpertArm::SmallM
    }
}

/// Whether `be`'s batched fp32 K-quant MoE expert GEMM serves every routed layer of `cfg` (loaded
/// from `g`) at a chunk of [`infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS`] rows — the height the
/// small-m path stops being measured at, which is what the chunk cap bounds, and one every taller
/// chunk matches since the arm has no other row dependence. Asked as
/// [`Backend::moe_experts_kq_fma`] once per routed layer, with the model's activation and widths;
/// `false` when the model declares no routed layer, sets no FFN activation, or the file lacks a
/// bank a layer reads.
pub fn moe_experts_run_kq_fma(cfg: &Config, g: &Gguf, be: &dyn Backend) -> bool {
    let (Some(mc), Some(act)) = (cfg.moe.as_ref(), cfg.ffn_act) else {
        return false;
    };
    let Some(banks) = moe_layer_banks(cfg, g) else {
        return false;
    };
    banks.iter().all(|b| {
        be.moe_experts_kq_fma(&MoeExpertGemm {
            gate_dtype: b.gate,
            up_dtype: b.up,
            down_dtype: b.down,
            act,
            fused_gate_up: b.fused,
            ungated: b.ungated,
            ne: cfg.moe_n_embd(),
            nff: mc.n_ff_exp,
            rows: infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS,
        })
        .unwrap_or(false)
    })
}
