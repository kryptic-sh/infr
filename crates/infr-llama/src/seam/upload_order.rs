//! Where each weight of the file falls in the load's upload order, which the price of the resident
//! arena depends on. The order itself is `load_weights`'; this is its sort key. A debug build
//! checks every load against it ([`assert_load_follows`]), and a test the priced units against
//! the loader's allocations.

use super::runner::jina_fused_ffn_up;
use crate::Config;
use infr_core::TensorInfo;

/// A weight's place in the load. Weights of one place keep the order they were given in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::seam) struct UploadRank {
    group: Group,
    phase: Phase,
    layer: usize,
    role: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Group {
    Weights,
    /// The native EXL3 rotation signs, after every other weight.
    Signs,
    /// Layers past the model's, which the main load does not upload: after all it does, so they
    /// move none of those in the arena.
    Extra,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Phase {
    /// The per-layer weights, layer by layer.
    Layers,
    /// The head, the embedding tables and the model-wide MLPs.
    ModelWide,
}

/// A role no list names: after the ranked ones of its layer, in the order given.
const UNRANKED: usize = usize::MAX;

impl UploadRank {
    /// Whether the load's order is known for this weight.
    #[cfg(debug_assertions)]
    pub(in crate::seam) fn is_ranked(self) -> bool {
        self.role != UNRANKED
    }

    /// The place of the rotation signs of the native EXL3 weight at `self`: after every weight,
    /// in the order of the weights they belong to.
    pub(in crate::seam) fn signs(self) -> Self {
        Self {
            group: self.group.max(Group::Signs),
            ..self
        }
    }
}

/// The load's order over one file's tensors.
pub(in crate::seam) struct UploadOrder<'a> {
    c: &'a Config,
    has_output: bool,
    /// For each layer of a `jina-bert-v2` model, whether its FFN is the plain ungated form.
    /// Empty for every other model.
    plain_jina: Vec<bool>,
}

impl<'a> UploadOrder<'a> {
    pub(in crate::seam) fn new(c: &'a Config, tensors: &'a [TensorInfo]) -> Self {
        let has_output = tensors.iter().any(|t| t.name == "output.weight");
        // `jina-bert-v2` has three forms, told apart by the layer's tensors.
        let plain_jina = if c.jina_bert_v2 {
            (0..c.n_layer)
                .map(|l| {
                    let gate = format!("blk.{l}.ffn_gate.weight");
                    !tensors.iter().any(|t| t.name == gate) && !jina_fused_ffn_up(c, tensors, l)
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            c,
            has_output,
            plain_jina,
        }
    }

    /// The place of the tensor `name` in the load.
    pub(in crate::seam) fn rank(&self, name: &str) -> UploadRank {
        let c = self.c;
        let layer = name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(l, role)| Some((l.parse::<usize>().ok()?, role)));
        // gemma4's assistant loads this one with its head.
        let with_head = c.gemma4_assistant && name == "blk.0.nextn.pre_projection.weight";
        if let Some((l, role)) = layer.filter(|_| !with_head) {
            // The file's layer number is unchecked: `Config` is asked only about layers the
            // model has.
            let (group, role) = if l < c.n_layer {
                (Group::Weights, position(&self.layer_roles(l), role))
            } else {
                (Group::Extra, UNRANKED)
            };
            return UploadRank {
                group,
                phase: Phase::Layers,
                layer: l,
                role,
            };
        }
        // A tied head is the token embedding, in the head's place.
        let tied = c.gemma4_assistant
            || !(self.has_output || c.is_embedding_only() || c.eagle3 || c.dflash);
        let name = if tied && name == "token_embd.weight" {
            "output.weight"
        } else {
            name
        };
        UploadRank {
            group: Group::Weights,
            phase: Phase::ModelWide,
            layer: 0,
            role: position(&[MODEL_WIDE], name),
        }
    }

    /// Layer `l`'s roles, in upload order. A role the file lacks takes no place, so a list covers
    /// every variant that agrees on the order.
    fn layer_roles(&self, l: usize) -> Vec<&'static [&'static str]> {
        let c = self.c;
        let bert = c.is_bert_encoder();
        let mut roles: Vec<&[&str]> = vec![PREFIX];
        if !bert {
            roles.push(EAGLE_NORM);
        }
        roles.push(RESIDUAL_SCORES);
        if c.is_mla_layer(l) {
            roles.push(MLA);
            roles.push(if c.hy_v4_flash {
                POOLED_INDEXER
            } else {
                LIGHTNING_INDEXER
            });
            roles.push(HYPER_CONNECTIONS);
        } else if c.deepseek41 {
            roles.extend([DSV4_COMMON, HYPER_CONNECTIONS, DSV41_SOURCES]);
        } else if c.deepseek4 {
            roles.extend([DSV4_COMMON, HYPER_CONNECTIONS, DSV4_COMPRESSORS]);
        } else if c.is_kda_layer(l) {
            roles.extend([KDA, HYPER_CONNECTIONS]);
        } else if c.is_delta_layer(l) {
            roles.push(DELTA_NET);
        } else if c.falcon_h1 {
            roles.extend([PROJECTIONS, ATTENTION_TAIL, MAMBA2]);
        } else if c.is_mamba2_layer(l) {
            roles.extend([MAMBA2, ATTENTION_TAIL]);
        } else if c.is_shortconv_layer(l) {
            roles.extend([SHORT_CONV, ATTENTION_TAIL]);
        } else {
            roles.extend([PROJECTIONS, ATTENTION_TAIL]);
        }
        roles.push(if bert { BERT_PRE_FFN } else { PRE_FFN });
        if c.dual_moe() {
            roles.extend([DENSE_FFN, DUAL_MOE]);
        } else {
            roles.push(if self.biases_last(l) {
                UNGATED_FFN
            } else {
                DENSE_FFN
            });
            if c.hy_v4_flash {
                roles.push(EARLY_ROUTED);
            }
            roles.push(MOE_FFN);
        }
        roles.push(if bert { BERT_POST_FFN } else { POST_FFN });
        roles
    }

    /// Whether layer `l`'s FFN goes up as up, down and then their biases.
    fn biases_last(&self, l: usize) -> bool {
        let c = self.c;
        self.plain_jina.get(l) == Some(&true)
            || c.nomic_bert_moe
            || c.jina_bert_v3
            || c.pockettts
            || c.kokoro
            || c.nemotron_h
    }
}

/// In a debug build, every load's named uploads are held to the key: each has a place, and none
/// comes before the one uploaded ahead of it. The vectors the loader makes itself carry no name.
#[cfg(debug_assertions)]
pub(in crate::seam) fn assert_load_follows(
    c: &Config,
    tensors: &[TensorInfo],
    uploaded: &[String],
) {
    let order = UploadOrder::new(c, tensors);
    let mut last: Option<(UploadRank, &str)> = None;
    for name in uploaded {
        let rank = order.rank(name);
        assert!(
            rank.is_ranked(),
            "{name} is uploaded and has no place in the upload order"
        );
        if let Some((before, earlier)) = last {
            assert!(
                before <= rank,
                "{name} is uploaded after {earlier}; the upload order has it before"
            );
        }
        last = Some((rank, name));
    }
}

fn position(lists: &[&[&str]], name: &str) -> usize {
    lists
        .iter()
        .flat_map(|list| list.iter())
        .position(|&role| role == name)
        .unwrap_or(UNRANKED)
}

/// What comes before a layer's mixer: the per-layer embedding tables and the input norm.
const PREFIX: &[&str] = &[
    "ple_key.weight",
    "ple_value.weight",
    "ple_norm_key.weight",
    "ple_norm_query.weight",
    "ple_norm_conv.weight",
    "ple_conv1d.weight",
    "engram_kv.weight",
    "engram_gate.weight",
    "engram_kv_b.weight",
    "engram_lookup_norm.weight",
    "engram_pre_gamma.weight",
    "engram_hc_scale.weight",
    "hc_attn_norm.weight",
    "hc_attn_down.weight",
    "hc_attn_up.weight",
    "hc_attn_inject.weight",
    "attn_norm.weight",
    "attn_norm.bias",
];
/// A BERT encoder's `attn_norm_2` follows its mixer instead ([`BERT_PRE_FFN`]).
const EAGLE_NORM: &[&str] = &["attn_norm_2.weight"];
const RESIDUAL_SCORES: &[&str] = &["attn_res_score.weight", "ffn_res_score.weight"];

const PROJECTIONS: &[&str] = &[
    "attn_qkv.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
];
/// What follows a layer's mixer weights (`upload_attn_norms_and_output`).
const ATTENTION_TAIL: &[&str] = &[
    "attn_qkv.bias",
    "attn_q.bias",
    "attn_k.bias",
    "attn_v.bias",
    "attn_q_norm.weight",
    "attn_q_norm.bias",
    "attn_k_norm.weight",
    "attn_k_norm.bias",
    "attn_output.weight",
    "indexer.q_proj.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.k_norm.weight",
    "attn_gate.weight",
    "attn_output.bias",
    "attn_sinks.weight",
];
const MLA: &[&str] = &[
    "attn_sinks.weight",
    "attn_q_a.weight",
    "attn_q_a_norm.weight",
    "attn_q.weight",
    "attn_q_b.weight",
    "attn_kv_a_mqa.weight",
    "attn_kv_a_norm.weight",
    "attn_k_norm.weight",
    "attn_k_b.weight",
    "attn_v_b.weight",
    "attn_output.weight",
    "attn_gate.weight",
    "attn_ssmax.weight",
    "attn_ssmax.bias",
];
const LIGHTNING_INDEXER: &[&str] = &[
    "indexer.q_norm.weight",
    "indexer.q_norm.bias",
    "indexer.k_norm.weight",
    "indexer.k_norm.bias",
    "indexer.proj.weight",
    "indexer.attn_k.weight",
    "indexer.attn_q_b.weight",
    "indexer.ssmax.weight",
    "indexer.ssmax.bias",
    "indexer_compressor_gate.weight",
    "indexer_compressor_ape.weight",
];
const POOLED_INDEXER: &[&str] = &[
    "indexer.k_norm.weight",
    "indexer_compressor_value.weight",
    "indexer_compressor_gate.weight",
    "indexer_compressor_ape.weight",
    "indexer_compressor_norm.weight",
    "indexer.proj.weight",
    "indexer.attn_k.weight",
    "indexer.attn_q_b.weight",
];
const HYPER_CONNECTIONS: &[&str] = &[
    "hc_attn_fn.weight",
    "hc_attn_base.weight",
    "hc_attn_scale.weight",
    "hc_ffn_fn.weight",
    "hc_ffn_base.weight",
    "hc_ffn_scale.weight",
];
const DSV4_COMMON: &[&str] = &[
    "attn_sinks.weight",
    "attn_q_a.weight",
    "attn_q_a_norm.weight",
    "attn_q_b.weight",
    "attn_kv.weight",
    "attn_kv_a_norm.weight",
    "attn_output_a.weight",
    "attn_output_b.weight",
];
const DSV4_COMPRESSORS: &[&str] = &[
    "attn_compressor_kv.weight",
    "attn_compressor_gate.weight",
    "attn_compressor_ape.weight",
    "attn_compressor_norm.weight",
    "indexer.proj.weight",
    "indexer.attn_q_b.weight",
    "indexer_compressor_kv.weight",
    "indexer_compressor_gate.weight",
    "indexer_compressor_ape.weight",
    "indexer_compressor_norm.weight",
];
const DSV41_SOURCES: &[&str] = &[
    "attn_compressor_kv.weight",
    "attn_compressor_norm.weight",
    "attn_compressor_gate.weight",
    "indexer.attn_k.weight",
    "indexer.k_norm.weight",
    "indexer.attn_q_b.weight",
    "indexer.proj.weight",
];
const KDA: &[&str] = &[
    "attn_qkv.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "ssm_conv1d_q.weight",
    "ssm_conv1d_k.weight",
    "ssm_conv1d_v.weight",
    "ssm_f_a.weight",
    "ssm_f_b.weight",
    "ssm_beta.weight",
    "ssm_a",
    "ssm_dt.bias",
    "ssm_g.weight",
    "ssm_g_a.weight",
    "ssm_g_b.weight",
    "ssm_norm.weight",
    "attn_output.weight",
];
const DELTA_NET: &[&str] = &[
    "attn_qkv.weight",
    "attn_gate.weight",
    "ssm_in.weight",
    "ssm_conv1d.weight",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ssm_ba.weight",
    "ssm_a",
    "ssm_dt.bias",
    "ssm_norm.weight",
    "ssm_out.weight",
];
const MAMBA2: &[&str] = &[
    "ssm_in.weight",
    "ssm_conv1d.weight",
    "ssm_conv1d.bias",
    "ssm_x.weight",
    "ssm_dt.weight",
    "ssm_dt.bias",
    "ssm_a",
    "ssm_d",
    "ssm_dt_norm",
    "ssm_b_norm",
    "ssm_c_norm",
    "ssm_norm.weight",
    "ssm_out.weight",
];
const SHORT_CONV: &[&str] = &[
    "shortconv.in_proj.weight",
    "shortconv.conv.weight",
    "shortconv.out_proj.weight",
];

const PRE_FFN: &[&str] = &[
    "attn_sub_norm.weight",
    "post_attention_norm",
    "post_attention_norm.weight",
    "hc_ffn_norm.weight",
    "hc_ffn_down.weight",
    "hc_ffn_up.weight",
    "hc_ffn_inject.weight",
    "ffn_norm",
    "ffn_norm.weight",
    "ffn_norm.bias",
];
const BERT_PRE_FFN: &[&str] = &[
    "attn_output_norm.weight",
    "attn_output_norm.bias",
    "attn_norm_2.weight",
    "attn_norm_2.bias",
];
const DENSE_FFN: &[&str] = &[
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_gate.bias",
    "ffn_up.bias",
    "ffn_down.weight",
    "ffn_down.bias",
];
const UNGATED_FFN: &[&str] = &[
    "ffn_up.weight",
    "ffn_down.weight",
    "ffn_up.bias",
    "ffn_down.bias",
];
const DUAL_MOE: &[&str] = &[
    "post_ffw_norm_1.weight",
    "pre_ffw_norm_2.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp.scale",
    "ffn_gate_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_down_exps.scale",
    "post_ffw_norm_2.weight",
    "ffn_gate_up_exps.scale",
];
/// `hy_v4_flash` loads its routed projections before the expert banks.
const EARLY_ROUTED: &[&str] = &[
    "ffn_gate_inp.weight",
    "ffn_routed_down.weight",
    "ffn_routed_up.weight",
];
const MOE_FFN: &[&str] = &[
    "ffn_gate_inp.weight",
    "ffn_gate_up_exps.weight",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_gate_up_exps.scale",
    "ffn_gate_exps.scale",
    "ffn_up_exps.scale",
    "ffn_down_exps.scale",
    "ffn_gate_inp.bias",
    "ffn_gate_exps.bias",
    "ffn_up_exps.bias",
    "ffn_down_exps.bias",
    "exp_probs_b",
    "exp_probs_b.bias",
    "ffn_gate_tid2eid.weight",
    "ffn_routed_down.weight",
    "ffn_routed_norm.weight",
    "ffn_routed_up.weight",
    "ffn_latent_down.weight",
    "ffn_latent_up.weight",
    "ffn_gate_inp_shexp.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
];
const BERT_POST_FFN: &[&str] = &["layer_output_norm.weight", "layer_output_norm.bias"];
const POST_FFN: &[&str] = &[
    "ffn_sub_norm.weight",
    "post_ffw_norm",
    "post_ffw_norm.weight",
    "inp_gate.weight",
    "proj.weight",
    "post_norm.weight",
    "altup_correct_coef.weight",
    "altup_correct_scale.weight",
    "altup_predict_coef.weight",
    "altup_router.weight",
    "altup_router_norm.weight",
    "laurel_l.weight",
    "laurel_r.weight",
    "laurel_post_norm.weight",
];

/// The weights that belong to no layer, every head variant's in one list.
const MODEL_WIDE: &[&str] = &[
    "position_embd.weight",
    "fc.weight",
    "enc.output_norm.weight",
    "output_hc_norm.weight",
    "output_hc_down.weight",
    "output_hc_up.weight",
    "token_embd_norm.weight",
    "token_embd_norm.bias",
    "token_embd_proj.weight",
    "token_embd_proj.bias",
    "token_types.weight",
    "output_norm.weight",
    "output_norm.bias",
    "dense_2.weight",
    "dense_3.weight",
    "output.weight",
    "blk.0.nextn.pre_projection.weight",
    "nextn.post_projection.weight",
    "output_hc_fn.weight",
    "output_hc_base.weight",
    "output_hc_scale.weight",
    "output_res_score.weight",
    "token_embd.weight",
    "per_layer_token_embd.weight",
    "self_cond_pre_norm.weight",
    "self_cond_gate.weight",
    "self_cond_up.weight",
    "self_cond_down.weight",
    "per_layer_model_proj.weight",
    "per_layer_proj_norm.weight",
    "altup_proj.weight",
    "altup_unembd_proj.weight",
];
