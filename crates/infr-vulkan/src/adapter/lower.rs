//! The arms of `lower_op`, one module per op family.

use super::*;

pub(super) mod arithmetic;
pub(super) mod attention;
pub(super) mod attention_mla;
pub(super) mod copy;
pub(super) mod gated_act;
pub(super) mod gather;
pub(super) mod hyper;
pub(super) mod index_pool;
pub(super) mod linear;
pub(super) mod moe;
pub(super) mod msa;
pub(super) mod norm_rope;
pub(super) mod recurrent;
pub(super) mod sample;
pub(super) mod softmax_linear;
