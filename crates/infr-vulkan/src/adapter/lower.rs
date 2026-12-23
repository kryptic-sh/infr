//! The arms of `lower_op`, one module per op family.

use super::*;

pub(super) mod attention;
pub(super) mod attention_mla;
pub(super) mod copy;
pub(super) mod gated_act;
pub(super) mod gather;
pub(super) mod linear;
pub(super) mod misc;
pub(super) mod moe;
pub(super) mod norm_rope;
pub(super) mod recurrent;
pub(super) mod sample;
