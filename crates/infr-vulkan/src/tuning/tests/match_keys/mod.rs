//! The row-match-key and per-family parameter tests, one module per tuning family (a
//! parameter's `family`); `shared` holds the tests that span families.

use super::*;

mod attn_flash;
mod attn_mrows;
mod attn_split;
mod deltanet;
mod device;
mod gemm;
mod gemv;
mod logits;
mod memory;
mod mmv_mrow;
mod mmv_mw;
mod queue;
mod shared;
mod submit;
