//! The DeltaNet weights newer llama.cpp converters merge, served under their split names.
//!
//! llama.cpp's `conversion/qwen.py` concatenates two weights that read the same activation along
//! their rows, `[attn_qkv | attn_gate]` and `[ssm_beta | ssm_alpha]`, and its qwen35 graphs slice
//! the product in that order. A GGUF tensor's rows are contiguous and each quantization block lies
//! inside one row, so each part is a range of the merged tensor's own bytes: nothing is copied, and
//! everything downstream sees the file it would see had the converter kept them apart.

use crate::{Error, Gguf, Result, layout::checked_tensor_nbytes};
use infr_core::{
    loader::{Metadata, TensorInfo},
    tensor::DType,
};
use std::collections::HashSet;

/// The channels of a qwen35 DeltaNet in-projection, the rows of its `attn_qkv`: `ssm_d_inner`
/// value channels and a query and a key of `n_group * d_state` each. `None` when they overflow.
pub fn qwen35_conv_channels(d_inner: usize, n_group: usize, d_state: usize) -> Option<usize> {
    n_group
        .checked_mul(2)?
        .checked_mul(d_state)?
        .checked_add(d_inner)
}

/// The hyperparameters that give a merge's two row counts.
#[derive(Clone, Copy)]
enum Rows {
    /// The DeltaNet conv channels, then `ssm_d_inner`.
    QkvGate,
    /// The value heads, for each part.
    BetaAlpha,
}

/// A merged tensor's name after `blk.N.`, its parts' in the order their rows are stored, and the
/// rule for the parts' row counts.
const MERGES: [(&str, [&str; 2], Rows); 2] = [
    (
        "attn_qkv_gate.weight",
        ["attn_qkv.weight", "attn_gate.weight"],
        Rows::QkvGate,
    ),
    (
        "ssm_beta_alpha.weight",
        ["ssm_beta.weight", "ssm_alpha.weight"],
        Rows::BetaAlpha,
    ),
];

/// The hyperparameter `{arch}.{key}`, which says where `name` splits.
fn dimension(md: &Metadata, arch: &str, key: &str, name: &str) -> Result<usize> {
    let key = format!("{arch}.{key}");
    md.u64(&key)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| {
            Error::malformed(format!(
                "GGUF: tensor '{name}' holds merged weights, but {key}, which says where they \
                 split, is missing or not an unsigned integer this build can hold"
            ))
        })
}

/// The rows of each part of the merged tensor `name`, in [`MERGES`]' order.
fn part_rows(md: &Metadata, arch: &str, rule: Rows, name: &str) -> Result<[usize; 2]> {
    let dim = |key| dimension(md, arch, key, name);
    match rule {
        Rows::BetaAlpha => {
            let heads = dim("ssm.time_step_rank")?;
            Ok([heads, heads])
        }
        Rows::QkvGate => {
            let d_inner = dim("ssm.inner_size")?;
            let channels =
                qwen35_conv_channels(d_inner, dim("ssm.group_count")?, dim("ssm.state_size")?)
                    .ok_or_else(|| {
                        Error::malformed(format!(
                            "GGUF: tensor '{name}': the {arch}.ssm.* sizes make conv channels \
                             that overflow"
                        ))
                    })?;
            Ok([channels, d_inner])
        }
    }
}

/// The two views of the merged tensor `t`, or why it cannot be split.
fn split(md: &Metadata, arch: &str, t: &TensorInfo) -> Result<Option<[TensorInfo; 2]>> {
    let Some((layer, kind)) = t
        .name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
    else {
        return Ok(None);
    };
    let Some(&(_, parts, rule)) = MERGES.iter().find(|(merged, ..)| *merged == kind) else {
        return Ok(None);
    };
    let name = &t.name;
    // i2_s ends in one scale for the whole tensor, which no range of its rows includes.
    if t.dtype == DType::I2S {
        return Err(Error::unsupported(format!(
            "GGUF: tensor '{name}' holds merged weights in i2_s, whose one scale at the end \
             of the whole tensor no range of its rows includes"
        )));
    }
    let rows = part_rows(md, arch, rule, name)?;
    let names = parts.map(|part| format!("blk.{layer}.{part}"));
    let total = rows[0].checked_add(rows[1]);
    let wrong_rows = || {
        Error::malformed(format!(
            "GGUF: tensor '{name}' has shape {:?}, expected 2 dimensions with {} + {} rows: \
             those of '{}', then those of '{}'",
            t.shape, rows[0], rows[1], names[0], names[1]
        ))
    };
    let &[width, have] = &t.shape[..] else {
        return Err(wrong_rows());
    };
    if total != Some(have) {
        return Err(wrong_rows());
    }
    // Whole blocks: the loader has refused a row that is not.
    let row_bytes = checked_tensor_nbytes(t.dtype, width).ok_or_else(|| {
        Error::malformed(format!("GGUF: tensor '{name}' row size overflows usize"))
    })?;
    let [first, second] = names;
    let view = |name: String, skip: usize, rows: usize| TensorInfo {
        name,
        shape: vec![width, rows],
        dtype: t.dtype,
        offset: t.offset + (skip * row_bytes) as u64,
        nbytes: rows * row_bytes,
    };
    Ok(Some([
        view(first, 0, rows[0]),
        view(second, rows[0], rows[1]),
    ]))
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Gguf {
    /// Replace each merged tensor of a qwen35 or qwen35moe file with its parts, in place.
    pub(super) fn split_merged(mut self) -> Result<Self> {
        let Some(arch @ ("qwen35" | "qwen35moe")) = self.metadata.str("general.architecture")
        else {
            return Ok(self);
        };
        let names: HashSet<&str> = self.tensors.iter().map(|t| t.name.as_str()).collect();
        let mut tensors = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let Some(parts) = split(&self.metadata, arch, t)? else {
                tensors.push(t.clone());
                continue;
            };
            // llama.cpp reads the merged tensor, leaves the other unused and then refuses the file
            // for its tensor count.
            if let Some(part) = parts.iter().find(|p| names.contains(p.name.as_str())) {
                return Err(Error::malformed(format!(
                    "GGUF: the file holds both '{}' and '{}', two spellings of one weight",
                    t.name, part.name
                )));
            }
            tensors.extend(parts);
        }
        self.tensors = tensors;
        Ok(self)
    }
}

#[cfg(test)]
#[path = "merged_tests.rs"]
mod tests;
