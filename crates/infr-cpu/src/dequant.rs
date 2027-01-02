//! Stored weight and KV-cache bytes widened to f32.

use super::*;
use crate::kernels::{Q8_0_BYTES, Q8_0_D, Q8_0_QK};

/// Reinterpret raw buffer bytes as `f32` values per `dtype` (dequantizing quant/f16/bf16, widening
/// integer position tensors). The universal "read a tensor's value on the host".
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn bytes_to_f32(bytes: &[u8], dtype: DType) -> Vec<f32> {
    // Decoded per element, never cast: a weight slice of the GGUF mapping is only as aligned as the
    // file's `general.alignment`, which may be below 4.
    match dtype {
        DType::I32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c) as f32)
            .collect(),
        DType::U32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c) as f32)
            .collect(),
        DType::I64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c) as f32)
            .collect(),
        // F32 / F16 / Bf16 / all quant + codebook types go through the shared host dequant.
        other => dequant_block(other, bytes).expect("cpu backend: host dequant"),
    }
}

/// Whether the host reference can transpose an embedding table of `dtype` into DiffusionGemma's
/// f16 `sc_embT` weight: a dtype the host dequant reads (not an integer tensor) with a geometry
/// [`check_embed_transpose`](infr_core::graph::check_embed_transpose) accepts.
pub fn sc_embt_supported(dtype: DType, ne: usize, vocab: usize) -> bool {
    let elems = vocab.saturating_mul(ne);
    !matches!(dtype, DType::I32 | DType::U32 | DType::I64)
        && infr_core::graph::check_embed_transpose(dtype, elems, DType::F16, elems, ne, vocab)
            .is_ok()
}

/// The transposed f16 bytes of an embedding table — `dst[e * vocab + v] = f16(table[v * ne + e])`
/// — the host reference of the `embed_transpose` kernel ([`Backend::build_sc_embt`] on the CPU).
/// `bytes` is the table's `[vocab, ne]` raw data at `dtype`; the cast to f16 rounds as
/// `half::f16::from_f32` does (round to nearest even), like the host `build_sc_embt` and the
/// card's kernel.
///
/// [`Backend::build_sc_embt`]: infr_core::backend::Backend::build_sc_embt
pub fn sc_embt_from_bytes(
    bytes: &[u8],
    dtype: DType,
    ne: usize,
    vocab: usize,
) -> infr_core::Result<Vec<u8>> {
    let refuse = |m: String| infr_core::Error::Backend(m);
    let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
    let row_bytes = (ne / block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| refuse(format!("sc_embt: ne {ne} row size overflows")))?;
    let need_bytes = vocab
        .checked_mul(row_bytes)
        .ok_or_else(|| refuse(format!("sc_embt: {vocab}×{ne} table overflows")))?;
    if bytes.len() < need_bytes {
        return Err(refuse(format!(
            "sc_embt: the {dtype:?} table holds {} bytes, short of {vocab}×{ne} = {need_bytes}",
            bytes.len()
        )));
    }
    infr_core::graph::check_embed_transpose(
        dtype,
        (bytes.len() / block_bytes) * block_elems,
        DType::F16,
        vocab.saturating_mul(ne),
        ne,
        vocab,
    )
    .map_err(refuse)?;
    let mut out = vec![0u8; vocab * ne * 2];
    for v in 0..vocab {
        let row = dequant_block(dtype, &bytes[v * row_bytes..(v + 1) * row_bytes])
            .map_err(|e| refuse(format!("sc_embt: row {v}: {e}")))?;
        if row.len() < ne {
            return Err(refuse(format!(
                "sc_embt: row {v} decoded to {} elements, short of {ne}",
                row.len()
            )));
        }
        for (e, &x) in row[..ne].iter().enumerate() {
            let at = (e * vocab + v) * 2;
            out[at..at + 2].copy_from_slice(&half::f16::from_f32(x).to_le_bytes());
        }
    }
    Ok(out)
}

/// The bytes of `buf` to decode as `desc`'s tensor. An empty tensor's buffer still has the
/// backend's minimum size: a block format holds nothing in it, and the decode would refuse it as
/// a partial block. A plain dtype reads it as whole elements, which the write-back of an empty
/// input copies out again.
pub fn tensor_slice<'a>(buf: &'a [u8], desc: &infr_core::tensor::TensorDesc) -> &'a [u8] {
    if desc.numel() == 0 && desc.dtype.dense_bytes(0).is_none() {
        &[]
    } else {
        buf
    }
}

/// An F32 weight row as `f32`s: borrowed in place when it is 4-aligned (the hot path — every
/// real GGUF's alignment is a multiple of 4), copied through [`bytes_to_f32`] when the file's
/// `general.alignment` left it misaligned, where a cast would panic.
pub fn f32_row(row: &[u8]) -> std::borrow::Cow<'_, [f32]> {
    match bytemuck::try_cast_slice(row) {
        Ok(w) => std::borrow::Cow::Borrowed(w),
        Err(_) => std::borrow::Cow::Owned(bytes_to_f32(row, DType::F32)),
    }
}

/// Dequantize the first `need` elements of a one-row-per-token KV cache at its declared `dtype`.
///
/// The DeepSeek ops (`Op::Mla`, `Op::LightningIndexer`) read their cache straight out of the bound
/// buffer rather than through the interpreter's f32 store, and both want only the `kv_len` rows in
/// use — never the whole `max_ctx`-row allocation, which at DeepSeek's 576-wide latent is most of
/// the cost of a decode step. Every dtype `WriteKv` can produce is covered; anything else is read
/// as plain f32.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn dequant_cache_prefix(b: &[u8], dtype: DType, need: usize) -> Vec<f32> {
    match dtype {
        DType::F16 => match bytemuck::try_cast_slice::<u8, u16>(&b[..need * 2]) {
            Ok(xs) => xs
                .iter()
                .map(|&x| half::f16::from_bits(x).to_f32())
                .collect(),
            Err(_) => b[..need * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| half::f16::from_le_bytes(c).to_f32())
                .collect(),
        },
        DType::Q8_0 => crate::dequant_prefix_q8_0(b, need),
        dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4) => {
            crate::turbo::dequant_prefix_orig(dt, b, need)
        }
        DType::Bf16 | DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Iq4Nl => {
            let pb = infr_gguf::nbytes(dtype, need);
            infr_gguf::dequant::dequant_block(dtype, &b[..pb]).expect("cpu backend: KV dequant")
        }
        _ => f32_row(&b[..need * 4]).into_owned(),
    }
}

/// Dequantize `dst.len()` elements of a Q8_0-block buffer (34 B / 32 elems, y = d*q) into `dst`.
pub fn dequant_q8_0_into(bytes: &[u8], dst: &mut [f32]) {
    for (b, chunk) in dst.chunks_mut(Q8_0_QK).enumerate() {
        let off = b * Q8_0_BYTES + Q8_0_D;
        let d = half::f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32();
        for (i, o) in chunk.iter_mut().enumerate() {
            *o = d * (bytes[off + 2 + i] as i8) as f32;
        }
    }
}

/// Dequantize the first `need` elements of a Q8_0-block buffer (34 B / 32 elems, y = d*q).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn dequant_prefix_q8_0(bytes: &[u8], need: usize) -> Vec<f32> {
    let mut out = vec![0f32; need];
    dequant_q8_0_into(bytes, &mut out);
    out
}

#[cfg(test)]
#[path = "dequant_tests.rs"]
mod tests;
