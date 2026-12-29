//! Where a tensor's bytes are and what they are: the ggml type ids, the block sizes and byte
//! counts, and the check that a file's offsets agree with them.

use crate::{Error, Result};
use infr_core::{loader::TensorInfo, tensor::DType};

/// The ggml type id of every dtype a GGUF tensor can have, read in both directions:
/// `ggml_type_to_dtype` by the loader, [`ggml_type_of`] by a writer.
pub const GGML_TYPES: &[(u32, DType)] = &[
    (0, DType::F32),
    (1, DType::F16),
    (2, DType::Q4_0), // GGML_TYPE_Q4_0: 32 elems, 18 bytes/block
    (3, DType::Q4_1), // GGML_TYPE_Q4_1: 32 elems, 20 bytes/block
    // 4,5 removed from ggml
    (6, DType::Q5_0),    // GGML_TYPE_Q5_0: 32 elems, 22 bytes/block
    (7, DType::Q5_1),    // GGML_TYPE_Q5_1: 32 elems, 24 bytes/block
    (8, DType::Q8_0),    // GGML_TYPE_Q8_0: 32 elems, 34 bytes/block
    (10, DType::Q2K),    // GGML_TYPE_Q2_K: 256 elems, 84 bytes/block
    (11, DType::Q3K),    // GGML_TYPE_Q3_K: 256 elems, 110 bytes/block
    (12, DType::Q4K),    // GGML_TYPE_Q4_K: 256 elems, 144 bytes/block
    (13, DType::Q5K),    // GGML_TYPE_Q5_K: 256 elems, 176 bytes/block
    (14, DType::Q6K),    // GGML_TYPE_Q6_K: 256 elems, 210 bytes/block
    (16, DType::Iq2Xxs), // GGML_TYPE_IQ2_XXS: 256 elems, 66 bytes/block
    (17, DType::Iq2Xs),  // GGML_TYPE_IQ2_XS: 256 elems, 74 bytes/block
    (18, DType::Iq3Xxs), // GGML_TYPE_IQ3_XXS: 256 elems, 98 bytes/block
    (19, DType::Iq1S),   // GGML_TYPE_IQ1_S: 256 elems, 50 bytes/block
    (20, DType::Iq4Nl),  // GGML_TYPE_IQ4_NL: 32 elems, 18 bytes/block
    (21, DType::Iq3S),   // GGML_TYPE_IQ3_S: 256 elems, 110 bytes/block
    (22, DType::Iq2S),   // GGML_TYPE_IQ2_S: 256 elems, 82 bytes/block
    (23, DType::Iq4Xs),  // GGML_TYPE_IQ4_XS: 256 elems, 136 bytes/block
    // GGML_TYPE_I32: a plain 4-byte integer tensor, not a weight. Shipped models carry these as
    // lookup TABLES that a kernel indexes with — DeepSeek V4's `blk.N.ffn_gate_tid2eid.weight`
    // hash-routing table (token id → expert ids) is the first one infr meets.
    (26, DType::I32),
    (27, DType::I64), // GGML_TYPE_I64 (e.g. eagle3 / dflash `d2t` draft-to-target vocab table)
    (29, DType::Iq1M), // GGML_TYPE_IQ1_M: 256 elems, 56 bytes/block
    (30, DType::Bf16), // GGML_TYPE_BF16
    (34, DType::Tq1_0), // GGML_TYPE_TQ1_0: 256 elems, 54 bytes/block
    (35, DType::Tq2_0), // GGML_TYPE_TQ2_0: 256 elems, 66 bytes/block
    (39, DType::Mxfp4), // GGML_TYPE_MXFP4: 32 elems, 17 bytes/block
    (40, DType::Nvfp4), // GGML_TYPE_NVFP4: 64 elems, 36 bytes/block
    (41, DType::Q1_0), // GGML_TYPE_Q1_0: 128 elems, 18 bytes/block (1-bit signs)
    (42, DType::Q2_0), // GGML_TYPE_Q2_0: 64 elems, 18 bytes/block (Bonsai ternary)
    (142, DType::Pq2_0), // Prism ML GGML_TYPE_PQ2_0: 128 elems, 34 bytes/block
    (143, DType::Ptq1_0), // Prism ML GGML_TYPE_PTQ1_0: 128 elems, 28 bytes/block
    (144, DType::Pq1_0), // Prism ML GGML_TYPE_PQ1_0: 64 elems, 10 bytes/block
    (36, DType::I2S), // GGML_TYPE_I2_S (microsoft/BitNet): ternary 2bpw + per-tensor f32 scale
];

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn ggml_type_to_dtype(name: &str, t: u32) -> Result<DType> {
    GGML_TYPES
        .iter()
        .find(|&&(id, _)| id == t)
        .map(|&(_, dtype)| dtype)
        .ok_or_else(|| Error::unsupported(format!("GGUF: tensor '{name}' uses ggml type {t}")))
}

/// The ggml type id a tensor of `dtype` is stored under, or `None` for a dtype GGUF has no id for.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn ggml_type_of(dtype: DType) -> Option<u32> {
    GGML_TYPES
        .iter()
        .find(|&&(_, d)| d == dtype)
        .map(|&(id, _)| id)
}

/// Returns `(elements_per_block, bytes_per_block)` for the GGUF block layout.
///
/// Thin re-export of [`infr_core::decode_spec::block_layout`], the single source of truth for block
/// geometry (sizes from llama.cpp `ggml/src/ggml.c` `type_traits[]` `.blck_size` / `.type_size`;
/// each arm's defining formula is cross-checked there by `block_bytes_match_the_ggml_formulas`).
/// GGUF dim order: `ne[0]` is the fastest-varying axis (innermost / columns).
/// Public so placement code (dense layer streaming) can align streamed slot strides to whole
/// quant blocks — a slot base that isn't a whole number of blocks breaks the kernels'
/// element-offset weight addressing.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn block_layout(dtype: DType) -> (usize, usize) {
    infr_core::decode_spec::block_layout(dtype)
}

/// Elements of a tensor of `shape`, or `None` when the shape is too large to work with: its
/// nonzero dimensions multiply past `usize`, or, beside a zero dimension, past what `usize` holds
/// as f32 bytes. Every dtype is widened to f32 somewhere.
///
/// A zero dimension makes the tensor empty, but it does not excuse the others: a reader that
/// multiplies a part of the shape, or the whole of it in another order, never meets the zero and
/// would overflow. Without one the elements are in the file, so the byte counts and the file's
/// length bound them. Size every shape read from a file with this.
pub fn checked_numel(shape: &[usize]) -> Option<usize> {
    let nonzero = shape
        .iter()
        .filter(|&&d| d != 0)
        .try_fold(1usize, |n, &d| n.checked_mul(d))?;
    if shape.contains(&0) {
        nonzero.checked_mul(size_of::<f32>())?;
        return Some(0);
    }
    Some(nonzero)
}

/// Bytes for `numel` elements of `dtype`, ROUNDED UP to a whole number of blocks.
///
/// `numel` is required to be a whole number of blocks — every real caller either owns a whole
/// tensor (validated at load, see [`Gguf::open`](crate::Gguf::open)'s `block_elems` check) or
/// deliberately sizes a block-aligned PREFIX. The rounding is what happens if that precondition is
/// ever broken, and the direction matters: plain `(numel / be) * bb` TRUNCATES, so a numel one
/// element short of a block boundary silently reports a SHORT byte count — for `Q4_K` with `numel =
/// 100` it reports ZERO — and every bounds check downstream (`resolve` against the file size, a
/// `&b[..pb]` prefix slice) then passes trivially while dequant/upload code works from a slice that
/// doesn't cover the data it is about to address. Rounding up can only ever produce a range that is
/// too LARGE, which the same bounds checks catch loudly instead. `debug_assert` states the contract
/// so a new caller that breaks it trips in tests rather than inheriting the rounding.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn checked_tensor_nbytes(dtype: DType, numel: usize) -> Option<usize> {
    // i2_s stores `numel/4` bytes of 2-bit ternary codes followed by ONE per-tensor f32 scale (see
    // `DType::I2S`). The scale is part of the tensor's data region (in the file the tensor
    // occupies more, see `i2s_stored_nbytes`, but the readable tensor bytes end after the scale).
    // Size the slice to include it so `dequant_block` can read the scale from the tail. An empty
    // tensor stores nothing, scale included, so it reads nothing.
    if dtype == DType::I2S {
        if numel == 0 {
            return Some(0);
        }
        debug_assert!(
            numel.is_multiple_of(4),
            "i2_s packs 4 ternary codes per byte; numel {numel} is not a multiple of 4"
        );
        return numel.div_ceil(4).checked_add(4);
    }
    // EXL3 trellis tiles are not a per-row block format and have no byte count per element count
    // (it depends on the bit width): a tensor of it is sized by its safetensors header.
    if dtype == DType::Exl3 {
        return None;
    }
    let (be, bb) = block_layout(dtype);
    debug_assert!(
        numel.is_multiple_of(be),
        "{dtype:?} blocks hold {be} elements; numel {numel} is not a whole number of blocks"
    );
    numel.div_ceil(be).checked_mul(bb)
}

/// [`checked_tensor_nbytes`] for a tensor known to have a byte count.
///
/// # Panics
/// When it has none: the count overflows `usize`, or `dtype` is EXL3, which has no per-row block
/// size. `numel` must be whole blocks: a build with debug assertions panics otherwise, and one
/// without them rounds up to the next block.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn tensor_nbytes(dtype: DType, numel: usize) -> usize {
    checked_tensor_nbytes(dtype, numel).unwrap_or_else(|| {
        panic!("{dtype:?} tensor of {numel} elements has no byte count (overflow, or EXL3, which has no per-row block size)")
    })
}

/// Bytes occupied by `numel` elements of `dtype` in its GGUF block layout (`numel` must be a whole
/// number of blocks). Public helper so backends can size a block-aligned prefix (e.g. a quantized
/// KV cache: dequant only the first `kv_len` rows).
///
/// This is the second entry point into `tensor_nbytes` — the first being tensor sizing in
/// [`Gguf::open`](crate::Gguf::open), which REJECTS a misaligned `numel` outright. This one cannot:
/// its callers pass a prefix length they computed themselves, so there is no tensor name to name
/// and no `Result` in the signatures of the CPU kernels that call it (`kvquant::quantize_row`, the
/// KV dequant prefix in `infr-cpu`, the seam runner's per-row weight stride). Making it fallible
/// would push a `Result` into those hot loops for a condition their own callers already guarantee —
/// the block-quant KV path is gated on `kv_row_align_ok`, and a weight row is `n_embd` elements
/// wide. The contract is instead enforced by `tensor_nbytes`'s `debug_assert` plus its round-UP
/// behaviour, so a violation is a loud test failure or an out-of-range slice panic, never a
/// silently short buffer.
///
/// # Panics
/// When there is no byte count: it overflows `usize`, or `dtype` is EXL3, which has no per-row
/// block size. `numel` must be whole blocks: a build with debug assertions panics otherwise, and
/// one without them rounds up to the next block.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn nbytes(dtype: DType, numel: usize) -> usize {
    tensor_nbytes(dtype, numel)
}

/// `(elements_per_block, bytes_per_block)` of the legacy Prism ML Q2_0 layout: group-128 blocks,
/// byte-identical to [`DType::Pq2_0`] (ggml type id 142), that older Bonsai `*-Q2_0.gguf` files
/// store under type id 42 — the id of the group-64 [`DType::Q2_0`].
const LEGACY_Q2_0_BLOCK: (usize, usize) = infr_core::decode_spec::block_layout(DType::Pq2_0);

/// Appended to a layout error that the legacy Q2_0 layout explains exactly.
const LEGACY_Q2_0_HINT: &str = "; this matches the legacy Prism ML Q2_0 layout (group-128 \
    blocks, the PQ2_0 layout, stored under ggml type id 42), but type id 42 is the group-64 Q2_0 \
    format: use the model's group-64 `*-Q2_0_g64.gguf` file or its `*-PQ2_0.gguf` file (the \
    same group-128 blocks under type id 142), both of which this build loads";

/// Bytes an i2_s tensor of `numel` elements occupies in the file: its packed codes plus a 32-byte
/// tail, of which infr reads only the leading f32 scale. BitNet's ggml sizes it so
/// (`ggml_nbytes`: `nbytes / 4 + 32` for `GGML_TYPE_I2_S`, in the llama.cpp that microsoft/BitNet
/// pins as `3rdparty/llama.cpp`), and its gguf.cpp places the next tensor by that size. An empty
/// tensor occupies nothing, as `ggml_nbytes` returns 0 for any tensor with an empty dimension.
fn i2s_stored_nbytes(numel: usize) -> Option<usize> {
    if numel == 0 {
        return Some(0);
    }
    (numel / 4).checked_add(32)
}

/// Refuse a file whose tensor offsets do not match the sizes computed from their shapes and
/// types.
///
/// The rule is gguf.cpp's (`gguf_init_from_file_impl`): tensors are stored in header order, each
/// starting where the one listed before it ends, padded up to `alignment`, the first at offset 0.
/// gguf.cpp refuses anything else, so a file it accepts passes here wherever infr sizes each type
/// as ggml does. Without the check a tensor whose type infr sizes differently from the producer
/// (see [`LEGACY_Q2_0_BLOCK`]) loads and decodes its neighbours' bytes without any error. As in
/// the Prism fork's gguf.cpp, a mismatch that the legacy group-128 Q2_0 layout explains exactly
/// is named, with the file to use instead.
///
/// Each tensor must also end inside the file (`file_len` bytes, data region at
/// `data_region_start`), as llama.cpp's model loader requires, so a truncated file fails here. A
/// legacy file whose Q2_0 tensors come last fails this way rather than on an offset, and gets the
/// same hint when the file ends exactly where the legacy layout does.
pub fn check_tensor_layout(
    tensors: &[TensorInfo],
    alignment: usize,
    data_region_start: usize,
    file_len: usize,
) -> Result<()> {
    let overflow =
        |name: &str| Error::malformed(format!("GGUF: tensor '{name}' size overflows u64"));
    let pad = |n: u64| n.checked_next_multiple_of(alignment as u64);
    // Where the next tensor starts: as sized here, and as sized if every Q2_0 tensor so far were
    // in the legacy layout.
    let mut expected: u64 = 0;
    let mut legacy_expected: u64 = 0;
    let mut has_q2_0 = false;
    for t in tensors {
        if t.offset != expected {
            let mut msg = format!(
                "GGUF: tensor '{}' has offset {}, expected {expected} (each tensor must start \
                 where the one listed before it ends, padded to the {alignment}-byte alignment)",
                t.name, t.offset
            );
            if has_q2_0 && t.offset == legacy_expected {
                msg.push_str(LEGACY_Q2_0_HINT);
                return Err(Error::unsupported(msg));
            }
            return Err(Error::malformed(msg));
        }
        let numel = checked_numel(&t.shape).ok_or_else(|| overflow(&t.name))?;
        let stored = if t.dtype == DType::I2S {
            i2s_stored_nbytes(numel).ok_or_else(|| overflow(&t.name))?
        } else {
            t.nbytes
        };
        let padded = pad(stored as u64).ok_or_else(|| overflow(&t.name))?;
        // A Q2_0 row that is not whole group-128 blocks keeps its group-64 size, as in the fork:
        // the legacy layout cannot hold such a row. With whole blocks per row, the legacy size is
        // whole blocks of the tensor's elements.
        let (be, bb) = LEGACY_Q2_0_BLOCK;
        let ne0 = t.shape.first().copied().unwrap_or(1);
        has_q2_0 |= t.dtype == DType::Q2_0;
        let legacy_padded = if t.dtype == DType::Q2_0 && ne0.is_multiple_of(be) {
            (numel / be)
                .checked_mul(bb)
                .and_then(|n| pad(n as u64))
                .ok_or_else(|| overflow(&t.name))?
        } else {
            padded
        };

        let end = (data_region_start as u64)
            .checked_add(t.offset)
            .and_then(|s| s.checked_add(stored as u64))
            .ok_or_else(|| overflow(&t.name))?;
        if end > file_len as u64 {
            let mut msg = format!(
                "GGUF: tensor '{}' ends at byte {end}, past the end of the file ({file_len} \
                 bytes); the file is truncated or corrupt",
                t.name
            );
            let legacy_end = (data_region_start as u64)
                .checked_add(legacy_expected)
                .and_then(|s| s.checked_add(legacy_padded));
            if has_q2_0 && legacy_end == Some(file_len as u64) {
                msg.push_str(LEGACY_Q2_0_HINT);
                return Err(Error::unsupported(msg));
            }
            return Err(Error::malformed(msg));
        }

        expected = expected
            .checked_add(padded)
            .ok_or_else(|| overflow(&t.name))?;
        legacy_expected = legacy_expected
            .checked_add(legacy_padded)
            .ok_or_else(|| overflow(&t.name))?;
    }
    Ok(())
}
