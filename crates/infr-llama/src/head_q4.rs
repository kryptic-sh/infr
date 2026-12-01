//! `INFR_HEAD_Q4` (on by default on Android, opt-in elsewhere): upload a TIED `Q8_0`
//! `token_embd.weight` as `Q4_0`.
//!
//! The tied table is the output projection (one matvec over the whole table per generated token,
//! memory-bandwidth bound) and the input embedding gather table. Re-quantized on the host at load,
//! it is half the bytes: the per-token projection reads half as much and the `Q8_0` table is never
//! uploaded. The logits change slightly (4-bit head instead of 8-bit); that is the trade.
//!
//! The switch is read here and nowhere else. Three places ask this module: the runner's weight
//! load (which substitutes the bytes and the dtype), the runner's embedding-gather gate (which
//! must test the dtype that is uploaded), and the weight accounting (which must price the bytes
//! that are uploaded).
//!
//! The quantizer itself is not written here: it is [`infr_cpu::kvquant::quantize_row`], this
//! repository's port of ggml's reference `quantize_row_q4_0_ref` (llama.cpp, MIT license,
//! `ggml/src/ggml-quants.c`). This module adds the `Q8_0` block decode in front of it
//! (`dequantize_row_q8_0` in the same file: `x = d * q`).

use anyhow::{anyhow, Result};
use infr_core::{DType, TensorInfo};
use rayon::prelude::*;

/// The one tensor the switch rewrites.
const TABLE: &str = "token_embd.weight";
/// Elements in a block, in both formats.
const BLOCK_ELEMS: usize = 32;
/// `Q8_0` block: an f16 scale and 32 int8.
const Q8_BLOCK_BYTES: usize = 34;
/// `Q4_0` block: an f16 scale and 32 nibbles.
const Q4_BLOCK_BYTES: usize = 18;
/// Blocks one parallel task converts (about 140 KiB read, 72 KiB written).
const BLOCKS_PER_TASK: usize = 4096;

/// On by default on Android only: on the Adreno 830 the Q8_0 head of Gemma 4 26B-A4B took
/// 12.7 ms of GPU per generated token, all of it on the token's critical path (the end-of-token
/// wait fell 6 to 9 ms with the Q4_0 head, same tokens). Elsewhere it stays opt-in, so the
/// parity tests and the desktop backends keep the file's head.
const ON_BY_DEFAULT: bool = cfg!(target_os = "android");

/// Whether the switch is on: `INFR_HEAD_Q4=1` turns it on, `INFR_HEAD_Q4=0` off, and without the
/// variable [`ON_BY_DEFAULT`] decides. Read once: the upload, the graph and the accounting of a
/// process must all see the same answer.
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("INFR_HEAD_Q4") {
        Ok(v) => v == "1",
        Err(_) => ON_BY_DEFAULT,
    })
}

/// The table to re-quantize among `tensors`, were the switch on: `token_embd.weight` when it is
/// the TIED output projection (the file has no `output.weight`), stored as `Q8_0`, with rows of a
/// whole number of blocks (GGUF shape `[n_embd, vocab]` is `vocab` rows of `n_embd` values, so a
/// block never straddles two tokens) and exactly the bytes that shape takes.
fn eligible(tensors: &[TensorInfo]) -> Option<&TensorInfo> {
    if tensors.iter().any(|t| t.name == "output.weight") {
        return None;
    }
    let t = tensors.iter().find(|t| t.name == TABLE)?;
    let numel: usize = t.shape.iter().product();
    let whole_blocks = t.shape.first().is_some_and(|n| n % BLOCK_ELEMS == 0);
    (t.dtype == DType::Q8_0 && whole_blocks && t.nbytes == numel / BLOCK_ELEMS * Q8_BLOCK_BYTES)
        .then_some(t)
}

/// The table this process uploads as `Q4_0`, if any.
pub(crate) fn target(tensors: &[TensorInfo]) -> Option<&TensorInfo> {
    if enabled() {
        eligible(tensors)
    } else {
        None
    }
}

/// The dtype and byte length `t` is uploaded as, given the table [`target`] picked: `Q4_0` and its
/// length for that table, the file's own for every other tensor.
fn upload_form_given(picked: Option<&TensorInfo>, t: &TensorInfo) -> (DType, usize) {
    match picked {
        Some(p) if p.name == t.name => (DType::Q4_0, q4_0_nbytes(t.nbytes)),
        _ => (t.dtype, t.nbytes),
    }
}

/// The dtype and byte length `t` (one of `tensors`) is uploaded as.
pub(crate) fn upload_form(tensors: &[TensorInfo], t: &TensorInfo) -> (DType, usize) {
    upload_form_given(target(tensors), t)
}

/// Bytes of the `Q4_0` form of `q8_nbytes` bytes of `Q8_0` blocks.
fn q4_0_nbytes(q8_nbytes: usize) -> usize {
    q8_nbytes / Q8_BLOCK_BYTES * Q4_BLOCK_BYTES
}

/// Re-quantize `Q8_0` blocks to `Q4_0`, block for block: each block's 32 values are decoded
/// (`d * q`) and handed to the reference quantizer, which picks `d = max / -8` from the value of
/// greatest magnitude and stores `min(15, trunc(x / d + 8.5))`, elements 0..16 in the low nibbles
/// and 16..32 in the high ones.
///
/// Both formats hold 32 values a block, so block `b` of the output covers the same values as block
/// `b` of the input and the row layout is unchanged. Nothing wider than one block is ever held as
/// f32: the only allocation is the output.
///
/// Error of one value against its `Q8_0` decode, as a fraction of the block's greatest magnitude:
/// at most 1/16, except for a value of the OPPOSITE sign to the greatest one and within 1/16 of
/// it, which has no code (the grid is `-8..=7` steps) and lands up to 1/8 away.
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub(crate) fn requantize_q8_0_to_q4_0(q8: &[u8]) -> Result<Vec<u8>> {
    if !q8.len().is_multiple_of(Q8_BLOCK_BYTES) {
        return Err(anyhow!(
            "{TABLE}: {} bytes is not a whole number of Q8_0 blocks",
            q8.len()
        ));
    }
    let mut q4 = vec![0u8; q4_0_nbytes(q8.len())];
    q4.par_chunks_mut(BLOCKS_PER_TASK * Q4_BLOCK_BYTES)
        .zip(q8.par_chunks(BLOCKS_PER_TASK * Q8_BLOCK_BYTES))
        .for_each(|(dst, src)| {
            let mut x = [0f32; BLOCK_ELEMS];
            for (out, blk) in dst
                .chunks_exact_mut(Q4_BLOCK_BYTES)
                .zip(src.chunks_exact(Q8_BLOCK_BYTES))
            {
                let d = infr_gguf::dequant::rdf16(blk);
                for (v, &q) in x.iter_mut().zip(&blk[2..]) {
                    *v = d * f32::from(q as i8);
                }
                infr_cpu::kvquant::quantize_row(DType::Q4_0, &x, out);
            }
        });
    Ok(q4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use infr_gguf::dequant::dequant_block;

    /// Deterministic values in `[-1, 1)`.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        }
    }

    fn q8_block(d: f32, q: &[i8; 32]) -> Vec<u8> {
        let mut b = f16::from_f32(d).to_le_bytes().to_vec();
        b.extend(q.iter().map(|&v| v as u8));
        b
    }

    fn random_q8(blocks: usize, seed: u64) -> Vec<u8> {
        let mut r = Lcg(seed);
        let mut out = Vec::with_capacity(blocks * Q8_BLOCK_BYTES);
        for _ in 0..blocks {
            let d = 0.001 + (r.next() + 1.0) * 0.01;
            let mut q = [0i8; 32];
            for v in &mut q {
                *v = (r.next() * 127.0) as i8;
            }
            out.extend(q8_block(d, &q));
        }
        out
    }

    /// `quantize_row_q4_0_ref`, written out from ggml-quants.c independently of the quantizer the
    /// module calls.
    fn reference_q4_0(x: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for blk in x.chunks_exact(32) {
            let (mut amax, mut max) = (0f32, 0f32);
            for &v in blk {
                if amax < v.abs() {
                    amax = v.abs();
                    max = v;
                }
            }
            let d = max / -8.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend(f16::from_f32(d).to_le_bytes());
            for j in 0..16 {
                let lo = ((blk[j] * id + 8.5) as i8).min(15) as u8;
                let hi = ((blk[16 + j] * id + 8.5) as i8).min(15) as u8;
                out.push(lo | (hi << 4));
            }
        }
        out
    }

    fn dq(dt: DType, bytes: &[u8]) -> Vec<f32> {
        dequant_block(dt, bytes).unwrap()
    }

    /// (a) The bytes are the reference quantizer's over the Q8_0 decode, on random blocks (more
    /// than one parallel task, with a short last one) and on the edge blocks.
    #[test]
    fn matches_the_scalar_reference() {
        let mut q8 = random_q8(2 * BLOCKS_PER_TASK + 37, 1);
        // All zero, with a zero and with a non-zero scale.
        q8.extend(q8_block(0.0, &[5; 32]));
        q8.extend(q8_block(0.5, &[0; 32]));
        // Greatest magnitude negative; then positive with an equal negative one after it.
        let mut neg = [3i8; 32];
        neg[7] = -100;
        q8.extend(q8_block(0.02, &neg));
        let mut both = [1i8; 32];
        both[2] = 90;
        both[20] = -90;
        q8.extend(q8_block(0.02, &both));
        // The int8 extreme.
        let mut low = [0i8; 32];
        low[31] = -128;
        q8.extend(q8_block(0.25, &low));

        let got = requantize_q8_0_to_q4_0(&q8).unwrap();
        assert_eq!(got, reference_q4_0(&dq(DType::Q8_0, &q8)));
    }

    /// (a) Values already on a Q4_0 grid survive exactly: with `d = 0.5` and the greatest
    /// magnitude at `-8` steps, every code `0..=15` comes back as the value it went in as.
    #[test]
    fn grid_values_round_trip_exactly() {
        let mut q = [0i8; 32];
        for (j, v) in q.iter_mut().enumerate() {
            *v = (j % 16) as i8 - 8; // -8..=7, in both halves of the block
        }
        let q8 = q8_block(0.5, &q);
        let q4 = requantize_q8_0_to_q4_0(&q8).unwrap();
        assert_eq!(f16::from_le_bytes([q4[0], q4[1]]).to_f32(), 0.5);
        // Low nibbles hold elements 0..16, high nibbles 16..32.
        for j in 0..16 {
            assert_eq!(q4[2 + j] & 0x0F, j as u8, "low nibble {j}");
            assert_eq!(q4[2 + j] >> 4, j as u8, "high nibble {j}");
        }
        assert_eq!(dq(DType::Q4_0, &q4), dq(DType::Q8_0, &q8));
    }

    /// An all-zero block decodes to zeros.
    #[test]
    fn zero_block_stays_zero() {
        let q4 = requantize_q8_0_to_q4_0(&q8_block(0.5, &[0; 32])).unwrap();
        assert!(dq(DType::Q4_0, &q4).iter().all(|&v| v == 0.0));
    }

    /// (b) Against the Q8_0 decode, relative to the block's greatest magnitude: within 1/16 for
    /// every value that has a code, within 1/8 for the ones past the top of the grid (opposite
    /// sign to the greatest value, within 1/16 of it). `EPS` covers the scale's f16 rounding.
    #[test]
    fn error_is_bounded_by_the_block_maximum() {
        const EPS: f32 = 2e-3;
        let q8 = random_q8(20_000, 2);
        let (a, b) = (
            dq(DType::Q8_0, &q8),
            dq(DType::Q4_0, &requantize_q8_0_to_q4_0(&q8).unwrap()),
        );
        let (mut past_grid, mut worst, mut worst_past) = (0usize, 0f32, 0f32);
        for (xa, xb) in a.chunks_exact(32).zip(b.chunks_exact(32)) {
            let (mut amax, mut max) = (0f32, 0f32);
            for &v in xa {
                if amax < v.abs() {
                    amax = v.abs();
                    max = v;
                }
            }
            for (&va, &vb) in xa.iter().zip(xb) {
                let err = (va - vb).abs() / amax;
                // Steps from the greatest value's side: the grid ends at 7.5 of them.
                if va / (max / -8.0) > 7.5 {
                    past_grid += 1;
                    worst_past = worst_past.max(err);
                    assert!(err <= 1.0 / 8.0 + EPS, "past the grid: {err}");
                } else {
                    worst = worst.max(err);
                    assert!(err <= 1.0 / 16.0 + EPS, "on the grid: {err}");
                }
            }
        }
        println!(
            "worst error / block max: {worst:.4} on the grid, {worst_past:.4} past it \
             ({past_grid} of {} values past it)",
            a.len()
        );
        assert!(past_grid > 0, "the data never reached past the grid");
    }

    /// (c) Rows of 2816 values are 88 blocks of 18 bytes; a ragged input is refused.
    #[test]
    fn output_is_88_blocks_of_18_bytes_a_row() {
        let rows = 7;
        let q8 = random_q8(rows * (2816 / 32), 3);
        assert_eq!(q8.len(), infr_gguf::nbytes(DType::Q8_0, rows * 2816));
        let q4 = requantize_q8_0_to_q4_0(&q8).unwrap();
        assert_eq!(q4.len(), rows * 88 * 18);
        assert_eq!(q4.len(), infr_gguf::nbytes(DType::Q4_0, rows * 2816));
        assert!(requantize_q8_0_to_q4_0(&q8[..q8.len() - 1]).is_err());
    }

    fn info(name: &str, shape: Vec<usize>, dtype: DType) -> TensorInfo {
        let numel: usize = shape.iter().product();
        TensorInfo {
            name: name.into(),
            shape,
            dtype,
            offset: 0,
            nbytes: infr_gguf::nbytes(dtype, numel),
        }
    }

    /// Only a tied Q8_0 table with whole-block rows is picked, and only that tensor's upload form
    /// changes.
    #[test]
    fn only_a_tied_q8_0_table_is_eligible() {
        let table = |dt| info(TABLE, vec![2816, 4], dt);
        let other = info("blk.0.attn_q.weight", vec![2816, 64], DType::Q8_0);

        let tied = [table(DType::Q8_0), other.clone()];
        let picked = eligible(&tied);
        assert_eq!(picked.map(|t| t.name.as_str()), Some(TABLE));
        assert_eq!(
            upload_form_given(picked, &tied[0]),
            (DType::Q4_0, 4 * 88 * 18)
        );
        assert_eq!(
            upload_form_given(picked, &tied[1]),
            (DType::Q8_0, other.nbytes)
        );
        assert_eq!(
            upload_form_given(None, &tied[0]),
            (DType::Q8_0, tied[0].nbytes)
        );

        let untied = [
            table(DType::Q8_0),
            info("output.weight", vec![2816, 4], DType::Q8_0),
        ];
        assert!(eligible(&untied).is_none());
        assert!(eligible(&[table(DType::Q6K)]).is_none());
        assert!(eligible(&[table(DType::Q4_0)]).is_none());
        assert!(eligible(&[other]).is_none());
    }

    /// Conversion time for a full-size table (262144 rows of 2816), on synthetic bytes. Ignored:
    /// it allocates 738 MB + 369 MB. `cargo test ... head_q4 -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn time_a_full_size_table() {
        let blocks = 262_144 * 88;
        let mut q8 = vec![0u8; blocks * Q8_BLOCK_BYTES];
        q8.par_chunks_mut(Q8_BLOCK_BYTES)
            .enumerate()
            .for_each(|(b, blk)| {
                blk[..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                for (j, v) in blk[2..].iter_mut().enumerate() {
                    *v = (b.wrapping_mul(31).wrapping_add(j * 7919) % 251) as u8;
                }
            });
        let t = std::time::Instant::now();
        let q4 = requantize_q8_0_to_q4_0(&q8).unwrap();
        println!(
            "{} -> {} bytes in {:.2?} on {} threads",
            q8.len(),
            q4.len(),
            t.elapsed(),
            rayon::current_num_threads()
        );
        assert_eq!(q4.len(), 262_144 * 88 * 18);
    }
}
