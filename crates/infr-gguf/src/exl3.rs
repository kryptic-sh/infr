//! Host dequantization of EXL3 (ExLlamaV3) trellis weights: the ring bitstream of a 16x16 tile,
//! the 3inst codebook, the tile element order, the rotated weight `W_hat`, and the full weight
//! `diag(suh) · H · W_hat · H · diag(svh)`.
//!
//! Transcribed from ExLlamaV3's NumPy reference, `tests/testlib/trellis.py`
//! (<https://github.com/turboderp-org/exllamav3>, pinned in
//! docs/testing/reference-implementations.md), which its own kernel tests use as the oracle for
//! `exllamav3_ext/quant/reconstruct.cu`, `exl3_dq.cuh` and `codebook.cuh`. ExLlamaV3's licence,
//! which asks for this notice where its code lands, is:
//!
//! ```text
//! MIT License
//!
//! Copyright (c) 2025 Turboderp
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all
//! copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.
//! ```
//!
//! Only integer bit widths and the 3inst codebook are decoded, which is what the reader accepts
//! (`hf/exl3.rs`). A matrix is `[in_features, out_features]` row-major, the orientation of
//! ExLlamaV3's `y = x @ W`, so `suh` scales the input side (rows) and `svh` the output side
//! (columns).

use crate::{Error, Result};
use half::f16;
use infr_core::graph::hadamard_block;

/// A trellis tile is 16x16 weights.
pub const TILE: usize = 16;
/// Weights, and so ring positions, per tile.
pub const TILE_ELEMS: usize = TILE * TILE;
/// The Hadamard rotation works on blocks of 128 along each axis.
pub const HADAMARD_BLOCK: usize = 128;
/// The integer bit widths ExLlamaV3 packs.
pub const BITS: std::ops::RangeInclusive<usize> = 1..=8;
/// Width in bits of one codeword (a ring window).
const WINDOW_BITS: usize = 16;
/// `u16`s of a packed tile per bit of width: the ring holds `256 * K` bits.
const TILE_WORDS_PER_BIT: usize = TILE_ELEMS / 16;

/// 3inst: the index's affine hash, then masked and xored into two fp16 bit patterns whose sum is
/// the value (`decode` in trellis.py).
const INST3_MUL: u32 = 89_226_354;
const INST3_ADD: u32 = 64_248_484;
const INST3_MASK: u32 = 0x8FFF_8FFF;
const INST3_XOR: u32 = 0x3B60_3B60;

/// The row-major tile element held by ring position `i` (the tensor-core fragment order).
pub const TILE_PERM: [usize; TILE_ELEMS] = tile_perm();

/// `tile_perm` of trellis.py.
const fn tile_perm() -> [usize; TILE_ELEMS] {
    let mut perm = [0; TILE_ELEMS];
    let mut t = 0;
    while t < 32 {
        let mut j = 0;
        while j < 8 {
            let r = (t % 4) * 2 + (j & 1) + if j & 2 != 0 { 8 } else { 0 };
            let c = t / 4 + if j & 4 != 0 { 8 } else { 0 };
            perm[t * 8 + j] = r * TILE + c;
            j += 1;
        }
        t += 1;
    }
    perm
}

/// The `u16`s of one packed tile at `bits` per weight.
pub const fn tile_words(bits: usize) -> usize {
    TILE_WORDS_PER_BIT * bits
}

/// The 16-bit windows of one packed tile, in ring order (`unpack` of trellis.py).
///
/// The tile is a ring of `256 * bits` bits, ring bit 0 the MSB of the first 32-bit word, each word
/// stored as two little-endian `u16`s, low half first. Position `i` advances the ring by `bits`
/// and its window is the 16 ring bits ending there, MSB first, wrapping past the end: the top
/// `16 - bits` bits repeat the previous window's low bits (tail-biting).
fn unpack_tile(tile: &[u16], bits: usize) -> [u16; TILE_ELEMS] {
    assert!(BITS.contains(&bits), "EXL3 bit width {bits} is not 1..=8");
    assert_eq!(tile.len(), tile_words(bits), "a tile is 16 * K u16s");
    let ring = TILE_ELEMS * bits;
    let mut words = [0u32; tile_words(*BITS.end()) / 2];
    let words = &mut words[..tile.len() / 2];
    for (w, p) in words.iter_mut().zip(tile.as_chunks::<2>().0.iter()) {
        *w = u32::from(p[0]) | u32::from(p[1]) << 16;
    }
    let mut out = [0u16; TILE_ELEMS];
    for (i, o) in out.iter_mut().enumerate() {
        // The window starts 16 bits before the position's end, wrapping: `ring` is a multiple of
        // 32, so adding it keeps the offset unsigned.
        let start = ((i + 1) * bits + ring - WINDOW_BITS) % ring;
        let (word, off) = (start / 32, start % 32);
        let pair = u64::from(words[word]) << 32 | u64::from(words[(word + 1) % words.len()]);
        *o = (pair >> (64 - WINDOW_BITS - off)) as u16;
    }
    out
}

/// The fp16 value of a 3inst codeword (`decode(.., "3inst")` of trellis.py; `codebook.cuh`'s
/// `__hadd` of the two halves).
pub fn codebook_3inst(idx: u16) -> f16 {
    let x = u32::from(idx)
        .wrapping_mul(INST3_MUL)
        .wrapping_add(INST3_ADD);
    let x = (x & INST3_MASK) ^ INST3_XOR;
    let lo = f16::from_bits(x as u16);
    let hi = f16::from_bits((x >> 16) as u16);
    // The sum of two fp16 values can need more bits than f32 holds, so it is formed in f64 and
    // rounded to fp16 once, as the single `__hadd` does.
    f16::from_f64(lo.to_f64() + hi.to_f64())
}

/// The geometry checks shared by the entry points; returns the tile grid `(in / 16, out / 16)`.
fn check_geometry(
    trellis: &[u8],
    in_features: usize,
    out_features: usize,
    bits: usize,
    multiple: usize,
) -> Result<(usize, usize)> {
    if !BITS.contains(&bits) {
        return Err(Error::malformed(format!(
            "EXL3 bit width {bits} is not an integer in 1..=8"
        )));
    }
    if in_features == 0
        || out_features == 0
        || !in_features.is_multiple_of(multiple)
        || !out_features.is_multiple_of(multiple)
    {
        return Err(Error::malformed(format!(
            "EXL3 weight [{in_features}, {out_features}] is not a non-empty multiple of {multiple} on each side"
        )));
    }
    let (tk, tn) = (in_features / TILE, out_features / TILE);
    let too_big = || {
        Error::malformed(format!(
            "EXL3 weight [{in_features}, {out_features}] at {bits} bits overflows usize"
        ))
    };
    in_features.checked_mul(out_features).ok_or_else(too_big)?;
    let want = tk
        .checked_mul(tn)
        .and_then(|t| t.checked_mul(tile_words(bits) * 2))
        .ok_or_else(too_big)?;
    if trellis.len() != want {
        return Err(Error::malformed(format!(
            "EXL3 trellis of [{in_features}, {out_features}] at {bits} bits is {want} bytes, got {}",
            trellis.len()
        )));
    }
    Ok((tk, tn))
}

/// The rotated weight `W_hat`, `[in_features, out_features]` row-major fp16: every tile's windows
/// through the 3inst codebook, placed by [`TILE_PERM`] (`dequant_rotated` of trellis.py). No
/// Hadamard and no scale; bit-exact with ExLlamaV3's `reconstruct`.
///
/// `trellis` is the stored int16 tensor's little-endian bytes, `[in / 16, out / 16, 16 * bits]`.
///
/// # Errors
/// [`Error::Malformed`] for a bit width outside [`BITS`], and for dimensions or a length that do
/// not fit it.
pub fn dequant_exl3_rotated(
    trellis: &[u8],
    in_features: usize,
    out_features: usize,
    bits: usize,
) -> Result<Vec<f16>> {
    let (_, tn) = check_geometry(trellis, in_features, out_features, bits, TILE)?;
    let words = tile_words(bits);
    let mut out = vec![f16::ZERO; in_features * out_features];
    let mut tile = [0u16; tile_words(*BITS.end())];
    for (t, bytes) in trellis.chunks_exact(words * 2).enumerate() {
        for (w, b) in tile.iter_mut().zip(bytes.as_chunks::<2>().0.iter()) {
            *w = u16::from_le_bytes(*b);
        }
        let windows = unpack_tile(&tile[..words], bits);
        let (kt, nt) = (t / tn, t % tn);
        for (&window, &elem) in windows.iter().zip(&TILE_PERM) {
            let (r, c) = (elem / TILE, elem % TILE);
            out[(kt * TILE + r) * out_features + nt * TILE + c] = codebook_3inst(window);
        }
    }
    Ok(out)
}

/// The full weight `W = diag(suh) · H · W_hat · H · diag(svh)`, `[in_features, out_features]`
/// row-major f32, with `H` the 128x128 Sylvester Hadamard over `sqrt(128)`, applied to each block
/// of 128 rows on the left and of 128 columns on the right (`dequant` of trellis.py; the
/// reference model is `y = x @ W`). `suh` and `svh` are the stored fp16 vectors' little-endian
/// bytes, `in_features` and `out_features` values.
///
/// The two `1/sqrt(128)` factors multiply to exactly `1/128`, so the butterflies stay unnormalized
/// (`H±`, [`hadamard_block`], the form `Op::Hadamard` computes) and the normalization is one exact
/// power-of-two scale at the end, folded into the scale vectors' product.
///
/// # Errors
/// As [`dequant_exl3_rotated`], and [`Error::Malformed`] for a scale vector of the wrong length.
pub fn dequant_exl3(
    trellis: &[u8],
    suh: &[u8],
    svh: &[u8],
    in_features: usize,
    out_features: usize,
    bits: usize,
) -> Result<Vec<f32>> {
    check_geometry(trellis, in_features, out_features, bits, HADAMARD_BLOCK)?;
    for (what, bytes, len) in [("suh", suh, in_features), ("svh", svh, out_features)] {
        if bytes.len() != len * 2 {
            return Err(Error::malformed(format!(
                "EXL3 {what} must hold {len} fp16 values, got {} bytes",
                bytes.len()
            )));
        }
    }
    let half_vec = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect()
    };
    let (suh, svh) = (half_vec(suh), half_vec(svh));
    let mut w: Vec<f32> = dequant_exl3_rotated(trellis, in_features, out_features, bits)?
        .into_iter()
        .map(f16::to_f32)
        .collect();
    // Left: the rows of each block of 128 mix, one column at a time.
    let mut col = [0f32; HADAMARD_BLOCK];
    for rows in w.chunks_exact_mut(HADAMARD_BLOCK * out_features) {
        for c in 0..out_features {
            for (r, v) in col.iter_mut().enumerate() {
                *v = rows[r * out_features + c];
            }
            hadamard_block(&mut col);
            for (r, v) in col.iter().enumerate() {
                rows[r * out_features + c] = *v;
            }
        }
    }
    // Right: the columns of each block of 128 mix within a row, then the scales.
    // 1/sqrt(128) per side, squared.
    const NORM: f32 = 1.0 / HADAMARD_BLOCK as f32;
    for (row, &u) in w.chunks_exact_mut(out_features).zip(&suh) {
        row.as_chunks_mut::<HADAMARD_BLOCK>()
            .0
            .iter_mut()
            .for_each(|b| hadamard_block(b));
        for (v, &s) in row.iter_mut().zip(&svh) {
            *v = *v * NORM * u * s;
        }
    }
    Ok(w)
}

#[cfg(test)]
#[path = "exl3/exl3_tests.rs"]
mod tests;
