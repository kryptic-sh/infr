//! On-the-fly activation → GGUF-block quantizers for the KV cache (`q4_0`, `q4_1`, `q5_0`, `q5_1`,
//! `iq4_nl`, and Prism's `pq2_0m`). These are the `quantize_row_*_ref` reference formulas from
//! llama.cpp `ggml/src/ggml-quants.c` (block size 32), and for `pq2_0m` from the Bonsai fork's
//! (block size 128). (Weights are pre-quantized on disk so infr only ever *dequantized* before; a
//! quantized KV cache needs to quantize activations each step, like Q8_0.) The read side is the
//! shared [`infr_gguf::dequant::dequant_block`] over the block-aligned prefix, and [`dequant`] for
//! the KV-only `pq2_0m`, which no model file holds.

use half::f16;
use infr_core::decode_spec::block_layout;
use infr_core::tensor::DType;
use infr_gguf::dequant::KVALUES_IQ4NL;

const QK: usize = 32; // the block of every format here but `pq2_0m`

#[inline]
#[cfg_attr(infr_profile, infr_prof::instrument)]
fn h(x: f32) -> [u8; 2] {
    f16::from_f32(x).to_bits().to_le_bytes()
}

/// The least and greatest of `x` (NaNs skipped), by comparisons: among equal values the first
/// wins, so a block whose least value is a zero of both signs stores the same `min` bits on every
/// architecture. (`f32::min`/`max` may return either zero there, and do differ between x86 and
/// AArch64 lowerings; the decoded values would agree, the cache bytes would not.)
fn min_max(x: &[f32]) -> (f32, f32) {
    let (mut min, mut max) = (f32::MAX, f32::MIN);
    for &v in x {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }
    (min, max)
}

/// q4_0 (18 B): `d = max/-8`, `q = clamp(x/d + 8.5, .., 15)`, 4-bit, low/high halves interleaved.
#[cfg_attr(infr_profile, infr_prof::instrument)]
fn q4_0_block(x: &[f32], dst: &mut [u8]) {
    let (mut amax, mut max) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    dst[0..2].copy_from_slice(&h(d));
    for j in 0..QK / 2 {
        let x0 = (x[j] * id + 8.5) as i32 as i8;
        let x1 = (x[j + QK / 2] * id + 8.5) as i32 as i8;
        let (xi0, xi1) = (x0.clamp(0, 15) as u8, x1.clamp(0, 15) as u8);
        dst[2 + j] = xi0 | (xi1 << 4);
    }
}

/// q4_1 (20 B): asymmetric — `d = (max-min)/15`, `q = clamp((x-min)/d + 0.5, 0, 15)`, stores `min`.
#[cfg_attr(infr_profile, infr_prof::instrument)]
fn q4_1_block(x: &[f32], dst: &mut [u8]) {
    let (min, max) = min_max(x);
    let d = (max - min) / 15.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    dst[0..2].copy_from_slice(&h(d));
    dst[2..4].copy_from_slice(&h(min));
    for j in 0..QK / 2 {
        let x0 = ((x[j] - min) * id + 0.5) as i32 as i8;
        let x1 = ((x[j + QK / 2] - min) * id + 0.5) as i32 as i8;
        let (xi0, xi1) = (x0.clamp(0, 15) as u8, x1.clamp(0, 15) as u8);
        dst[4 + j] = xi0 | (xi1 << 4);
    }
}

/// q5_0 (22 B): `d = max/-16`, 5-bit — low nibble in `qs`, 5th bit packed into the `qh` u32.
#[cfg_attr(infr_profile, infr_prof::instrument)]
fn q5_0_block(x: &[f32], dst: &mut [u8]) {
    let (mut amax, mut max) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -16.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    dst[0..2].copy_from_slice(&h(d));
    let mut qh: u32 = 0;
    for j in 0..QK / 2 {
        let xi0 = (((x[j] * id + 16.5) as i32 as i8).clamp(0, 31)) as u8;
        let xi1 = (((x[j + QK / 2] * id + 16.5) as i32 as i8).clamp(0, 31)) as u8;
        dst[6 + j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
        qh |= (((xi0 & 0x10) >> 4) as u32) << j;
        qh |= (((xi1 & 0x10) >> 4) as u32) << (j + QK / 2);
    }
    dst[2..6].copy_from_slice(&qh.to_le_bytes());
}

/// q5_1 (24 B): asymmetric 5-bit — `d = (max-min)/31`, low nibble in `qs`, 5th bit in `qh`, `min`.
#[cfg_attr(infr_profile, infr_prof::instrument)]
fn q5_1_block(x: &[f32], dst: &mut [u8]) {
    let (min, max) = min_max(x);
    let d = (max - min) / 31.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    dst[0..2].copy_from_slice(&h(d));
    dst[2..4].copy_from_slice(&h(min));
    let mut qh: u32 = 0;
    for j in 0..QK / 2 {
        let xi0 = q5_1_code(x[j], min, id);
        let xi1 = q5_1_code(x[j + QK / 2], min, id);
        dst[8 + j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
        qh |= (((xi0 & 0x10) >> 4) as u32) << j;
        qh |= (((xi1 & 0x10) >> 4) as u32) << (j + QK / 2);
    }
    dst[4..8].copy_from_slice(&qh.to_le_bytes());
}

/// One q5_1 element's 5-bit code. `.min(31)` matches the clamp its q4_0/q4_1/q5_0 siblings apply.
/// Unreachable in practice ((x-min)*id ≤ 31, so the +0.5 truncates to ≤ 31), but a stray 32 would
/// otherwise set the 5th bit with a zero low nibble (decoding to 16, not 31). The guard saturates
/// an index in 32..=255 only: the `as u8` cast runs first, so 256 or more has already wrapped.
/// Byte-identical for every real block.
#[inline]
fn q5_1_code(v: f32, min: f32, id: f32) -> u8 {
    (((v - min) * id + 0.5) as i32 as u8).min(31)
}

/// Nearest codebook index (llama.cpp `best_index_int8`, binary search on the sorted values).
#[inline]
#[cfg_attr(infr_profile, infr_prof::instrument)]
fn best_index(val: &[i8; 16], x: f32) -> usize {
    if x <= val[0] as f32 {
        return 0;
    }
    if x >= val[15] as f32 {
        return 15;
    }
    let (mut ml, mut mu) = (0usize, 15usize);
    while mu - ml > 1 {
        let mav = (ml + mu) / 2;
        if x < val[mav] as f32 {
            mu = mav;
        } else {
            ml = mav;
        }
    }
    if (x - val[mu - 1] as f32) < (val[mu] as f32 - x) {
        mu - 1
    } else {
        mu
    }
}

/// iq4_nl (18 B): non-linear 16-entry codebook. `d = max/values[0]`, least-squares refine
/// `d = Σwqx/Σwq²` (w = x², no imatrix → the `ntry=-1` path). Indices packed low/high halves.
#[cfg_attr(infr_profile, infr_prof::instrument)]
fn iq4nl_block(x: &[f32], dst: &mut [u8]) {
    let (mut amax, mut max) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    let mut l = [0u8; QK];
    let mut d = 0f32;
    if amax >= 1e-15 {
        d = max / KVALUES_IQ4NL[0] as f32;
        let id = 1.0 / d;
        let (mut sumqx, mut sumq2) = (0f32, 0f32);
        for j in 0..QK {
            let li = best_index(&KVALUES_IQ4NL, id * x[j]);
            l[j] = li as u8;
            let q = KVALUES_IQ4NL[li] as f32;
            let w = x[j] * x[j];
            sumqx += w * q * x[j];
            sumq2 += w * q * q;
        }
        d = if sumq2 > 0.0 { sumqx / sumq2 } else { 0.0 };
    }
    dst[0..2].copy_from_slice(&h(d));
    for j in 0..QK / 2 {
        dst[2 + j] = l[j] | (l[j + QK / 2] << 4);
    }
}

/// pq2_0m (36 B / 128): asymmetric over the block's whole range — `m = min`, `d = (max-min)/3`,
/// `q = clamp(round((x-min)/d), 0, 3)` rounding half away from zero (`roundf`), four 2-bit codes
/// per byte from the low bits. Prism's `quantize_row_pq2_0m_ref`; like it, the codes divide by the
/// f32 `d`, and only the stored `d` and `m` are f16.
#[cfg_attr(infr_profile, infr_prof::instrument)]
fn pq2_0m_block(x: &[f32], dst: &mut [u8]) {
    let (min, max) = min_max(x);
    let d = (max - min) / 3.0;
    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
    dst[0..2].copy_from_slice(&h(d));
    dst[2..4].copy_from_slice(&h(min));
    let qs = &mut dst[4..];
    qs.fill(0);
    for (j, &v) in x.iter().enumerate() {
        let q = (((v - min) * id).round() as i32).clamp(0, 3) as u8;
        qs[j / 4] |= q << ((j % 4) * 2);
    }
}

/// The first `need` elements of a `pq2_0m` cache `b` as f32: `m + q·d` per element, Prism's
/// `dequantize_row_pq2_0m`. `need` is a whole number of blocks (every KV row is, see the runner's
/// alignment gate).
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub fn dequant(dt: DType, b: &[u8], need: usize) -> Vec<f32> {
    assert_eq!(dt, DType::Pq2_0m, "kvquant::dequant reads only pq2_0m");
    let (qk, bb) = block_layout(dt);
    assert!(
        need.is_multiple_of(qk),
        "kvquant::dequant: {need} elements is not a whole number of {qk}-element blocks"
    );
    let mut out = Vec::with_capacity(need);
    for blk in b[..need / qk * bb].chunks_exact(bb) {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let m = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        for j in 0..qk {
            let q = (blk[4 + j / 4] >> ((j % 4) * 2)) & 3;
            out.push(m + q as f32 * d);
        }
    }
    out
}

/// Quantize `src.len()` activations (a whole number of `dt`'s blocks) into blocks of `dt` in
/// `dst`.
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub fn quantize_row(dt: DType, src: &[f32], dst: &mut [u8]) {
    let (qk, bb) = block_layout(dt);
    for (b, chunk) in src.chunks_exact(qk).enumerate() {
        let blk = &mut dst[b * bb..(b + 1) * bb];
        match dt {
            DType::Q4_0 => q4_0_block(chunk, blk),
            DType::Q4_1 => q4_1_block(chunk, blk),
            DType::Q5_0 => q5_0_block(chunk, blk),
            DType::Q5_1 => q5_1_block(chunk, blk),
            DType::Iq4Nl => iq4nl_block(chunk, blk),
            DType::Pq2_0m => pq2_0m_block(chunk, blk),
            _ => unreachable!("kvquant::quantize_row for non-KV-quant dtype {dt:?}"),
        }
    }
}

/// Which dtypes this module can quantize on the fly for the KV cache.
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub fn supported(dt: DType) -> bool {
    matches!(
        dt,
        DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Iq4Nl | DType::Pq2_0m
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blocks the Bonsai fork's `ggml_quantize_chunk(GGML_TYPE_PQ2_0M, ..)` quantized, and its
    /// `to_float` levels for each (the block's codes replaced by 0, 1, 2, 3 in turn), over
    /// [`synthetic_blocks`]. Generated with the fork's `ggml-base` through ctypes; the generator is
    /// described in `docs/plan/28-bonsai-support.md`, S6.
    const FORK_SYNTHETIC: &str = concat!(
        "413a71bc503a940ea553e9543a954ea553e9543aa54ea953ea943aa54ea953fa943ea54f0000003a00000000",
        "00000000000000000000000000000000000000000000000000000000003c00001c993b47e6ce91b97364ee1c",
        "993b47e6ce91b97364ee1c993b47e6ce91b973640000110000000000005055555555555555555555aaaaaaaa",
        "aaaaaaaaaaaafaffffffffff5b5ee4da55555555555555555555555555555555550100000000000000030000",
        "00000000",
    );
    const FORK_SYNTHETIC_LEVELS: [[u32; 4]; 5] = [
        [0xbf8e2000, 0xbea84000, 0x3ee80000, 0x3f9e1000],
        [0x3f400000, 0x3f400000, 0x3f400000, 0x3f400000],
        [0x00000000, 0x3f800000, 0x40000000, 0x40400000],
        [0x35880000, 0x35880000, 0x35880000, 0x35880000],
        [0xc35c8000, 0x433a4000, 0x44144000, 0x4479f000],
    ];

    /// Five 128-element blocks, in step with the generator: a generic spread; one value throughout
    /// (`d` = 0); every halfway point of a `d` = 1 block and its two f32 neighbours, where `roundf`
    /// and `floor(x + 0.5)` part; a range too small for an f16 `d`; zeros of both signs, a
    /// negative ramp and one outlier.
    fn synthetic_blocks() -> Vec<f32> {
        let mut v: Vec<f32> = (0..128)
            .map(|j| (((j % 7) as f64 - 3.0) * 0.37 + j as f64 * 0.001) as f32)
            .collect();
        v.extend([0.75f32; 128]);
        let mut probes = vec![0.0f32, 3.0];
        for h in [0x3f00_0000u32, 0x3fc0_0000, 0x4020_0000] {
            probes.extend([h, h - 1, h + 1].map(f32::from_bits));
        }
        v.extend((0..128).map(|j| probes[j % probes.len()]));
        v.extend((0..128).map(|j| (1e-6 + j as f64 * 1e-10) as f32));
        v.extend((0..128).map(|j| match j {
            0..8 if j % 3 == 0 => -0.0,
            0..8 => 0.0,
            100 => 1000.0,
            _ => ((j as f64 - 64.0) * -3.5) as f32,
        }));
        v
    }

    /// Bytes from a hex string.
    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
            .collect()
    }

    /// `kvquant::dequant`'s value for each code of each block of `blocks`, its codes replaced by
    /// 0, 1, 2, 3 in turn: the four levels the fork's `to_float` reads back, as f32 bits.
    fn pq2_0m_levels(blocks: &[u8]) -> Vec<[u32; 4]> {
        let (qk, bb) = block_layout(DType::Pq2_0m);
        blocks
            .chunks_exact(bb)
            .map(|blk| {
                let mut blk = blk.to_vec();
                blk[4..].fill(0b1110_0100);
                let y = dequant(DType::Pq2_0m, &blk, qk);
                [0, 1, 2, 3].map(|q| y[q].to_bits())
            })
            .collect()
    }

    /// pq2_0m quantizes [`synthetic_blocks`] to the Bonsai fork's bytes, and reads every code back
    /// as the fork's `dequantize_row_pq2_0m` does, bit for bit. Turns red if the codes round any
    /// other way than `roundf`, if `d` or `m` is stored at the wrong precision or place, or if the
    /// codes pack in another order.
    #[test]
    fn pq2_0m_quantizes_and_reads_back_as_the_bonsai_fork_does() {
        let src = synthetic_blocks();
        let mut got = vec![0u8; infr_gguf::nbytes(DType::Pq2_0m, src.len())];
        quantize_row(DType::Pq2_0m, &src, &mut got);
        let want = unhex(FORK_SYNTHETIC);
        let bb = block_layout(DType::Pq2_0m).1;
        for (b, (g, w)) in got.chunks_exact(bb).zip(want.chunks_exact(bb)).enumerate() {
            assert_eq!(g, w, "block {b}: infr's bytes against the fork's");
        }
        assert_eq!(got.len(), want.len());
        assert_eq!(pq2_0m_levels(&want), FORK_SYNTHETIC_LEVELS);
    }

    /// `kvquant::dequant` reads a block of codes as `m + q·d` in element order, four codes per
    /// byte from the low bits: a block whose codes run 0, 1, 2, 3 reads back as that ramp.
    #[test]
    fn pq2_0m_reads_codes_from_the_low_bits_in_element_order() {
        let mut blk = vec![0u8; 36];
        blk[0..2].copy_from_slice(&h(0.5));
        blk[2..4].copy_from_slice(&h(-1.0));
        blk[4..].fill(0b1110_0100);
        let y = dequant(DType::Pq2_0m, &blk, 128);
        for (j, v) in y.iter().enumerate() {
            assert_eq!(*v, -1.0 + (j % 4) as f32 * 0.5, "element {j}");
        }
    }

    /// A block whose least value is zero of both signs stores the first one's `min` bits, and NaNs
    /// are skipped as `f32::min` skips them. Turns red if `min_max` returns the other zero (as
    /// `f32::min` may, depending on the architecture's lowering) or takes a NaN.
    #[test]
    fn min_max_keeps_the_first_of_equal_zeros() {
        let tail: Vec<f32> = (0..30).map(|i| i as f32 / 8.0 + 0.5).collect();
        for (first, second) in [(-0.0f32, 0.0f32), (0.0, -0.0)] {
            let mut x = vec![first, second];
            x.extend(&tail);
            x[7] = f32::NAN;
            let (min, max) = min_max(&x);
            assert_eq!(min.to_bits(), first.to_bits(), "first {first:?}");
            assert_eq!(max, tail[29]);
            for dt in [DType::Q4_1, DType::Q5_1] {
                let mut blk = vec![0u8; infr_gguf::nbytes(dt, QK)];
                quantize_row(dt, &x, &mut blk);
                assert_eq!(blk[2..4], h(first), "{dt:?}, first {first:?}: stored min");
            }
        }
    }

    // Each format quantize→dequant recovers a Gaussian block within its bit-width tolerance, and the
    // higher-bit formats are more accurate.
    #[test]
    fn quantize_dequant_roundtrip() {
        let mut s: u64 = 0xC0FFEE;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u32 << 31) as f32) - 1.0
        };
        let mut src = [0f32; QK];
        for v in src.iter_mut() {
            *v = (rnd() + rnd() + rnd()) * 4.0;
        }
        for (dt, tol) in [
            (DType::Q4_0, 0.10),
            (DType::Q4_1, 0.09),
            (DType::Q5_0, 0.05),
            (DType::Q5_1, 0.05),
            (DType::Iq4Nl, 0.08),
        ] {
            let mut blk = vec![0u8; infr_gguf::nbytes(dt, QK)];
            quantize_row(dt, &src, &mut blk);
            let got = infr_gguf::dequant::dequant_block(dt, &blk).expect("dequant");
            let (mut num, mut den) = (0f32, 0f32);
            for i in 0..QK {
                num += (got[i] - src[i]).powi(2);
                den += src[i].powi(2);
            }
            let rel = (num / den).sqrt();
            assert!(rel < tol, "{dt:?} rel L2 err {rel} >= {tol}");
        }
    }

    // #3: `q5_1_block` now `.min(31)`s each 5-bit code like its q4_0/q4_1/q5_0 siblings. This is
    // byte-identical for real blocks (the max element lands exactly on index 31, never 32), and a
    // synthetic overflow saturates to 31 rather than wrapping to the catastrophic (bit-set, low-
    // nibble-zero) encoding that decodes to 16.
    #[test]
    fn q5_1_saturates_to_31() {
        // Decode the 5-bit index the block stored for element `j` (low nibble + the qh 5th bit).
        fn code(blk: &[u8], j: usize) -> u8 {
            let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            let nib = if j < QK / 2 {
                blk[8 + j] & 0x0F
            } else {
                blk[8 + (j - QK / 2)] >> 4
            };
            nib | (((qh >> j) & 1) as u8) << 4
        }

        // A normal ramp: the maximum element must encode to exactly 31, none above it.
        let mut x = [0f32; QK];
        for (i, v) in x.iter_mut().enumerate() {
            *v = i as f32; // min = 0, max = 31 → d = 1, every code = the value itself
        }
        let mut blk = vec![0u8; infr_gguf::nbytes(DType::Q5_1, QK)];
        q5_1_block(&x, &mut blk);
        for j in 0..QK {
            let c = code(&blk, j);
            assert!(c <= 31, "code {c} at j={j} exceeds the 5-bit range");
        }
        assert_eq!(code(&blk, QK - 1), 31, "max element must encode to 31");

        // Exercise the guard through the encoder's own code path. A real block never reaches an
        // index above 31 (see `q5_1_code`), so the out-of-range value is fed to it directly.
        assert_eq!(
            q5_1_code(40.0, 0.0, 1.0),
            31,
            "overflow must clamp to 31, not wrap to 8 (40 & 0x1F)"
        );
    }
}
