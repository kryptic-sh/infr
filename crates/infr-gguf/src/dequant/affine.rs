//! The affine block quants (legacy and K-quants): their factored form, the per-block
//! decoders and the expansion to f32.
use crate::Result;
use infr_core::decode_spec::block_layout;

// per-call leaf, too small to probe (see docs/perf/playbook.md)
#[cfg_attr(feature = "profile", infr_prof::skip)]
#[inline]
pub fn k4(j: usize, q: &[u8]) -> (u32, u32) {
    // get_scale_min_k4: extract 6-bit scale `d` and min `m` for sub-block j (0..8) from scales[12]
    if j < 4 {
        ((q[j] & 63) as u32, (q[j + 4] & 63) as u32)
    } else {
        (
            ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)) as u32,
            ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as u32,
        )
    }
}

/// A quant tensor in FACTORED unified form: `weight[g] = (d·sc)·code + (dmin·m)`, with one u8
/// `code` per element, one `(sc, m)` i16 pair per consecutive 16-element block, and one `(d, dmin)`
/// f16 pair per `dblk` elements (32 for the legacy formats, 256 for K-quants) — the two-level
/// scale structure every affine GGUF quant actually has. Recomputing `f32(d) * f32(sc)` yields
/// [`dequant_block`](super::dequant_block)'s per-block f32 scale bit-for-bit (it is the same f32
/// multiply; sign flips and the ×4/×32 factors folded into `m` are exact power-of-two scalings), so
/// a consumer keeping this compact form reconstructs the exact dequant reference while reading
/// ~2 bits/elem of scale metadata instead of 64.
pub struct Factored {
    /// Per-element quant index.
    pub codes: Vec<u8>,
    /// Per-16-element-block `(sc, m)` multipliers, interleaved `[sc0, m0, sc1, m1, ..]`.
    pub scm: Vec<i16>,
    /// Per-`dblk` `(d, dmin)` f16 super scales, interleaved `[d0, dmin0, d1, dmin1, ..]`.
    pub dd: Vec<half::f16>,
    /// Elements per `(d, dmin)` pair.
    pub dblk: usize,
}

// per-call leaf, too small to probe (see docs/perf/playbook.md)
#[cfg_attr(feature = "profile", infr_prof::skip)]
fn rf16(b: &[u8]) -> half::f16 {
    half::f16::from_le_bytes([b[0], b[1]])
}

/// Whether `dtype` is an affine quant with a [`Factored`] form — the formats
/// [`dequant_factored`] and [`factor_block`] decode.
pub fn has_factored_form(dtype: infr_core::DType) -> bool {
    dtype.is_legacy_round() || dtype.is_kquant()
}

/// Decode any affine quant into [`Factored`] form. Each format's decoder under [`factor_block`]
/// mirrors the llama.cpp reference dequant (see its comment), but instead of expanding to
/// per-element f32 scale/min it records the format's own structure: the f16 super scale(s) per
/// block and the small integer multipliers per 16-element sub-block.
///
/// # Errors
/// [`Error::Unsupported`](crate::Error::Unsupported) for a dtype without a factored form,
/// [`Error::Malformed`](crate::Error::Malformed) for `bytes` that are not whole blocks.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn dequant_factored(dtype: infr_core::DType, bytes: &[u8]) -> Result<Factored> {
    // Only affine quants have a factored form; a non-affine dtype (F16/Iq*/Tq*/fp4)
    // must error, never panic — callers can pass an untrusted-model dtype here.
    // Which formats have a factored form is the decision here; the block GEOMETRY comes from the
    // shared decode spec (`infr_core::decode_spec::block_layout`) rather than a second hand-kept
    // `(elems, bytes)` table that could drift from the loader's.
    if !has_factored_form(dtype) {
        return Err(super::unsupported(format_args!(
            "dequant_factored: non-affine dtype {dtype:?}"
        )));
    }
    let (qpb, bpb) = block_layout(dtype);
    super::check_whole(dtype, bytes.len(), bpb, "blocks")?;
    let nblk = bytes.len() / bpb;
    let numel = nblk * qpb;
    let dblk = qpb; // every affine format's (d, dmin) covers exactly one quant block
    let mut codes = vec![0u8; numel];
    let mut scm = vec![0i16; numel / 16 * 2];
    let mut dd = vec![half::f16::ZERO; nblk * 2];
    let spb = qpb / 16 * 2; // `scm` entries per quant block
    for b in 0..nblk {
        let [d, dmin] = factor_block(
            dtype,
            &bytes[b * bpb..(b + 1) * bpb],
            &mut codes[b * qpb..(b + 1) * qpb],
            &mut scm[b * spb..(b + 1) * spb],
        );
        dd[2 * b] = d;
        dd[2 * b + 1] = dmin;
    }
    Ok(Factored {
        codes,
        scm,
        dd,
        dblk,
    })
}

/// Decode ONE quant block `blk` of the affine `dtype` into its factored parts: the block's
/// `qpb` codes into `codes`, its `(sc, m)` pair per 16 elements into `scm` (interleaved, as in
/// [`Factored::scm`]), and its `[d, dmin]` super scales as the return value. The value of element
/// `i` is then `(d·sc)·codes[i] + (dmin·m)` — see [`expand_factored`].
///
/// The one place the affine formats' bit layouts are decoded: [`dequant_factored`] runs it per
/// block, and a caller that wants one block at a time (the CPU backend's f32 expert dot) runs it
/// directly. `#[inline(always)]` so a caller passing a constant `dtype` can have the dispatch
/// folded away.
///
/// # Panics
/// On a dtype without a factored form ([`has_factored_form`]), or on buffers not sized to one
/// block.
#[inline(always)]
pub fn factor_block(
    dtype: infr_core::DType,
    blk: &[u8],
    codes: &mut [u8],
    scm: &mut [i16],
) -> [half::f16; 2] {
    use infr_core::DType::*;
    match dtype {
        Q4_0 => factor_q4_0(blk, codes, scm),
        Q4_1 => factor_q4_1(blk, codes, scm),
        Q5_0 => factor_q5_0(blk, codes, scm),
        Q5_1 => factor_q5_1(blk, codes, scm),
        Q8_0 => factor_q8_0(blk, codes, scm),
        Q2K => factor_q2_k(blk, codes, scm),
        Q3K => factor_q3_k(blk, codes, scm),
        Q4K => factor_q4_k(blk, codes, scm),
        Q5K => factor_q5_k(blk, codes, scm),
        Q6K => factor_q6_k(blk, codes, scm),
        other => panic!("factor_block: {other:?} has no factored form"),
    }
}

/// Write the `(sc, m)` pair of 16-element run `b16` into `scm`.
#[inline(always)]
fn set_run_scale(scm: &mut [i16], b16: usize, sc: i16, m: i16) {
    scm[2 * b16] = sc;
    scm[2 * b16 + 1] = m;
}

/// Split the 16 bytes of a Q4_0/Q4_1 block into its 32 codes: low nibbles first, then high.
#[inline(always)]
fn unpack_q4_nibbles(qs: &[u8], codes: &mut [u8]) {
    for j in 0..16 {
        codes[j] = qs[j] & 0x0F;
        codes[j + 16] = qs[j] >> 4;
    }
}

/// Join the 16 bytes of a Q5_0/Q5_1 block with `qh`, which holds each code's fifth bit, into
/// its 32 codes.
#[inline(always)]
fn unpack_q5_codes(qh: u32, qs: &[u8], codes: &mut [u8]) {
    for j in 0..16 {
        let xh0 = ((qh >> j) << 4) & 0x10;
        let xh1 = (qh >> (j + 12)) & 0x10;
        codes[j] = ((qs[j] as u32 & 0x0F) | xh0) as u8;
        codes[j + 16] = ((qs[j] as u32 >> 4) | xh1) as u8;
    }
}

/// Write the scales of group `j` of a Q4_K/Q5_K block: its two 32-element sub-blocks, two
/// 16-element runs each.
#[inline(always)]
fn set_k4_scales(scales: &[u8], j: usize, scm: &mut [i16]) {
    let (sc1, m1) = k4(2 * j, scales);
    let (sc2, m2) = k4(2 * j + 1, scales);
    let b16 = j * 4;
    set_run_scale(scm, b16, sc1 as i16, -(m1 as i16));
    set_run_scale(scm, b16 + 1, sc1 as i16, -(m1 as i16));
    set_run_scale(scm, b16 + 2, sc2 as i16, -(m2 as i16));
    set_run_scale(scm, b16 + 3, sc2 as i16, -(m2 as i16));
}

/// Q4_0: y = d*(q4 - 8), q4 ∈ 0..15
///
/// ```text
/// Block: [half d][uint8 qs[16]] → scale = d·1, min = d·(-8)
/// ```
/// Ref: llama.cpp dequantize_row_q4_0 (ggml-quants.c)
#[inline(always)]
fn factor_q4_0(blk: &[u8], codes: &mut [u8], scm: &mut [i16]) -> [half::f16; 2] {
    let d = rf16(blk);
    set_run_scale(scm, 0, 1, -8);
    set_run_scale(scm, 1, 1, -8);
    let qs = &blk[2..18];
    unpack_q4_nibbles(qs, codes);
    [d, d]
}

/// Q4_1: y = d*q4 + m
///
/// ```text
/// Block: [half d][half m][uint8 qs[16]] → scale = d·1, min = m·1
/// ```
/// Ref: llama.cpp dequantize_row_q4_1 (ggml-quants.c)
#[inline(always)]
fn factor_q4_1(blk: &[u8], codes: &mut [u8], scm: &mut [i16]) -> [half::f16; 2] {
    let d = rf16(blk);
    let m = rf16(&blk[2..4]);
    set_run_scale(scm, 0, 1, 1);
    set_run_scale(scm, 1, 1, 1);
    let qs = &blk[4..20];
    unpack_q4_nibbles(qs, codes);
    [d, m]
}

/// Q5_0: y = d*(q5 - 16), q5 ∈ 0..31
///
/// ```text
/// Block: [half d][uint8 qh[4]][uint8 qs[16]] → scale = d·1, min = d·(-16)
/// ```
/// Ref: llama.cpp dequantize_row_q5_0 (ggml-quants.c)
#[inline(always)]
fn factor_q5_0(blk: &[u8], codes: &mut [u8], scm: &mut [i16]) -> [half::f16; 2] {
    let d = rf16(blk);
    set_run_scale(scm, 0, 1, -16);
    set_run_scale(scm, 1, 1, -16);
    let qh = u32::from_le_bytes(super::field(&blk[2..6]));
    let qs = &blk[6..22];
    unpack_q5_codes(qh, qs, codes);
    [d, d]
}

/// Q5_1: y = d*q5 + m
///
/// ```text
/// Block: [half d][half m][uint8 qh[4]][uint8 qs[16]] → scale = d·1, min = m·1
/// ```
/// Ref: llama.cpp dequantize_row_q5_1 (ggml-quants.c)
#[inline(always)]
fn factor_q5_1(blk: &[u8], codes: &mut [u8], scm: &mut [i16]) -> [half::f16; 2] {
    let d = rf16(blk);
    let m = rf16(&blk[2..4]);
    set_run_scale(scm, 0, 1, 1);
    set_run_scale(scm, 1, 1, 1);
    let qh = u32::from_le_bytes(super::field(&blk[4..8]));
    let qs = &blk[8..24];
    unpack_q5_codes(qh, qs, codes);
    [d, m]
}

/// Q8_0: y = d*q8, q8 i8 stored biased by +128 → scale = d·1, min = d·(-128)
#[inline(always)]
fn factor_q8_0(blk: &[u8], codes: &mut [u8], scm: &mut [i16]) -> [half::f16; 2] {
    let d = rf16(blk);
    set_run_scale(scm, 0, 1, -128);
    set_run_scale(scm, 1, 1, -128);
    for i in 0..32 {
        codes[i] = (blk[2 + i] as i8 as i16 + 128) as u8;
    }
    [d, d]
}

/// Q2_K: y = d*(sc&0xF)*q2 - dmin*(sc>>4); per-16-elem sub-block scale/min
///
/// ```text
/// Block (84 bytes): [uint8 scales[16]][uint8 qs[64]][half d][half dmin]
/// ```
/// Ref: llama.cpp dequantize_row_q2_K (ggml-quants.c)
#[inline(always)]
fn factor_q2_k(blk: &[u8], codes: &mut [u8], scm: &mut [i16]) -> [half::f16; 2] {
    let scales = &blk[0..16];
    let qs = &blk[16..80];
    let dd = [rf16(&blk[80..82]), rf16(&blk[82..84])];
    let mut out = 0usize;
    let mut is = 0usize;
    let mut qoff = 0usize;
    for _n in 0..2 {
        let mut shift = 0u32;
        for _j in 0..4 {
            for half in 0..2 {
                let sc = scales[is];
                is += 1;
                set_run_scale(scm, out / 16, (sc & 0xF) as i16, -((sc >> 4) as i16));
                for l in 0..16 {
                    codes[out] = (qs[qoff + half * 16 + l] >> shift) & 3;
                    out += 1;
                }
            }
            shift += 2;
        }
        qoff += 32;
    }
    dd
}

/// Q3_K: y = d*(sc6-32)*(q3u - 4); per-16-elem 6-bit sub-block scale
///
/// ```text
/// Block (110 bytes): [uint8 hmask[32]][uint8 qs[64]][uint8 scales[12]][half d]
/// scale = d·(sc6-32), min = -4·scale = d·(-4·(sc6-32))
/// ```
/// Ref: llama.cpp dequantize_row_q3_K (ggml-quants.c)
#[inline(always)]
fn factor_q3_k(blk: &[u8], codes: &mut [u8], scm: &mut [i16]) -> [half::f16; 2] {
    let hmask = &blk[0..32];
    let qs = &blk[32..96];
    let scales_raw = &blk[96..108];
    let d = rf16(&blk[108..110]);

    // Decode 6-bit scales: port of the llama.cpp bit manipulation exactly.
    // scales_raw is 12 bytes encoding 16 × 6-bit values.
    // kmask1=0x03030303, kmask2=0x0f0f0f0f
    let mut aux = [0u32; 4];
    aux[0] = u32::from_le_bytes(super::field(&scales_raw[0..4]));
    aux[1] = u32::from_le_bytes(super::field(&scales_raw[4..8]));
    aux[2] = u32::from_le_bytes(super::field(&scales_raw[8..12]));
    let kmask1: u32 = 0x0303_0303;
    let kmask2: u32 = 0x0f0f_0f0f;
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    // aux as i8[16] gives decoded 6-bit scales; subtract 32 to get signed scale.
    let sc6 = |i: usize| -> i16 {
        let sc = ((aux[i / 4] >> ((i % 4) * 8)) & 0xFF) as u8 as i8;
        sc as i16 - 32
    };

    let mut out = 0usize;
    let mut is = 0usize;
    let mut qoff = 0usize;
    let mut m = 1u8;
    for _n in 0..2 {
        let mut shift = 0u32;
        for _j in 0..4 {
            for half in 0..2 {
                let s = sc6(is);
                is += 1;
                set_run_scale(scm, out / 16, s, -4 * s);
                for l in 0..16 {
                    let low2 = (qs[qoff + half * 16 + l] >> shift) & 3;
                    let high = if hmask[half * 16 + l] & m != 0 {
                        1u8
                    } else {
                        0u8
                    };
                    codes[out] = low2 | (high << 2); // 0..7
                    out += 1;
                }
            }
            shift += 2;
            m <<= 1;
        }
        qoff += 32;
    }
    [d, d]
}

/// Q4_K: y = d*sc6·q4 - dmin*m6; 6-bit scale/min per 32-elem sub-block
///
/// Ref: llama.cpp dequantize_row_q4_K (via get_scale_min_k4)
#[inline(always)]
fn factor_q4_k(blk: &[u8], codes: &mut [u8], scm: &mut [i16]) -> [half::f16; 2] {
    let dd = [rf16(&blk[0..2]), rf16(&blk[2..4])];
    let scales = &blk[4..16];
    let qs = &blk[16..144];
    for j in 0..4 {
        set_k4_scales(scales, j, scm);
        for l in 0..32 {
            let v = qs[j * 32 + l];
            codes[j * 64 + l] = v & 0xF;
            codes[j * 64 + 32 + l] = v >> 4;
        }
    }
    dd
}

/// Q5_K: like Q4_K with a 5th code bit from qh
#[inline(always)]
fn factor_q5_k(blk: &[u8], codes: &mut [u8], scm: &mut [i16]) -> [half::f16; 2] {
    let dd = [rf16(&blk[0..2]), rf16(&blk[2..4])];
    let scales = &blk[4..16];
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let (mut u1, mut u2) = (1u8, 2u8);
    for j in 0..4 {
        set_k4_scales(scales, j, scm);
        for l in 0..32 {
            let v = qs[j * 32 + l];
            codes[j * 64 + l] = (v & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 };
            codes[j * 64 + 32 + l] = (v >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
        }
        u1 <<= 2;
        u2 <<= 2;
    }
    dd
}

/// Q6_K: y = d*sc_i8*(q6 - 32); i8 scale per 16-elem sub-block
///
/// ```text
/// scale = d·sc, min = -32·scale = d·(-32·sc); -32·sc ∈ [-4064, 4096] needs i16.
/// ```
#[inline(always)]
fn factor_q6_k(blk: &[u8], codes: &mut [u8], scm: &mut [i16]) -> [half::f16; 2] {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let scales = &blk[192..208]; // 16 × int8
    let d = rf16(&blk[208..210]);
    for half in 0..2 {
        let (qlo, qho, sco, base) = (half * 64, half * 32, half * 8, half * 128);
        for sci in [0usize, 2, 4, 6] {
            for is in 0..2usize {
                let s = scales[sco + is + sci] as i8 as i16;
                set_run_scale(scm, base / 16 + sci + is, s, -32 * s);
            }
        }
        for l in 0..32 {
            codes[base + l] = (ql[qlo + l] & 0xF) | ((qh[qho + l] & 3) << 4);
            codes[base + l + 32] = (ql[qlo + l + 32] & 0xF) | (((qh[qho + l] >> 2) & 3) << 4);
            codes[base + l + 64] = (ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4);
            codes[base + l + 96] = (ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4);
        }
    }
    [d, d]
}

/// Expand factored parts sharing one `(d, dmin)` pair to f32: per 16-element run `k`,
/// `out[i] = (d·scm[2k])·codes[i] + (dmin·scm[2k+1])` — a multiply then an add, no FMA
/// contraction. `d`/`dmin` are the block's f16 super scales already widened.
/// [`dequant_block`](super::dequant_block) expands through this, so anything else that does is the
/// same bits by construction.
#[inline(always)]
pub fn expand_factored(d: f32, dmin: f32, codes: &[u8], scm: &[i16], out: &mut [f32]) {
    let runs = out
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(codes.as_chunks::<16>().0)
        .zip(scm.as_chunks::<2>().0);
    for ((o, c), &[sc, m]) in runs {
        let sc = d * sc as f32;
        let mn = dmin * m as f32;
        for (o, &c) in o.iter_mut().zip(c) {
            *o = sc * c as f32 + mn;
        }
    }
}

#[cfg(test)]
#[path = "affine_tests.rs"]
mod dequant_tests;
