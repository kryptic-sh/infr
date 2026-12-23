//! Quantized-block encoders and decoders, so a host reference dequantizes the bytes a
//! shader reads.

// ---- Q8_0 helpers (block=32: f16 scale + 32×int8 = 34 bytes) so a MoE test can bind id-native
// expert banks and the host reference dequants the SAME rounded values the GPU shader does. ----
pub(super) fn q8_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for blk in x.chunks(32) {
        let amax = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for &v in blk {
            out.push(((v * id).round().clamp(-127.0, 127.0) as i8) as u8);
        }
    }
    out
}

pub(super) fn deq_q8(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 34 * 32);
    for blk in bytes.chunks(34) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        for i in 0..32 {
            out.push((blk[2 + i] as i8 as f32) * d);
        }
    }
    out
}

// ---- Q4_K helpers (block=256: f16 d + f16 dmin + 12-byte packed 6-bit scale/min ×8 sub-blocks
// + 128 nibbles = 144 bytes) — mirrors `native_gemm_mmq_q4k`'s decode exactly (including the
// `get_scale_min_k4`-style 6-bit pack/unpack and the (sub_even low nibble, sub_odd high nibble)
// interleave), so the batched-fused isolation test can synthesize a real Q4_K gate_up bank and
// have the host reference dequant the SAME rounded values the GPU shader reads. Not a
// rate-distortion-optimal quantizer (min/max per sub-block, not llama.cpp's search) — only
// internal round-trip consistency matters for this test.
pub(super) fn q4k(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 256 * 144);
    for blk in x.chunks(256) {
        let mut sc = [0u32; 8];
        let mut mn = [0u32; 8];
        let mut sub_lo = [0f32; 8]; // per-sub-block min
        let mut sub_sc = [0f32; 8]; // per-sub-block (max-min)/15
        for (j, sub) in blk.chunks(32).enumerate() {
            let lo = sub.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = sub.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            sub_lo[j] = lo;
            sub_sc[j] = ((hi - lo) / 15.0).max(1e-8);
        }
        let d = sub_sc.iter().cloned().fold(0f32, f32::max) / 63.0;
        let dmin = sub_lo
            .iter()
            .cloned()
            .fold(0f32, |m, v| m.max(v.abs()))
            .max(1e-8)
            / 63.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let idmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };
        for j in 0..8 {
            sc[j] = ((sub_sc[j] * id).round() as i32).clamp(0, 63) as u32;
            mn[j] = ((sub_lo[j].abs() * idmin).round() as i32).clamp(0, 63) as u32;
        }
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
        // Pack the 8 (sc,mn) pairs into 12 bytes (get_scale_min_k4 convention).
        let mut scales = [0u8; 12];
        for k in 0..4 {
            scales[k] = (sc[k] & 0x3F) as u8 | (((sc[4 + k] >> 4) & 0x3) as u8) << 6;
            scales[4 + k] = (mn[k] & 0x3F) as u8 | (((mn[4 + k] >> 4) & 0x3) as u8) << 6;
            scales[8 + k] = (sc[4 + k] & 0xF) as u8 | (((mn[4 + k] & 0xF) as u8) << 4);
        }
        out.extend_from_slice(&scales);
        // Quantize each sub-block's 32 elements against ITS recovered (d*sc, dmin*mn) — the
        // SAME values the GPU decode reconstructs — then pack (sub_even low nibble, sub_odd
        // high nibble) per 32-byte pair-region.
        let mut q = [[0u8; 32]; 8];
        for j in 0..8 {
            let scale = d * sc[j] as f32;
            let min = dmin * mn[j] as f32;
            let iscale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            for (l, &v) in blk[j * 32..j * 32 + 32].iter().enumerate() {
                q[j][l] = (((v - min) * iscale).round() as i32).clamp(0, 15) as u8;
            }
        }
        let mut qs = [0u8; 128];
        for pair in 0..4 {
            let (lo, hi) = (&q[2 * pair], &q[2 * pair + 1]);
            for l in 0..32 {
                qs[pair * 32 + l] = (lo[l] & 0xF) | (hi[l] << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    out
}

pub(super) fn deq_q4k(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 144 * 256);
    for blk in bytes.chunks(144) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for j in 0..8u32 {
            let (sc, mn) = if j < 4 {
                (
                    (scales[j as usize] & 0x3F) as u32,
                    (scales[j as usize + 4] & 0x3F) as u32,
                )
            } else {
                let i2 = j as usize - 4;
                (
                    (scales[j as usize + 4] as u32 & 0xF) | (((scales[i2] as u32) >> 6) << 4),
                    (scales[j as usize + 4] as u32 >> 4) | (((scales[i2 + 4] as u32) >> 6) << 4),
                )
            };
            let scale = d * sc as f32;
            let min = dmin * mn as f32;
            let pair = (j / 2) as usize;
            let lo = (j % 2) == 0;
            for l in 0..32 {
                let byte = qs[pair * 32 + l];
                let nib = if lo { byte & 0xF } else { byte >> 4 };
                out.push(scale * nib as f32 - min);
            }
        }
    }
    out
}

// ---- Q5_K helpers (block=256: Q4_K's f16 d + f16 dmin + 12-byte packed 6-bit scale/min plus
// a 32-byte qh high-bit plane + 128 nibbles = 176 bytes) — mirrors `native_gemm_mmq_q5k`'s
// decode exactly (qh bit `sub` of byte `l` supplies quant bit 4), so the batched split-gate
// isolation test (in `moe`) can synthesize a real Q5_K down bank and have the host reference
// dequant the SAME rounded values the GPU shader reads. Same internal-round-trip-only caveat
// as the Q4_K helpers above.
pub(super) fn q5k(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 256 * 176);
    for blk in x.chunks(256) {
        let mut sc = [0u32; 8];
        let mut mn = [0u32; 8];
        let mut sub_lo = [0f32; 8]; // per-sub-block min
        let mut sub_sc = [0f32; 8]; // per-sub-block (max-min)/31
        for (j, sub) in blk.chunks(32).enumerate() {
            let lo = sub.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = sub.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            sub_lo[j] = lo;
            sub_sc[j] = ((hi - lo) / 31.0).max(1e-8);
        }
        let d = sub_sc.iter().cloned().fold(0f32, f32::max) / 63.0;
        let dmin = sub_lo
            .iter()
            .cloned()
            .fold(0f32, |m, v| m.max(v.abs()))
            .max(1e-8)
            / 63.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let idmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };
        for j in 0..8 {
            sc[j] = ((sub_sc[j] * id).round() as i32).clamp(0, 63) as u32;
            mn[j] = ((sub_lo[j].abs() * idmin).round() as i32).clamp(0, 63) as u32;
        }
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
        // Pack the 8 (sc,mn) pairs into 12 bytes (get_scale_min_k4 convention).
        let mut scales = [0u8; 12];
        for k in 0..4 {
            scales[k] = (sc[k] & 0x3F) as u8 | (((sc[4 + k] >> 4) & 0x3) as u8) << 6;
            scales[4 + k] = (mn[k] & 0x3F) as u8 | (((mn[4 + k] >> 4) & 0x3) as u8) << 6;
            scales[8 + k] = (sc[4 + k] & 0xF) as u8 | (((mn[4 + k] & 0xF) as u8) << 4);
        }
        out.extend_from_slice(&scales);
        // Quantize to 5 bits against the recovered (d*sc, dmin*mn); low nibble → qs (sub_even
        // low, sub_odd high per 32-byte pair-region), bit 4 → qh bit `sub`.
        let mut q = [[0u8; 32]; 8];
        for j in 0..8 {
            let scale = d * sc[j] as f32;
            let min = dmin * mn[j] as f32;
            let iscale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            for (l, &v) in blk[j * 32..j * 32 + 32].iter().enumerate() {
                q[j][l] = (((v - min) * iscale).round() as i32).clamp(0, 31) as u8;
            }
        }
        let mut qh = [0u8; 32];
        for (j, qj) in q.iter().enumerate() {
            for (l, &qv) in qj.iter().enumerate() {
                qh[l] |= ((qv >> 4) & 1) << j;
            }
        }
        out.extend_from_slice(&qh);
        let mut qs = [0u8; 128];
        for pair in 0..4 {
            let (lo, hi) = (&q[2 * pair], &q[2 * pair + 1]);
            for l in 0..32 {
                qs[pair * 32 + l] = (lo[l] & 0xF) | ((hi[l] & 0xF) << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    out
}

pub(super) fn deq_q5k(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 176 * 256);
    for blk in bytes.chunks(176) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        for j in 0..8u32 {
            let (sc, mn) = if j < 4 {
                (
                    (scales[j as usize] & 0x3F) as u32,
                    (scales[j as usize + 4] & 0x3F) as u32,
                )
            } else {
                let i2 = j as usize - 4;
                (
                    (scales[j as usize + 4] as u32 & 0xF) | (((scales[i2] as u32) >> 6) << 4),
                    (scales[j as usize + 4] as u32 >> 4) | (((scales[i2 + 4] as u32) >> 6) << 4),
                )
            };
            let scale = d * sc as f32;
            let min = dmin * mn as f32;
            let pair = (j / 2) as usize;
            let lo = (j % 2) == 0;
            for l in 0..32 {
                let byte = qs[pair * 32 + l];
                let nib = if lo { byte & 0xF } else { byte >> 4 };
                let hb = (qh[l] >> j) & 1;
                out.push(scale * (nib | (hb << 4)) as f32 - min);
            }
        }
    }
    out
}

// ---- Q5_1 helpers (block=32: f16 d + f16 m + 4-byte qh + 16-byte qs) — mirrors
// `native_gemm_mmq_q5_1`'s decode exactly: min-carrying like Q4_K/Q5_K (`w = d*q + m`, PLUS
// convention, not Q5_K's stored-negated minus) but with NO superblock sub-scale — one d/m pair
// per 32-element block, ggml's legacy Q4_1-family layout (gemma-4-26B-A4B-it-GGUF's shipped
// MoE down-projection format). Same internal-round-trip-only caveat as the Q4_K/Q5_K helpers.
pub(super) fn q5_1(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 24);
    for blk in x.chunks(32) {
        let lo = blk.iter().cloned().fold(f32::INFINITY, f32::min);
        let hi = blk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let d = ((hi - lo) / 31.0).max(1e-8);
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(lo).to_le_bytes());
        let q: Vec<u8> = blk
            .iter()
            .map(|&v| (((v - lo) * id).round() as i32).clamp(0, 31) as u8)
            .collect();
        let mut qh = 0u32;
        for (l, &qv) in q.iter().enumerate() {
            qh |= ((qv as u32 >> 4) & 1) << l;
        }
        out.extend_from_slice(&qh.to_le_bytes());
        let mut qs = [0u8; 16];
        for l in 0..16 {
            qs[l] = (q[l] & 0xF) | ((q[l + 16] & 0xF) << 4);
        }
        out.extend_from_slice(&qs);
    }
    out
}

pub(super) fn deq_q5_1(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 24 * 32);
    for blk in bytes.chunks(24) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let m = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let qh = u32::from_le_bytes(blk[4..8].try_into().unwrap());
        let qs = &blk[8..24];
        let mut code = [0u8; 32];
        for j in 0..16 {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let xh1 = (qh >> (j + 12)) & 0x10;
            code[j] = ((qs[j] as u32 & 0xF) | xh0) as u8;
            code[j + 16] = ((qs[j] as u32 >> 4) | xh1) as u8;
        }
        out.extend(code.iter().map(|&c| d * c as f32 + m));
    }
    out
}

// ---- Q4_0 helpers (block=18: f16 d + 16-byte qs) — mirrors `native_gemm_mmq_q4_0`'s decode
// exactly: symmetric (no min, no highbit) `w = d*(q4-8)`, q4 stored as a plain nibble (unlike
// Q5_0 there is no `qh` 5th-bit field). Same internal-round-trip-only caveat as the other
// quant helpers here (self-consistent test-data encoder, not a bit-exact ggml quantizer).
pub(super) fn q4_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 18);
    for blk in x.chunks(32) {
        let amax = blk.iter().cloned().fold(0f32, |m, v| m.max(v.abs()));
        let d = (amax / 7.0).max(1e-8);
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        let q: Vec<u8> = blk
            .iter()
            .map(|&v| ((v * id).round() as i32 + 8).clamp(0, 15) as u8)
            .collect();
        let mut qs = [0u8; 16];
        for l in 0..16 {
            qs[l] = (q[l] & 0xF) | ((q[l + 16] & 0xF) << 4);
        }
        out.extend_from_slice(&qs);
    }
    out
}

pub(super) fn deq_q4_0(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 18 * 32);
    for blk in bytes.chunks(18) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..18];
        let mut code = [0u8; 32];
        for j in 0..16 {
            code[j] = qs[j] & 0xF;
            code[j + 16] = qs[j] >> 4;
        }
        out.extend(code.iter().map(|&c| d * (c as f32 - 8.0)));
    }
    out
}

// ---- Q4_1 helpers (block=20: f16 d + f16 m + 16-byte qs) — mirrors `native_gemm_mmq_q4_1`'s
// decode exactly: min-carrying like Q5_1 (`w = d*q4 + m`, PLUS convention), no highbit field.
pub(super) fn q4_1(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 20);
    for blk in x.chunks(32) {
        let lo = blk.iter().cloned().fold(f32::INFINITY, f32::min);
        let hi = blk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let d = ((hi - lo) / 15.0).max(1e-8);
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(lo).to_le_bytes());
        let q: Vec<u8> = blk
            .iter()
            .map(|&v| (((v - lo) * id).round() as i32).clamp(0, 15) as u8)
            .collect();
        let mut qs = [0u8; 16];
        for l in 0..16 {
            qs[l] = (q[l] & 0xF) | ((q[l + 16] & 0xF) << 4);
        }
        out.extend_from_slice(&qs);
    }
    out
}

pub(super) fn deq_q4_1(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 20 * 32);
    for blk in bytes.chunks(20) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let m = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let qs = &blk[4..20];
        let mut code = [0u8; 32];
        for j in 0..16 {
            code[j] = qs[j] & 0xF;
            code[j + 16] = qs[j] >> 4;
        }
        out.extend(code.iter().map(|&c| d * c as f32 + m));
    }
    out
}

/// IQ4_NL/IQ4_XS's 16-entry signed codebook (ggml-common.h `kvalues_iq4nl`) — same table the
/// GPU shaders' `kv_iq4nl` uses, duplicated here for the host reference/test-data encoder.
const KVALUES_IQ4NL_TEST: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn nearest_iq4nl(v: f32) -> u8 {
    let mut best = 0usize;
    let mut bd = f32::INFINITY;
    for (i, &k) in KVALUES_IQ4NL_TEST.iter().enumerate() {
        let dd = (v - k as f32).abs();
        if dd < bd {
            bd = dd;
            best = i;
        }
    }
    best as u8
}

// ---- IQ4_NL helpers (block=18: f16 d + 16-byte qs, SAME layout as Q4_0) — mirrors
// `native_gemm_mmq_iq4_nl`'s decode: codebook (not affine), symmetric — the looked-up table
// value IS the signed dp4a operand, no min/centering.
pub(super) fn iq4_nl(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 18);
    for blk in x.chunks(32) {
        let amax = blk.iter().cloned().fold(0f32, |m, v| m.max(v.abs()));
        let d = (amax / 113.0).max(1e-8);
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        let q: Vec<u8> = blk.iter().map(|&v| nearest_iq4nl(v * id)).collect();
        let mut qs = [0u8; 16];
        for l in 0..16 {
            qs[l] = (q[l] & 0xF) | ((q[l + 16] & 0xF) << 4);
        }
        out.extend_from_slice(&qs);
    }
    out
}

pub(super) fn deq_iq4_nl(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 18 * 32);
    for blk in bytes.chunks(18) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..18];
        let mut code = [0u8; 32];
        for j in 0..16 {
            code[j] = qs[j] & 0xF;
            code[j + 16] = qs[j] >> 4;
        }
        out.extend(
            code.iter()
                .map(|&c| d * KVALUES_IQ4NL_TEST[c as usize] as f32),
        );
    }
    out
}

// ---- IQ4_XS helpers (block=136: f16 d + u16 scales_h + u8 scales_l[4] + u8 qs[128], 8
// sub-blocks of 32 elements) — mirrors `native_gemm_mmq_iq4_xs`'s decode: codebook +
// Q4_K-shaped superblock, symmetric (`ls-32` is signed, no separate min).
pub(super) fn iq4_xs(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 256 * 136);
    for blk in x.chunks(256) {
        let mut sub_amax = [0f32; 8];
        for (si, sub) in blk.chunks(32).enumerate() {
            sub_amax[si] = sub.iter().cloned().fold(0f32, |m, v| m.max(v.abs()));
        }
        let dmax = sub_amax.iter().cloned().fold(1e-8f32, f32::max);
        let d = dmax / 113.0 / 31.0; // covers the largest sub-block at ls-32==31
        let mut ls = [0u32; 8];
        let mut codes = [0u8; 256];
        for (si, sub) in blk.chunks(32).enumerate() {
            let target_dl = sub_amax[si] / 113.0;
            let ls_signed = (target_dl / d).round().clamp(-32.0, 31.0) as i32;
            ls[si] = (ls_signed + 32) as u32;
            let dl = d * ls_signed as f32;
            let idl = if dl.abs() > 1e-12 { 1.0 / dl } else { 0.0 };
            for (l, &v) in sub.iter().enumerate() {
                codes[si * 32 + l] = nearest_iq4nl(v * idl);
            }
        }
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        let mut scales_h: u16 = 0;
        for (si, &l) in ls.iter().enumerate() {
            scales_h |= (((l >> 4) & 3) as u16) << (2 * si);
        }
        out.extend_from_slice(&scales_h.to_le_bytes());
        let mut scales_l = [0u8; 4];
        for si in 0..8 {
            scales_l[si / 2] |= ((ls[si] & 0xF) as u8) << (4 * (si % 2));
        }
        out.extend_from_slice(&scales_l);
        let mut qs = [0u8; 128];
        for si in 0..8 {
            for l in 0..16 {
                qs[si * 16 + l] =
                    (codes[si * 32 + l] & 0xF) | ((codes[si * 32 + l + 16] & 0xF) << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    out
}

pub(super) fn deq_iq4_xs(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 136 * 256);
    for blk in bytes.chunks(136) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let mut vals = [0f32; 256];
        for si in 0..8usize {
            let lo = ((scales_l[si / 2] >> (4 * (si % 2))) & 0xF) as u32;
            let hi = ((scales_h >> (2 * si)) & 3) as u32;
            let ls = lo | (hi << 4);
            let dl = d * (ls as i32 - 32) as f32;
            for l in 0..16 {
                let byte = qs[si * 16 + l];
                vals[si * 32 + l] = dl * KVALUES_IQ4NL_TEST[(byte & 0xF) as usize] as f32;
                vals[si * 32 + l + 16] = dl * KVALUES_IQ4NL_TEST[(byte >> 4) as usize] as f32;
            }
        }
        out.extend_from_slice(&vals);
    }
    out
}

// ---- Q2_K helpers (block=256: 16-byte scales[16] (low nibble=4-bit scale, high nibble=4-bit
// min) + 64-byte qs (2-bit codes) + f16 d + f16 dmin = 84 bytes) — mirrors
// `native_gemm_mmq_q2_k`'s decode exactly: min-carrying (like Q4_K/Q5_K, MINUS convention:
// `y = d*(sc&0xF)*q2 - dmin*(sc>>4)`) but with 16-element sub-block granularity (one whole
// byte per sub-block, no 6-bit packing) — Llama-4-Scout's shipped gate/up MoE format. The
// byte/shift mapping (`base(si) = 32*(si>>3) + 16*(si&1)`, `shift(si) = 2*((si&7)>>1)`) is
// ground-truthed against infr-gguf's dequant/affine.rs Q2_K reference (and the shader's own doc).
// Same internal-round-trip-only caveat as the Q4_K/Q5_K helpers (this is a self-consistent
// encoder for test data, not a bit-exact ggml quantizer — only the DECODER must match the GPU
// shader exactly).
pub(super) fn q2_k(x: &[f32]) -> Vec<u8> {
    let base = |si: usize| 32 * (si >> 3) + 16 * (si & 1);
    let shift = |si: usize| 2 * ((si & 7) >> 1);
    let mut out = Vec::with_capacity(x.len() / 256 * 84);
    for blk in x.chunks(256) {
        let mut sub_lo = [0f32; 16];
        let mut sub_sc = [0f32; 16];
        for (si, sub) in blk.chunks(16).enumerate() {
            let lo = sub.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = sub.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            sub_lo[si] = lo;
            sub_sc[si] = ((hi - lo) / 3.0).max(1e-8);
        }
        let d = sub_sc.iter().cloned().fold(0f32, f32::max) / 15.0;
        let dmin = sub_lo
            .iter()
            .cloned()
            .fold(0f32, |m, v| m.max(v.abs()))
            .max(1e-8)
            / 15.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let idmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };
        let mut scales = [0u8; 16];
        let mut sc = [0u32; 16];
        let mut mn = [0u32; 16];
        for si in 0..16 {
            sc[si] = ((sub_sc[si] * id).round() as i32).clamp(0, 15) as u32;
            mn[si] = ((sub_lo[si].abs() * idmin).round() as i32).clamp(0, 15) as u32;
            scales[si] = (sc[si] | (mn[si] << 4)) as u8;
        }
        out.extend_from_slice(&scales);
        let mut qs = [0u8; 64];
        for si in 0..16 {
            let scale = d * sc[si] as f32;
            let min = dmin * mn[si] as f32;
            let iscale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let b = base(si);
            let sh = shift(si);
            for l in 0..16 {
                let v = blk[si * 16 + l];
                let q = (((v - min) * iscale).round() as i32).clamp(0, 3) as u8;
                qs[b + l] |= q << sh;
            }
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
    }
    out
}

pub(super) fn deq_q2_k(bytes: &[u8]) -> Vec<f32> {
    let base = |si: usize| 32 * (si >> 3) + 16 * (si & 1);
    let shift = |si: usize| 2 * ((si & 7) >> 1);
    let mut out = Vec::with_capacity(bytes.len() / 84 * 256);
    for blk in bytes.chunks(84) {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = half::f16::from_le_bytes([blk[80], blk[81]]).to_f32();
        let dmin = half::f16::from_le_bytes([blk[82], blk[83]]).to_f32();
        for (si, &scb) in scales.iter().enumerate() {
            let scale = d * (scb & 0xF) as f32;
            let min = dmin * (scb >> 4) as f32;
            let b = base(si);
            let sh = shift(si);
            for l in 0..16 {
                let q = (qs[b + l] >> sh) & 3;
                out.push(scale * q as f32 - min);
            }
        }
    }
    out
}

// ---- Q3_K helpers (block=256: 32-byte hmask + 64-byte qs (2-bit) + 12-byte packed 6-bit
// scales + f16 d = 110 bytes) — mirrors `native_gemm_mmq_q3_k`'s decode exactly: SYMMETRIC (no
// min, unlike Q2_K/Q4_K/Q5_K), `y = d*(sc6-32)*(q3u-4)` with q3u = 2 low bits from `qs` OR'd
// with a high bit from `hmask` — Llama-4-Scout's shipped down-projection MoE format. Same
// byte/shift mapping as Q2_K for the low 2 bits; `hmask` bit position cycles
// `4*(si>>3) + ((si&7)>>1)` within byte `16*(si&1)+l`. Scale packing follows llama.cpp's
// 4-word bit-interleave (`sc3` in the shader); this encoder inverts it directly (no need for
// the CPU reference's SIMD-vectorized reconstruction — one scalar per sub-block suffices for
// test-data synthesis). Same internal-round-trip-only caveat as the other K-quant helpers.
pub(super) fn q3_k(x: &[f32]) -> Vec<u8> {
    let base = |si: usize| 32 * (si >> 3) + 16 * (si & 1);
    let shift = |si: usize| 2 * ((si & 7) >> 1);
    let hbit = |si: usize| 4 * (si >> 3) + ((si & 7) >> 1);
    let mut out = Vec::with_capacity(x.len() / 256 * 110);
    for blk in x.chunks(256) {
        let mut sub_sc = [0f32; 16]; // per-sub-block (max abs)/3, sign-agnostic
        for (si, sub) in blk.chunks(16).enumerate() {
            let amax = sub.iter().cloned().fold(0f32, |m, v| m.max(v.abs()));
            sub_sc[si] = (amax / 3.0).max(1e-8);
        }
        let d = sub_sc.iter().cloned().fold(0f32, f32::max) / 31.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        // signed 6-bit scale in [-32, 31]; keep it positive here (>=1) since a real 3-bit
        // symmetric quantizer never needs a negative overall sub-block scale for this
        // synthetic (non-adversarial) test data.
        let mut s6 = [0i32; 16];
        for si in 0..16 {
            s6[si] = ((sub_sc[si] * id).round() as i32).clamp(1, 31);
        }
        // Pack s6 (stored as sc6+32, i.e. 33..63) into the 12-byte scales_raw using the SAME
        // byte-wise scheme `sc3()` decodes (inverse of that function).
        let mut sr = [0u8; 12];
        for (si, &s) in s6.iter().enumerate() {
            let val = (s + 32) as u8; // 0..63
            let k = si >> 2;
            let bi = si & 3;
            let lo4 = val & 0xF;
            let hi2 = (val >> 4) & 3;
            match k {
                0 => {
                    sr[bi] |= lo4;
                    sr[8 + bi] |= hi2;
                }
                1 => {
                    sr[4 + bi] |= lo4;
                    sr[8 + bi] |= hi2 << 2;
                }
                2 => {
                    sr[bi] |= lo4 << 4;
                    sr[8 + bi] |= hi2 << 4;
                }
                _ => {
                    sr[4 + bi] |= lo4 << 4;
                    sr[8 + bi] |= hi2 << 6;
                }
            }
        }
        out.extend_from_slice(&[0u8; 32]); // hmask placeholder, filled below
        let hmask_start = out.len() - 32;
        let mut qs = [0u8; 64];
        for si in 0..16 {
            let scale = d * s6[si] as f32;
            let iscale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let b = base(si);
            let sh = shift(si);
            let hb = hbit(si);
            for l in 0..16 {
                let v = blk[si * 16 + l];
                let q3u = (((v * iscale) + 4.0).round() as i32).clamp(0, 7) as u8;
                qs[b + l] |= (q3u & 3) << sh;
                if q3u & 4 != 0 {
                    let hbyte_idx = hmask_start + 16 * (si & 1) + l;
                    out[hbyte_idx] |= 1 << hb;
                }
            }
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&sr);
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
    }
    out
}

pub(super) fn deq_q3_k(bytes: &[u8]) -> Vec<f32> {
    let base = |si: usize| 32 * (si >> 3) + 16 * (si & 1);
    let shift = |si: usize| 2 * ((si & 7) >> 1);
    let hbit = |si: usize| 4 * (si >> 3) + ((si & 7) >> 1);
    let sc3 = |sr: &[u8], si: usize| -> i32 {
        let k = si >> 2;
        let bi = si & 3;
        let a = sr[bi] as u32;
        let b = sr[4 + bi] as u32;
        let c = sr[8 + bi] as u32;
        let val = match k {
            0 => (a & 0xF) | ((c & 3) << 4),
            1 => (b & 0xF) | (((c >> 2) & 3) << 4),
            2 => ((a >> 4) & 0xF) | (((c >> 4) & 3) << 4),
            _ => ((b >> 4) & 0xF) | (((c >> 6) & 3) << 4),
        };
        val as i32 - 32
    };
    let mut out = Vec::with_capacity(bytes.len() / 110 * 256);
    for blk in bytes.chunks(110) {
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sr = &blk[96..108];
        let d = half::f16::from_le_bytes([blk[108], blk[109]]).to_f32();
        for si in 0..16usize {
            let s = sc3(sr, si);
            let scale = d * s as f32;
            let b = base(si);
            let sh = shift(si);
            let hb = hbit(si);
            for l in 0..16 {
                let low2 = (qs[b + l] >> sh) & 3;
                let high = (hmask[16 * (si & 1) + l] >> hb) & 1;
                let q3u = low2 | (high << 2);
                out.push(scale * (q3u as f32 - 4.0));
            }
        }
    }
    out
}
