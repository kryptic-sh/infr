use super::*;
use crate::quant::{quantize_q8, quantize_q8_32};
// These pack/gemm helpers exist only on x86_64 (AVX2/AVX512-VNNI); the tests that use them
// gate their bodies on the same arch, so the import must be gated too or it fails to resolve
// on aarch64.
#[cfg(target_arch = "x86_64")]
use crate::repack::{
    GemmOut, MAX_TILE_TOKENS, PackedTile, q4k_gemm_group_out, q4k_pack, q6k_pack_and_gemm_group,
};
use infr_core::tensor::DType;
use infr_gguf::dequant::dequant_block;

mod act;
#[cfg(target_arch = "x86_64")]
mod avxvnni;
mod block32;
mod dots;
mod fp4;
mod iq4xs;
mod iquant;
mod q2k;
mod q3k;
mod q4k;
mod q5k;
mod q6k;
mod q8_0;
mod ternary;

/// Advances `seed` one step of `rngr::Lcg64` and returns the new state; the callers keep their
/// seeds as plain `u64`.
fn lcg(seed: &mut u64) -> u64 {
    *seed = rngr::Lcg64::new(*seed).next_u64();
    *seed
}
fn det_bytes(n: usize, mut seed: u64) -> Vec<u8> {
    (0..n).map(|_| (lcg(&mut seed) >> 33) as u8).collect()
}
fn det_x(n: usize, mut seed: u64) -> Vec<f32> {
    (0..n)
        .map(|_| ((lcg(&mut seed) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
        .collect()
}
fn put_f16(b: &mut [u8], v: f32) {
    b.copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
}

/// The reference activation the integer kernels actually see: `d8 * q8` per super-block.
fn dequant_q8(q8: &Q8) -> Vec<f32> {
    let mut x = vec![0f32; q8.qs.len()];
    for (b, &d) in q8.d.iter().enumerate() {
        for i in 0..256 {
            x[b * 256 + i] = d * q8.qs[b * 256 + i] as f32;
        }
    }
    x
}
/// The reference activation the `_32` native-block int8 kernels actually see: `d*q8` per 32-block.
fn dequant_q8_32(q8: &Q8x32) -> Vec<f32> {
    let mut x = vec![0f32; q8.qs.len()];
    for (b, &d) in q8.d.iter().enumerate() {
        for i in 0..32 {
            x[b * 32 + i] = d * q8.qs[b * 32 + i] as f32;
        }
    }
    x
}
fn rel_err(got: f32, want: f32) -> f32 {
    (got - want).abs() / want.abs().max(1.0)
}

/// Build `nb` real 20-byte Q4_1 blocks: fixed per-block `d`/`m`, random nibbles (both halves
/// exercised). `d`/`m` land weights at Q4_0 scale so the int8-activation dot tracks the
/// full-precision reference within a tight tolerance.
fn build_q4_1(nb: usize, d: f32, m: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 20, seed);
    for k in 0..nb {
        put_f16(&mut w[k * 20..k * 20 + 2], d);
        put_f16(&mut w[k * 20 + 2..k * 20 + 4], m);
    }
    w
}

/// Build `nb` real 24-byte Q5_1 blocks: fixed per-block `d`/`m`, random `qh`+`qs` (both nibble
/// halves AND the 5th `qh` bit exercised). `d`/`m` land weights at Q4_0 scale so the
/// int8-activation dot tracks the full-precision reference within a tight tolerance.
fn build_q5_1(nb: usize, d: f32, m: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 24, seed);
    for k in 0..nb {
        put_f16(&mut w[k * 24..k * 24 + 2], d);
        put_f16(&mut w[k * 24 + 2..k * 24 + 4], m);
    }
    w
}

/// Build `nb` real 18-byte IQ4_NL blocks: fixed per-block `d`, random `qs` nibbles (both halves
/// exercised, every code 0..15 reachable). Any byte pattern is a legal IQ4_NL block.
fn build_iq4nl(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 18, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 18..b * 18 + 2], d);
    }
    w
}

/// Build `nb` real 17-byte MXFP4 blocks with the E8M0 scale byte clamped to a narrow band
/// (`127..130` → `d ∈ {0.5, 1, 2}`) so the codebook · f32-activation reference stays well inside
/// f32 range (the full E8M0 range spans 2^-127..2^127, which overflows/underflows the reference
/// dot) AND the per-block `d` dynamic range stays small (4×). A wide `d` spread lets one
/// high-scale block's absolute contribution dwarf the (mean-zero) total, amplifying that block's
/// lossy int8-activation-quant error past the tolerance; keeping the band narrow keeps the
/// end-to-end reference well-conditioned, exactly as IQ4_NL's fixed-`d` reference is. `qs` bytes
/// stay fully random (both nibble halves, every code reachable); the full `e` range is exercised
/// against the scalar oracle by the bit-identity test instead.
fn build_mxfp4_band(nb: usize, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 17, seed);
    for b in 0..nb {
        w[b * 17] = 127 + (w[b * 17] % 3); // e ∈ {127,128,129} → d ∈ {0.5,1,2}
    }
    w
}

/// Build `nb` real 36-byte NVFP4 blocks with the four UE4M3 scale bytes clamped to a moderate
/// band (`64..72` → exp 8, `d ∈ [1.0, 1.875]`) so the codebook · f32-activation reference
/// stays well inside f32 range and the per-sub-block `d` dynamic range stays small (like the
/// MXFP4 band builder). `qs` bytes stay fully random (both nibble halves, every code reachable);
/// the full UE4M3 scale range is exercised against the scalar oracle by the bit-identity test.
fn build_nvfp4_band(nb: usize, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 36, seed);
    for b in 0..nb {
        for s in 0..4usize {
            // exp 8 (bytes 64..71); mantissa spans the low 3 bits → d ∈ [1.0, 1.875]. Keeping the
            // per-sub-block scale spread tight (1.875×) bounds the int8-activation-quant error a
            // wide spread would amplify through the mean-zero (cancelling) codebook dot.
            w[b * 36 + s] = 64 + (w[b * 36 + s] % 8);
        }
    }
    w
}

/// Build `nb` real 136-byte IQ4_XS super-blocks with a fixed `d` and otherwise random (but
/// structurally valid) `scales_h`/`scales_l`/`qs` bytes — any byte pattern is a legal IQ4_XS
/// block (6-bit `ls` from arbitrary bits, 4-bit codes are nibbles 0–15). The full `ls` range
/// (0..63) and every code is exercised — used by the bit-identity oracle test.
fn build_iq4xs_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 136, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 136..b * 136 + 2], d);
    }
    w
}

/// Build `nb` fully-random 82-byte IQ2_S super-blocks with a fixed `d`. Every byte pattern is a
/// legal IQ2_S block: the grid index is 10-bit into the 1024-entry `IQ2S_GRID`, and the sign /
/// scale bytes are arbitrary — so random bytes exercise the full grid, all `KMASK_IQ2XS` sign
/// combinations, both 4-bit scale nibbles, and every 2-bit `qh` high-bit pattern.
fn build_iq2s_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 82, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 82..b * 82 + 2], d);
    }
    w
}

/// Build `nb` fully-random 66-byte IQ2_XXS super-blocks with a fixed `d`. Every byte pattern is a
/// legal IQ2_XXS block: each 8-bit grid index selects into the 256-entry `IQ2XXS_GRID`, each 7-bit
/// sign index into the 128-entry `KSIGNS_IQ2XS`, and the 4-bit scale magnitude (`aux1>>28`) is
/// arbitrary — so random bytes exercise the full grid, all sign masks, and every scale nibble.
fn build_iq2xxs_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 66, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 66..b * 66 + 2], d);
    }
    w
}

/// Build `nb` random 66-byte TQ2_0 super-blocks with a fixed `d`. TQ2_0 has NO structural
/// constraints on `qs`: every one of the 64 bytes packs four arbitrary 2-bit codes `q ∈ 0..3`,
/// so fully-random bytes exercise all four code values (→ all `(q − 1) ∈ {−1,0,1,2}` weights) in
/// every block. Only the trailing f16 `d` is pinned.
fn build_tq2_0_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 66, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 66 + 64..b * 66 + 66], d);
    }
    w
}

/// Build `nb` random blocks of the TQ1_0 codec on `QK`-element blocks (54-byte TQ1_0 at 256,
/// 28-byte PTQ1_0 at 128) with a fixed `d`. The base-3 packing places NO constraint on
/// `qs`/`qh`: EVERY byte value 0..255 is a legal base-3 packing (the digit extraction
/// `((b·POW3[n])·3 >> 8)` maps any byte to five ternary digits ∈ 0..2), so fully-random bytes
/// exercise all three dequant weight values (`(digit − 1) ∈ {−1,0,1}`) across the block. Only
/// the trailing f16 `d` is pinned.
fn build_tq1_0_rand<const QK: usize>(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let bpb = infr_gguf::block_layout(if QK == 256 {
        DType::Tq1_0
    } else {
        DType::Ptq1_0
    })
    .1;
    assert_eq!(bpb, (QK - 4 * QK / 64) / 5 + QK / 64 + 2);
    let mut w = det_bytes(nb * bpb, seed);
    for b in 0..nb {
        put_f16(&mut w[b * bpb + bpb - 2..b * bpb + bpb], d);
    }
    w
}

/// Build `nb` random blocks of the Q1_0 codec on `QK`-element blocks with a fixed leading `d`:
/// every byte is a legal set of eight sign bits.
fn build_q1_0_rand<const QK: usize>(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let bpb = 2 + QK / 8;
    let mut w = det_bytes(nb * bpb, seed);
    for b in 0..nb {
        put_f16(&mut w[b * bpb..b * bpb + 2], d);
    }
    w
}

/// Build `nb` random 50-byte IQ1_S super-blocks with a fixed `d`. Every generated block is a
/// legal IQ1_S block: `qs[32]` are the low 8 bits of each 11-bit grid index and the `qh[8]`
/// `u16`s supply the high 3 bits per group (`(qh>>3l)&7`) → any 11-bit index ∈ 0..2047 hits the
/// 2048-entry `IQ1S_GRID`. The per-sub-block scale bits `(qh>>12)&7` are drawn across their full
/// 0..7 range and the `0x8000` delta-sign bit across {0,1}, so both `dl` magnitudes and both
/// `delta` signs are exercised (per the TDD requirement).
fn build_iq1s_rand(nb: usize, d: f32, mut seed: u64) -> Vec<u8> {
    let mut w = vec![0u8; nb * 50];
    for b in 0..nb {
        let blk = &mut w[b * 50..b * 50 + 50];
        put_f16(&mut blk[0..2], d);
        // qs[32]: random grid low bytes.
        for j in 0..32usize {
            blk[2 + j] = (lcg(&mut seed) >> 33) as u8;
        }
        // qh[16] = 8 × u16 LE. Low 12 bits carry the per-group grid high bits (3 bits each for
        // l=0..3, i.e. bits 0..11); bits 12..14 are the scale, bit 15 the delta sign.
        for ib in 0..8usize {
            let low = (lcg(&mut seed) >> 20) as u16 & 0x0fff;
            let scale = (lcg(&mut seed) % 8) as u16; // (qh>>12)&7 across 0..7 → both dl mags
            let sign = ((lcg(&mut seed) >> 40) & 1) as u16; // 0x8000 across both delta signs
            let qh = low | (scale << 12) | (sign << 15);
            blk[34 + 2 * ib..34 + 2 * ib + 2].copy_from_slice(&qh.to_le_bytes());
        }
    }
    w
}

/// Build `nb` random 56-byte IQ1_M super-blocks with a fixed `d`. Every generated block is a
/// legal IQ1_M block: `qs[32]` supply the low 8 bits of each grid index and each `qh` byte's low
/// bits supply the 3 high bits (`(qh<<8|<<4)&0x700`) per group → any 11-bit index ∈ 0..2047 hits
/// the 2048-entry `IQ1S_GRID`. The four `u16` scale words carry random 12-bit low halves (so the
/// per-16 `dl1`/`dl2` nibbles `(sc >> {0,3,6,9}) & 7` span 0..7) with `d`'s f16 bits packed into
/// their high nibbles (the `dequant` d-extraction round-trips). The `qh` `0x08`/`0x80` delta
/// bits are drawn fully random so both per-8 delta signs are exercised (per the TDD requirement).
fn build_iq1m_rand(nb: usize, d: f32, mut seed: u64) -> Vec<u8> {
    let d_bits = half::f16::from_f32(d).to_bits();
    let mut w = vec![0u8; nb * 56];
    for b in 0..nb {
        let blk = &mut w[b * 56..b * 56 + 56];
        // qs[32]: random grid low bytes.
        for q in &mut blk[..32] {
            *q = (lcg(&mut seed) >> 33) as u8;
        }
        // qh[16]: random — low 3 bits = grid high, bit3/bit7 = delta signs, bits4-6 = grid high.
        for j in 0..16usize {
            blk[32 + j] = (lcg(&mut seed) >> 33) as u8;
        }
        // scales[8] = 4 × u16 LE. Low 12 bits carry the per-16 scale nibbles; the high nibble of
        // word i carries nibble i of d_bits so `dequant`'s d-extraction reconstructs `d`.
        for i in 0..4usize {
            let low = (lcg(&mut seed) >> 20) as u16 & 0x0fff;
            let d_nib = (d_bits >> (4 * i)) & 0xf;
            let sc = low | (d_nib << 12);
            blk[48 + 2 * i..48 + 2 * i + 2].copy_from_slice(&sc.to_le_bytes());
        }
    }
    w
}

/// Build `nb` fully-random 74-byte IQ2_XS super-blocks with a fixed `d`. Every byte pattern is a
/// legal IQ2_XS block: each `u16` in `qs` splits into a 9-bit grid index (`&511`) into the
/// 512-entry `IQ2XS_GRID` and a 7-bit sign index (`>>9`) into the 128-entry `KSIGNS_IQ2XS`, and
/// the scale bytes are arbitrary — so random bytes exercise the full grid, all sign masks, and
/// both 4-bit scale nibbles.
fn build_iq2xs_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 74, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 74..b * 74 + 2], d);
    }
    w
}

/// Build `nb` fully-random 110-byte IQ3_S super-blocks with a fixed `d`. Every byte pattern is a
/// legal IQ3_S block: each grid index is 9-bit (8 low bits from `qs`, 1 high bit from `qh`) into
/// the 512-entry `IQ3S_GRID`, and the sign / scale bytes are arbitrary — so random bytes exercise
/// the full grid, all `KMASK_IQ2XS` sign combinations, both 4-bit scale nibbles, and every `qh`
/// high-bit pattern.
fn build_iq3s_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 110, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 110..b * 110 + 2], d);
    }
    w
}

/// Build `nb` fully-random 98-byte IQ3_XXS super-blocks with a fixed `d`. Every byte pattern is a
/// legal IQ3_XXS block: each grid index is an 8-bit index into the 256-entry `IQ3XXS_GRID`, and
/// the scales-and-signs `aux32` words are arbitrary — so random bytes exercise the full grid, all
/// `KMASK_IQ2XS` sign combinations (via every `KSIGNS_IQ2XS` entry) and every top-nibble scale.
fn build_iq3xxs_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 98, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 98..b * 98 + 2], d);
    }
    w
}

/// Build `nb` fully-random 84-byte Q2_K super-blocks with fixed `d`/`dmin` — every scale nibble
/// (0–15), min nibble (0–15) and 2-bit code (0–3) is exercised. Any byte pattern is a legal
/// Q2_K block. Used by the bit-identity oracle test.
fn build_q2k_rand(nb: usize, d: f32, dmin: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 84, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 84 + 80..b * 84 + 82], d);
        put_f16(&mut w[b * 84 + 82..b * 84 + 84], dmin);
    }
    w
}

/// Build `nb` fully-random 110-byte Q3_K super-blocks with fixed `d` — every 2-bit `qs` field,
/// `hmask` bit-plane and 6-bit packed scale is exercised (any byte pattern is a legal Q3_K
/// block). Used by the bit-identity oracle test.
fn build_q3k_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 110, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 110 + 108..b * 110 + 110], d);
    }
    w
}

// ── Op::Linear dispatch: awkward-in_f coverage for EVERY weight quant dtype ───────────────
//
// A *routing* mistake is one the kernel-direct tests cannot see: a dispatch in `exec/linear.rs`
// that picks the 256-superblock `quantize_q8` activation for a NATIVE 32-block Q8_0 weight makes
// `vec_dot_q8_0`'s `nb = in_f/256` silently drop the sub-256 tail (gemma3-1b's `in_f = 1152 =
// 4.5×256` sums only 1024 of 1152 elements). Only driving the real graph executor can show that.
// This test builds a small `Op::Linear` graph per dtype and runs it through the actual
// `CpuBackend::execute` path at a format-valid but non-256 (or non-super-block) `in_f`, for BOTH
// the m==1 (single-row) and m>1 (batch) dispatch arms, and checks the output against the
// full-precision `dequant_block`·f32-activation reference. The only error source is the lossy int8
// activation quant, so the tolerance is 2e-2 of the output's dynamic range: a truncated tail shifts
// every output far past that.
#[test]
fn op_linear_dispatch_awkward_in_f_all_quants() {
    use crate::CpuBackend;
    use infr_core::backend::{Backend, Bindings, BufferUsage};
    use infr_core::graph::{Graph, Op};
    use infr_core::tensor::TensorDesc;

    // f32 reference: out[r*out_f + o] = Σ_k x[r*in_f+k] · w[o*in_f+k].
    fn ref_linear(x: &[f32], w: &[f32], m: usize, in_f: usize, out_f: usize) -> Vec<f32> {
        let mut out = vec![0f32; m * out_f];
        for r in 0..m {
            for o in 0..out_f {
                out[r * out_f + o] =
                    dot_scalar(&w[o * in_f..o * in_f + in_f], &x[r * in_f..r * in_f + in_f]);
            }
        }
        out
    }

    // Drive ONE Op::Linear through the real CPU graph executor and read the Output back.
    fn run_linear(
        dtype: DType,
        wbytes: &[u8],
        xs: &[f32],
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Vec<f32> {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let w = g.weight(TensorDesc::new(vec![out_f, in_f], dtype));
        let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst,
            m: m as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        let be = CpuBackend::new();
        let alloc_upload = |bytes: &[u8]| -> Box<dyn infr_core::backend::Buffer> {
            let b = be
                .alloc(bytes.len().max(4), BufferUsage::Activations)
                .unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = alloc_upload(bytemuck::cast_slice(xs));
        let wb = alloc_upload(wbytes);
        let ob = be
            .alloc((m * out_f * 4).max(4), BufferUsage::Activations)
            .unwrap();
        let mut binds = Bindings::new();
        binds.bind(x, xb.as_ref());
        binds.bind(w, wb.as_ref());
        binds.bind(dst, ob.as_ref());
        let plan = be.compile(&g).unwrap();
        be.execute(plan.as_ref(), &binds).unwrap();
        let mut bytes = vec![0u8; m * out_f * 4];
        be.download(ob.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
    }

    // Valid GGUF bytes for `tb` format-blocks (the whole [out_f, in_f] tensor is just a flat run
    // of blocks). Reuses the per-dtype block builders the kernel tests already validate; the
    // few "legacy" formats without a helper are trivial (fixed f16 scale + random codes).
    fn synth(dtype: DType, tb: usize) -> Vec<u8> {
        let put_scale = |bpb: usize, doff: usize, dval: f32, seed: u64| -> Vec<u8> {
            let mut w = det_bytes(tb * bpb, seed);
            for k in 0..tb {
                put_f16(&mut w[k * bpb + doff..k * bpb + doff + 2], dval);
            }
            w
        };
        match dtype {
            DType::Q4_0 => put_scale(18, 0, 0.03, 501),
            DType::Q5_0 => put_scale(22, 0, 0.03, 502),
            DType::Q8_0 => put_scale(34, 0, 0.03, 503),
            DType::Q2_0 => put_scale(18, 0, 0.03, 504),
            DType::Pq2_0 => put_scale(34, 0, 0.03, 525),
            DType::Q6K => put_scale(210, 208, 0.04, 505),
            DType::Q4K => {
                let mut w = det_bytes(tb * 144, 506);
                for k in 0..tb {
                    put_f16(&mut w[k * 144..k * 144 + 2], 0.05);
                    put_f16(&mut w[k * 144 + 2..k * 144 + 4], 0.015);
                }
                w
            }
            DType::Q5K => {
                let mut w = det_bytes(tb * 176, 507);
                for k in 0..tb {
                    put_f16(&mut w[k * 176..k * 176 + 2], 0.05);
                    put_f16(&mut w[k * 176 + 2..k * 176 + 4], 0.01);
                }
                w
            }
            DType::Q4_1 => build_q4_1(tb, 0.02, -0.01, 508),
            DType::Q5_1 => build_q5_1(tb, 0.02, -0.01, 509),
            DType::Q2K => build_q2k_rand(tb, 0.05, 0.015, 510),
            DType::Q3K => build_q3k_rand(tb, 0.05, 511),
            DType::Iq4Nl => build_iq4nl(tb, 0.02, 512),
            DType::Iq4Xs => build_iq4xs_rand(tb, 0.05, 513),
            DType::Iq2S => build_iq2s_rand(tb, 0.05, 514),
            DType::Iq2Xs => build_iq2xs_rand(tb, 0.05, 515),
            DType::Iq2Xxs => build_iq2xxs_rand(tb, 0.05, 516),
            DType::Iq3S => build_iq3s_rand(tb, 0.05, 517),
            DType::Iq3Xxs => build_iq3xxs_rand(tb, 0.05, 518),
            DType::Iq1S => build_iq1s_rand(tb, 0.05, 519),
            DType::Iq1M => build_iq1m_rand(tb, 0.05, 520),
            DType::Tq1_0 => build_tq1_0_rand::<256>(tb, 0.05, 521),
            DType::Ptq1_0 => build_tq1_0_rand::<128>(tb, 0.05, 526),
            DType::Q1_0 => build_q1_0_rand::<128>(tb, 0.05, 527),
            DType::Pq1_0 => build_q1_0_rand::<64>(tb, 0.05, 528),
            DType::Tq2_0 => build_tq2_0_rand(tb, 0.05, 522),
            // `_band` variants clamp the per-block exponent/scale to a narrow range: the
            // fully-random `e`/UE4M3 byte spans 2^±127, which overflows the f32 reference dot.
            DType::Mxfp4 => build_mxfp4_band(tb, 523),
            DType::Nvfp4 => build_nvfp4_band(tb, 524),
            other => panic!("synth: unhandled dtype {other:?}"),
        }
    }

    // (dtype, weight-block elems, awkward in_f set). Every in_f is a whole number of weight
    // blocks (format-valid) but deliberately NOT super-block-friendly — the exact shape that
    // exposed the Q8_0 mis-route: 1152/320 are ×32 not ×256; 128/320 are ×64 not ×256.
    let cases: &[(DType, usize, &[usize])] = &[
        // 32-block quants → Q8x32 activation; in_f ×32 but not ×256.
        (DType::Q4_0, 32, &[1152, 320]),
        (DType::Q4_1, 32, &[1152, 320]),
        (DType::Q5_0, 32, &[1152, 320]),
        (DType::Q5_1, 32, &[1152, 320]),
        (DType::Q8_0, 32, &[1152, 320]),
        (DType::Iq4Nl, 32, &[1152, 320]),
        (DType::Mxfp4, 32, &[1152, 320]),
        // 64-block quants → Q8x32 activation, 2 sub-blocks/block; in_f ×64 but not ×256.
        (DType::Q2_0, 64, &[128, 320]),
        (DType::Nvfp4, 64, &[128, 320]),
        // 128-block PQ2_0 and PTQ1_0 → Q8x32 activation, 4 sub-blocks/block; in_f ×128 but
        // not ×256.
        (DType::Pq2_0, 128, &[128, 384]),
        (DType::Ptq1_0, 128, &[128, 384]),
        (DType::Q1_0, 128, &[128, 384]),
        // 64-block PQ1_0 → Q8x32 activation, 2 sub-blocks/block; in_f ×64 but not ×128.
        (DType::Pq1_0, 64, &[64, 320]),
        // 256-block quants → Q8 super-block activation; both in_f are ×256 (all valid).
        (DType::Q4K, 256, &[256, 512]),
        (DType::Q5K, 256, &[256, 512]),
        (DType::Q6K, 256, &[256, 512]),
        (DType::Q2K, 256, &[256, 512]),
        (DType::Q3K, 256, &[256, 512]),
        (DType::Iq4Xs, 256, &[256, 512]),
        (DType::Iq2S, 256, &[256, 512]),
        (DType::Iq2Xs, 256, &[256, 512]),
        (DType::Iq2Xxs, 256, &[256, 512]),
        (DType::Iq3S, 256, &[256, 512]),
        (DType::Iq3Xxs, 256, &[256, 512]),
        (DType::Iq1S, 256, &[256, 512]),
        (DType::Iq1M, 256, &[256, 512]),
        (DType::Tq1_0, 256, &[256, 512]),
        (DType::Tq2_0, 256, &[256, 512]),
    ];

    // out_f = 13: odd and > 8, so the m>1 arm exercises Q4_K/Q6_K's 8-row batch group PLUS the
    // 2-row pair and the odd single-row remainder tails.
    let out_f = 13usize;
    for &(dtype, blk, in_fs) in cases {
        for &in_f in in_fs {
            let tb = out_f * (in_f / blk);
            let wbytes = synth(dtype, tb);
            let wref = dequant_block(dtype, &wbytes).unwrap();
            assert_eq!(wref.len(), out_f * in_f, "{dtype:?}: dequant length");
            for &m in &[1usize, 5] {
                let xs = det_x(m * in_f, 900 + in_f as u64 + m as u64);
                let got = run_linear(dtype, &wbytes, &xs, m, in_f, out_f);
                let reference = ref_linear(&xs, &wref, m, in_f, out_f);
                // Absolute tolerance = 2e-2 × the output's dynamic range: robust to isolated
                // near-zero (cancelled) outputs, yet a truncated/mis-routed dot moves the
                // large-magnitude outputs by a big fraction of that range and is caught.
                let scale = reference.iter().fold(1e-3f32, |a, &v| a.max(v.abs()));
                for (i, (&g_i, &r_i)) in got.iter().zip(reference.iter()).enumerate() {
                    let diff = (g_i - r_i).abs();
                    assert!(
                        diff <= 2e-2 * scale,
                        "{dtype:?} in_f={in_f} m={m} out[{i}]: got {g_i}, want {r_i} (|diff| {diff} > {})",
                        2e-2 * scale,
                    );
                }
            }
        }
    }
}

// ── SIMD tier agreement ────────────────────────────────────────────────────────────────────
//
// Every `vec_dot_*` is a runtime dispatch (avx512vnni → avx512bw → avx2 → scalar), so a plain
// test run would only exercise the top tier the test box has. `tier_tests` runs every family
// through its dispatcher at every tier the host has and holds it to the scalar tier's bits;
// the tests below pin particular kernels' edge cases.

/// The AVX-512BW single-row Q4_K and Q6_K kernels fold the scales into the widening
/// multiply but keep the integer sums exact, so they must give the scalar kernels' bits, not
/// just a close value: over several rows and widths of one to eight super-blocks, with an
/// activation whose first block is zero (`d = 0`) where there are several, and at the edges
/// of the scale, code and activation ranges, where an intermediate would saturate first.
#[cfg(target_arch = "x86_64")]
#[test]
fn q4k_q6k_avx512bw_match_the_scalar_kernels_bitwise() {
    if !is_x86_feature_detected!("avx512bw") {
        infr_testkit::note_skip(&"q4k_q6k_avx512bw_match_the_scalar_kernels_bitwise: no avx512bw");
        return;
    }
    let mut ran = 0;
    for nb in [1usize, 3, 8] {
        let in_f = nb * 256;
        // A zeroed first block (`d = 0` there) once the row has other blocks to carry it.
        let mut xs = vec![det_x(in_f, 0x5CA1E + nb as u64)];
        if nb > 1 {
            let mut x0 = det_x(in_f, 0xB17 + nb as u64);
            x0[..256].fill(0.0);
            xs.push(x0);
        }
        for x in xs {
            let q8 = quantize_q8(&x);
            for seed in 0..6u32 {
                let w4 = infr_testkit::synth_weight(DType::Q4K, in_f, 0x4B + seed);
                let w6 = infr_testkit::synth_weight(DType::Q6K, in_f, 0x6B + seed);
                // SAFETY: AVX-512BW was detected above; the kernels check their own lengths.
                let (s4, v4) = (vec_dot_q4k_scalar(&w4, &q8, in_f), unsafe {
                    vec_dot_q4k_avx512bw(&w4, &q8, in_f)
                });
                // SAFETY: AVX-512BW was detected above; the kernels check their own lengths.
                let (s6, v6) = (vec_dot_q6k_scalar(&w6, &q8, in_f), unsafe {
                    vec_dot_q6k_avx512bw(&w6, &q8, in_f)
                });
                assert_eq!(
                    v4.to_bits(),
                    s4.to_bits(),
                    "q4k nb={nb} seed={seed}: {v4} vs {s4}"
                );
                assert_eq!(
                    v6.to_bits(),
                    s6.to_bits(),
                    "q6k nb={nb} seed={seed}: {v6} vs {s6}"
                );
                assert!(s4 != 0.0 && s6 != 0.0, "vacuous case nb={nb} seed={seed}");
                ran += 1;
            }
        }
    }
    assert_eq!(ran, 30);

    // The ranges' edges: every 6-bit scale and min at 63 (Q4_K), every int8 scale at 127 and
    // at -128 (Q6_K), codes all at their top (15 / 63), all zero and mixed, against
    // activations that quantize to +127 everywhere, -127 everywhere and alternating.
    let nb = 2usize;
    let in_f = nb * 256;
    let acts: [Vec<f32>; 3] = [
        vec![1.0; in_f],
        vec![-1.0; in_f],
        (0..in_f)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect(),
    ];
    let mut edges = 0;
    for x in &acts {
        let q8 = quantize_q8(x);
        assert!(
            q8.qs.iter().all(|&q| q.abs() == 127),
            "activation is not at its edge"
        );
        for code in [0xFFu8, 0x00, 0xA5] {
            let mut w4 = vec![code; nb * 144];
            for b in 0..nb {
                put_f16(&mut w4[b * 144..b * 144 + 2], 0.75);
                put_f16(&mut w4[b * 144 + 2..b * 144 + 4], 0.5);
                w4[b * 144 + 4..b * 144 + 16].fill(0xFF);
            }
            let s4 = vec_dot_q4k_scalar(&w4, &q8, in_f);
            // SAFETY: AVX-512BW was detected above; the kernels check their own lengths.
            let v4 = unsafe { vec_dot_q4k_avx512bw(&w4, &q8, in_f) };
            assert_eq!(
                v4.to_bits(),
                s4.to_bits(),
                "q4k code {code:#x}: {v4} vs {s4}"
            );
            for scale in [127u8, 0x80] {
                let mut w6 = vec![code; nb * 210];
                for b in 0..nb {
                    w6[b * 210 + 192..b * 210 + 208].fill(scale);
                    put_f16(&mut w6[b * 210 + 208..b * 210 + 210], 0.25);
                }
                let s6 = vec_dot_q6k_scalar(&w6, &q8, in_f);
                // SAFETY: AVX-512BW was detected above; the kernels check their own lengths.
                let v6 = unsafe { vec_dot_q6k_avx512bw(&w6, &q8, in_f) };
                assert_eq!(
                    v6.to_bits(),
                    s6.to_bits(),
                    "q6k code {code:#x} scale {scale:#x}: {v6} vs {s6}"
                );
                edges += 1;
            }
        }
    }
    assert_eq!(edges, 18);
}

/// Short slices must panic in BOTH debug and `--release` builds across all 19 x86 SIMD
/// `vec_dot` kernels supported on this host instead of executing out-of-bounds wide loads.
#[cfg(target_arch = "x86_64")]
#[test]
fn x86_simd_vec_dot_kernels_reject_short_slices_in_release() {
    let assert_panics = |label: &str, f: Box<dyn FnOnce() + std::panic::UnwindSafe>| {
        let res = std::panic::catch_unwind(f);
        assert!(res.is_err(), "{label}: short slice did not panic");
    };

    let has_avx2 = crate::simd::avx2::<false>();
    let has_avxvnni = crate::simd::avxvnni::<false>();
    let has_avx512 = crate::simd::avx512::<false>();
    let has_vnni = crate::simd::vnni::<false>();

    // 256-super-block Q8_0 (avx2, avx512bw) — test both short q8.qs and short row.
    let in_f_256 = 256usize;
    let q8_full = quantize_q8(&det_x(in_f_256, 701));
    let mut q8_short = q8_full.clone();
    q8_short.qs.pop();
    let w_q8_full = det_bytes(8 * 34, 702);
    let w_q8_short = &w_q8_full[..w_q8_full.len() - 1];

    if has_avx2 {
        assert_panics(
            "vec_dot_q8_0_avx2 short qs",
            Box::new({
                let w = w_q8_full.clone();
                let q = q8_short.clone();
                // SAFETY: the feature check above licenses the kernel, and its own `assert!`s stop
                // the short slice before any load, which is what this asserts.
                move || unsafe {
                    let _ = vec_dot_q8_0_avx2(&w, &q, in_f_256);
                }
            }),
        );
        assert_panics(
            "vec_dot_q8_0_avx2 short row",
            Box::new({
                let w = w_q8_short.to_vec();
                let q = q8_full.clone();
                // SAFETY: the feature check above licenses the kernel, and its own `assert!`s stop
                // the short slice before any load, which is what this asserts.
                move || unsafe {
                    let _ = vec_dot_q8_0_avx2(&w, &q, in_f_256);
                }
            }),
        );
    }
    if has_avx512 {
        assert_panics(
            "vec_dot_q8_0_avx512bw short qs",
            Box::new({
                let w = w_q8_full.clone();
                let q = q8_short.clone();
                // SAFETY: the feature check above licenses the kernel, and its own `assert!`s stop
                // the short slice before any load, which is what this asserts.
                move || unsafe {
                    let _ = vec_dot_q8_0_avx512bw(&w, &q, in_f_256);
                }
            }),
        );
        assert_panics(
            "vec_dot_q8_0_avx512bw short row",
            Box::new({
                let w = w_q8_short.to_vec();
                let q = q8_full.clone();
                // SAFETY: the feature check above licenses the kernel, and its own `assert!`s stop
                // the short slice before any load, which is what this asserts.
                move || unsafe {
                    let _ = vec_dot_q8_0_avx512bw(&w, &q, in_f_256);
                }
            }),
        );
    }
    if has_vnni {
        assert_panics(
            "vec_dot_q8_0_vnni short qs",
            Box::new({
                let w = w_q8_full.clone();
                let q = q8_short.clone();
                // SAFETY: the feature check above licenses the kernel, and its own `assert!`s stop
                // the short slice before any load, which is what this asserts.
                move || unsafe {
                    let _ = vec_dot_q8_0_vnni(&w, &q, in_f_256);
                }
            }),
        );
        assert_panics(
            "vec_dot_q8_0_vnni short row",
            Box::new({
                let w = w_q8_short.to_vec();
                let q = q8_full.clone();
                // SAFETY: the feature check above licenses the kernel, and its own `assert!`s stop
                // the short slice before any load, which is what this asserts.
                move || unsafe {
                    let _ = vec_dot_q8_0_vnni(&w, &q, in_f_256);
                }
            }),
        );
    }

    // Native 32/64-block batch kernels.
    let in_f_128 = 128usize; // multiple of 32, 64, and 128
    let q32_full = quantize_q8_32(&det_x(in_f_128, 703));
    let mut q32_short = q32_full.clone();
    q32_short.qs.pop();

    macro_rules! check_batch32 {
        ($cond:expr, $name:literal, $fn:expr, $row_bytes:expr) => {
            if $cond {
                let w_full = det_bytes($row_bytes, 704);
                let w_short = w_full[..w_full.len() - 1].to_vec();
                let q_short = vec![q32_short.clone()];
                let q_full = vec![q32_full.clone()];
                assert_panics(
                    concat!($name, " short qs"),
                    Box::new(move || {
                        let mut out = [0.0f32];
                        // SAFETY: the feature check above licenses the kernel, and its own
                        // `assert!`s stop the short slice before any load, which is what this
                        // asserts.
                        unsafe { $fn(&w_full, &q_short, in_f_128, &mut out) };
                    }),
                );
                assert_panics(
                    concat!($name, " short row"),
                    Box::new(move || {
                        let mut out = [0.0f32];
                        // SAFETY: the feature check above licenses the kernel, and its own
                        // `assert!`s stop the short slice before any load, which is what this
                        // asserts.
                        unsafe { $fn(&w_short, &q_full, in_f_128, &mut out) };
                    }),
                );
            }
        };
    }

    check_batch32!(
        has_avx2,
        "vec_dot_q8_0_32_batch_avx2",
        vec_dot_q8_0_32_batch_avx2,
        4 * 34
    );
    check_batch32!(
        has_avx512,
        "vec_dot_q8_0_32_batch_avx512bw",
        vec_dot_q8_0_32_batch_avx512bw,
        4 * 34
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q8_0_32_batch_vnni",
        vec_dot_q8_0_32_batch_vnni,
        4 * 34
    );

    check_batch32!(
        has_avx2,
        "vec_dot_q4_0_32_batch_avx2",
        vec_dot_q4_0_32_batch_avx2,
        4 * 18
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q4_0_32_batch_vnni",
        vec_dot_q4_0_32_batch_vnni,
        4 * 18
    );

    check_batch32!(
        has_avx2,
        "vec_dot_q2_0_batch_avx2<64>",
        vec_dot_q2_0_batch_avx2::<64>,
        2 * 18
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q2_0_batch_vnni<64>",
        vec_dot_q2_0_batch_vnni::<64>,
        2 * 18
    );
    check_batch32!(
        has_avx2,
        "vec_dot_q2_0_batch_avx2<128>",
        vec_dot_q2_0_batch_avx2::<128>,
        34
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q2_0_batch_vnni<128>",
        vec_dot_q2_0_batch_vnni::<128>,
        34
    );

    check_batch32!(
        has_avx2,
        "vec_dot_q4_1_32_batch_avx2",
        vec_dot_q4_1_32_batch_avx2,
        4 * 20
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q4_1_32_batch_vnni",
        vec_dot_q4_1_32_batch_vnni,
        4 * 20
    );

    check_batch32!(
        has_avx2,
        "vec_dot_q5_1_32_batch_avx2",
        vec_dot_q5_1_32_batch_avx2,
        4 * 24
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q5_1_32_batch_vnni",
        vec_dot_q5_1_32_batch_vnni,
        4 * 24
    );

    check_batch32!(
        has_avx2,
        "vec_dot_iq4nl_32_batch_avx2",
        vec_dot_iq4nl_32_batch_avx2,
        4 * 18
    );
    check_batch32!(
        has_vnni,
        "vec_dot_iq4nl_32_batch_vnni",
        vec_dot_iq4nl_32_batch_vnni,
        4 * 18
    );

    check_batch32!(
        has_avx2,
        "vec_dot_mxfp4_32_batch_avx2",
        vec_dot_mxfp4_32_batch_avx2,
        4 * 17
    );
    check_batch32!(
        has_vnni,
        "vec_dot_mxfp4_32_batch_vnni",
        vec_dot_mxfp4_32_batch_vnni,
        4 * 17
    );

    check_batch32!(
        has_avx2,
        "vec_dot_nvfp4_batch_avx2",
        vec_dot_nvfp4_batch_avx2,
        2 * 36
    );
    check_batch32!(
        has_vnni,
        "vec_dot_nvfp4_batch_vnni",
        vec_dot_nvfp4_batch_vnni,
        2 * 36
    );

    check_batch32!(
        has_avx2,
        "vec_dot_ptq1_0_batch_avx2",
        vec_dot_ptq1_0_batch_avx2,
        28
    );
    check_batch32!(
        has_avxvnni,
        "vec_dot_ptq1_0_batch_avxvnni",
        vec_dot_ptq1_0_batch_avxvnni,
        28
    );
    check_batch32!(
        has_avx512,
        "vec_dot_ptq1_0_batch_avx512bw",
        vec_dot_ptq1_0_batch_avx512bw,
        28
    );
    check_batch32!(
        has_vnni,
        "vec_dot_ptq1_0_batch_vnni",
        vec_dot_ptq1_0_batch_vnni,
        28
    );

    check_batch32!(
        has_avx2,
        "vec_dot_q1_0_batch_avx2<128>",
        vec_dot_q1_0_batch_avx2::<128>,
        18
    );
    check_batch32!(
        has_avxvnni,
        "vec_dot_q1_0_batch_avxvnni<128>",
        vec_dot_q1_0_batch_avxvnni::<128>,
        18
    );
    check_batch32!(
        has_avx512,
        "vec_dot_q1_0_batch_avx512bw<128>",
        vec_dot_q1_0_batch_avx512bw::<128>,
        18
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q1_0_batch_vnni<128>",
        vec_dot_q1_0_batch_vnni::<128>,
        18
    );

    check_batch32!(
        has_avx2,
        "vec_dot_q1_0_batch_avx2<64>",
        vec_dot_q1_0_batch_avx2::<64>,
        2 * 10
    );
    check_batch32!(
        has_avxvnni,
        "vec_dot_q1_0_batch_avxvnni<64>",
        vec_dot_q1_0_batch_avxvnni::<64>,
        2 * 10
    );
    check_batch32!(
        has_avx512,
        "vec_dot_q1_0_batch_avx512bw<64>",
        vec_dot_q1_0_batch_avx512bw::<64>,
        2 * 10
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q1_0_batch_vnni<64>",
        vec_dot_q1_0_batch_vnni::<64>,
        2 * 10
    );

    let mut q8_short_bsums = q8_full.clone();
    q8_short_bsums.bsums.pop();
    macro_rules! check_q8_batch {
        ($cond:expr, $name:literal, $fn:expr, $row_bytes:expr) => {
            if $cond {
                let w_full = det_bytes($row_bytes, 705);
                let w_short = w_full[..w_full.len() - 1].to_vec();
                let q_short_qs = vec![q8_short.clone()];
                let q_short_bsums = vec![q8_short_bsums.clone()];
                let q_full = vec![q8_full.clone()];
                assert_panics(
                    concat!($name, " short qs"),
                    Box::new(move || {
                        let mut out = [0.0f32];
                        // SAFETY: the feature check above licenses the kernel, and its own
                        // `assert!`s stop the short slice before any load, which is what this
                        // asserts.
                        unsafe { $fn(&w_full, &q_short_qs, in_f_256, &mut out) };
                    }),
                );
                let w_full2 = det_bytes($row_bytes, 705);
                assert_panics(
                    concat!($name, " short bsums"),
                    Box::new(move || {
                        let mut out = [0.0f32];
                        // SAFETY: as above.
                        unsafe { $fn(&w_full2, &q_short_bsums, in_f_256, &mut out) };
                    }),
                );
                assert_panics(
                    concat!($name, " short row"),
                    Box::new(move || {
                        let mut out = [0.0f32];
                        // SAFETY: as above.
                        unsafe { $fn(&w_short, &q_full, in_f_256, &mut out) };
                    }),
                );
            }
        };
    }

    check_q8_batch!(
        has_avx2,
        "vec_dot_tq2_0_batch_avx2",
        vec_dot_tq2_0_batch_avx2,
        66
    );
    check_q8_batch!(
        has_avxvnni,
        "vec_dot_tq2_0_batch_avxvnni",
        vec_dot_tq2_0_batch_avxvnni,
        66
    );
    check_q8_batch!(
        has_avx512,
        "vec_dot_tq2_0_batch_avx512bw",
        vec_dot_tq2_0_batch_avx512bw,
        66
    );
    check_q8_batch!(
        has_vnni,
        "vec_dot_tq2_0_batch_vnni",
        vec_dot_tq2_0_batch_vnni,
        66
    );

    check_q8_batch!(
        has_avx2,
        "vec_dot_tq1_0_batch_avx2",
        vec_dot_tq1_0_batch_avx2,
        54
    );
    check_q8_batch!(
        has_avxvnni,
        "vec_dot_tq1_0_batch_avxvnni",
        vec_dot_tq1_0_batch_avxvnni,
        54
    );
    check_q8_batch!(
        has_avx512,
        "vec_dot_tq1_0_batch_avx512bw",
        vec_dot_tq1_0_batch_avx512bw,
        54
    );
    check_q8_batch!(
        has_vnni,
        "vec_dot_tq1_0_batch_vnni",
        vec_dot_tq1_0_batch_vnni,
        54
    );
}
