//! The interleaved 8-row tile of the Q8_0 and Q5_0 native-block dots.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(Q8_0_BYTES - 2 >= 32);
const _: () = assert!(Q8_0_QK >= 32);

/// Interleaved-x8 tile over native 32-element blocks (AVX512-VNNI) for the MoE `down`
/// projections — the interleaved Q4_K pack's structure (`repack::Q4kPackGroup`) at Q8_0/Q5_0's
/// own block size.
/// Weights become UNSIGNED for dpbusd: Q5_0's 5-bit codes already are (0..31; the −16 rides the
/// `−16·bsum` term); Q8_0's signed bytes are biased `+128` at repack and the exact integer
/// correction `−128·bsum[b]` is applied per block — both integer-exact, so results stay
/// bit-identical to the scalar oracles (same per-block f32 expression and order).
///
/// # Safety
/// The CPU must have AVX-512BW and AVX-512 VNNI. No length is the caller's duty: every weight block
/// and activation block is a range-checked sub-slice, and `ilv` is allocated here at 256 bytes a
/// block and loaded inside its block; the load widths rest on the assertions on `Q8_0_BYTES` and
/// `Q8_0_QK` at the top of this file (`Q5_0_QK` is asserted equal to the latter).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn vec_dot_q32_batch8_ilv_vnni(
    rows: [&[u8]; 8],
    q8s: &[Q8x32],
    in_f: usize,
    outs: [&mut [f32]; 8],
    q5: bool, // false = Q8_0 (bias +128), true = Q5_0 (codes, −16·bsum)
) {
    use std::arch::x86_64::*;
    let (qk, d_at) = if q5 {
        (Q5_0_QK, Q5_0_D)
    } else {
        (Q8_0_QK, Q8_0_D)
    };
    let nb = in_f / qk;
    let bias = _mm_set1_epi8(-128i8); // +128 == xor 0x80 on u8 lanes

    // ── repack: per row, unsigned block bytes; then interleave 8-byte groups across rows ──
    // ilv[b*256 + g*64 + i*8 .. +8] = row i, block b, byte group g.
    let mut d_w: [Vec<f32>; 8] = std::array::from_fn(|_| vec![0f32; nb]);
    // PERM-ordered per-block f32 weight-scale vector (the lane order of `repack::Q4kPackGroup`).
    let mut d_vec = vec![_mm256_setzero_ps(); nb];
    let mut ilv = vec![0u8; nb * 256];
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives. The stores fill the
    // `Q8_0_QK`-byte array `tmp[i]` in two halves. The CPU features the calls need are among this
    // fn's.
    unsafe {
        // One length for both formats' codes.
        const { assert!(Q5_0_QK == Q8_0_QK) };
        let bpr = if q5 { Q5_0_BYTES } else { Q8_0_BYTES };
        let mut tmp = [[0u8; Q8_0_QK]; 8];
        for b in 0..nb {
            for i in 0..8 {
                let blk = &rows[i][b * bpr..b * bpr + bpr];
                d_w[i][b] = rdf16(&blk[d_at..d_at + 2]);
                if q5 {
                    let qh = u32::from_le_bytes(
                        blk[2..6]
                            .try_into()
                            .expect("the slice has the array's length"),
                    );
                    let qs = &blk[6..Q5_0_BYTES];
                    for j in 0..16 {
                        let xh0 = ((qh >> j) << 4) & 0x10;
                        let xh1 = (qh >> (j + 12)) & 0x10;
                        tmp[i][j] = (qs[j] as u32 & 0x0F | xh0) as u8;
                        tmp[i][j + 16] = (qs[j] as u32 >> 4 | xh1) as u8;
                    }
                } else {
                    // Q8_0: bias the signed bytes to unsigned (two 16-byte xors).
                    let q = &blk[2..Q8_0_BYTES];
                    let v0 = load128(q, 0);
                    let v1 = load128(q, 16);
                    _mm_storeu_si128(tmp[i].as_mut_ptr() as *mut __m128i, _mm_xor_si128(v0, bias));
                    _mm_storeu_si128(
                        tmp[i][16..].as_mut_ptr() as *mut __m128i,
                        _mm_xor_si128(v1, bias),
                    );
                }
            }
            for g in 0..4usize {
                let dst = &mut ilv[b * 256 + g * 64..b * 256 + g * 64 + 64];
                for i in 0..8 {
                    dst[i * 8..i * 8 + 8].copy_from_slice(&tmp[i][g * 8..g * 8 + 8]);
                }
            }
            const PERM: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
            d_vec[b] = _mm256_setr_ps(
                d_w[PERM[0]][b],
                d_w[PERM[1]][b],
                d_w[PERM[2]][b],
                d_w[PERM[3]][b],
                d_w[PERM[4]][b],
                d_w[PERM[5]][b],
                d_w[PERM[6]][b],
                d_w[PERM[7]][b],
            );
        }
    }

    let sub = if q5 { 16i32 } else { 128i32 }; // per-block bsum multiplier to subtract
    let [o0, o1, o2, o3, o4, o5, o6, o7] = outs;
    // SAFETY: Each load is inside block `b` of `ilv` or of a range-checked piece of the activation,
    // the 8 bytes `read_unaligned` takes from `q8b[g * 8..]` among them; the widths rest on the
    // assertions on `Q8_0_QK` above. The store writes the eight floats of `lanes`. The CPU features
    // the calls need are among this fn's.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf_v = _mm256_setzero_ps();
            for b in 0..nb {
                let mut acc = _mm512_setzero_si512();
                let q8b = &q8.qs[b * qk..b * qk + qk];
                for g in 0..4usize {
                    let w = load512(&ilv, b * 256 + g * 64);
                    let a =
                        _mm512_set1_epi64((q8b[g * 8..].as_ptr() as *const i64).read_unaligned());
                    acc = _mm512_dpbusd_epi32(acc, w, a);
                }
                let lo = _mm512_castsi512_si256(acc);
                let hi = _mm512_extracti64x4_epi64::<1>(acc);
                let sums_perm = _mm256_hadd_epi32(lo, hi);
                // Same expression as the scalar oracles, 8 rows wide (no FMA — each mul/add rounds
                // separately, matching the scalar `d_w * q8.d * iprod` left-assoc sequence): Q8_0
                // has no bsum term of its own (the −128·bsum was the bias correction, folded into
                // `corr`); Q5_0's −16·bsum likewise.
                let corr = _mm256_set1_epi32(sub * q8.bsum[b]);
                let iprod_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(sums_perm, corr));
                let scale = _mm256_mul_ps(d_vec[b], _mm256_set1_ps(q8.d[b]));
                sumf_v = _mm256_add_ps(sumf_v, _mm256_mul_ps(scale, iprod_f));
            }
            let mut lanes = [0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), sumf_v);
            o0[r] = lanes[0];
            o1[r] = lanes[1];
            o4[r] = lanes[2];
            o5[r] = lanes[3];
            o2[r] = lanes[4];
            o3[r] = lanes[5];
            o6[r] = lanes[6];
            o7[r] = lanes[7];
        }
    }
}

/// 8-row tile dispatcher for the native-32-block dots (Q8_0/Q5_0): the interleaved VNNI kernel
/// on capable hardware, else 8x the per-row batch kernel.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q32_batch8<const CAPPED: bool>(
    rows: [&[u8]; 8],
    q8s: &[Q8x32],
    in_f: usize,
    outs: [&mut [f32]; 8],
    q5: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses the VNNI tier. In the kernel every weight block and
            // activation block is a range-checked sub-slice, and `ilv` is allocated here at 256
            // bytes a block and loaded inside its block; the load widths rest on the assertions on
            // `Q8_0_BYTES` and `Q8_0_QK` at the top of this file (`Q5_0_QK` is asserted equal to
            // the latter).
            return unsafe { vec_dot_q32_batch8_ilv_vnni(rows, q8s, in_f, outs, q5) };
        }
    }
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let [
        mut_o0,
        mut_o1,
        mut_o2,
        mut_o3,
        mut_o4,
        mut_o5,
        mut_o6,
        mut_o7,
    ] = outs;
    let per = |row: &[u8], out: &mut [f32]| {
        if q5 {
            vec_dot_q5_0_32_batch::<CAPPED>(row, q8s, in_f, out);
        } else {
            vec_dot_q8_0_32_batch::<CAPPED>(row, q8s, in_f, out);
        }
    };
    per(r0, mut_o0);
    per(r1, mut_o1);
    per(r2, mut_o2);
    per(r3, mut_o3);
    per(r4, mut_o4);
    per(r5, mut_o5);
    per(r6, mut_o6);
    per(r7, mut_o7);
}
