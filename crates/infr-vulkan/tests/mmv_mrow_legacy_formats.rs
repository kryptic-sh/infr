#![cfg(not(target_os = "macos"))]
//! Host-reference parity for the LEGACY 32-block int8 dp4a GEMV arms — Q5_0, Q4_1, Q5_1, IQ4_NL
//! (`native_mmv_mrow.comp`'s `FMT_Q5_0`/`FMT_Q4_1`/… `wdec`s). Q8_0 and Q4_0 are held to their
//! bound by `kernel_precision`'s `int8_mmv` cases, at both block parities. Q8_0 is here only in
//! `mmv_mrow_chunked_rows_match_host_reference_and_separate_calls`, which covers the row ranges of
//! `Recorder::linear_mmv_mrow_chunked_at`, not the weight decode.
//!
//! Same technique as `mmv_mw_parity`'s Q2_K/Q3_K/Q5_K host references, and for the same reason: the
//! shader unpacks these blocks WORD-parallel (aligned/funnel-shifted u32 loads, nibble masks, SWAR
//! rebias, a 4-bit→4-byte-lane `qh` spread), so a reference that merely re-expressed the same
//! word tricks would prove nothing. This one re-derives each block layout from the GGUF spec
//! BYTE-at-a-time and element-at-a-time (`wcode` below), accumulates in f64 to take reassociation
//! out of the comparison, and dots it against the GPU's OWN `quant_q8` output (qa/dact/sact read
//! back) so only the weight-side math is under test.
//!
//! These are the traps this file exists to catch:
//!   * **Alignment.** Q5_0's 22-byte and IQ4_NL's 18-byte block strides are
//!     all `% 4 == 2`, so every odd block sits at a 2-mod-4 byte offset and a plain `nw[byte >> 2]`
//!     word load would silently misread HALF the blocks (Q4_1's 20 B and Q5_1's 24 B are aligned —
//!     a per-format property, not a family one). Odd `out_f` shapes below put both parities on
//!     every dtype.
//!   * **SWAR rebias.** `q − 16` (Q5_0) done as one 32-bit subtract would borrow
//!     across byte lanes; the shader uses the `(q + K) ^ 0x80808080` identity instead.
//!   * **Min folding.** Q4_1/Q5_1's `w = q·d + m` has NO zero-point — the min rides the ones-dot Σa
//!     (`dact·sact`, `sa`), with `f1 = −m` through the shared `f0·dact·dp − f1·sa` arm.
//!
//! Run: cargo test -p infr-vulkan --test mmv_mrow_legacy_formats -- --ignored --nocapture
use infr_core::DType;
use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::{Q2WarpMode, VulkanBackend};

/// Bytes per 32-element block (llama.cpp `block_q*` sizes), from the shared decode spec
/// (`infr_core::decode_spec` via `infr_gguf::block_layout`) — not a hand-kept local table. Each
/// format's field layout is documented in the spec's `block_spec` arm.
fn blk_bytes(dt: DType) -> usize {
    infr_gguf::block_layout(dt).1
}

/// The IQ4_NL non-linear codebook (llama.cpp `kvalues_iq4nl`), spelled out rather than decoded from
/// the shader's packed-word form — the whole point of a from-scratch reference.
const KV_IQ4NL: [i32; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn f16b(x: f32) -> [u8; 2] {
    half::f16::from_f32(x).to_le_bytes()
}
fn f16v(lo: u8, hi: u8) -> f32 {
    half::f16::from_le_bytes([lo, hi]).to_f32()
}
fn u32le(w: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([w[at], w[at + 1], w[at + 2], w[at + 3]])
}

/// From-scratch decode of the 32-element block containing `gelem`: the 32 SIGNED integer codes the
/// dp4a operand must hold, the block scale `d`, and the additive min `m` (0 for the symmetric
/// formats). Element order per llama.cpp's `dequantize_row_*`: for the 4-bit families element
/// `j < 16` is the LOW nibble of `qs[j]` and element `16 + j` the HIGH nibble of the SAME byte.
fn wcode(dt: DType, w: &[u8], gelem: usize) -> ([i32; 32], f32, f32) {
    let bd = (gelem / 32) * blk_bytes(dt);
    let mut q = [0i32; 32];
    let d = f16v(w[bd], w[bd + 1]);
    let mut m = 0.0f32;
    match dt {
        DType::Iq4Nl => {
            for j in 0..16 {
                let b = w[bd + 2 + j];
                q[j] = KV_IQ4NL[(b & 0xF) as usize];
                q[16 + j] = KV_IQ4NL[(b >> 4) as usize];
            }
        }
        DType::Q5_0 => {
            let qh = u32le(w, bd + 2);
            for j in 0..16 {
                let b = w[bd + 6 + j];
                q[j] = (((b & 0xF) as u32 | (((qh >> j) & 1) << 4)) as i32) - 16;
                q[16 + j] = (((b >> 4) as u32 | (((qh >> (16 + j)) & 1) << 4)) as i32) - 16;
            }
        }
        DType::Q4_1 => {
            m = f16v(w[bd + 2], w[bd + 3]);
            for j in 0..16 {
                let b = w[bd + 4 + j];
                q[j] = (b & 0xF) as i32; // NO zero-point — the min is additive
                q[16 + j] = (b >> 4) as i32;
            }
        }
        DType::Q5_1 => {
            m = f16v(w[bd + 2], w[bd + 3]);
            let qh = u32le(w, bd + 4);
            for j in 0..16 {
                let b = w[bd + 8 + j];
                q[j] = ((b & 0xF) as u32 | (((qh >> j) & 1) << 4)) as i32;
                q[16 + j] = ((b >> 4) as u32 | (((qh >> (16 + j)) & 1) << 4)) as i32;
            }
        }
        DType::Q8_0 => {
            for (q, &b) in q.iter_mut().zip(&w[bd + 2..]) {
                *q = i32::from(b as i8);
            }
        }
        _ => unreachable!(),
    }
    (q, d, m)
}

/// Pseudo-random weight bank + sane per-block f16 scales (and mins for the `_1` twins).
fn make_weights(dt: DType, nblocks: usize) -> Vec<u8> {
    let blk = blk_bytes(dt);
    let mut src: Vec<u8> = (0..nblocks * blk)
        .map(|i| ((i as u32).wrapping_mul(2654435761) >> 24) as u8)
        .collect();
    for (bi, b) in src.chunks_exact_mut(blk).enumerate() {
        let scale = f16b(0.25 + (bi % 11) as f32 * 0.05);
        match dt {
            DType::Tq1_0 => b[52..54].copy_from_slice(&scale),
            DType::Ptq1_0 => b[26..28].copy_from_slice(&scale),
            _ => b[0..2].copy_from_slice(&scale),
        }
        if matches!(dt, DType::Q4_1 | DType::Q5_1) {
            // Signed min, block-varying — a positive-only min would hide a sign error in the
            // `f1 = −m` fold.
            b[2..4].copy_from_slice(&f16b(((bi % 7) as f32 - 3.0) * 0.04));
        }
    }
    src
}

/// The GPU int8 mrow GEMV must match a from-scratch host replay of the block layout at the m>=3
/// prefill/verify shape. (The m=1 decode shape's agreement with row 0 of this dispatch is the
/// separate, EXACT bit-identity contract — `mmv_row1_bit_identical` covers every dtype here.)
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_mrow_legacy_formats_match_host_reference() {
    let be = VulkanBackend::new().unwrap();
    // in_f < 2048 takes the -DOUTS4 layout, >= 2048 the 2-output one; odd out_f exercises the tail
    // guard AND puts the last row's blocks at the opposite 4-byte parity for the odd-stride
    // formats (Q5_0/IQ4_NL).
    let shapes = [(1536usize, 66usize), (2048, 2048), (6144, 2049)];
    let dtypes = [DType::Q5_0, DType::Q4_1, DType::Q5_1, DType::Iq4Nl];
    let read = |b: &dyn infr_core::backend::Buffer, n: usize| -> Vec<u8> {
        let mut out = vec![0u8; n];
        be.download(b, &mut out).unwrap();
        out
    };
    let mut worst = 0f64;
    for dt in dtypes {
        for &(in_f, out_f) in &shapes {
            let src = make_weights(dt, in_f * out_f / 32);
            let w = be
                .alloc(src.len().next_multiple_of(4), BufferUsage::Weights)
                .unwrap();
            be.upload(w.as_ref(), &src).unwrap();

            let m = 3usize;
            let nblk = in_f / 32;
            let xs: Vec<f32> = (0..m * in_f)
                .map(|i| ((i % 97) as f32 - 48.0) * 0.021 + ((i % 13) as f32) * 0.004)
                .collect();
            let x = be.alloc(m * in_f * 4, BufferUsage::Activations).unwrap();
            be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
            let qa = be.alloc(m * in_f, BufferUsage::Activations).unwrap();
            let dact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
            let sact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
            let y = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
            let rec = be.recorder().unwrap();
            rec.quant_q8(
                x.as_ref(),
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                m,
                in_f,
            );
            rec.linear_mmv_mrow(
                dt,
                w.as_ref(),
                0,
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                None,
                y.as_ref(),
                m,
                in_f,
                out_f,
            );
            rec.finish().unwrap();

            // The GPU's own quantized activations — only the weight-side unpack is under test.
            let qa_h: Vec<i32> = read(qa.as_ref(), m * in_f)
                .iter()
                .map(|&b| b as i8 as i32)
                .collect();
            let da_h: Vec<f32> = read(dact.as_ref(), m * nblk * 2)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16v(c[0], c[1]))
                .collect();
            // `sact` holds each block's int8 code sum; its activation sum is that times `dact`.
            let sa_h: Vec<f32> = read(sact.as_ref(), m * nblk * 2)
                .as_chunks::<2>()
                .0
                .iter()
                .zip(&da_h)
                .map(|(c, &d)| d * f32::from(i16::from_le_bytes(*c)))
                .collect();
            let got: Vec<f32> =
                bytemuck::cast_slice::<u8, f32>(&read(y.as_ref(), m * out_f * 4)).to_vec();

            // Metric: worst absolute deviation, scaled by the RMS of the reference outputs — NOT a
            // per-element relative error. These weight banks are pseudo-random, so an output dot is
            // a random walk and a handful of the 2049 outputs land near zero by cancellation; their
            // per-element relative error explodes on f32-vs-f64 rounding alone and says nothing
            // about the unpack (Q5_0's codes span −16..15 with a nonzero mean, so it cancels
            // hardest and peaked at 4.6e-3 per-element while being bit-exact). Against the output
            // RMS, an actual mis-decoded lane — one wrong nibble, one dropped `qh` bit, one SWAR
            // borrow across a byte — moves this by orders of magnitude, which is what it's for.
            let mut worst_abs = 0f64;
            let mut sumsq = 0f64;
            for r in 0..m {
                for o in 0..out_f {
                    let mut acc = 0f64;
                    for s in 0..nblk {
                        let (q, d, mn) = wcode(dt, &src, o * in_f + s * 32);
                        let mut dp = 0i64;
                        for (j, &qj) in q.iter().enumerate() {
                            dp += qj as i64 * qa_h[r * in_f + s * 32 + j] as i64;
                        }
                        acc += d as f64 * da_h[r * nblk + s] as f64 * dp as f64
                            + mn as f64 * sa_h[r * nblk + s] as f64;
                    }
                    let g = got[r * out_f + o] as f64;
                    worst_abs = infr_testkit::nan_max64(worst_abs, (g - acc).abs());
                    sumsq += acc * acc;
                }
            }
            let rms = (sumsq / (m * out_f) as f64).sqrt();
            let mr = worst_abs / rms;
            worst = worst.max(mr);
            println!(
                "  {dt:?} in{in_f} out{out_f} m{m}: worst |Δ| {worst_abs:.3e} / out-RMS {rms:.3e} \
                 = {mr:.2e}"
            );
            assert!(
                mr < 2e-3,
                "{dt:?} {in_f}x{out_f}: int8 mrow diverges from the host reference ({mr:.2e} of \
                 the output RMS)"
            );
        }
    }
    println!("legacy 32-block int8 mrow == from-scratch host reference (worst {worst:.2e})");
}

/// A `Linear` of more rows than the kernel's band (`Recorder::linear_mmv_mrow_chunked_at`, the route
/// `mmv_mrow.untiled_int8` turns on) takes the row-tile build in one dispatch for Q8_0 and one
/// dispatch per chunk of rows for every other format, Q4_1 here. Each tile or chunk reads its own
/// rows of the one quantized activation and writes its own rows of `y`. One recording must (a) match
/// the host reference within the bound above and (b) match, bit for bit, a separate call on each
/// tile's own buffers: a wrong row offset on any of `qa`, `dact`, `sact` or `y` reads or writes the
/// wrong rows. Only a format with a min term reads `sact`, hence Q4_1 for the chunks. The row-tile
/// build's last separate call is filled up to `chunk` rows, because a shorter one takes a build that
/// sums its lanes in another order; a chunk's is not, as the chunk itself takes that build. It
/// drives the recorder directly, so it runs on the device `INFR_DEV` picks whatever
/// `mmv_mrow.untiled_int8` says.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_mrow_chunked_rows_match_host_reference_and_separate_calls() {
    let be = VulkanBackend::new().unwrap();
    for dt in [DType::Q8_0, DType::Q4_1] {
        chunked_rows_match(&be, dt);
    }
    println!("chunked int8 mrow == host reference == separate per-chunk calls");
}

fn chunked_rows_match(be: &VulkanBackend, dt: DType) {
    let (in_f, out_f, chunk) = (1024usize, 16usize, 16usize);
    let row_tiles = dt == DType::Q8_0;
    let nblk = in_f / 32;
    let read = |b: &dyn infr_core::backend::Buffer, n: usize| -> Vec<u8> {
        let mut out = vec![0u8; n];
        be.download(b, &mut out).unwrap();
        out
    };
    let src = make_weights(dt, in_f * out_f / 32);
    let (arena, addr) = be.alloc_arena_bda(src.len()).unwrap();
    be.upload(arena.as_ref(), &src).unwrap();
    // 33 and 180 rows leave a one-row and a four-row tail.
    for m in [33usize, 180] {
        let xs: Vec<f32> = (0..m * in_f)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.021 + ((i / in_f) as f32) * 0.013)
            .collect();
        let x = be.alloc(m * in_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
        let qa = be.alloc(m * in_f, BufferUsage::Activations).unwrap();
        let dact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
        let y = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.quant_q8(
            x.as_ref(),
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            m,
            in_f,
        );
        rec.linear_mmv_mrow_chunked_at(
            dt,
            addr,
            0,
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            y.as_ref(),
            m,
            chunk,
            in_f,
            out_f,
        );
        rec.finish().unwrap();
        let qa_b = read(qa.as_ref(), m * in_f);
        let dact_b = read(dact.as_ref(), m * nblk * 2);
        let sact_b = read(sact.as_ref(), m * nblk * 2);
        let got: Vec<f32> =
            bytemuck::cast_slice::<u8, f32>(&read(y.as_ref(), m * out_f * 4)).to_vec();

        // (a) The host reference over the GPU's own quantized activations.
        let da_h: Vec<f64> = dact_b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16v(c[0], c[1]) as f64)
            .collect();
        let sa_h: Vec<f64> = sact_b
            .as_chunks::<2>()
            .0
            .iter()
            .zip(&da_h)
            .map(|(c, &d)| d * f64::from(i16::from_le_bytes(*c)))
            .collect();
        let mut worst_abs = 0f64;
        let mut sumsq = 0f64;
        for r in 0..m {
            for o in 0..out_f {
                let mut acc = 0f64;
                for s in 0..nblk {
                    let (q, d, mn) = wcode(dt, &src, o * in_f + s * 32);
                    let dp: i64 = q
                        .iter()
                        .zip(&qa_b[r * in_f + s * 32..])
                        .map(|(&q, &a)| q as i64 * a as i8 as i64)
                        .sum();
                    acc +=
                        d as f64 * da_h[r * nblk + s] * dp as f64 + mn as f64 * sa_h[r * nblk + s];
                }
                worst_abs =
                    infr_testkit::nan_max64(worst_abs, (got[r * out_f + o] as f64 - acc).abs());
                sumsq += acc * acc;
            }
        }
        let rms = (sumsq / (m * out_f) as f64).sqrt();
        assert!(rms > 0.0, "{dt:?} m = {m}: the reference is all zeros");
        println!("  chunked {dt:?} m{m}: worst |Δ| {worst_abs:.3e} / out-RMS {rms:.3e}");
        assert!(
            worst_abs / rms < 2e-3,
            "{dt:?} m = {m}: chunked int8 mrow diverges from the host reference ({:.2e} of the \
             output RMS)",
            worst_abs / rms
        );

        // (b) Separate calls, each on its own buffers holding that tile's rows, and behind the
        // last row tile's the batch's first ones.
        let filled = |bytes: &[u8], row0: usize, rows: usize, row_bytes: usize| -> Vec<u8> {
            let mut out = bytes[row0 * row_bytes..(row0 + rows) * row_bytes].to_vec();
            if row_tiles {
                out.extend_from_slice(&bytes[..(chunk - rows) * row_bytes]);
            }
            out
        };
        for row0 in (0..m).step_by(chunk) {
            let rows = chunk.min(m - row0);
            let call_rows = if row_tiles { chunk } else { rows };
            let up = |bytes: &[u8]| {
                let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
                be.upload(b.as_ref(), bytes).unwrap();
                b
            };
            let qa_c = up(&filled(&qa_b, row0, rows, in_f));
            let dact_c = up(&filled(&dact_b, row0, rows, nblk * 2));
            let sact_c = up(&filled(&sact_b, row0, rows, nblk * 2));
            let y_c = be
                .alloc(call_rows * out_f * 4, BufferUsage::Activations)
                .unwrap();
            let rec = be.recorder().unwrap();
            rec.linear_mmv_mrow_at(
                dt,
                addr,
                0,
                qa_c.as_ref(),
                dact_c.as_ref(),
                sact_c.as_ref(),
                None,
                y_c.as_ref(),
                call_rows,
                in_f,
                out_f,
            );
            rec.finish().unwrap();
            let want = read(y_c.as_ref(), rows * out_f * 4);
            let have = bytemuck::cast_slice::<f32, u8>(&got[row0 * out_f..(row0 + rows) * out_f]);
            assert_eq!(
                have,
                &want[..],
                "{dt:?} m = {m}: chunk at row {row0} ({rows} rows) differs from a separate call"
            );
        }
    }
}

/// From-scratch host decode of a 32-element sub-block of `Q2_0` (18-byte, 64-element block) or
/// `PQ2_0` (34-byte, 128-element block): `[f16 d][u8 qs[qk/4]]`, sequential 2-bit codes `(q - 1) * d`
/// in `{-1, 0, +1, +2}`.
fn wcode_q2(dt: DType, w: &[u8], gelem: usize) -> ([i32; 32], f32) {
    let (qk, bpb) = match dt {
        DType::Q2_0 => (64usize, 18usize),
        DType::Pq2_0 => (128usize, 34usize),
        other => panic!("unexpected dtype {other:?}"),
    };
    let bd = (gelem / qk) * bpb;
    let d = f16v(w[bd], w[bd + 1]);
    let qoff = bd + 2 + ((gelem % qk) / 4);
    let mut q = [0i32; 32];
    for (j, qj) in q.iter_mut().enumerate() {
        let b = w[qoff + j / 4];
        *qj = ((b >> ((j % 4) * 2)) & 3) as i32 - 1;
    }
    (q, d)
}

/// From-scratch decode of the 32-element slice starting at `gelem` inside a `Q1_0` (`QK=128`, 18 B)
/// or `PQ1_0` (`QK=64`, 10 B) block: `[f16 d][u8 qs[QK / 8]]`, sign bit `b` at byte `p / 8`,
/// bit `p % 8` (LSB first) -> `+1` if set else `-1`.
fn wcode_q1(dt: DType, w: &[u8], gelem: usize) -> ([i32; 32], f32) {
    let (qk, bpb) = infr_gguf::block_layout(dt);
    let bd = (gelem / qk) * bpb;
    let d = f16v(w[bd], w[bd + 1]);
    let p0 = gelem % qk;
    let mut q = [0i32; 32];
    for (j, qj) in q.iter_mut().enumerate() {
        let p = p0 + j;
        let b = w[bd + 2 + p / 8];
        *qj = if ((b >> (p % 8)) & 1) != 0 { 1 } else { -1 };
    }
    (q, d)
}

/// From-scratch decode of the 32-element slice starting at `gelem` inside a `TQ1_0` (`QK=256`,
/// 54 B) or `PTQ1_0` (`QK=128`, 28 B) block: `[u8 qs[3*QK/16]][u8 qh[QK/64]][f16 d]`.
/// Each byte packs 5 base-3 trits via `xi = (((b * 3^n) & 0xFF) * 3) >> 8`, value `xi - 1`.
fn wcode_tq1(dt: DType, w: &[u8], gelem: usize) -> ([i32; 32], f32) {
    const POW3: [u32; 5] = [1, 3, 9, 27, 81];
    let (qk, bpb) = infr_gguf::block_layout(dt);
    let c1 = qk / 8;
    let c2 = qk / 16;
    let qh = qk / 64;
    let doff = c1 + c2 + qh;
    let bd = (gelem / qk) * bpb;
    let d = f16v(w[bd + doff], w[bd + doff + 1]);
    let p0 = gelem % qk;
    let mut q = [0i32; 32];
    for (j, qj) in q.iter_mut().enumerate() {
        let p = p0 + j;
        let (src, n) = if p < 5 * c1 {
            (w[bd + (p % c1)] as u32, p / c1)
        } else if p < 5 * (c1 + c2) {
            let pp = p - 5 * c1;
            (w[bd + c1 + (pp % c2)] as u32, pp / c2)
        } else {
            let pp = p - 5 * (c1 + c2);
            (w[bd + c1 + c2 + (pp % qh)] as u32, pp / qh)
        };
        let xi = (((src * POW3[n]) & 0xFF) * 3) >> 8;
        *qj = xi as i32 - 1;
    }
    (q, d)
}

fn wcode_q1_or_q2(dt: DType, w: &[u8], gelem: usize) -> ([i32; 32], f32) {
    match dt {
        DType::Q1_0 | DType::Pq1_0 => wcode_q1(dt, w, gelem),
        DType::Q2_0 | DType::Pq2_0 => wcode_q2(dt, w, gelem),
        DType::Tq1_0 | DType::Ptq1_0 => wcode_tq1(dt, w, gelem),
        _ => unreachable!(),
    }
}

/// Host-reference parity for `TQ1_0` and `PTQ1_0` int8 dp4a decode & multi-row GEMV (`FMT_TQ1_0`
/// in `native_mmv_mrow.comp`, with `-DTQ1_0_QK=128` for `PTQ1_0`): exercises
/// `rows ∈ {1, 2, 4, 8, 16}`, fused residual on/off at `rows = 1`, both `OUTS4` (`in_f < 2048`)
/// and 2-output (`in_f >= 2048`) layouts, and odd block counts per row with odd `out_f` so both
/// 4-byte block parities (for `TQ1_0`'s 54 B blocks) and the exact end-of-buffer boundary are hit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_mrow_tq1_0_matches_host_reference() {
    let be = VulkanBackend::new().unwrap();
    let read = |b: &dyn infr_core::backend::Buffer, n: usize| -> Vec<u8> {
        let mut out = vec![0u8; n];
        be.download(b, &mut out).unwrap();
        out
    };
    let mut worst = 0f64;
    for (dt, qk, shapes) in [
        (
            DType::Tq1_0,
            256usize,
            [
                (768usize, 65usize), // 3 * 256 (odd block count per row), OUTS4, odd out_f
                (1792, 67),          // 7 * 256, OUTS4, odd out_f
                (2048, 257),         // 8 * 256, 2-output, odd out_f
                (2304, 129),         // 9 * 256 (odd block count per row), 2-output, odd out_f
            ],
        ),
        (
            DType::Ptq1_0,
            128usize,
            [
                (384usize, 65usize), // 3 * 128 (odd block count per row), OUTS4, odd out_f
                (1664, 67),          // 13 * 128, OUTS4, odd out_f
                (2048, 257),         // 16 * 128, 2-output, odd out_f
                (2176, 129),         // 17 * 128 (odd block count per row), 2-output, odd out_f
            ],
        ),
    ] {
        for &(in_f, out_f) in &shapes {
            let src = make_weights(dt, in_f * out_f / qk);
            let w = be
                .alloc(src.len().next_multiple_of(4), BufferUsage::Weights)
                .unwrap();
            be.upload(w.as_ref(), &src).unwrap();
            let nblk = in_f / 32;

            for &m in &[1usize, 2, 4, 8, 16] {
                let xs: Vec<f32> = (0..m * in_f)
                    .map(|i| ((i % 97) as f32 - 48.0) * 0.021 + ((i % 13) as f32) * 0.004)
                    .collect();
                let x = be.alloc(m * in_f * 4, BufferUsage::Activations).unwrap();
                be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
                let qa = be.alloc(m * in_f, BufferUsage::Activations).unwrap();
                let dact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
                let sact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
                let y = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();

                let rec = be.recorder().unwrap();
                rec.quant_q8(
                    x.as_ref(),
                    qa.as_ref(),
                    dact.as_ref(),
                    sact.as_ref(),
                    m,
                    in_f,
                );
                rec.finish().unwrap();

                let qa_h: Vec<i32> = read(qa.as_ref(), m * in_f)
                    .iter()
                    .map(|&b| b as i8 as i32)
                    .collect();
                let da_h: Vec<f32> = read(dact.as_ref(), m * nblk * 2)
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16v(c[0], c[1]))
                    .collect();

                let res_vals: Vec<f32> = (0..out_f)
                    .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                    .collect();
                let res_buf = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
                be.upload(res_buf.as_ref(), bytemuck::cast_slice(&res_vals))
                    .unwrap();

                let res_modes: &[bool] = if m == 1 { &[false, true] } else { &[false] };
                for &use_res in res_modes {
                    let rec = be.recorder().unwrap();
                    rec.linear_mmv_mrow(
                        dt,
                        w.as_ref(),
                        0,
                        qa.as_ref(),
                        dact.as_ref(),
                        sact.as_ref(),
                        use_res.then_some(res_buf.as_ref()),
                        y.as_ref(),
                        m,
                        in_f,
                        out_f,
                    );
                    rec.finish().unwrap();

                    let got: Vec<f32> =
                        bytemuck::cast_slice::<u8, f32>(&read(y.as_ref(), m * out_f * 4)).to_vec();
                    let mut worst_abs = 0f64;
                    let mut sumsq = 0f64;
                    for r in 0..m {
                        for o in 0..out_f {
                            let mut acc = 0f64;
                            for s in 0..nblk {
                                let (q, d) = wcode_tq1(dt, &src, o * in_f + s * 32);
                                let mut dp = 0i64;
                                for (j, &qj) in q.iter().enumerate() {
                                    dp += qj as i64 * qa_h[r * in_f + s * 32 + j] as i64;
                                }
                                acc += d as f64 * da_h[r * nblk + s] as f64 * dp as f64;
                            }
                            if use_res {
                                acc += res_vals[o] as f64;
                            }
                            let g = got[r * out_f + o] as f64;
                            worst_abs = infr_testkit::nan_max64(worst_abs, (g - acc).abs());
                            sumsq += acc * acc;
                        }
                    }
                    let rms = (sumsq / (m * out_f) as f64).sqrt();
                    let mr = worst_abs / rms;
                    worst = worst.max(mr);
                    println!(
                        "  {dt:?} in{in_f} out{out_f} m{m} res={use_res}: worst |Δ| {worst_abs:.3e} / \
                         out-RMS {rms:.3e} = {mr:.2e}"
                    );
                    assert!(
                        mr < 2e-3,
                        "{dt:?} {in_f}x{out_f} m={m} res={use_res}: int8 mrow diverges from host \
                         reference ({mr:.2e} of output RMS)"
                    );
                }
            }
        }
    }
    println!("TQ1_0/PTQ1_0 int8 mrow == from-scratch host reference (worst {worst:.2e})");
}

/// Host-reference parity for `Q1_0` and `PQ1_0` int8 dp4a decode & multi-row GEMV (`FMT_Q1_0` in
/// `native_mmv_mrow.comp`, with `-DQ1_0_QK=64u` for `PQ1_0`): exercises `rows ∈ {1, 2, 4, 8, 16}`,
/// fused residual on/off at `rows = 1`, both `OUTS4` (`in_f < 2048`) and 2-output (`in_f >= 2048`)
/// layouts, and odd block counts per row with odd `out_f` so both 4-byte block parities and the
/// exact end-of-buffer boundary are hit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_mrow_q1_0_matches_host_reference() {
    let be = VulkanBackend::new().unwrap();
    let read = |b: &dyn infr_core::backend::Buffer, n: usize| -> Vec<u8> {
        let mut out = vec![0u8; n];
        be.download(b, &mut out).unwrap();
        out
    };
    let mut worst = 0f64;
    for (dt, qk, shapes) in [
        (
            DType::Q1_0,
            128usize,
            [
                (384usize, 65usize), // 3 * 128 (odd block count per row), OUTS4, odd out_f
                (1664, 67),          // 13 * 128, OUTS4, odd out_f
                (2048, 257),         // 16 * 128, 2-output, odd out_f
                (2176, 129),         // 17 * 128 (odd block count per row), 2-output, odd out_f
            ],
        ),
        (
            DType::Pq1_0,
            64usize,
            [
                (192usize, 65usize), // 3 * 64 (odd block count per row), OUTS4, odd out_f
                (1600, 67),          // 25 * 64, OUTS4, odd out_f
                (2048, 257),         // 32 * 64, 2-output, odd out_f
                (2112, 129),         // 33 * 64 (odd block count per row), 2-output, odd out_f
            ],
        ),
    ] {
        for &(in_f, out_f) in &shapes {
            let src = make_weights(dt, in_f * out_f / qk);
            let w = be
                .alloc(src.len().next_multiple_of(4), BufferUsage::Weights)
                .unwrap();
            be.upload(w.as_ref(), &src).unwrap();
            let nblk = in_f / 32;

            for &m in &[1usize, 2, 4, 8, 16] {
                let xs: Vec<f32> = (0..m * in_f)
                    .map(|i| ((i % 97) as f32 - 48.0) * 0.021 + ((i % 13) as f32) * 0.004)
                    .collect();
                let x = be.alloc(m * in_f * 4, BufferUsage::Activations).unwrap();
                be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
                let qa = be.alloc(m * in_f, BufferUsage::Activations).unwrap();
                let dact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
                let sact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
                let y = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();

                let res_cases: &[bool] = if m == 1 { &[false, true] } else { &[false] };
                for &use_res in res_cases {
                    let res_vals: Vec<f32> = (0..out_f)
                        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                        .collect();
                    let res_buf = if use_res {
                        let b = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
                        be.upload(b.as_ref(), bytemuck::cast_slice(&res_vals))
                            .unwrap();
                        Some(b)
                    } else {
                        None
                    };

                    let rec = be.recorder().unwrap();
                    rec.quant_q8(
                        x.as_ref(),
                        qa.as_ref(),
                        dact.as_ref(),
                        sact.as_ref(),
                        m,
                        in_f,
                    );
                    rec.linear_mmv_mrow(
                        dt,
                        w.as_ref(),
                        0,
                        qa.as_ref(),
                        dact.as_ref(),
                        sact.as_ref(),
                        res_buf.as_deref(),
                        y.as_ref(),
                        m,
                        in_f,
                        out_f,
                    );
                    rec.finish().unwrap();

                    let qa_h: Vec<i32> = read(qa.as_ref(), m * in_f)
                        .iter()
                        .map(|&b| b as i8 as i32)
                        .collect();
                    let da_h: Vec<f32> = read(dact.as_ref(), m * nblk * 2)
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| f16v(c[0], c[1]))
                        .collect();
                    let got: Vec<f32> =
                        bytemuck::cast_slice::<u8, f32>(&read(y.as_ref(), m * out_f * 4)).to_vec();

                    let mut worst_abs = 0f64;
                    let mut sumsq = 0f64;
                    for r in 0..m {
                        for o in 0..out_f {
                            let mut acc = 0f64;
                            for s in 0..nblk {
                                let (q, d) = wcode_q1(dt, &src, o * in_f + s * 32);
                                let mut dp = 0i64;
                                for (j, &qj) in q.iter().enumerate() {
                                    dp += qj as i64 * qa_h[r * in_f + s * 32 + j] as i64;
                                }
                                acc += d as f64 * da_h[r * nblk + s] as f64 * dp as f64;
                            }
                            if use_res {
                                acc += res_vals[o] as f64;
                            }
                            let g = got[r * out_f + o] as f64;
                            worst_abs = infr_testkit::nan_max64(worst_abs, (g - acc).abs());
                            sumsq += acc * acc;
                        }
                    }
                    let rms = (sumsq / (m * out_f) as f64).sqrt();
                    let mr = worst_abs / rms;
                    worst = worst.max(mr);
                    println!(
                        "  {dt:?} in{in_f} out{out_f} m{m} res={use_res}: worst |Δ| {worst_abs:.3e} / \
                         out-RMS {rms:.3e} = {mr:.2e}"
                    );
                    assert!(
                        mr < 2e-3,
                        "{dt:?} {in_f}x{out_f} m={m} res={use_res}: int8 mrow diverges from host \
                         reference ({mr:.2e} of output RMS)"
                    );
                }
            }
        }
    }
    println!("Q1_0/PQ1_0 int8 mrow == from-scratch host reference (worst {worst:.2e})");
}

/// Host-reference parity for `Q2_0` and `PQ2_0` int8 dp4a decode & multi-row GEMV (`FMT_Q2_0` in
/// `native_mmv_mrow.comp`, with `-DQ2_0_QK=128u` for `PQ2_0`): exercises `rows ∈ {1, 2, 4, 8, 16}`,
/// fused residual on/off at `rows = 1`, both `OUTS4` (`in_f < 2048`) and 2-output (`in_f >= 2048`)
/// layouts, and odd block counts per row with odd `out_f` so both 4-byte block parities and the
/// exact end-of-buffer boundary are hit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_mrow_q2_0_matches_host_reference() {
    let be = VulkanBackend::new().unwrap();
    let read = |b: &dyn infr_core::backend::Buffer, n: usize| -> Vec<u8> {
        let mut out = vec![0u8; n];
        be.download(b, &mut out).unwrap();
        out
    };
    let mut worst = 0f64;
    for (dt, qk, shapes) in [
        (
            DType::Q2_0,
            64usize,
            [
                (192usize, 65usize), // 3 * 64 (odd block count per row), OUTS4, odd out_f
                (1600, 67),          // 25 * 64, OUTS4, odd out_f
                (2048, 257),         // 32 * 64, 2-output, odd out_f
                (2112, 129),         // 33 * 64 (odd block count per row), 2-output, odd out_f
            ],
        ),
        (
            DType::Pq2_0,
            128usize,
            [
                (384usize, 65usize), // 3 * 128 (odd block count per row), OUTS4, odd out_f
                (1664, 67),          // 13 * 128, OUTS4, odd out_f
                (2048, 257),         // 16 * 128, 2-output, odd out_f
                (2176, 129),         // 17 * 128 (odd block count per row), 2-output, odd out_f
            ],
        ),
    ] {
        for &(in_f, out_f) in &shapes {
            let src = make_weights(dt, in_f * out_f / qk);
            let w = be
                .alloc(src.len().next_multiple_of(4), BufferUsage::Weights)
                .unwrap();
            be.upload(w.as_ref(), &src).unwrap();
            let nblk = in_f / 32;

            for &m in &[1usize, 2, 4, 8, 16] {
                let xs: Vec<f32> = (0..m * in_f)
                    .map(|i| ((i % 97) as f32 - 48.0) * 0.021 + ((i % 13) as f32) * 0.004)
                    .collect();
                let x = be.alloc(m * in_f * 4, BufferUsage::Activations).unwrap();
                be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
                let qa = be.alloc(m * in_f, BufferUsage::Activations).unwrap();
                let dact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
                let sact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
                let y = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();

                let res_cases: &[bool] = if m == 1 { &[false, true] } else { &[false] };
                for &use_res in res_cases {
                    let res_vals: Vec<f32> = (0..out_f)
                        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                        .collect();
                    let res_buf = if use_res {
                        let b = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
                        be.upload(b.as_ref(), bytemuck::cast_slice(&res_vals))
                            .unwrap();
                        Some(b)
                    } else {
                        None
                    };

                    let rec = be.recorder().unwrap();
                    rec.quant_q8(
                        x.as_ref(),
                        qa.as_ref(),
                        dact.as_ref(),
                        sact.as_ref(),
                        m,
                        in_f,
                    );
                    rec.linear_mmv_mrow(
                        dt,
                        w.as_ref(),
                        0,
                        qa.as_ref(),
                        dact.as_ref(),
                        sact.as_ref(),
                        res_buf.as_deref(),
                        y.as_ref(),
                        m,
                        in_f,
                        out_f,
                    );
                    rec.finish().unwrap();

                    let qa_h: Vec<i32> = read(qa.as_ref(), m * in_f)
                        .iter()
                        .map(|&b| b as i8 as i32)
                        .collect();
                    let da_h: Vec<f32> = read(dact.as_ref(), m * nblk * 2)
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| f16v(c[0], c[1]))
                        .collect();
                    let got: Vec<f32> =
                        bytemuck::cast_slice::<u8, f32>(&read(y.as_ref(), m * out_f * 4)).to_vec();

                    let mut worst_abs = 0f64;
                    let mut sumsq = 0f64;
                    for r in 0..m {
                        for o in 0..out_f {
                            let mut acc = 0f64;
                            for s in 0..nblk {
                                let (q, d) = wcode_q2(dt, &src, o * in_f + s * 32);
                                let mut dp = 0i64;
                                for (j, &qj) in q.iter().enumerate() {
                                    dp += qj as i64 * qa_h[r * in_f + s * 32 + j] as i64;
                                }
                                acc += d as f64 * da_h[r * nblk + s] as f64 * dp as f64;
                            }
                            if use_res {
                                acc += res_vals[o] as f64;
                            }
                            let g = got[r * out_f + o] as f64;
                            worst_abs = infr_testkit::nan_max64(worst_abs, (g - acc).abs());
                            sumsq += acc * acc;
                        }
                    }
                    let rms = (sumsq / (m * out_f) as f64).sqrt();
                    let mr = worst_abs / rms;
                    worst = worst.max(mr);
                    println!(
                        "  {dt:?} in{in_f} out{out_f} m{m} res={use_res}: worst |Δ| {worst_abs:.3e} / \
                         out-RMS {rms:.3e} = {mr:.2e}"
                    );
                    assert!(
                        mr < 2e-3,
                        "{dt:?} {in_f}x{out_f} m={m} res={use_res}: int8 mrow diverges from host \
                         reference ({mr:.2e} of output RMS)"
                    );
                }
            }
        }
    }
    println!("Q2_0/PQ2_0 int8 mrow == from-scratch host reference (worst {worst:.2e})");
}

fn run_q2_linear(
    be: &VulkanBackend,
    dt: DType,
    w_bytes: &[u8],
    x: &[f32],
    (m, in_f, out_f): (usize, usize, usize),
    mtp_verify: bool,
) -> Vec<f32> {
    use infr_core::graph::{Graph, Op};
    use infr_core::tensor::TensorDesc;
    let mut g = Graph::new();
    g.mtp_verify = mtp_verify;
    let xid = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wid = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xid,
        weight: wid,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    infr_testkit::run_graph(
        be,
        &g,
        &[(xid, infr_testkit::f32_bytes(x)), (wid, w_bytes.to_vec())],
        dst,
        m * out_f,
    )
}

/// One dtype of the Q2 warp GEMVs and the `(in_f, out_f, w_base)` shapes each path runs.
struct Q2WarpDtypeCase<'a> {
    dt: DType,
    qk: usize,
    m1_shapes: &'a [(usize, usize, usize)],
    mrow_shapes: &'a [(usize, usize, usize)],
}

/// Q2_0 (QK=64), PQ2_0 (QK=128), Q1_0 (QK=128), PQ1_0 (QK=64), TQ1_0 (QK=256), and PTQ1_0 (QK=128).
const Q2_WARP_CASES: [Q2WarpDtypeCase<'static>; 6] = [
    Q2WarpDtypeCase {
        dt: DType::Q2_0,
        qk: 64,
        m1_shapes: &[
            (64usize, 1usize, 0usize),
            (128, 1, 0),
            (192, 13, 64),
            (256, 13, 0),
            (512, 257, 0),
            (1024, 64, 256),
            (1536, 37, 256),
            (2048, 13, 0),
        ],
        mrow_shapes: &[
            (64usize, 1usize, 0usize),
            (128, 1, 0),
            (192, 13, 64),
            (1536, 257, 256),
        ],
    },
    Q2WarpDtypeCase {
        dt: DType::Pq2_0,
        qk: 128,
        m1_shapes: &[
            (128usize, 1usize, 0usize),
            (256, 1, 0),
            (384, 13, 128), // odd block count (3) + odd w_base block (1)
            (512, 257, 0),
            (1024, 64, 256),
            (1664, 37, 128), // odd block count (13) + odd w_base block (1)
            (2048, 13, 0),
        ],
        mrow_shapes: &[(128usize, 1usize, 0usize), (384, 13, 128), (1536, 257, 256)],
    },
    Q2WarpDtypeCase {
        dt: DType::Q1_0,
        qk: 128,
        m1_shapes: &[
            (128usize, 1usize, 0usize),
            (256, 1, 0),
            (384, 13, 128), // odd block count (3) + odd w_base block (1)
            (512, 257, 0),
            (1024, 64, 256),
            (1664, 37, 128), // odd block count (13) + odd w_base block (1)
            (2048, 13, 0),
        ],
        mrow_shapes: &[(128usize, 1usize, 0usize), (384, 13, 128), (1536, 257, 256)],
    },
    Q2WarpDtypeCase {
        dt: DType::Pq1_0,
        qk: 64,
        m1_shapes: &[
            (64usize, 1usize, 0usize),
            (128, 1, 0),
            (192, 13, 64),
            (256, 13, 0),
            (512, 257, 0),
            (1024, 64, 256),
            (1536, 37, 256),
            (2048, 13, 0),
        ],
        mrow_shapes: &[
            (64usize, 1usize, 0usize),
            (128, 1, 0),
            (192, 13, 64),
            (1536, 257, 256),
        ],
    },
    Q2WarpDtypeCase {
        dt: DType::Tq1_0,
        qk: 256,
        m1_shapes: &[
            (256usize, 1usize, 0usize),
            (512, 1, 0),
            (768, 13, 256), // odd block count (3) + odd w_base block (1)
            (1024, 64, 256),
            (1792, 37, 256), // odd block count (7) + odd w_base block (1)
            (2048, 13, 0),
        ],
        mrow_shapes: &[(256usize, 1usize, 0usize), (768, 13, 256), (1536, 257, 256)],
    },
    Q2WarpDtypeCase {
        dt: DType::Ptq1_0,
        qk: 128,
        m1_shapes: &[
            (128usize, 1usize, 0usize),
            (256, 1, 0),
            (384, 13, 128), // odd block count (3) + odd w_base block (1)
            (512, 257, 0),
            (1024, 64, 256),
            (1664, 37, 128), // odd block count (13) + odd w_base block (1)
            (2048, 13, 0),
        ],
        mrow_shapes: &[(128usize, 1usize, 0usize), (384, 13, 128), (1536, 257, 256)],
    },
];

const Q2_WARP_MODES: [Q2WarpMode; 3] = [Q2WarpMode::Nr2, Q2WarpMode::K16Nr1, Q2WarpMode::K16Nr2];

fn read_bytes(be: &VulkanBackend, b: &dyn infr_core::backend::Buffer, n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    be.download(b, &mut out).unwrap();
    out
}

/// m = 1 decode parity (every mode; res off and on) against a from-scratch f64 host reference.
fn check_q2_warp_decode(be: &VulkanBackend, case: &Q2WarpDtypeCase<'_>) {
    let Q2WarpDtypeCase {
        dt, qk, m1_shapes, ..
    } = *case;
    for &(in_f, out_f, w_base) in m1_shapes {
        let total_elems = w_base + in_f * out_f;
        let src = make_weights(dt, total_elems / qk);
        let w = be
            .alloc(src.len().next_multiple_of(4), BufferUsage::Weights)
            .unwrap();
        be.upload(w.as_ref(), &src).unwrap();
        let w_addr = w.device_addr().unwrap();

        let nblk = in_f / 32;
        let xs: Vec<f32> = (0..in_f)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.021 + ((i % 13) as f32) * 0.004)
            .collect();
        let res_vals: Vec<f32> = (0..out_f)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
            .collect();
        let x = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
        let res_buf = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        be.upload(res_buf.as_ref(), bytemuck::cast_slice(&res_vals))
            .unwrap();
        let qa = be.alloc(in_f, BufferUsage::Activations).unwrap();
        let dact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();

        let rec = be.recorder().unwrap();
        rec.quant_q8(
            x.as_ref(),
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            1,
            in_f,
        );
        rec.finish().unwrap();

        let qa_h: Vec<i32> = read_bytes(be, qa.as_ref(), in_f)
            .iter()
            .map(|&b| b as i8 as i32)
            .collect();
        let da_h: Vec<f32> = read_bytes(be, dact.as_ref(), nblk * 2)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16v(c[0], c[1]))
            .collect();

        for mode in Q2_WARP_MODES {
            let mode_name = mode.name();
            for use_res in [false, true] {
                let rec = be.recorder().unwrap();
                rec.linear_mmv_q2_warp_mode_at(
                    dt,
                    w_addr,
                    w_base,
                    qa.as_ref(),
                    dact.as_ref(),
                    use_res.then_some(res_buf.as_ref()),
                    y.as_ref(),
                    in_f,
                    out_f,
                    mode,
                );
                rec.finish().unwrap();

                let got: Vec<f32> =
                    bytemuck::cast_slice::<u8, f32>(&read_bytes(be, y.as_ref(), out_f * 4))
                        .to_vec();
                let mut worst_err = 0f64;
                for (o, &g_f32) in got.iter().enumerate() {
                    let mut acc = 0f64;
                    let mut l1 = 0f64;
                    for s in 0..nblk {
                        let (q, d) = wcode_q1_or_q2(dt, &src, w_base + o * in_f + s * 32);
                        let mut dp = 0i64;
                        for (j, &qj) in q.iter().enumerate() {
                            dp += qj as i64 * qa_h[s * 32 + j] as i64;
                        }
                        let term = d as f64 * da_h[s] as f64 * dp as f64;
                        acc += term;
                        l1 += term.abs();
                    }
                    if use_res {
                        acc += res_vals[o] as f64;
                        l1 += (res_vals[o] as f64).abs();
                    }
                    let diff = (g_f32 as f64 - acc).abs();
                    let bound = 1e-4 * l1 + 1e-5;
                    worst_err = infr_testkit::nan_max64(worst_err, diff / l1.max(1.0));
                    assert!(
                        diff <= bound,
                        "q2_warp {dt:?} m=1 in{in_f} out{out_f} w_base={w_base} mode={mode_name} \
                         res={use_res} out={o}: got {g_f32} want {acc} (|Δ|={diff:.3e} > \
                         {bound:.3e})"
                    );
                }
                println!(
                    "  q2_warp {dt:?} m=1 in{in_f} out{out_f} w_base={w_base} mode={mode_name} \
                     res={use_res}: OK (worst |Δ|/L1 = {worst_err:.2e})"
                );
            }
        }
    }
}

/// The multi-row MTP-verify twin against the host reference, and bit for bit against m = 1.
fn check_q2_warp_mrow(be: &VulkanBackend, case: &Q2WarpDtypeCase<'_>) {
    let Q2WarpDtypeCase {
        dt,
        qk,
        mrow_shapes,
        ..
    } = *case;
    for &(in_f, out_f, w_base) in mrow_shapes {
        let total_elems = w_base + in_f * out_f;
        let src = make_weights(dt, total_elems / qk);
        let w = be
            .alloc(src.len().next_multiple_of(4), BufferUsage::Weights)
            .unwrap();
        be.upload(w.as_ref(), &src).unwrap();
        let w_addr = w.device_addr().unwrap();
        let nblk = in_f / 32;

        for rows in [2usize, 4, 7] {
            let xs: Vec<f32> = (0..rows * in_f)
                .map(|i| ((i % 97) as f32 - 48.0) * 0.021 + ((i % 13) as f32) * 0.004)
                .collect();
            let x = be.alloc(rows * in_f * 4, BufferUsage::Activations).unwrap();
            be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
            let qa = be.alloc(rows * in_f, BufferUsage::Activations).unwrap();
            let dact = be.alloc(rows * nblk * 2, BufferUsage::Activations).unwrap();
            let sact = be.alloc(rows * nblk * 2, BufferUsage::Activations).unwrap();
            let y_mrow = be
                .alloc(rows * out_f * 4, BufferUsage::Activations)
                .unwrap();

            let rec = be.recorder().unwrap();
            rec.quant_q8(
                x.as_ref(),
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                rows,
                in_f,
            );
            rec.finish().unwrap();

            let qa_bytes = read_bytes(be, qa.as_ref(), rows * in_f);
            let da_bytes = read_bytes(be, dact.as_ref(), rows * nblk * 2);
            let qa_h: Vec<i32> = qa_bytes.iter().map(|&b| b as i8 as i32).collect();
            let da_h: Vec<f32> = da_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16v(c[0], c[1]))
                .collect();

            // Per-row buffers for m = 1 decode comparison (using the exact same quantized row
            // slice from `quant_q8`).
            let qa1 = be.alloc(in_f, BufferUsage::Activations).unwrap();
            let da1 = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
            let y1 = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();

            for mode in Q2_WARP_MODES {
                let mode_name = mode.name();
                let rec = be.recorder().unwrap();
                rec.linear_mmv_q2_warp_mrow_mode_at(
                    dt,
                    w_addr,
                    w_base,
                    qa.as_ref(),
                    dact.as_ref(),
                    y_mrow.as_ref(),
                    rows,
                    in_f,
                    out_f,
                    mode,
                );
                rec.finish().unwrap();

                let got_mrow: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&read_bytes(
                    be,
                    y_mrow.as_ref(),
                    rows * out_f * 4,
                ))
                .to_vec();

                for r in 0..rows {
                    be.upload(qa1.as_ref(), &qa_bytes[r * in_f..(r + 1) * in_f])
                        .unwrap();
                    be.upload(da1.as_ref(), &da_bytes[r * nblk * 2..(r + 1) * nblk * 2])
                        .unwrap();
                    let rec = be.recorder().unwrap();
                    rec.linear_mmv_q2_warp_mode_at(
                        dt,
                        w_addr,
                        w_base,
                        qa1.as_ref(),
                        da1.as_ref(),
                        None,
                        y1.as_ref(),
                        in_f,
                        out_f,
                        mode,
                    );
                    rec.finish().unwrap();
                    let got_m1: Vec<f32> =
                        bytemuck::cast_slice::<u8, f32>(&read_bytes(be, y1.as_ref(), out_f * 4))
                            .to_vec();

                    for o in 0..out_f {
                        let mut acc = 0f64;
                        let mut l1 = 0f64;
                        for s in 0..nblk {
                            let (q, d) = wcode_q1_or_q2(dt, &src, w_base + o * in_f + s * 32);
                            let mut dp = 0i64;
                            for (j, &qj) in q.iter().enumerate() {
                                dp += qj as i64 * qa_h[r * in_f + s * 32 + j] as i64;
                            }
                            let term = d as f64 * da_h[r * nblk + s] as f64 * dp as f64;
                            acc += term;
                            l1 += term.abs();
                        }
                        let gm = got_mrow[r * out_f + o];
                        let g1 = got_m1[o];
                        let diff = (gm as f64 - acc).abs();
                        let bound = 1e-4 * l1 + 1e-5;
                        assert!(
                            diff <= bound,
                            "q2_warp_mrow {dt:?} in{in_f} out{out_f} w_base={w_base} rows={rows} \
                             mode={mode_name} ({r},{o}): got {gm} want {acc} (|Δ|={diff:.3e} > \
                             {bound:.3e})"
                        );
                        assert_eq!(
                            gm.to_bits(),
                            g1.to_bits(),
                            "q2_warp_mrow {dt:?} in{in_f} out{out_f} w_base={w_base} rows={rows} \
                             mode={mode_name} ({r},{o}): mrow {gm} ({:#x}) != m1 {g1} ({:#x})",
                            gm.to_bits(),
                            g1.to_bits()
                        );
                    }
                }
                println!(
                    "  q2_warp_mrow {dt:?} in{in_f} out{out_f} w_base={w_base} rows={rows} \
                     mode={mode_name}: OK (host + m1-bit-exact)"
                );
            }
        }
    }
}

/// Adapter routing check: `mmv_mw.q2_warp=nr2|k16_nr1|k16_nr2` dispatches
/// `native_mmv_q2_warp_*` / `native_mmv_pq2_warp_*` on decode and their `_mrow_*` twins on
/// MTP verify, bit-identical row for row.
fn check_q2_warp_adapter_routing() {
    for (dt, qk, qual, prefix) in [
        (DType::Q2_0, 64usize, "mmv_mw.decode_int8@q2_0", "q2"),
        (DType::Pq2_0, 128usize, "mmv_mw.decode_int8@pq2_0", "pq2"),
        (DType::Q1_0, 128usize, "mmv_mw.decode_int8@q1_0", "q1"),
        (DType::Pq1_0, 64usize, "mmv_mw.decode_int8@pq1_0", "pq1"),
        (DType::Tq1_0, 256usize, "mmv_mw.decode_int8@tq1_0", "tq1"),
        (DType::Ptq1_0, 128usize, "mmv_mw.decode_int8@ptq1_0", "ptq1"),
    ] {
        for mode in ["nr2", "k16_nr1", "k16_nr2"] {
            let want_decode = format!("native_mmv_{prefix}_warp_{mode}");
            let want_verify = format!("native_mmv_{prefix}_warp_mrow_{mode}");
            let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
                ("mmv_mw.q2_warp", mode),
                ("mmv_mw.min_elems", "0"),
                (qual, "true"),
            ]);
            let Some(abe) =
                infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
            else {
                return;
            };
            let (m, in_f, out_f) = (4usize, 512usize, 37usize);
            let w_bytes = make_weights(dt, in_f * out_f / qk);
            let x: Vec<f32> = (0..m * in_f)
                .map(|i| ((i % 89) as f32 - 44.0) * 0.019 + ((i % 11) as f32) * 0.003)
                .collect();
            let verify = run_q2_linear(&abe, dt, &w_bytes, &x, (m, in_f, out_f), true);
            for r in 0..m {
                let xr = &x[r * in_f..(r + 1) * in_f];
                let decode = run_q2_linear(&abe, dt, &w_bytes, xr, (1, in_f, out_f), false);
                for o in 0..out_f {
                    assert_eq!(
                        decode[o].to_bits(),
                        verify[r * out_f + o].to_bits(),
                        "adapter {dt:?} mmv_mw.q2_warp={mode}: row {r} out {o} mismatch"
                    );
                }
            }
            let built = abe.built_kernel_names();
            for want in [want_decode.as_str(), want_verify.as_str()] {
                assert!(
                    built.contains(&want),
                    "adapter {dt:?} mmv_mw.q2_warp={mode} missing {want} in {built:?}"
                );
            }
            println!("  adapter {dt:?} mmv_mw.q2_warp={mode}: OK ({built:?})");
        }
    }
}

/// Host-reference parity, decode/verify bit-identity, and adapter routing check for the 1-warp
/// (32-lane / 2×16-lane clustered) int8 dp4a `Q2_0` / `PQ2_0` GEMV (`native_mmv_q2_warp.comp`) and
/// its multi-row MTP-verify twin (`native_mmv_q2_warp_mrow.comp`).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_q2_warp_and_mrow_parity() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(
        infr_testkit::gpu_env::env_config(),
    ))) else {
        return;
    };
    if !be.capabilities().i8_dot {
        infr_testkit::note_skip(&"mmv_q2_warp_and_mrow_parity: device lacks i8_dot");
        return;
    }
    for case in &Q2_WARP_CASES {
        check_q2_warp_decode(&be, case);
        check_q2_warp_mrow(&be, case);
    }
    check_q2_warp_adapter_routing();
}
