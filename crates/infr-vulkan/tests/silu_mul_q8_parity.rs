#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for fused `silu_mul_fused_q8`, `gelu_mul_fused_q8` and `silu_mul_q8`
//! against separate `silu_mul_fused` / `gelu_mul_fused` / `silu_mul` + `quant_q8` dispatches over
//! single-row and multi-row shapes (`rows = 1, 2, 4, 8, 16, 64`, `nff = 256, 3072, 12288`), with
//! SwiGLU clamp off and on.

use infr_core::backend::{Backend, BufferUsage};
use infr_core::graph::SwigluClamp;
use infr_vulkan::VulkanBackend;

/// Deterministic `(gate, up)` pair covering zeros (including an all-zero 32-element block),
/// negatives, half-way rounding ties, clamp-exceeding magnitudes, small values and outliers
/// across `rows` distinct rows.
fn make_inputs(rows: usize, nff: usize) -> (Vec<f32>, Vec<f32>) {
    let total = rows * nff;
    let mut gate = Vec::with_capacity(total);
    let mut up = Vec::with_capacity(total);
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ ((rows as u64) << 32) ^ (nff as u64);
    let mut next_u32 = || -> u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    for r in 0..rows {
        for i in 0..nff {
            let blk = i / 32;
            let lane = i % 32;
            let gv = match (r, blk) {
                // All-zero block on row 0: amax == 0, inv == 0, d == 0, s == 0.
                (0, 0) => 0.0,
                // Exact ties and alternating signs.
                (_, 1) if r % 2 == 0 => {
                    let s = if lane % 2 == 0 { 1.0 } else { -1.0 };
                    s * ((lane as f32) + 0.5)
                }
                // Block with a large outlier alongside small values.
                (_, 2) => {
                    if lane == (17 + r) % 32 {
                        127.0 * 3.5 * if r % 2 == 0 { 1.0 } else { -1.0 }
                    } else {
                        (lane as f32 - 15.5) * 0.01
                    }
                }
                // Mixed pseudo-random magnitudes spanning clamp limits across signs.
                _ => {
                    let u = (next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                    (u * 10.0) as f32
                }
            };
            let uv = match (r, blk) {
                (0, 0) => 0.0,
                (_, 1) if r % 2 == 0 => 1.0,
                (_, 2) => {
                    if lane == (17 + r) % 32 {
                        -127.0 * 2.0
                    } else {
                        (lane as f32 - 15.5) * 0.02
                    }
                }
                _ => {
                    let u = (next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                    (u * 10.0) as f32
                }
            };
            gate.push(gv);
            up.push(uv);
        }
    }
    (gate, up)
}

#[derive(Clone, Copy)]
enum Variant {
    SiluFused,
    GeluFused,
    SiluSeparate,
}

impl Variant {
    const fn label(self) -> &'static str {
        match self {
            Self::SiluFused => "silu_mul_fused_q8",
            Self::GeluFused => "gelu_mul_fused_q8",
            Self::SiluSeparate => "silu_mul_q8",
        }
    }
}

fn check_variant(
    be: &VulkanBackend,
    variant: Variant,
    rows: usize,
    nff: usize,
    clamp: Option<SwigluClamp>,
) {
    let total = rows * nff;
    let nblk = total / 32;
    let (gate, up) = make_inputs(rows, nff);
    let mut gu = Vec::with_capacity(2 * total);
    for r in 0..rows {
        let base = r * nff;
        gu.extend_from_slice(&gate[base..base + nff]);
        gu.extend_from_slice(&up[base..base + nff]);
    }

    let gbuf = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let ubuf = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let gubuf = be.alloc(2 * total * 4, BufferUsage::Activations).unwrap();
    be.upload(gbuf.as_ref(), bytemuck::cast_slice(&gate))
        .unwrap();
    be.upload(ubuf.as_ref(), bytemuck::cast_slice(&up)).unwrap();
    be.upload(gubuf.as_ref(), bytemuck::cast_slice(&gu))
        .unwrap();

    // Reference: separate activation + `quant_q8`.
    let y_ref = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(total, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    // Fused: activation + Q8 in one dispatch.
    let y_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let qa_got = be.alloc(total, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    match variant {
        Variant::SiluFused => {
            rec.silu_mul_fused(gubuf.as_ref(), y_ref.as_ref(), rows, nff, clamp);
            rec.quant_q8(
                y_ref.as_ref(),
                qa_ref.as_ref(),
                d_ref.as_ref(),
                s_ref.as_ref(),
                rows,
                nff,
            );
            rec.silu_mul_fused_q8(
                gubuf.as_ref(),
                y_got.as_ref(),
                qa_got.as_ref(),
                d_got.as_ref(),
                s_got.as_ref(),
                rows,
                nff,
                clamp,
            );
        }
        Variant::GeluFused => {
            rec.gelu_mul_fused(
                gubuf.as_ref(),
                y_ref.as_ref(),
                rows,
                nff,
                clamp.map(SwigluClamp::limit),
            );
            rec.quant_q8(
                y_ref.as_ref(),
                qa_ref.as_ref(),
                d_ref.as_ref(),
                s_ref.as_ref(),
                rows,
                nff,
            );
            rec.gelu_mul_fused_q8(
                gubuf.as_ref(),
                y_got.as_ref(),
                qa_got.as_ref(),
                d_got.as_ref(),
                s_got.as_ref(),
                rows,
                nff,
                clamp.map(SwigluClamp::limit),
            );
        }
        Variant::SiluSeparate => {
            rec.silu_mul(gbuf.as_ref(), ubuf.as_ref(), y_ref.as_ref(), total, clamp);
            rec.quant_q8(
                y_ref.as_ref(),
                qa_ref.as_ref(),
                d_ref.as_ref(),
                s_ref.as_ref(),
                rows,
                nff,
            );
            rec.silu_mul_q8(
                gbuf.as_ref(),
                ubuf.as_ref(),
                y_got.as_ref(),
                qa_got.as_ref(),
                d_got.as_ref(),
                s_got.as_ref(),
                total,
                clamp,
            );
        }
    }
    rec.finish().unwrap();

    let mut y_ref_b = vec![0u8; total * 4];
    let mut y_got_b = vec![0u8; total * 4];
    let mut qa_ref_b = vec![0u8; total];
    let mut qa_got_b = vec![0u8; total];
    let mut d_ref_b = vec![0u8; nblk * 2];
    let mut d_got_b = vec![0u8; nblk * 2];
    let mut s_ref_b = vec![0u8; nblk * 2];
    let mut s_got_b = vec![0u8; nblk * 2];

    be.download(y_ref.as_ref(), &mut y_ref_b).unwrap();
    be.download(y_got.as_ref(), &mut y_got_b).unwrap();
    be.download(qa_ref.as_ref(), &mut qa_ref_b).unwrap();
    be.download(qa_got.as_ref(), &mut qa_got_b).unwrap();
    be.download(d_ref.as_ref(), &mut d_ref_b).unwrap();
    be.download(d_got.as_ref(), &mut d_got_b).unwrap();
    be.download(s_ref.as_ref(), &mut s_ref_b).unwrap();
    be.download(s_got.as_ref(), &mut s_got_b).unwrap();

    let label = variant.label();
    assert_eq!(
        y_got_b, y_ref_b,
        "{label} rows={rows} nff={nff} clamp={clamp:?}: y bits differ"
    );
    assert_eq!(
        qa_got_b, qa_ref_b,
        "{label} rows={rows} nff={nff} clamp={clamp:?}: qa bits differ"
    );
    assert_eq!(
        d_got_b, d_ref_b,
        "{label} rows={rows} nff={nff} clamp={clamp:?}: dact bits differ"
    );
    assert_eq!(
        s_got_b, s_ref_b,
        "{label} rows={rows} nff={nff} clamp={clamp:?}: sact bits differ"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn silu_mul_q8_matches_separate_activation_and_quant_q8_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for variant in [
        Variant::SiluFused,
        Variant::GeluFused,
        Variant::SiluSeparate,
    ] {
        let clamps: &[Option<SwigluClamp>] = if matches!(variant, Variant::GeluFused) {
            &[None, Some(SwigluClamp::PreAct(7.0))]
        } else {
            &[
                None,
                Some(SwigluClamp::PreAct(7.0)),
                Some(SwigluClamp::PostAct(7.0)),
            ]
        };
        for rows in [1usize, 2, 4, 8, 16, 64] {
            for nff in [256usize, 3072] {
                for &clamp in clamps {
                    check_variant(&be, variant, rows, nff, clamp);
                }
            }
        }
        for rows in [1usize, 4, 16] {
            for &clamp in clamps {
                check_variant(&be, variant, rows, 12288, clamp);
            }
        }
    }
    eprintln!(
        "silu_mul_fused_q8 / gelu_mul_fused_q8 / silu_mul_q8 bit-identical to separate + quant_q8 \
         across rows 1, 2, 4, 8, 16, 64 and nff 256, 3072, 12288 (clamp off/on)"
    );
}
