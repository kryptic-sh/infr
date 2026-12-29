#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for llama4's weight-before-FFN folded into the SiLU activation
//! (`silu_mul_weight_before`, `silu_mul_q8_weight_before`, `silu_mul_fused_weight_before`,
//! `silu_mul_fused_q8_weight_before`) against `moe_weight_scale` over the gate/up buffers followed
//! by the plain activation (+ `quant_q8` for the Q8 twins), over single-row and multi-row shapes
//! (`rows = 1, 4, 32`, `nff = 64, 128`), split and fused, with SwiGLU clamp off and on.

use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;

/// Deterministic `(gate, up, weights)` covering zeros (including an all-zero 32-element block),
/// negatives, half-way rounding ties, clamp-exceeding magnitudes, small values, outliers across
/// rows, and routing weights that include 0, negatives and fractions.
fn make_inputs(rows: usize, nff: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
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
                (0, 0) => 0.0,
                (_, 1) if r % 2 == 0 => {
                    let s = if lane % 2 == 0 { 1.0 } else { -1.0 };
                    s * ((lane as f32) + 0.5)
                }
                (_, 2) => {
                    if lane == (17 + r) % 32 {
                        127.0 * 3.5 * if r % 2 == 0 { 1.0 } else { -1.0 }
                    } else {
                        (lane as f32 - 15.5) * 0.01
                    }
                }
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
    let weights: Vec<f32> = (0..rows)
        .map(|r| match r % 4 {
            0 => 0.0,
            1 => -0.75,
            2 => 0.125,
            _ => 1.5,
        })
        .collect();
    (gate, up, weights)
}

#[derive(Clone, Copy)]
enum Variant {
    SplitF32,
    SplitQ8,
    FusedF32,
    FusedQ8,
}

impl Variant {
    const fn q8(self) -> bool {
        matches!(self, Self::SplitQ8 | Self::FusedQ8)
    }

    const fn fused(self) -> bool {
        matches!(self, Self::FusedF32 | Self::FusedQ8)
    }

    const fn label(self) -> &'static str {
        match self {
            Self::SplitF32 => "silu_mul_weight_before",
            Self::SplitQ8 => "silu_mul_q8_weight_before",
            Self::FusedF32 => "silu_mul_fused_weight_before",
            Self::FusedQ8 => "silu_mul_fused_q8_weight_before",
        }
    }
}

fn upload(be: &VulkanBackend, bytes: &[u8]) -> Box<dyn infr_core::backend::Buffer> {
    let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
    be.upload(b.as_ref(), bytes).unwrap();
    b
}

fn alloc(be: &VulkanBackend, bytes: usize) -> Box<dyn infr_core::backend::Buffer> {
    be.alloc(bytes, BufferUsage::Activations).unwrap()
}

fn check_variant(
    be: &VulkanBackend,
    variant: Variant,
    rows: usize,
    nff: usize,
    clamp: Option<f32>,
) {
    let total = rows * nff;
    let nblk = total / 32;
    let q8 = variant.q8();
    let fused = variant.fused();
    let (gate, up, weights) = make_inputs(rows, nff);
    // Combined `gu` layout: per row, gate half then up half.
    let gu: Vec<f32> = (0..rows)
        .flat_map(|r| {
            let b = r * nff;
            gate[b..b + nff].iter().chain(&up[b..b + nff]).copied()
        })
        .collect();

    let weights_buf = upload(be, bytemuck::cast_slice(&weights));

    // Reference: `moe_weight_scale` in place over the gate/up (or combined) buffers, then the
    // plain activation (+ `quant_q8` for Q8).
    let (y_ref, qa_ref, d_ref, s_ref) = if fused {
        let gu_buf = upload(be, bytemuck::cast_slice(&gu));
        let y_ref = alloc(be, total * 4);
        let (qa_ref, d_ref, s_ref) = if q8 {
            (alloc(be, total), alloc(be, nblk * 2), alloc(be, nblk * 2))
        } else {
            (alloc(be, 4), alloc(be, 4), alloc(be, 4))
        };
        let rec = be.recorder().unwrap();
        rec.moe_weight_scale(gu_buf.as_ref(), weights_buf.as_ref(), rows, 2 * nff);
        if q8 {
            rec.silu_mul_fused_q8(
                gu_buf.as_ref(),
                y_ref.as_ref(),
                qa_ref.as_ref(),
                d_ref.as_ref(),
                s_ref.as_ref(),
                rows,
                nff,
                clamp.map(infr_core::graph::SwigluClamp::PreAct),
            );
        } else {
            rec.silu_mul_fused(
                gu_buf.as_ref(),
                y_ref.as_ref(),
                rows,
                nff,
                clamp.map(infr_core::graph::SwigluClamp::PreAct),
            );
        }
        rec.finish().unwrap();
        (y_ref, qa_ref, d_ref, s_ref)
    } else {
        let g_buf = upload(be, bytemuck::cast_slice(&gate));
        let u_buf = upload(be, bytemuck::cast_slice(&up));
        let y_ref = alloc(be, total * 4);
        let (qa_ref, d_ref, s_ref) = if q8 {
            (alloc(be, total), alloc(be, nblk * 2), alloc(be, nblk * 2))
        } else {
            (alloc(be, 4), alloc(be, 4), alloc(be, 4))
        };
        let rec = be.recorder().unwrap();
        rec.moe_weight_scale(g_buf.as_ref(), weights_buf.as_ref(), rows, nff);
        rec.moe_weight_scale(u_buf.as_ref(), weights_buf.as_ref(), rows, nff);
        if q8 {
            rec.silu_mul_q8(
                g_buf.as_ref(),
                u_buf.as_ref(),
                y_ref.as_ref(),
                qa_ref.as_ref(),
                d_ref.as_ref(),
                s_ref.as_ref(),
                total,
                clamp.map(infr_core::graph::SwigluClamp::PreAct),
            );
        } else {
            rec.silu_mul(
                g_buf.as_ref(),
                u_buf.as_ref(),
                y_ref.as_ref(),
                total,
                clamp.map(infr_core::graph::SwigluClamp::PreAct),
            );
        }
        rec.finish().unwrap();
        (y_ref, qa_ref, d_ref, s_ref)
    };

    // Weight-before variant: original unmodified gate/up inputs, the routing weight folded into
    // the activation dispatch itself.
    let (y_got, qa_got, d_got, s_got) = if fused {
        let gu_buf = upload(be, bytemuck::cast_slice(&gu));
        let y_got = alloc(be, total * 4);
        let (qa_got, d_got, s_got) = if q8 {
            (alloc(be, total), alloc(be, nblk * 2), alloc(be, nblk * 2))
        } else {
            (alloc(be, 4), alloc(be, 4), alloc(be, 4))
        };
        let rec = be.recorder().unwrap();
        if q8 {
            rec.silu_mul_fused_q8_weight_before(
                gu_buf.as_ref(),
                weights_buf.as_ref(),
                y_got.as_ref(),
                qa_got.as_ref(),
                d_got.as_ref(),
                s_got.as_ref(),
                rows,
                nff,
                clamp,
            );
        } else {
            rec.silu_mul_fused_weight_before(
                gu_buf.as_ref(),
                weights_buf.as_ref(),
                y_got.as_ref(),
                rows,
                nff,
                clamp,
            );
        }
        rec.finish().unwrap();
        (y_got, qa_got, d_got, s_got)
    } else {
        let g_buf = upload(be, bytemuck::cast_slice(&gate));
        let u_buf = upload(be, bytemuck::cast_slice(&up));
        let y_got = alloc(be, total * 4);
        let (qa_got, d_got, s_got) = if q8 {
            (alloc(be, total), alloc(be, nblk * 2), alloc(be, nblk * 2))
        } else {
            (alloc(be, 4), alloc(be, 4), alloc(be, 4))
        };
        let rec = be.recorder().unwrap();
        if q8 {
            rec.silu_mul_q8_weight_before(
                g_buf.as_ref(),
                u_buf.as_ref(),
                weights_buf.as_ref(),
                y_got.as_ref(),
                qa_got.as_ref(),
                d_got.as_ref(),
                s_got.as_ref(),
                total,
                nff,
                clamp,
            );
        } else {
            rec.silu_mul_weight_before(
                g_buf.as_ref(),
                u_buf.as_ref(),
                weights_buf.as_ref(),
                y_got.as_ref(),
                total,
                nff,
                clamp,
            );
        }
        rec.finish().unwrap();
        (y_got, qa_got, d_got, s_got)
    };

    let mut y_ref_b = vec![0u8; total * 4];
    let mut y_got_b = vec![0u8; total * 4];
    be.download(y_ref.as_ref(), &mut y_ref_b).unwrap();
    be.download(y_got.as_ref(), &mut y_got_b).unwrap();
    let label = variant.label();
    assert_eq!(
        y_got_b, y_ref_b,
        "{label} rows={rows} nff={nff} clamp={clamp:?}: y bits differ"
    );
    if q8 {
        let mut qa_ref_b = vec![0u8; total];
        let mut qa_got_b = vec![0u8; total];
        let mut d_ref_b = vec![0u8; nblk * 2];
        let mut d_got_b = vec![0u8; nblk * 2];
        let mut s_ref_b = vec![0u8; nblk * 2];
        let mut s_got_b = vec![0u8; nblk * 2];
        be.download(qa_ref.as_ref(), &mut qa_ref_b).unwrap();
        be.download(qa_got.as_ref(), &mut qa_got_b).unwrap();
        be.download(d_ref.as_ref(), &mut d_ref_b).unwrap();
        be.download(d_got.as_ref(), &mut d_got_b).unwrap();
        be.download(s_ref.as_ref(), &mut s_ref_b).unwrap();
        be.download(s_got.as_ref(), &mut s_got_b).unwrap();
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
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn weight_before_silu_matches_moe_weight_scale_then_activation_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for variant in [
        Variant::SplitF32,
        Variant::SplitQ8,
        Variant::FusedF32,
        Variant::FusedQ8,
    ] {
        for rows in [1usize, 4, 32] {
            for nff in [64usize, 128] {
                for clamp in [None, Some(7.0f32)] {
                    check_variant(&be, variant, rows, nff, clamp);
                }
            }
        }
    }
    eprintln!(
        "all weight-before SiLU variants bit-identical to moe_weight_scale + activation \
         (rows 1, 4, 32; nff 64, 128; split/fused; f32/Q8; clamp off/on)"
    );
}
