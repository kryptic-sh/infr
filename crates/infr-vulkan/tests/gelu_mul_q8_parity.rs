#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for fused `gelu_mul_q8` (split GeGLU, `silu_mul.comp -DGELU -DQ8`)
//! against `gelu_mul_off` followed by `quant_q8`, including strided up and gate inputs.

use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;

fn make_values(len: usize, rows: usize, row_width: usize, seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut state = 0x9e37_79b9_7f4a_7c15 ^ seed ^ ((rows as u64) << 32) ^ (row_width as u64);
    let mut next_u32 = || -> u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    for i in 0..len {
        let r = i / row_width.max(1);
        let blk = (i % row_width.max(1)) / 32;
        let lane = i % 32;
        let v = match (r, blk) {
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
        out.push(v);
    }
    out
}

fn download_bytes(be: &VulkanBackend, buf: &dyn infr_core::backend::Buffer, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    be.download(buf, &mut out).unwrap();
    out
}

struct Layout {
    up_off_el: usize,
    up_stride_el: usize,
    gate_stride_el: usize,
    gate_block_width_el: usize,
    gate_len: usize,
    up_len: usize,
}

#[allow(clippy::too_many_arguments)]
fn check_layout(be: &VulkanBackend, rows: usize, nff: usize, lay: &Layout, seed: u64) {
    let n = rows * nff;
    let nblk = n / 32;
    let gate_len = lay.gate_len.max(rows * nff);
    let up_len = lay.up_len.max(rows * nff + lay.up_off_el);
    let gate = make_values(gate_len, rows, nff, seed);
    let up = make_values(up_len, rows, nff, seed ^ 0x55);

    let gbuf = be.alloc(gate_len * 4, BufferUsage::Activations).unwrap();
    let ubuf = be.alloc(up_len * 4, BufferUsage::Activations).unwrap();
    be.upload(gbuf.as_ref(), bytemuck::cast_slice(&gate))
        .unwrap();
    be.upload(ubuf.as_ref(), bytemuck::cast_slice(&up)).unwrap();

    let y_ref = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(n, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let y_got = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let qa_got = be.alloc(n, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.gelu_mul_off(
        gbuf.as_ref(),
        ubuf.as_ref(),
        lay.up_off_el * 4,
        lay.up_stride_el * 4,
        nff,
        lay.gate_stride_el * 4,
        nff,
        lay.gate_block_width_el * 4,
        y_ref.as_ref(),
        n,
    );
    rec.quant_q8(
        y_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        rows,
        nff,
    );
    rec.gelu_mul_q8(
        gbuf.as_ref(),
        ubuf.as_ref(),
        lay.up_off_el * 4,
        lay.up_stride_el * 4,
        nff,
        lay.gate_stride_el * 4,
        nff,
        lay.gate_block_width_el * 4,
        y_got.as_ref(),
        qa_got.as_ref(),
        d_got.as_ref(),
        s_got.as_ref(),
        n,
    );
    rec.finish().unwrap();

    let label = format!(
        "rows={rows} nff={nff} up_off={} up_stride={} gate_stride={} gate_block={}",
        lay.up_off_el, lay.up_stride_el, lay.gate_stride_el, lay.gate_block_width_el
    );
    assert_eq!(
        download_bytes(be, y_got.as_ref(), n * 4),
        download_bytes(be, y_ref.as_ref(), n * 4),
        "{label}: y bits differ"
    );
    assert_eq!(
        download_bytes(be, qa_got.as_ref(), n),
        download_bytes(be, qa_ref.as_ref(), n),
        "{label}: qa bits differ"
    );
    assert_eq!(
        download_bytes(be, d_got.as_ref(), nblk * 2),
        download_bytes(be, d_ref.as_ref(), nblk * 2),
        "{label}: dact bits differ"
    );
    assert_eq!(
        download_bytes(be, s_got.as_ref(), nblk * 2),
        download_bytes(be, s_ref.as_ref(), nblk * 2),
        "{label}: sact bits differ"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn gelu_mul_q8_matches_gelu_mul_off_and_quant_q8_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for rows in [1usize, 2, 4, 8] {
        for nff in [256usize, 1024] {
            // Flat gate and up.
            check_layout(
                &be,
                rows,
                nff,
                &Layout {
                    up_off_el: 0,
                    up_stride_el: 0,
                    gate_stride_el: 0,
                    gate_block_width_el: 0,
                    gate_len: rows * nff,
                    up_len: rows * nff,
                },
                0x1111 + rows as u64,
            );
            // Strided up (gemma4 per-layer slice: offset + row stride) and flat gate.
            let up_stride = nff + 32;
            check_layout(
                &be,
                rows,
                nff,
                &Layout {
                    up_off_el: 16,
                    up_stride_el: up_stride,
                    gate_stride_el: 0,
                    gate_block_width_el: 0,
                    gate_len: rows * nff,
                    up_len: 16 + rows * up_stride,
                },
                0x2222 + rows as u64,
            );
            // Head-interleaved gate layout (q+g blocks) and strided up.
            let (nh, hd) = (4usize, 64usize);
            if nff == nh * hd {
                let gate_stride = nh * 2 * hd;
                let gate_block = 2 * hd;
                check_layout(
                    &be,
                    rows,
                    nff,
                    &Layout {
                        up_off_el: 0,
                        up_stride_el: up_stride,
                        gate_stride_el: gate_stride,
                        gate_block_width_el: gate_block,
                        gate_len: rows * gate_stride,
                        up_len: rows * up_stride,
                    },
                    0x3333 + rows as u64,
                );
            }
        }
    }
    eprintln!(
        "gelu_mul_q8 bit-identical to gelu_mul_off + quant_q8 across flat, strided up and \
         interleaved gate layouts, rows 1, 2, 4, 8"
    );
}
