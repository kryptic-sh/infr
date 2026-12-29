#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for fused `head_gate_q8` against `head_gate` followed by `quant_q8`,
//! out-of-place and in-place (`y` aliases `x`), over several row counts, head counts and head
//! widths.

use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;

fn make_values(len: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut state = 0x9e37_79b9_7f4a_7c15 ^ seed ^ ((dim as u64) << 32);
    let mut next_u32 = || -> u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    for i in 0..len {
        let r = i / dim.max(1);
        let blk = (i % dim.max(1)) / 32;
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

fn check(be: &VulkanBackend, rows: usize, nh: usize, hd: usize, in_place: bool) {
    let dim = nh * hd;
    let n = rows * dim;
    let nblk = n / 32;
    let x = make_values(n, dim, 0x1111 + rows as u64 + hd as u64);
    let g = make_values(rows * nh, nh, 0x2222 + rows as u64 + hd as u64);

    let xbuf = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let gbuf = be.alloc(rows * nh * 4, BufferUsage::Activations).unwrap();
    be.upload(gbuf.as_ref(), bytemuck::cast_slice(&g)).unwrap();

    let y_ref = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(n, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let y_got = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let qa_got = be.alloc(n, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    if in_place {
        be.upload(y_ref.as_ref(), bytemuck::cast_slice(&x)).unwrap();
        be.upload(y_got.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    }

    let rec = be.recorder().unwrap();
    let (xr, xg): (
        &dyn infr_core::backend::Buffer,
        &dyn infr_core::backend::Buffer,
    ) = if in_place {
        (y_ref.as_ref(), y_got.as_ref())
    } else {
        (xbuf.as_ref(), xbuf.as_ref())
    };
    rec.head_gate(xr, gbuf.as_ref(), y_ref.as_ref(), n, hd);
    rec.quant_q8(
        y_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        rows,
        dim,
    );
    rec.head_gate_q8(
        xg,
        gbuf.as_ref(),
        y_got.as_ref(),
        qa_got.as_ref(),
        d_got.as_ref(),
        s_got.as_ref(),
        n,
        hd,
    );
    rec.finish().unwrap();

    let label = format!("rows={rows} nh={nh} hd={hd} in_place={in_place}");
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
fn head_gate_q8_matches_head_gate_and_quant_q8_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for rows in [1usize, 2, 4, 8] {
        for (nh, hd) in [(4usize, 64usize), (2, 128), (8, 32)] {
            for in_place in [false, true] {
                check(&be, rows, nh, hd, in_place);
            }
        }
    }
    eprintln!(
        "head_gate_q8 bit-identical to head_gate + quant_q8 (out-of-place and in-place) across \
         rows 1, 2, 4, 8 and head widths 32, 64, 128"
    );
}
