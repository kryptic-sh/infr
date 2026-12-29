#![cfg(not(target_os = "macos"))]
//! GPU parity for `Op::HadamardPerm` across the `hadamard_s512`, `hadamard_s1024` and
//! `hadamard_q8` builds, against a host-permuted `Op::Hadamard`.

use std::sync::Arc;

use infr_core::backend::{Backend, BufferUsage};
use infr_core::config::Config;
use infr_core::graph::HadamardPerm;
use infr_vulkan::VulkanBackend;

fn synth(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 * 0.173 + seed).sin()) * 1.7)
        .collect()
}
fn signs_of(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| if (i * 7 + i / 3) % 5 < 2 { -0.25 } else { 0.25 })
        .collect()
}
fn dev(be: &VulkanBackend, data: &[f32]) -> Box<dyn infr_core::backend::Buffer> {
    let b = be
        .alloc((data.len() * 4).max(4), BufferUsage::Activations)
        .unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(data)).unwrap();
    b
}
fn read(be: &VulkanBackend, buf: &dyn infr_core::backend::Buffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    be.download(buf, &mut bytes).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}
#[test]
#[ignore = "requires a Vulkan GPU"]
fn grouped_hadamard_matches_host_permuted_hadamard_and_q8() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(Config::default())))
    else {
        return;
    };
    for (rows, n, block, hd, nk, rep) in [
        (1usize, 128usize, 128usize, 32usize, 2usize, 2usize),
        (2, 256, 128, 32, 2, 4),
        (1, 512, 512, 128, 2, 2),
        (2, 1024, 512, 128, 2, 4),
        (1, 1024, 1024, 128, 2, 4),
        (3, 512, 512, 64, 2, 4),
        (1, 2048, 2048, 128, 2, 8),
    ] {
        let total = rows * n;
        let x = synth(total, 1.3);
        let signs = signs_of(n);
        let mut xp = vec![0.0f32; total];
        for r in 0..rows {
            for col in 0..n {
                let head = col / hd;
                let lane = col % hd;
                let k = head / rep;
                let rr = head % rep;
                xp[r * n + col] = x[r * n + (rr * nk + k) * hd + lane];
            }
        }
        let xb = dev(&be, &x);
        let xpb = dev(&be, &xp);
        let sb = dev(&be, &signs);
        let perm = HadamardPerm {
            hd: hd as u32,
            nk: nk as u32,
            rep: rep as u32,
        };
        for inverse in [false, true] {
            let y_ref = be.alloc(total * 4, BufferUsage::Activations).unwrap();
            let y_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();
            let rec = be.recorder().unwrap();
            rec.hadamard(
                xpb.as_ref(),
                sb.as_ref(),
                y_ref.as_ref(),
                rows,
                n,
                block,
                inverse,
                None,
            )
            .unwrap();
            rec.hadamard(
                xb.as_ref(),
                sb.as_ref(),
                y_got.as_ref(),
                rows,
                n,
                block,
                inverse,
                Some(perm),
            )
            .unwrap();
            rec.finish().unwrap();
            let rv = read(&be, y_ref.as_ref(), total);
            let gv = read(&be, y_got.as_ref(), total);
            let differ = rv
                .iter()
                .zip(&gv)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                differ, 0,
                "permuted hadamard rows={rows} n={n} block={block} inverse={inverse}"
            );

            let nblk = total / 32;
            let y2_ref = be.alloc(total * 4, BufferUsage::Activations).unwrap();
            let y2_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();
            let qa_ref = be.alloc(total, BufferUsage::Activations).unwrap();
            let qa_got = be.alloc(total, BufferUsage::Activations).unwrap();
            let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
            let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
            let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
            let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
            let rec = be.recorder().unwrap();
            rec.hadamard(
                xpb.as_ref(),
                sb.as_ref(),
                y2_ref.as_ref(),
                rows,
                n,
                block,
                inverse,
                None,
            )
            .unwrap();
            rec.quant_q8(
                y2_ref.as_ref(),
                qa_ref.as_ref(),
                d_ref.as_ref(),
                s_ref.as_ref(),
                rows,
                n,
            );
            rec.hadamard_q8(
                xb.as_ref(),
                sb.as_ref(),
                y2_got.as_ref(),
                qa_got.as_ref(),
                d_got.as_ref(),
                s_got.as_ref(),
                rows,
                n,
                block,
                inverse,
                Some(perm),
            )
            .unwrap();
            rec.finish().unwrap();
            let mut yb_ref = vec![0u8; total * 4];
            let mut yb_got = vec![0u8; total * 4];
            be.download(y2_ref.as_ref(), &mut yb_ref).unwrap();
            be.download(y2_got.as_ref(), &mut yb_got).unwrap();
            assert_eq!(yb_ref, yb_got, "permuted hadamard_q8 y");
            let mut rb = vec![0u8; total];
            let mut gb = vec![0u8; total];
            be.download(qa_ref.as_ref(), &mut rb).unwrap();
            be.download(qa_got.as_ref(), &mut gb).unwrap();
            assert_eq!(rb, gb, "permuted hadamard_q8 qa");
            let mut db = vec![0u8; nblk * 2];
            let mut dgb = vec![0u8; nblk * 2];
            be.download(d_ref.as_ref(), &mut db).unwrap();
            be.download(d_got.as_ref(), &mut dgb).unwrap();
            assert_eq!(db, dgb, "permuted hadamard_q8 dact");
            let mut sb2 = vec![0u8; nblk * 2];
            let mut sgb = vec![0u8; nblk * 2];
            be.download(s_ref.as_ref(), &mut sb2).unwrap();
            be.download(s_got.as_ref(), &mut sgb).unwrap();
            assert_eq!(sb2, sgb, "permuted hadamard_q8 sact");
        }
    }
}
