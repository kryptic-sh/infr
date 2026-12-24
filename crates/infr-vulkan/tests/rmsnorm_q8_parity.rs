//! GPU bit-identity parity for fused decode `rmsnorm_q8` and `rmsnorm_wide_q8` against separate
//! `rmsnorm` + `quant_q8` dispatches over `dim = 1024, 2048, 4096`.

use std::sync::Arc;

use infr_core::backend::{Backend, BufferUsage};
use infr_core::config::Config;
use infr_vulkan::VulkanBackend;

/// Deterministic input row covering zeros (including an all-zero 32-element block), negatives,
/// half-way rounding ties, small values and outliers.
fn make_inputs(dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut x = Vec::with_capacity(dim);
    let mut w = Vec::with_capacity(dim);
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ (dim as u64);
    let mut next_u32 = || -> u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    for i in 0..dim {
        let blk = i / 32;
        let lane = i % 32;
        let xv = match blk {
            // All-zero block: amax == 0, inv == 0, d == 0, s == 0.
            0 => 0.0,
            // Exact ties and alternating signs.
            1 => {
                let s = if lane % 2 == 0 { 1.0 } else { -1.0 };
                s * ((lane as f32) + 0.5)
            }
            // Block with a large outlier alongside small values.
            2 => {
                if lane == 17 {
                    -127.0 * 3.5
                } else {
                    (lane as f32 - 15.5) * 0.01
                }
            }
            // Mixed pseudo-random magnitudes across signs.
            _ => {
                let u = (next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                (u * 4.0) as f32
            }
        };
        let wv = match blk {
            1 => 1.0,
            _ => {
                let u = (next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                (u * 1.5 + 0.25) as f32
            }
        };
        x.push(xv);
        w.push(wv);
    }
    (x, w)
}

fn check_dim(be: &VulkanBackend, dim: usize, label: &str) {
    let rows = 1usize;
    let nblk = dim / 32;
    let eps = 1e-6f32;
    let (x, w) = make_inputs(dim);

    let xbuf = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
    let wbuf = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
    be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be.upload(wbuf.as_ref(), bytemuck::cast_slice(&w)).unwrap();

    // Reference: separate `rmsnorm` + `quant_q8`.
    let y_ref = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(dim, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    // Fused: `rmsnorm_q8` (dispatches `rmsnorm_q8` or `rmsnorm_wide_q8`).
    let y_got = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
    let qa_got = be.alloc(dim, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.rmsnorm(xbuf.as_ref(), wbuf.as_ref(), y_ref.as_ref(), rows, dim, eps);
    rec.quant_q8(
        y_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        rows,
        dim,
    );
    rec.rmsnorm_q8(
        xbuf.as_ref(),
        wbuf.as_ref(),
        y_got.as_ref(),
        qa_got.as_ref(),
        d_got.as_ref(),
        s_got.as_ref(),
        rows,
        dim,
        eps,
    );
    rec.finish().unwrap();

    let mut y_ref_b = vec![0u8; dim * 4];
    let mut y_got_b = vec![0u8; dim * 4];
    let mut qa_ref_b = vec![0u8; dim];
    let mut qa_got_b = vec![0u8; dim];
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

    assert_eq!(y_got_b, y_ref_b, "{label} dim={dim}: y bits differ");
    assert_eq!(qa_got_b, qa_ref_b, "{label} dim={dim}: qa bits differ");
    assert_eq!(d_got_b, d_ref_b, "{label} dim={dim}: dact bits differ");
    assert_eq!(s_got_b, s_ref_b, "{label} dim={dim}: sact bits differ");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn rmsnorm_q8_matches_separate_rmsnorm_and_quant_q8_bit_for_bit() {
    let mut cfg_narrow = Config::default();
    cfg_narrow.kernels.vulkan.tune.pin("rmsnorm.wide", "false");
    let Some(be_narrow) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg_narrow)))
    else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    for dim in [1024usize, 2048, 4096] {
        check_dim(&be_narrow, dim, "rmsnorm_q8");
    }

    let mut cfg_wide = Config::default();
    cfg_wide.kernels.vulkan.tune.pin("rmsnorm.wide", "true");
    cfg_wide
        .kernels
        .vulkan
        .tune
        .pin("rmsnorm.wide_min_dim", "1024");
    let be_wide = VulkanBackend::new_with(Arc::new(cfg_wide)).unwrap();
    for dim in [1024usize, 2048, 4096] {
        check_dim(&be_wide, dim, "rmsnorm_wide_q8");
    }
    eprintln!(
        "rmsnorm_q8 / rmsnorm_wide_q8 bit-identical to rmsnorm + quant_q8 across 1024, 2048, 4096"
    );
}
