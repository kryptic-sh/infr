#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for the fused pre-norm `add_rmsnorm` and `add_rmsnorm_q8` kernels
//! against separate `add` + `rmsnorm` / `rmsnorm_q8` dispatches, across row counts, dims, wide
//! decode builds and in-place residual aliases.

use std::sync::Arc;

use infr_core::backend::{Backend, BufferUsage};
use infr_core::config::Config;
use infr_vulkan::VulkanBackend;

fn make_inputs(rows: usize, dim: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut state: u64 =
        0x9e37_79b9_7f4a_7c15 ^ ((rows as u64) << 32) ^ (dim as u64) ^ (seed << 16);
    let mut next_u32 = || -> u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    let mut make = |n: usize, amp: f32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                if i % 37 == 0 {
                    0.0
                } else {
                    let u = (next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                    (u * amp as f64) as f32
                }
            })
            .collect()
    };
    let a = make(rows * dim, 2.0);
    let b = make(rows * dim, 2.0);
    let w = make(dim, 1.5);
    (a, b, w)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

fn download_u32(be: &VulkanBackend, buf: &dyn infr_core::backend::Buffer) -> Vec<u32> {
    let mut bytes = vec![0u8; buf.len_bytes()];
    be.download(buf, &mut bytes).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}

fn download_bytes(be: &VulkanBackend, buf: &dyn infr_core::backend::Buffer) -> Vec<u8> {
    let mut bytes = vec![0u8; buf.len_bytes()];
    be.download(buf, &mut bytes).unwrap();
    bytes
}

/// `alias`: 0 out-of-place residual, 1 residual == `a`, 2 residual == `b`.
fn check_shape(
    be: &VulkanBackend,
    rows: usize,
    dim: usize,
    alias: u8,
    q8: bool,
    wide_build: bool,
    seed: u64,
) {
    let total = rows * dim;
    let nblk = total / 32;
    let eps = 1e-6f32;
    let (a, b, w) = make_inputs(rows, dim, seed);

    // A sharded wide Q8 launch (dim > 1024) falls back to the non-wide build when the residual
    // aliases an input, so its reference is the narrow build, forced here with two rows.
    let narrow_ref = q8 && wide_build && dim > 1024 && alias != 0;
    let ref_rows = if narrow_ref { 2 } else { rows };
    let ref_total = ref_rows * dim;
    let ref_nblk = ref_total / 32;

    let a_ref = be.alloc(ref_total * 4, BufferUsage::Activations).unwrap();
    let b_ref = be.alloc(ref_total * 4, BufferUsage::Activations).unwrap();
    be.upload(a_ref.as_ref(), &f32_bytes(&a)).unwrap();
    be.upload(b_ref.as_ref(), &f32_bytes(&b)).unwrap();
    let a_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let b_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    be.upload(a_got.as_ref(), &f32_bytes(&a)).unwrap();
    be.upload(b_got.as_ref(), &f32_bytes(&b)).unwrap();
    let wbuf = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
    be.upload(wbuf.as_ref(), &f32_bytes(&w)).unwrap();

    let res_ref = be.alloc(ref_total * 4, BufferUsage::Activations).unwrap();
    let res_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let y_ref = be.alloc(ref_total * 4, BufferUsage::Activations).unwrap();
    let y_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let (qa_ref, d_ref, s_ref, qa_got, d_got, s_got) = if q8 {
        (
            Some(be.alloc(ref_total, BufferUsage::Activations).unwrap()),
            Some(be.alloc(ref_nblk * 2, BufferUsage::Activations).unwrap()),
            Some(be.alloc(ref_nblk * 2, BufferUsage::Activations).unwrap()),
            Some(be.alloc(total, BufferUsage::Activations).unwrap()),
            Some(be.alloc(nblk * 2, BufferUsage::Activations).unwrap()),
            Some(be.alloc(nblk * 2, BufferUsage::Activations).unwrap()),
        )
    } else {
        (None, None, None, None, None, None)
    };

    let rec = be.recorder().unwrap();
    let (ref_a, ref_b, ref_res, got_a, got_b, got_res) = match alias {
        0 => (
            a_ref.as_ref(),
            b_ref.as_ref(),
            res_ref.as_ref(),
            a_got.as_ref(),
            b_got.as_ref(),
            res_got.as_ref(),
        ),
        1 => (
            a_ref.as_ref(),
            b_ref.as_ref(),
            a_ref.as_ref(),
            a_got.as_ref(),
            b_got.as_ref(),
            a_got.as_ref(),
        ),
        _ => (
            a_ref.as_ref(),
            b_ref.as_ref(),
            b_ref.as_ref(),
            a_got.as_ref(),
            b_got.as_ref(),
            b_got.as_ref(),
        ),
    };
    rec.add(ref_a, ref_b, ref_res, total);
    if q8 {
        rec.rmsnorm_q8(
            ref_res,
            wbuf.as_ref(),
            y_ref.as_ref(),
            qa_ref.as_ref().unwrap().as_ref(),
            d_ref.as_ref().unwrap().as_ref(),
            s_ref.as_ref().unwrap().as_ref(),
            ref_rows,
            dim,
            eps,
        );
        rec.add_rmsnorm_q8(
            got_a,
            got_b,
            wbuf.as_ref(),
            got_res,
            y_got.as_ref(),
            qa_got.as_ref().unwrap().as_ref(),
            d_got.as_ref().unwrap().as_ref(),
            s_got.as_ref().unwrap().as_ref(),
            rows,
            dim,
            eps,
        );
    } else {
        rec.rmsnorm(ref_res, wbuf.as_ref(), y_ref.as_ref(), rows, dim, eps);
        rec.add_rmsnorm(
            got_a,
            got_b,
            wbuf.as_ref(),
            got_res,
            y_got.as_ref(),
            rows,
            dim,
            eps,
        );
    }
    rec.finish().unwrap();

    let mode = ["out-of-place", "residual==a", "residual==b"][alias as usize];
    let tag = format!("add_rmsnorm (q8={q8}, {mode}) rows={rows} dim={dim}");
    assert_eq!(
        download_bytes(be, y_got.as_ref())[..],
        download_bytes(be, y_ref.as_ref())[..total * 4],
        "{tag}: y bits differ"
    );
    let (ref_res_bits, got_res_bits) = match alias {
        0 => (
            download_u32(be, res_ref.as_ref())[..total].to_vec(),
            download_u32(be, res_got.as_ref())[..total].to_vec(),
        ),
        1 => (
            download_u32(be, a_ref.as_ref())[..total].to_vec(),
            download_u32(be, a_got.as_ref())[..total].to_vec(),
        ),
        _ => (
            download_u32(be, b_ref.as_ref())[..total].to_vec(),
            download_u32(be, b_got.as_ref())[..total].to_vec(),
        ),
    };
    assert_eq!(got_res_bits, ref_res_bits, "{tag}: residual bits differ");
    if q8 {
        assert_eq!(
            download_bytes(be, qa_got.as_ref().unwrap().as_ref())[..],
            download_bytes(be, qa_ref.as_ref().unwrap().as_ref())[..total],
            "{tag}: qa bits differ"
        );
        assert_eq!(
            download_bytes(be, d_got.as_ref().unwrap().as_ref())[..],
            download_bytes(be, d_ref.as_ref().unwrap().as_ref())[..nblk * 2],
            "{tag}: dact bits differ"
        );
        assert_eq!(
            download_bytes(be, s_got.as_ref().unwrap().as_ref())[..],
            download_bytes(be, s_ref.as_ref().unwrap().as_ref())[..nblk * 2],
            "{tag}: sact bits differ"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn add_rmsnorm_matches_add_then_rmsnorm_bit_for_bit() {
    let mut cfg_narrow = Config::default();
    cfg_narrow.kernels.vulkan.tune.pin("rmsnorm.wide", "false");
    let Some(be_narrow) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg_narrow)))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for rows in [1usize, 2, 4, 8, 64] {
        for dim in [1024usize, 1536, 2048, 4096, 8192] {
            for alias in [0u8, 1, 2] {
                check_shape(&be_narrow, rows, dim, alias, false, false, 0);
            }
        }
    }
    let mut cfg_wide = Config::default();
    cfg_wide.kernels.vulkan.tune.pin("rmsnorm.wide", "true");
    cfg_wide
        .kernels
        .vulkan
        .tune
        .pin("rmsnorm.wide_min_dim", "1024");
    let be_wide = VulkanBackend::new_with(Arc::new(cfg_wide)).unwrap();
    for dim in [1024usize, 1536, 2048, 4096, 8192] {
        for alias in [0u8, 1, 2] {
            check_shape(&be_wide, 1, dim, alias, false, true, 0);
        }
    }
    eprintln!(
        "add_rmsnorm (narrow rows 1,2,4,8,64; wide rows 1) bit-identical to add + rmsnorm, \
         residual aliases out-of-place/a/b, across 1024, 1536, 2048, 4096, 8192"
    );
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn add_rmsnorm_q8_matches_add_then_rmsnorm_q8_bit_for_bit() {
    let mut cfg_narrow = Config::default();
    cfg_narrow.kernels.vulkan.tune.pin("rmsnorm.wide", "false");
    let Some(be_narrow) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg_narrow)))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for rows in [1usize, 2, 4, 8, 64] {
        for dim in [1024usize, 1536, 2048, 4096, 8192] {
            for alias in [0u8, 1, 2] {
                check_shape(&be_narrow, rows, dim, alias, true, false, 0);
            }
        }
    }
    let mut cfg_wide = Config::default();
    cfg_wide.kernels.vulkan.tune.pin("rmsnorm.wide", "true");
    cfg_wide
        .kernels
        .vulkan
        .tune
        .pin("rmsnorm.wide_min_dim", "1024");
    let be_wide = VulkanBackend::new_with(Arc::new(cfg_wide)).unwrap();
    for dim in [
        288usize, 640, 768, 896, 1024, 1152, 1280, 1536, 2048, 3584, 4096, 5120, 8192,
    ] {
        for seed in 0..8u64 {
            for alias in [0u8, 1, 2] {
                check_shape(&be_wide, 1, dim, alias, true, true, seed);
            }
        }
    }
    eprintln!(
        "add_rmsnorm_q8 (narrow rows 1,2,4,8,64; wide rows 1, 8 seeds) bit-identical to add + \
         rmsnorm_q8, residual aliases out-of-place/a/b, across 288, 640, 768, 896, 1024, 1152, \
         1280, 1536, 2048, 3584, 4096, 5120, 8192"
    );
}
