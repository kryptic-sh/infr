#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for the fused `rmsnorm_act_quant` kernel against separate `rmsnorm` +
//! `act_quant` dispatches, across row counts, dims, wide decode builds and in-place `x == dst`.

use std::sync::Arc;

use infr_core::backend::{Backend, BufferUsage};
use infr_core::config::Config;
use infr_vulkan::VulkanBackend;

fn make_inputs(rows: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ ((rows as u64) << 32) ^ (dim as u64);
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
    let x = make(rows * dim, 3.0);
    let w = make(dim, 1.5);
    (x, w)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

fn download_u32(be: &VulkanBackend, buf: &dyn infr_core::backend::Buffer) -> Vec<u32> {
    let mut bytes = vec![0u8; buf.len_bytes()];
    be.download(buf, &mut bytes).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}

fn check_shape(be: &VulkanBackend, rows: usize, dim: usize, in_place: bool) {
    let eps = 1e-6f32;
    let (x, w) = make_inputs(rows, dim);
    let total = rows * dim;

    let wbuf = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
    be.upload(wbuf.as_ref(), &f32_bytes(&w)).unwrap();

    // Reference: `rmsnorm` then in-place `act_quant`.
    let x_ref = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    be.upload(x_ref.as_ref(), &f32_bytes(&x)).unwrap();
    let y_ref = be.alloc(total * 4, BufferUsage::Activations).unwrap();

    // Fused: `rmsnorm_act_quant`, out-of-place (`x_got -> y_got`) or in-place (`x_got` alone).
    let x_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    be.upload(x_got.as_ref(), &f32_bytes(&x)).unwrap();
    let y_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.rmsnorm(
        x_ref.as_ref(),
        wbuf.as_ref(),
        y_ref.as_ref(),
        rows,
        dim,
        eps,
    );
    rec.act_quant(y_ref.as_ref(), y_ref.as_ref(), rows, dim);
    if in_place {
        rec.rmsnorm_act_quant(
            x_got.as_ref(),
            wbuf.as_ref(),
            x_got.as_ref(),
            rows,
            dim,
            eps,
        );
    } else {
        rec.rmsnorm_act_quant(
            x_got.as_ref(),
            wbuf.as_ref(),
            y_got.as_ref(),
            rows,
            dim,
            eps,
        );
    }
    rec.finish().unwrap();

    let got_out: &dyn infr_core::backend::Buffer = if in_place {
        x_got.as_ref()
    } else {
        y_got.as_ref()
    };
    let mode = if in_place { "in-place" } else { "out-of-place" };
    assert_eq!(
        download_u32(be, got_out),
        download_u32(be, y_ref.as_ref()),
        "rmsnorm_act_quant ({mode}) rows={rows} dim={dim}: bits differ"
    );
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn rmsnorm_act_quant_matches_rmsnorm_then_act_quant_bit_for_bit() {
    let mut cfg_narrow = Config::default();
    cfg_narrow.kernels.vulkan.tune.pin("rmsnorm.wide", "false");
    let Some(be_narrow) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg_narrow)))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for rows in [1usize, 2, 4, 8, 64] {
        for dim in [1024usize, 2048, 4096] {
            for in_place in [false, true] {
                check_shape(&be_narrow, rows, dim, in_place);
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
    for dim in [1024usize, 2048, 4096] {
        for in_place in [false, true] {
            check_shape(&be_wide, 1, dim, in_place);
        }
    }
    let narrow_names = be_narrow.built_kernel_names();
    assert!(
        narrow_names.contains(&"rmsnorm_act_quant"),
        "narrow rmsnorm_act_quant kernel was not built: {narrow_names:?}"
    );
    assert!(
        !narrow_names.contains(&"rmsnorm_act_quant_wide"),
        "narrow backend dispatched the wide build: {narrow_names:?}"
    );
    let wide_names = be_wide.built_kernel_names();
    // The wide build runs only where the device admits its 1024-thread workgroup; otherwise the
    // recorder falls back to the narrow build.
    if wide_names.contains(&"rmsnorm_act_quant_wide") {
        assert!(
            !wide_names.contains(&"rmsnorm_act_quant"),
            "wide backend also dispatched the narrow build: {wide_names:?}"
        );
    } else {
        eprintln!(
            "wide rmsnorm_act_quant not admitted on this device; fell back to narrow: \
             {wide_names:?}"
        );
        assert!(
            wide_names.contains(&"rmsnorm_act_quant"),
            "neither rmsnorm_act_quant build was built: {wide_names:?}"
        );
    }
    eprintln!(
        "rmsnorm_act_quant (narrow rows 1,2,4,8,64; wide rows 1) bit-identical to rmsnorm + \
         act_quant, in-place and out-of-place, across 1024, 2048, 4096"
    );
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn rmsnorm_add_applies_non_unit_scale() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(Config::default())))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let eps = 1e-6f32;
    let scale = 0.5f32;
    for (rows, dim) in [(1usize, 300usize), (2, 512), (4, 1024)] {
        let total = rows * dim;
        let (x, w) = make_inputs(rows, dim);
        // Non-zero residual so an ignored or misplaced scale changes every element.
        let dst_init: Vec<f32> = (0..total)
            .map(|i| ((i as f32) * 0.013).sin() * 0.7 + 0.25)
            .collect();
        let xbuf = be.alloc(total * 4, BufferUsage::Activations).unwrap();
        be.upload(xbuf.as_ref(), &f32_bytes(&x)).unwrap();
        let wbuf = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
        be.upload(wbuf.as_ref(), &f32_bytes(&w)).unwrap();
        let dstbuf = be.alloc(total * 4, BufferUsage::Activations).unwrap();
        be.upload(dstbuf.as_ref(), &f32_bytes(&dst_init)).unwrap();

        let rec = be.recorder().unwrap();
        rec.rmsnorm_add(
            xbuf.as_ref(),
            wbuf.as_ref(),
            dstbuf.as_ref(),
            rows,
            dim,
            eps,
            scale,
        );
        rec.finish().unwrap();

        let got = download_u32(&be, dstbuf.as_ref());
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let ss: f64 = row.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
            let inv_rms = 1.0 / (ss / dim as f64 + f64::from(eps)).sqrt();
            for i in 0..dim {
                let norm = f64::from(row[i]) * inv_rms * f64::from(w[i]);
                let expected =
                    ((f64::from(dst_init[r * dim + i]) + norm) * f64::from(scale)) as f32;
                let actual = f32::from_bits(got[r * dim + i]);
                let tol = 1e-5 * (1.0 + expected.abs());
                assert!(
                    (actual - expected).abs() <= tol,
                    "rmsnorm_add scale=0.5 rows={rows} dim={dim} r={r} i={i}: \
                     got {actual}, expected {expected}"
                );
            }
        }
    }
    eprintln!("rmsnorm_add applies scale=0.5 over (dst + rmsnorm(x)*w)");
}
