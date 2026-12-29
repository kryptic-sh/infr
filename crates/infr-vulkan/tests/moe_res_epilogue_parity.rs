#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for the MoE residual epilogues: `moe_accumulate_res`,
//! `moe_accumulate_scaled_res` and `moe_scatter_reduce_res` against the unfused
//! accumulate / scatter-reduce followed by `add`, for both `prescaled` modes and both Add operand
//! orders.

use std::sync::Arc;

use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::config::Config;
use infr_vulkan::VulkanBackend;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

fn seeded(n: usize, salt: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.013 + salt).sin() * 0.4 + 0.02)
        .collect()
}

fn download_u32(be: &VulkanBackend, buf: &dyn Buffer) -> Vec<u32> {
    let mut bytes = vec![0u8; buf.len_bytes()];
    be.download(buf, &mut bytes).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}

fn check_accumulate(be: &VulkanBackend, scaled: bool, prescaled: bool, dst_is_a: bool, ne: usize) {
    let (rows, n_used, n_expert) = (2usize, 3usize, 4usize);
    let n_slots = rows * n_used;
    let down: Vec<f32> = seeded(n_slots * ne, 0.17);
    let wts: Vec<f32> = (0..n_slots).map(|i| 0.1 + (i as f32) * 0.07).collect();
    let ids: Vec<u32> = (0..n_slots).map(|i| (i % n_expert) as u32).collect();
    let dscale: Vec<f32> = (0..n_expert).map(|i| 0.5 + i as f32 * 0.25).collect();
    let residual: Vec<f32> = seeded(rows * ne, 0.53);

    let bd = be.alloc(down.len() * 4, BufferUsage::Activations).unwrap();
    let bw = be.alloc(wts.len() * 4, BufferUsage::Activations).unwrap();
    let bi = be.alloc(ids.len() * 4, BufferUsage::Activations).unwrap();
    let bs = be
        .alloc(dscale.len() * 4, BufferUsage::Activations)
        .unwrap();
    let br = be
        .alloc(residual.len() * 4, BufferUsage::Activations)
        .unwrap();
    be.upload(bd.as_ref(), &f32_bytes(&down)).unwrap();
    be.upload(bw.as_ref(), &f32_bytes(&wts)).unwrap();
    be.upload(bi.as_ref(), &u32_bytes(&ids)).unwrap();
    be.upload(bs.as_ref(), &f32_bytes(&dscale)).unwrap();
    be.upload(br.as_ref(), &f32_bytes(&residual)).unwrap();

    let moe_out = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let dst_ref = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let dst_got = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    if scaled {
        rec.moe_accumulate_scaled(
            bd.as_ref(),
            bw.as_ref(),
            bi.as_ref(),
            bs.as_ref(),
            moe_out.as_ref(),
            ne,
            n_used,
            rows,
        );
    } else {
        rec.moe_accumulate(
            bd.as_ref(),
            bw.as_ref(),
            moe_out.as_ref(),
            ne,
            n_used,
            rows,
            prescaled,
        );
    }
    if dst_is_a {
        rec.add(moe_out.as_ref(), br.as_ref(), dst_ref.as_ref(), rows * ne);
    } else {
        rec.add(br.as_ref(), moe_out.as_ref(), dst_ref.as_ref(), rows * ne);
    }
    if scaled {
        rec.moe_accumulate_scaled_res(
            bd.as_ref(),
            bw.as_ref(),
            bi.as_ref(),
            bs.as_ref(),
            br.as_ref(),
            dst_got.as_ref(),
            ne,
            n_used,
            rows,
            dst_is_a,
        );
    } else {
        rec.moe_accumulate_res(
            bd.as_ref(),
            bw.as_ref(),
            br.as_ref(),
            dst_got.as_ref(),
            ne,
            n_used,
            rows,
            prescaled,
            dst_is_a,
        );
    }
    rec.finish().unwrap();
    assert_eq!(
        download_u32(be, dst_got.as_ref()),
        download_u32(be, dst_ref.as_ref()),
        "scaled={scaled} prescaled={prescaled} dst_is_a={dst_is_a} ne={ne}: bits differ"
    );
}

fn check_scatter(be: &VulkanBackend, prescaled: bool, dst_is_a: bool, ne: usize) {
    let (rows, n_used) = (2usize, 2usize);
    let n_pairs = rows * n_used;
    let y_all: Vec<f32> = seeded(n_pairs * ne, 0.29);
    let bucket_wts: Vec<f32> = (0..n_pairs).map(|i| 0.15 + i as f32 * 0.11).collect();
    let inv_pos: Vec<u32> = (0..n_pairs).map(|i| (n_pairs - 1 - i) as u32).collect();
    let residual: Vec<f32> = seeded(rows * ne, 0.67);

    let by = be.alloc(y_all.len() * 4, BufferUsage::Activations).unwrap();
    let bw = be
        .alloc(bucket_wts.len() * 4, BufferUsage::Activations)
        .unwrap();
    let bi = be
        .alloc(inv_pos.len() * 4, BufferUsage::Activations)
        .unwrap();
    let br = be
        .alloc(residual.len() * 4, BufferUsage::Activations)
        .unwrap();
    be.upload(by.as_ref(), &f32_bytes(&y_all)).unwrap();
    be.upload(bw.as_ref(), &f32_bytes(&bucket_wts)).unwrap();
    be.upload(bi.as_ref(), &u32_bytes(&inv_pos)).unwrap();
    be.upload(br.as_ref(), &f32_bytes(&residual)).unwrap();

    let moe_out = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let dst_ref = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let dst_got = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.moe_scatter_reduce(
        by.as_ref(),
        bw.as_ref(),
        bi.as_ref(),
        moe_out.as_ref(),
        rows,
        ne,
        n_used,
        prescaled,
    );
    if dst_is_a {
        rec.add(moe_out.as_ref(), br.as_ref(), dst_ref.as_ref(), rows * ne);
    } else {
        rec.add(br.as_ref(), moe_out.as_ref(), dst_ref.as_ref(), rows * ne);
    }
    rec.moe_scatter_reduce_res(
        by.as_ref(),
        bw.as_ref(),
        bi.as_ref(),
        br.as_ref(),
        dst_got.as_ref(),
        rows,
        ne,
        n_used,
        prescaled,
        dst_is_a,
    );
    rec.finish().unwrap();
    assert_eq!(
        download_u32(be, dst_got.as_ref()),
        download_u32(be, dst_ref.as_ref()),
        "scatter prescaled={prescaled} dst_is_a={dst_is_a} ne={ne}: bits differ"
    );
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_residual_epilogues_match_unfused_accumulate_add_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(Config::default())))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for ne in [510usize, 512] {
        for prescaled in [false, true] {
            for dst_is_a in [false, true] {
                check_accumulate(&be, false, prescaled, dst_is_a, ne);
                check_scatter(&be, prescaled, dst_is_a, ne);
            }
        }
        for dst_is_a in [false, true] {
            check_accumulate(&be, true, false, dst_is_a, ne);
        }
    }
    eprintln!(
        "moe_accumulate(_scaled)_res and moe_scatter_reduce_res bit-identical to unfused \
         accumulate/scatter + add for prescaled false/true, dst_is_a false/true, ne 510/512"
    );
}
