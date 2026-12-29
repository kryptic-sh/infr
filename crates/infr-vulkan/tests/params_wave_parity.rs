#![cfg(not(target_os = "macos"))]
//! Live Vulkan 32-lane vs native 64-lane parity tests for the `params.glsl` frontier,
//! elementwise, and quantizer kernels.
//!
//! Opens two [`VulkanBackend`] instances on the same GPU — one at `subgroup_width = Some(32)`
//! (native 32-lane) and one at `subgroup_width = Some(64)` (native 64-lane, `W64 = false`) — and
//! checks that every converted kernel produces matching outputs across both widths.
//!
//! Run:
//! `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --test params_wave_parity -- --ignored --nocapture --test-threads=1`

use half::f16;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_vulkan::VulkanBackend;
use std::sync::Arc;

fn open_pair() -> Option<(VulkanBackend, VulkanBackend)> {
    let mut cfg32 = infr_testkit::env_device_config();
    cfg32.kernels.vulkan.subgroup_width = Some(32);
    let be32 = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg32)))?;

    let mut cfg64 = infr_testkit::env_device_config();
    cfg64.kernels.vulkan.subgroup_width = Some(64);
    let be64 = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg64)))?;

    Some((be32, be64))
}

fn seeded_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut rng = rngr::Lcg64::new(seed);
    (0..n)
        .map(|_| {
            let u = (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn seeded_f16_u32(seed: u64, n_elems: usize, scale: f32) -> Vec<u32> {
    assert!(n_elems.is_multiple_of(2));
    let vals = seeded_f32(seed, n_elems, scale);
    vals.as_chunks::<2>()
        .0
        .iter()
        .map(|c| {
            let lo = f16::from_f32(c[0]).to_bits() as u32;
            let hi = f16::from_f32(c[1]).to_bits() as u32;
            lo | (hi << 16)
        })
        .collect()
}

fn upload<T: bytemuck::Pod>(be: &VulkanBackend, data: &[T]) -> Box<dyn Buffer> {
    let bytes = bytemuck::cast_slice(data);
    let buf = be.alloc(bytes.len().max(4), BufferUsage::Weights).unwrap();
    be.upload(buf.as_ref(), bytes).unwrap();
    buf
}

fn alloc_out(be: &VulkanBackend, bytes: usize) -> Box<dyn Buffer> {
    be.alloc(bytes.max(4), BufferUsage::Readback).unwrap()
}

fn download<T: bytemuck::Pod + Default>(be: &VulkanBackend, buf: &dyn Buffer, n: usize) -> Vec<T> {
    let mut out = vec![T::default(); n];
    be.download(buf, bytemuck::cast_slice_mut(&mut out))
        .unwrap();
    out
}

fn assert_close(label: &str, a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_diff = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "{label}[{i}]: non-finite ({x} vs {y})"
        );
        let d = (x - y).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    assert!(
        max_diff <= tol,
        "{label}: max_abs_diff {max_diff} exceeds tol {tol}"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU supporting both 32-lane and 64-lane subgroups"]
fn frontier_and_quantizer_kernels_match_between_wave32_and_native_wave64() {
    let Some((be32, be64)) = open_pair() else {
        return;
    };

    // 1. attn_res
    {
        let (rows, n_ckpt, n_embd, eps) = (3u32, 4u32, 387u32, 1e-5f32);
        let bank = seeded_f32(101, (n_ckpt * rows * n_embd) as usize, 1.5);
        let cur = seeded_f32(102, (rows * n_embd) as usize, 1.5);
        let score_w = seeded_f32(103, n_embd as usize, 0.5);
        let run = |be: &VulkanBackend| {
            let b_bank = upload(be, &bank);
            let b_cur = upload(be, &cur);
            let b_w = upload(be, &score_w);
            let b_dst = alloc_out(be, cur.len() * 4);
            let rec = be.recorder().unwrap();
            rec.attn_res(
                b_bank.as_ref(),
                b_cur.as_ref(),
                b_w.as_ref(),
                b_dst.as_ref(),
                rows,
                n_ckpt,
                n_embd,
                eps,
            )
            .unwrap();
            rec.finish().unwrap();
            download::<f32>(be, b_dst.as_ref(), cur.len())
        };
        assert_close("attn_res", &run(&be32), &run(&be64), 1e-5);
    }

    // 2. gaussian_topk
    {
        let (rows, dim, std_mul) = (3u32, 387u32, 0.5f32);
        let x = seeded_f32(201, (rows * dim) as usize, 2.0);
        let run = |be: &VulkanBackend| {
            let bx = upload(be, &x);
            let bd = alloc_out(be, x.len() * 4);
            let rec = be.recorder().unwrap();
            rec.gaussian_topk(bx.as_ref(), bd.as_ref(), rows, dim, std_mul)
                .unwrap();
            rec.finish().unwrap();
            download::<f32>(be, bd.as_ref(), x.len())
        };
        assert_close("gaussian_topk", &run(&be32), &run(&be64), 1e-5);
    }

    // 3. match_magnitude
    {
        let (rows, dim) = (3u32, 387u32);
        let x = seeded_f32(301, (rows * dim) as usize, 2.0);
        let target = seeded_f32(302, (rows * dim) as usize, 3.0);
        let run = |be: &VulkanBackend| {
            let bx = upload(be, &x);
            let bt = upload(be, &target);
            let bd = alloc_out(be, x.len() * 4);
            let rec = be.recorder().unwrap();
            rec.match_magnitude(bx.as_ref(), bt.as_ref(), bd.as_ref(), rows, dim)
                .unwrap();
            rec.finish().unwrap();
            download::<f32>(be, bd.as_ref(), x.len())
        };
        assert_close("match_magnitude", &run(&be32), &run(&be64), 1e-5);
    }

    // 4. dg_eb_sample
    {
        let (rows, dim, temp_inv) = (3usize, 1024usize, 1.25f32);
        let logits = seeded_f32(401, rows * dim, 4.0);
        let u = vec![0.17f32, 0.53, 0.89];
        let run = |be: &VulkanBackend| {
            let bl = upload(be, &logits);
            let bu = upload(be, &u);
            let ba = alloc_out(be, rows * 4);
            let be_out = alloc_out(be, rows * 4);
            let bs = alloc_out(be, rows * 4);
            let rec = be.recorder().unwrap();
            rec.dg_eb_sample(
                bl.as_ref(),
                bu.as_ref(),
                ba.as_ref(),
                be_out.as_ref(),
                bs.as_ref(),
                rows,
                dim,
                temp_inv,
            );
            rec.finish().unwrap();
            (
                download::<u32>(be, ba.as_ref(), rows),
                download::<f32>(be, be_out.as_ref(), rows),
                download::<u32>(be, bs.as_ref(), rows),
            )
        };
        let (a32, e32, s32) = run(&be32);
        let (a64, e64, s64) = run(&be64);
        assert_eq!(a32, a64, "dg_eb_sample argmax_id");
        assert_eq!(s32, s64, "dg_eb_sample sampled_id");
        assert_close("dg_eb_sample entropy", &e32, &e64, 1e-5);
    }

    // 5. hadamard + hadamard_q8 across all subgroup builds (128, 512, 1024, 2048)
    for block in [128usize, 512, 1024, 2048] {
        let rows = 2usize;
        let n = block;
        let x = seeded_f32(500 + block as u64, rows * n, 1.5);
        let signs: Vec<f32> = seeded_f32(550 + block as u64, n, 1.0)
            .into_iter()
            .map(|v| if v >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        let nblk = (rows * n) / 32;
        let run = |be: &VulkanBackend| {
            let bx = upload(be, &x);
            let bs = upload(be, &signs);
            let by_plain = alloc_out(be, x.len() * 4);
            let by_q8 = alloc_out(be, x.len() * 4);
            let bqa = alloc_out(be, x.len());
            let bdact = alloc_out(be, nblk * 2);
            let bsact = alloc_out(be, nblk * 2);
            let rec = be.recorder().unwrap();
            rec.hadamard(
                bx.as_ref(),
                bs.as_ref(),
                by_plain.as_ref(),
                rows,
                n,
                block,
                false,
                None,
            )
            .unwrap();
            rec.hadamard_q8(
                bx.as_ref(),
                bs.as_ref(),
                by_q8.as_ref(),
                bqa.as_ref(),
                bdact.as_ref(),
                bsact.as_ref(),
                rows,
                n,
                block,
                false,
                None,
            )
            .unwrap();
            rec.finish().unwrap();
            (
                download::<f32>(be, by_plain.as_ref(), x.len()),
                download::<f32>(be, by_q8.as_ref(), x.len()),
                download::<i8>(be, bqa.as_ref(), x.len()),
                download::<u16>(be, bdact.as_ref(), nblk),
                download::<i16>(be, bsact.as_ref(), nblk),
            )
        };
        let (yp32, yq32, qa32, d32, s32) = run(&be32);
        let (yp64, yq64, qa64, d64, s64) = run(&be64);
        assert_eq!(yp32, yp64, "hadamard block={block} plain");
        assert_eq!(yq32, yq64, "hadamard_q8 block={block} y");
        assert_eq!(qa32, qa64, "hadamard_q8 block={block} qa");
        assert_eq!(d32, d64, "hadamard_q8 block={block} dact");
        assert_eq!(s32, s64, "hadamard_q8 block={block} sact");
    }

    // 6. index_pool_select (plain + tail)
    for with_tail in [false, true] {
        let (rows, kv_len, n_pool, kpool, n_head, head_dim, n_top_pool, pos) =
            (2u32, 64u32, 16u32, 4u32, 4u32, 32u32, 5u32, 48u32);
        let q = seeded_f32(601, (rows * n_head * head_dim) as usize, 1.0);
        let kp = seeded_f32(602, (n_pool * head_dim) as usize, 1.0);
        let w = seeded_f32(603, (rows * n_head) as usize, 0.5);
        let pmask = vec![0.0f32; (rows * n_pool) as usize];
        let pidxs: Vec<u32> = (0..n_pool * kpool).map(|i| i % kv_len).collect();
        let tidxs: Vec<u32> = (0..rows * kpool).map(|i| (i * 3) % kv_len).collect();
        let run = |be: &VulkanBackend| {
            let bq = upload(be, &q);
            let bkp = upload(be, &kp);
            let bw = upload(be, &w);
            let bpm = upload(be, &pmask);
            let bpi = upload(be, &pidxs);
            let bti = upload(be, &tidxs);
            let bsc = alloc_out(be, (rows * n_pool * 4) as usize);
            let bdst = alloc_out(be, (rows * kv_len * 4) as usize);
            let rec = be.recorder().unwrap();
            rec.index_pool_select(
                bq.as_ref(),
                bkp.as_ref(),
                bw.as_ref(),
                bpm.as_ref(),
                bpi.as_ref(),
                with_tail.then_some(bti.as_ref()),
                bsc.as_ref(),
                bdst.as_ref(),
                rows,
                kv_len,
                n_pool,
                kpool,
                n_head,
                head_dim,
                n_top_pool,
                0.25,
                pos,
            );
            rec.finish().unwrap();
            download::<u32>(be, bdst.as_ref(), (rows * kv_len) as usize)
        };
        assert_eq!(
            run(&be32),
            run(&be64),
            "index_pool_select with_tail={with_tail}"
        );
    }

    // 7. lightning_indexer (plain, mask, cand_dst, cand_src)
    {
        let (rows, kv_len, n_head, head_dim, top_k, pos, block_ratio) =
            (2u32, 128u32, 4u32, 32u32, 8u32, 96u32, 1u32);
        let (cand_block_size, cand_top_k) = (16u32, 4u32);
        let n_blk = kv_len.div_ceil(cand_block_size);
        let q = seeded_f32(701, (rows * n_head * head_dim) as usize, 1.0);
        let k_u32 = seeded_f16_u32(702, (kv_len * head_dim) as usize, 1.0);
        let w = seeded_f32(703, (rows * n_head) as usize, 0.5);
        let cand_src_in: Vec<u32> = (0..rows * cand_top_k).map(|i| i % n_blk).collect();

        let run = |be: &VulkanBackend| {
            let bq = upload(be, &q);
            let bk = upload(be, &k_u32);
            let bw = upload(be, &w);
            let bcs = upload(be, &cand_src_in);
            let bsc = alloc_out(be, (rows * kv_len * 4) as usize);
            let bbmax = alloc_out(be, (rows * n_blk * 4) as usize);
            let bdst_plain = alloc_out(be, (rows * top_k * 4) as usize);
            let bdst_mask = alloc_out(be, (rows * top_k * 4) as usize);
            let bmask = alloc_out(be, (rows * kv_len * 4) as usize);
            let bdst_cdst = alloc_out(be, (rows * top_k * 4) as usize);
            let bcand_dst = alloc_out(be, (rows * cand_top_k * 4) as usize);
            let bdst_csrc = alloc_out(be, (rows * top_k * 4) as usize);

            let rec = be.recorder().unwrap();
            rec.lightning_indexer(
                bq.as_ref(),
                bk.as_ref(),
                bw.as_ref(),
                bsc.as_ref(),
                bdst_plain.as_ref(),
                rows,
                kv_len,
                n_head,
                head_dim,
                top_k,
                0.25,
                pos,
                block_ratio,
            );
            rec.lightning_indexer_mask(
                bq.as_ref(),
                bk.as_ref(),
                bw.as_ref(),
                bsc.as_ref(),
                bdst_mask.as_ref(),
                bmask.as_ref(),
                rows,
                kv_len,
                n_head,
                head_dim,
                top_k,
                0.25,
                pos,
                block_ratio,
                kv_len,
                1,
                pos,
                false,
            );
            rec.lightning_indexer_cand_dst(
                bq.as_ref(),
                bk.as_ref(),
                bw.as_ref(),
                bsc.as_ref(),
                bbmax.as_ref(),
                bdst_cdst.as_ref(),
                bcand_dst.as_ref(),
                rows,
                kv_len,
                n_head,
                head_dim,
                top_k,
                0.25,
                pos,
                block_ratio,
                cand_block_size,
                cand_top_k,
            );
            rec.lightning_indexer_cand_src(
                bq.as_ref(),
                bk.as_ref(),
                bw.as_ref(),
                bcs.as_ref(),
                bsc.as_ref(),
                bdst_csrc.as_ref(),
                rows,
                kv_len,
                n_head,
                head_dim,
                top_k,
                0.25,
                pos,
                block_ratio,
                cand_block_size,
                cand_top_k,
            );
            rec.finish().unwrap();
            (
                download::<u32>(be, bdst_plain.as_ref(), (rows * top_k) as usize),
                download::<u32>(be, bdst_mask.as_ref(), (rows * top_k) as usize),
                download::<u32>(be, bmask.as_ref(), (rows * kv_len) as usize),
                download::<u32>(be, bdst_cdst.as_ref(), (rows * top_k) as usize),
                download::<u32>(be, bcand_dst.as_ref(), (rows * cand_top_k) as usize),
                download::<u32>(be, bdst_csrc.as_ref(), (rows * top_k) as usize),
            )
        };
        assert_eq!(run(&be32), run(&be64), "lightning_indexer variants");
    }

    // 8. mamba2 (FAST128 ds=128, general register-resident ds=96, general streaming ds=320)
    for (ds, hd) in [(128usize, 4usize), (96, 4), (320, 2)] {
        let (rows, nh, ng) = (3usize, 4usize, 2usize);
        let x = seeded_f32(801 + ds as u64, rows * nh * hd, 0.5);
        let b = seeded_f32(802 + ds as u64, rows * ng * ds, 0.25);
        let c = seeded_f32(803 + ds as u64, rows * ng * ds, 0.25);
        let dt = seeded_f32(804 + ds as u64, rows * nh, 0.5);
        let a: Vec<f32> = seeded_f32(805 + ds as u64, nh, 0.5)
            .into_iter()
            .map(|v| -v.abs() - 0.1)
            .collect();
        let d = seeded_f32(806 + ds as u64, nh, 0.5);
        let dt_bias = seeded_f32(807 + ds as u64, nh, 0.25);
        let init_state = seeded_f32(808 + ds as u64, nh * hd * ds, 0.25);
        let run = |be: &VulkanBackend| {
            let bx = upload(be, &x);
            let bb = upload(be, &b);
            let bc = upload(be, &c);
            let bdt = upload(be, &dt);
            let ba = upload(be, &a);
            let bd = upload(be, &d);
            let bdtb = upload(be, &dt_bias);
            let bstate = alloc_out(be, init_state.len() * 4);
            be.upload(bstate.as_ref(), bytemuck::cast_slice(&init_state))
                .unwrap();
            let bdst = alloc_out(be, x.len() * 4);
            let rec = be.recorder().unwrap();
            rec.mamba2(
                bx.as_ref(),
                bb.as_ref(),
                bc.as_ref(),
                bdt.as_ref(),
                ba.as_ref(),
                bd.as_ref(),
                bdtb.as_ref(),
                bstate.as_ref(),
                bdst.as_ref(),
                rows,
                nh,
                hd,
                ds,
                ng,
            )
            .unwrap();
            rec.finish().unwrap();
            (
                download::<f32>(be, bdst.as_ref(), x.len()),
                download::<f32>(be, bstate.as_ref(), init_state.len()),
            )
        };
        let (y32, st32) = run(&be32);
        let (y64, st64) = run(&be64);
        assert_close(&format!("mamba2 ds={ds} dst"), &y32, &y64, 1e-5);
        assert_close(&format!("mamba2 ds={ds} state"), &st32, &st64, 1e-6);
    }

    // 9. msa_indexer (f32 + f16) and msa_attention
    {
        let (rows, kv_len, n_head, n_kv, head_dim, block_size, top_k, local_blocks, pos) =
            (2u32, 128u32, 4u32, 2u32, 64u32, 16u32, 4u32, 1u32, 96u32);
        let n_blk = kv_len.div_ceil(block_size);
        let q_idx_f32 = seeded_f32(901, (rows * n_kv * head_dim) as usize, 1.0);
        let q_idx_f16 = seeded_f16_u32(901, (rows * n_kv * head_dim) as usize, 1.0);
        let k_idx = seeded_f16_u32(902, (kv_len * head_dim) as usize, 1.0);
        let q_attn = seeded_f16_u32(903, (rows * n_head * head_dim) as usize, 1.0);
        let k_attn = seeded_f16_u32(904, (kv_len * n_kv * head_dim) as usize, 1.0);
        let v_attn = seeded_f16_u32(905, (kv_len * n_kv * head_dim) as usize, 1.0);

        let run = |be: &VulkanBackend| {
            let bqf32 = upload(be, &q_idx_f32);
            let bqf16 = upload(be, &q_idx_f16);
            let bki = upload(be, &k_idx);
            let bbmax = alloc_out(be, (rows * n_kv * n_blk * 4) as usize);
            let bidx_f32 = alloc_out(be, (rows * n_kv * top_k * 4) as usize);
            let bidx_f16 = alloc_out(be, (rows * n_kv * top_k * 4) as usize);
            let bqa = upload(be, &q_attn);
            let bka = upload(be, &k_attn);
            let bva = upload(be, &v_attn);
            let bo = alloc_out(be, (rows * n_head * head_dim * 4) as usize);

            let rec = be.recorder().unwrap();
            rec.msa_indexer(
                bqf32.as_ref(),
                bki.as_ref(),
                bbmax.as_ref(),
                bidx_f32.as_ref(),
                rows,
                kv_len,
                n_kv,
                head_dim,
                block_size,
                top_k,
                local_blocks,
                pos,
                n_blk,
                false,
            );
            rec.msa_indexer(
                bqf16.as_ref(),
                bki.as_ref(),
                bbmax.as_ref(),
                bidx_f16.as_ref(),
                rows,
                kv_len,
                n_kv,
                head_dim,
                block_size,
                top_k,
                local_blocks,
                pos,
                n_blk,
                true,
            );
            rec.msa_attention(
                bqa.as_ref(),
                bka.as_ref(),
                bva.as_ref(),
                bidx_f32.as_ref(),
                bo.as_ref(),
                rows,
                kv_len,
                n_head,
                n_kv,
                head_dim,
                1.0 / (head_dim as f32).sqrt(),
                block_size,
                top_k,
                pos,
                n_blk,
            );
            rec.finish().unwrap();
            (
                download::<u32>(be, bidx_f32.as_ref(), (rows * n_kv * top_k) as usize),
                download::<u32>(be, bidx_f16.as_ref(), (rows * n_kv * top_k) as usize),
                download::<f32>(be, bo.as_ref(), (rows * n_head * head_dim) as usize),
            )
        };
        let (i32_32, i16_32, o32) = run(&be32);
        let (i32_64, i16_64, o64) = run(&be64);
        assert_eq!(i32_32, i32_64, "msa_indexer f32");
        assert_eq!(i16_32, i16_64, "msa_indexer f16");
        assert_close("msa_attention", &o32, &o64, 1e-5);
    }

    // 10. quant_q8_row, quant_q8, act_quant
    {
        let (m, k) = (3usize, 512usize);
        let a = seeded_f32(1001, m * k, 3.0);
        let nblk = m * (k / 32);
        let run = |be: &VulkanBackend| {
            let ba = upload(be, &a);
            let bqa_row = alloc_out(be, m * k);
            let bd_row = alloc_out(be, m * 2);
            let bqa = alloc_out(be, m * k);
            let bd = alloc_out(be, nblk * 2);
            let bs = alloc_out(be, nblk * 2);
            let bact = alloc_out(be, m * k * 4);
            let rec = be.recorder().unwrap();
            rec.quant_q8_row(ba.as_ref(), bqa_row.as_ref(), bd_row.as_ref(), m, k);
            rec.quant_q8(ba.as_ref(), bqa.as_ref(), bd.as_ref(), bs.as_ref(), m, k);
            rec.act_quant(ba.as_ref(), bact.as_ref(), m, k);
            rec.finish().unwrap();
            (
                download::<i8>(be, bqa_row.as_ref(), m * k),
                download::<u16>(be, bd_row.as_ref(), m),
                download::<i8>(be, bqa.as_ref(), m * k),
                download::<u16>(be, bd.as_ref(), nblk),
                download::<i16>(be, bs.as_ref(), nblk),
                download::<f32>(be, bact.as_ref(), m * k),
            )
        };
        assert_eq!(
            run(&be32),
            run(&be64),
            "quant_q8_row / quant_q8 / act_quant"
        );
    }
}
