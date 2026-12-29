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

use half::{bf16, f16};
use infr_core::DType;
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

fn alloc_kv_zero(be: &VulkanBackend, bytes: usize) -> Box<dyn Buffer> {
    let zeros = vec![0u8; bytes.max(4)];
    let buf = be.alloc(zeros.len(), BufferUsage::KvCache).unwrap();
    be.upload(buf.as_ref(), &zeros).unwrap();
    buf
}

fn alloc_out_zero(be: &VulkanBackend, bytes: usize) -> Box<dyn Buffer> {
    let zeros = vec![0u8; bytes.max(4)];
    let buf = be.alloc(zeros.len(), BufferUsage::Readback).unwrap();
    be.upload(buf.as_ref(), &zeros).unwrap();
    buf
}

fn upload_kv<T: bytemuck::Pod>(be: &VulkanBackend, data: &[T]) -> Box<dyn Buffer> {
    let bytes = bytemuck::cast_slice(data);
    let buf = be.alloc(bytes.len().max(4), BufferUsage::KvCache).unwrap();
    be.upload(buf.as_ref(), bytes).unwrap();
    buf
}

#[test]
#[ignore = "requires a Vulkan GPU supporting both 32-lane and 64-lane subgroups"]
fn elementwise_rope_and_kv_write_kernels_match_between_wave32_and_native_wave64() {
    let Some((be32, be64)) = open_pair() else {
        return;
    };

    // 1. conv1d_silu (shortconv_q8) and conv1d_silu_par (shortconv_batch_q8) with odd block count
    for (rows, cc, kconv) in [(2usize, 96usize, 4usize), (5, 288, 4)] {
        let bcx = seeded_f32(1101 + rows as u64, rows * 3 * cc, 1.5);
        let w = seeded_f32(1102 + rows as u64, cc * kconv, 0.5);
        let init_state = seeded_f32(1103 + rows as u64, (kconv - 1) * cc, 0.75);
        let n = rows * cc;
        let nblk = n / 32;
        let run = |be: &VulkanBackend| {
            let b_bcx = upload(be, &bcx);
            let b_w = upload_kv(be, &w);
            let b_st_seq = alloc_out(be, init_state.len() * 4);
            be.upload(b_st_seq.as_ref(), bytemuck::cast_slice(&init_state))
                .unwrap();
            let b_st_par = alloc_out(be, init_state.len() * 4);
            be.upload(b_st_par.as_ref(), bytemuck::cast_slice(&init_state))
                .unwrap();
            let b_out_seq = alloc_out(be, n * 4);
            let b_qa_seq = alloc_out(be, n);
            let b_d_seq = alloc_out(be, nblk * 2);
            let b_s_seq = alloc_out(be, nblk * 2);
            let b_out_par = alloc_out(be, n * 4);
            let b_qa_par = alloc_out(be, n);
            let b_d_par = alloc_out(be, nblk * 2);
            let b_s_par = alloc_out(be, nblk * 2);
            let rec = be.recorder().unwrap();
            rec.shortconv_q8(
                b_bcx.as_ref(),
                b_w.as_ref(),
                b_st_seq.as_ref(),
                b_out_seq.as_ref(),
                b_qa_seq.as_ref(),
                b_d_seq.as_ref(),
                b_s_seq.as_ref(),
                rows,
                cc,
                kconv,
            );
            if rows >= kconv - 1 {
                rec.shortconv_batch_q8(
                    b_bcx.as_ref(),
                    b_w.as_ref(),
                    b_st_par.as_ref(),
                    b_out_par.as_ref(),
                    b_qa_par.as_ref(),
                    b_d_par.as_ref(),
                    b_s_par.as_ref(),
                    rows,
                    cc,
                    kconv,
                );
            }
            rec.finish().unwrap();
            (
                download::<f32>(be, b_out_seq.as_ref(), n),
                download::<i8>(be, b_qa_seq.as_ref(), n),
                download::<u16>(be, b_d_seq.as_ref(), nblk),
                download::<i16>(be, b_s_seq.as_ref(), nblk),
                download::<f32>(be, b_st_seq.as_ref(), init_state.len()),
                if rows >= kconv - 1 {
                    (
                        download::<f32>(be, b_out_par.as_ref(), n),
                        download::<i8>(be, b_qa_par.as_ref(), n),
                        download::<u16>(be, b_d_par.as_ref(), nblk),
                        download::<i16>(be, b_s_par.as_ref(), nblk),
                    )
                } else {
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new())
                },
            )
        };
        assert_eq!(
            run(&be32),
            run(&be64),
            "shortconv_q8 / shortconv_batch_q8 rows={rows} cc={cc}"
        );
    }

    // 2. Unary Q8 activations: gelu_q8, gelu_erf_q8, relu_squared_q8, xielu_q8 (odd block count 96)
    {
        let n = 96usize;
        let nblk = n / 32;
        let x = seeded_f32(1201, n, 2.5);
        let run = |be: &VulkanBackend| {
            let bx = upload(be, &x);
            let mut out = Vec::new();
            for kind in 0..4u32 {
                let by = alloc_out(be, n * 4);
                let bqa = alloc_out(be, n);
                let bd = alloc_out(be, nblk * 2);
                let bs = alloc_out(be, nblk * 2);
                let rec = be.recorder().unwrap();
                match kind {
                    0 => rec.gelu_q8(
                        bx.as_ref(),
                        by.as_ref(),
                        bqa.as_ref(),
                        bd.as_ref(),
                        bs.as_ref(),
                        n,
                    ),
                    1 => rec.gelu_erf_q8(
                        bx.as_ref(),
                        by.as_ref(),
                        bqa.as_ref(),
                        bd.as_ref(),
                        bs.as_ref(),
                        n,
                    ),
                    2 => rec.relu_squared_q8(
                        bx.as_ref(),
                        by.as_ref(),
                        bqa.as_ref(),
                        bd.as_ref(),
                        bs.as_ref(),
                        n,
                    ),
                    _ => rec.xielu_q8(
                        bx.as_ref(),
                        by.as_ref(),
                        bqa.as_ref(),
                        bd.as_ref(),
                        bs.as_ref(),
                        n as u32,
                        0.8,
                        0.5,
                        0.5,
                        -1e-4,
                    ),
                }
                rec.finish().unwrap();
                out.push((
                    download::<f32>(be, by.as_ref(), n),
                    download::<i8>(be, bqa.as_ref(), n),
                    download::<u16>(be, bd.as_ref(), nblk),
                    download::<i16>(be, bs.as_ref(), nblk),
                ));
            }
            out
        };
        assert_eq!(
            run(&be32),
            run(&be64),
            "gelu_q8 / gelu_erf_q8 / relu_squared_q8 / xielu_q8"
        );
    }

    // 3. head_gate_q8 and mul_sigmoid_q8 (odd block count 96 and 288)
    {
        let (rows, heads, hd) = (3usize, 3usize, 32usize);
        let n = rows * heads * hd;
        let nblk = n / 32;
        let x = seeded_f32(1301, n, 2.0);
        let g_head = seeded_f32(1302, rows * heads, 1.5);
        let g_elem = seeded_f32(1303, n, 1.5);
        let run = |be: &VulkanBackend| {
            let bx = upload(be, &x);
            let bgh = upload(be, &g_head);
            let bge = upload(be, &g_elem);
            let by1 = alloc_out(be, n * 4);
            let bqa1 = alloc_out(be, n);
            let bd1 = alloc_out(be, nblk * 2);
            let bs1 = alloc_out(be, nblk * 2);
            let by2 = alloc_out(be, n * 4);
            let bqa2 = alloc_out(be, n);
            let bd2 = alloc_out(be, nblk * 2);
            let bs2 = alloc_out(be, nblk * 2);
            let rec = be.recorder().unwrap();
            rec.head_gate_q8(
                bx.as_ref(),
                bgh.as_ref(),
                by1.as_ref(),
                bqa1.as_ref(),
                bd1.as_ref(),
                bs1.as_ref(),
                n,
                hd,
            );
            rec.mul_sigmoid_q8(
                bx.as_ref(),
                bge.as_ref(),
                by2.as_ref(),
                bqa2.as_ref(),
                bd2.as_ref(),
                bs2.as_ref(),
                n,
                0,
                0,
                0,
            );
            rec.finish().unwrap();
            (
                download::<f32>(be, by1.as_ref(), n),
                download::<i8>(be, bqa1.as_ref(), n),
                download::<u16>(be, bd1.as_ref(), nblk),
                download::<i16>(be, bs1.as_ref(), nblk),
                download::<f32>(be, by2.as_ref(), n),
                download::<i8>(be, bqa2.as_ref(), n),
                download::<u16>(be, bd2.as_ref(), nblk),
                download::<i16>(be, bs2.as_ref(), nblk),
            )
        };
        assert_eq!(run(&be32), run(&be64), "head_gate_q8 / mul_sigmoid_q8");
    }

    // 4. silu_mul_q8, gelu_mul_q8, situ_mul_q8 and fused counterparts (odd nff = 96)
    {
        let (rows, nff) = (2usize, 96usize);
        let n = rows * nff;
        let nblk = n / 32;
        let gate = seeded_f32(1401, n, 2.0);
        let up = seeded_f32(1402, n, 2.0);
        let mut gu = Vec::with_capacity(2 * n);
        for r in 0..rows {
            gu.extend_from_slice(&gate[r * nff..(r + 1) * nff]);
            gu.extend_from_slice(&up[r * nff..(r + 1) * nff]);
        }
        let run = |be: &VulkanBackend| {
            let bg = upload(be, &gate);
            let bu = upload(be, &up);
            let bgu = upload(be, &gu);
            let mut out = Vec::new();
            for kind in 0..6u32 {
                let by = alloc_out(be, n * 4);
                let bqa = alloc_out(be, n);
                let bd = alloc_out(be, nblk * 2);
                let bs = alloc_out(be, nblk * 2);
                let rec = be.recorder().unwrap();
                match kind {
                    0 => rec.silu_mul_q8(
                        bg.as_ref(),
                        bu.as_ref(),
                        by.as_ref(),
                        bqa.as_ref(),
                        bd.as_ref(),
                        bs.as_ref(),
                        n,
                        None,
                    ),
                    1 => rec.gelu_mul_q8(
                        bg.as_ref(),
                        bu.as_ref(),
                        0,
                        0,
                        nff,
                        0,
                        0,
                        0,
                        by.as_ref(),
                        bqa.as_ref(),
                        bd.as_ref(),
                        bs.as_ref(),
                        n,
                    ),
                    2 => rec.situ_mul_q8(
                        bg.as_ref(),
                        bu.as_ref(),
                        by.as_ref(),
                        bqa.as_ref(),
                        bd.as_ref(),
                        bs.as_ref(),
                        n,
                        1.5,
                        2.0,
                    ),
                    3 => rec.silu_mul_fused_q8(
                        bgu.as_ref(),
                        by.as_ref(),
                        bqa.as_ref(),
                        bd.as_ref(),
                        bs.as_ref(),
                        rows,
                        nff,
                        None,
                    ),
                    4 => rec.gelu_mul_fused_q8(
                        bgu.as_ref(),
                        by.as_ref(),
                        bqa.as_ref(),
                        bd.as_ref(),
                        bs.as_ref(),
                        rows,
                        nff,
                        None,
                    ),
                    _ => rec.situ_mul_fused_q8(
                        bgu.as_ref(),
                        by.as_ref(),
                        bqa.as_ref(),
                        bd.as_ref(),
                        bs.as_ref(),
                        rows,
                        nff,
                        1.5,
                        2.0,
                    ),
                }
                rec.finish().unwrap();
                out.push((
                    download::<f32>(be, by.as_ref(), n),
                    download::<i8>(be, bqa.as_ref(), n),
                    download::<u16>(be, bd.as_ref(), nblk),
                    download::<i16>(be, bs.as_ref(), nblk),
                ));
            }
            out
        };
        assert_eq!(run(&be32), run(&be64), "silu_mul*_q8 / silu_mul_fused*_q8");
    }

    // 5. ple_gate (with and without hc_scale + valid)
    for with_opt in [false, true] {
        let (rows, hc, n_embd) = (2u32, 4u32, 387u32);
        let key = seeded_f32(1501, (rows * hc * n_embd) as usize, 1.5);
        let query = seeded_f32(1502, (rows * hc * n_embd) as usize, 1.5);
        let value = seeded_f32(1503, (rows * n_embd) as usize, 1.5);
        let hc_scale = seeded_f32(1504, (hc * n_embd) as usize, 0.5);
        let valid = vec![1.0f32, 0.0f32];
        let run = |be: &VulkanBackend| {
            let bk = upload(be, &key);
            let bq = upload(be, &query);
            let bv = upload(be, &value);
            let bhs = upload(be, &hc_scale);
            let bvl = upload(be, &valid);
            let bdst = alloc_out(be, key.len() * 4);
            let rec = be.recorder().unwrap();
            rec.ple_gate(
                bk.as_ref(),
                bq.as_ref(),
                bv.as_ref(),
                with_opt.then_some(bhs.as_ref()),
                with_opt.then_some(bvl.as_ref()),
                bdst.as_ref(),
                rows,
                hc,
                n_embd,
                with_opt,
            )
            .unwrap();
            rec.finish().unwrap();
            download::<f32>(be, bdst.as_ref(), key.len())
        };
        assert_close(
            &format!("ple_gate with_opt={with_opt}"),
            &run(&be32),
            &run(&be64),
            1e-5,
        );
    }

    // 6. store_f16_row and row_scale_f16 (both normal <= 65504 and loud > 65504 rows)
    {
        let (m, k) = (3usize, 387usize);
        let mut src = seeded_f32(1601, m * k, 10.0);
        // Row 1 exceeds f16 max (65504.0) to exercise the power-of-two scaling path.
        src[k + 17] = 150_000.0;
        src[k + 211] = -90_000.0;
        let run = |be: &VulkanBackend| {
            let bs = upload(be, &src);
            let bd = alloc_out(be, m * k * 2);
            let bsr1 = alloc_out(be, m * 4);
            let bsr2 = alloc_out(be, m * 4);
            let rec = be.recorder().unwrap();
            rec.store_f16_row(bs.as_ref(), bd.as_ref(), bsr1.as_ref(), m, k);
            rec.row_scale_f16(bs.as_ref(), bsr2.as_ref(), m, k);
            rec.finish().unwrap();
            (
                download::<u16>(be, bd.as_ref(), m * k),
                download::<f32>(be, bsr1.as_ref(), m),
                download::<f32>(be, bsr2.as_ref(), m),
            )
        };
        assert_eq!(run(&be32), run(&be64), "store_f16_row / row_scale_f16");
    }

    // 7. indexer_kv_write and mla_kv_norm_rope_write (plain + freq_factors)
    for with_ff in [false, true] {
        let (rows, hd, rd, kv_lora, qk_rope, cap_rows) =
            (3usize, 128usize, 64usize, 512usize, 64usize, 8usize);
        let key_len = kv_lora + qk_rope;
        let x_idx = seeded_f32(1701, rows * hd, 1.5);
        let w_idx = seeded_f32(1702, hd, 0.75);
        let b_idx = seeded_f32(1703, hd, 0.25);
        let x_mla = seeded_f32(1704, rows * key_len, 1.5);
        let w_mla = seeded_f32(1705, kv_lora, 0.75);
        let ff: Vec<f32> = (0..rd / 2).map(|i| 1.0 + 0.05 * i as f32).collect();

        let run = |be: &VulkanBackend| {
            let rf_idx = be.rope_freq_table(10_000.0, rd).unwrap();
            let rf_mla = be.rope_freq_table(10_000.0, qk_rope).unwrap();
            let bff = upload(be, &ff);
            let bxi = upload(be, &x_idx);
            let bwi = upload(be, &w_idx);
            let bbi = upload(be, &b_idx);
            let bci = alloc_out_zero(be, cap_rows * hd * 2);
            let bxm = upload(be, &x_mla);
            let bwm = upload(be, &w_mla);
            let bcm = alloc_out_zero(be, cap_rows * key_len * 2);
            let rec = be.recorder().unwrap();
            rec.indexer_kv_write(
                bxi.as_ref(),
                bwi.as_ref(),
                bbi.as_ref(),
                rf_idx.as_ref(),
                with_ff.then_some(bff.as_ref()),
                bci.as_ref(),
                rows,
                hd,
                rd,
                2,
                5,
                1e-5,
            );
            rec.mla_kv_norm_rope_write(
                bxm.as_ref(),
                bwm.as_ref(),
                rf_mla.as_ref(),
                with_ff.then_some(bff.as_ref()),
                bcm.as_ref(),
                rows,
                key_len,
                kv_lora,
                qk_rope,
                2,
                5,
                1e-5,
            );
            rec.finish().unwrap();
            let ci: Vec<f32> = download::<u16>(be, bci.as_ref(), cap_rows * hd)
                .into_iter()
                .map(|b| f16::from_bits(b).to_f32())
                .collect();
            let cm: Vec<f32> = download::<u16>(be, bcm.as_ref(), cap_rows * key_len)
                .into_iter()
                .map(|b| f16::from_bits(b).to_f32())
                .collect();
            (ci, cm)
        };
        let (ci32, cm32) = run(&be32);
        let (ci64, cm64) = run(&be64);
        assert_close(
            &format!("indexer_kv_write ff={with_ff}"),
            &ci32,
            &ci64,
            1e-3,
        );
        assert_close(
            &format!("mla_kv_norm_rope_write ff={with_ff}"),
            &cm32,
            &cm64,
            1e-3,
        );
    }

    // 8. qk_norm_rope_q8_at / dyn_at and rope_f16_q8_at / rope_f16_l2norm_at / rope_f16_l2norm_q8_at
    // Test both hd = 96 (odd block count 3) and hd = 128 (even block count 4).
    for hd in [96usize, 128usize] {
        let (rows, nheads, rope_dim, cap_rows) = (2usize, 3usize, 64usize, 6usize);
        let x = seeded_f32(1801 + hd as u64, rows * nheads * hd, 1.5);
        let nw = seeded_f32(1802 + hd as u64, hd, 0.75);
        let ff: Vec<f32> = (0..rope_dim / 2).map(|i| 1.0 + 0.05 * i as f32).collect();
        let params_data = [3u32, 4u32]; // p_pos = 3, p_kvlen = 4
        let cap_elems = cap_rows * nheads * hd;
        let q8_bytes = cap_elems + (cap_elems / 32) * 2;
        let f16_bytes = cap_elems * 2;

        let run = |be: &VulkanBackend| {
            let rf = be.rope_freq_table(10_000.0, rope_dim).unwrap();
            let bx = upload(be, &x);
            let bnw = upload(be, &nw);
            let bff = upload(be, &ff);
            let bp = upload(be, &params_data);

            let c_qkn_s = alloc_kv_zero(be, q8_bytes);
            let c_qkn_d = alloc_kv_zero(be, q8_bytes);
            let c_rq8 = alloc_kv_zero(be, q8_bytes);
            let c_rl2 = alloc_kv_zero(be, f16_bytes);
            let c_rl2_q8 = alloc_kv_zero(be, q8_bytes);
            let rec = be.recorder().unwrap();
            rec.qk_norm_rope_q8_at(
                bx.as_ref(),
                bnw.as_ref(),
                c_qkn_s.as_ref(),
                c_qkn_s.device_addr().unwrap(),
                rows,
                nheads,
                hd,
                rope_dim,
                10_000.0,
                rf.as_ref(),
                3,
                1,
                1e-5,
                cap_rows,
                Some(bff.as_ref()),
                0,
                0,
                0,
            );
            rec.qk_norm_rope_q8_dyn_at(
                bx.as_ref(),
                bnw.as_ref(),
                bp.as_ref(),
                Some(bff.as_ref()),
                c_qkn_d.as_ref(),
                c_qkn_d.device_addr().unwrap(),
                1,
                nheads,
                hd,
                rope_dim,
                10_000.0,
                rf.as_ref(),
                1,
                1e-5,
                cap_rows,
                0,
                0,
                0,
            );
            rec.rope_f16_q8_at(
                bx.as_ref(),
                c_rq8.as_ref(),
                c_rq8.device_addr().unwrap(),
                rows,
                nheads,
                hd,
                rope_dim,
                10_000.0,
                rf.as_ref(),
                3,
                1,
                cap_rows,
                Some(bff.as_ref()),
            );
            rec.rope_f16_l2norm_at(
                bx.as_ref(),
                bnw.as_ref(),
                c_rl2.as_ref(),
                c_rl2.device_addr().unwrap(),
                rows,
                nheads,
                hd,
                rope_dim,
                10_000.0,
                rf.as_ref(),
                3,
                1,
                1e-5,
                cap_rows,
                Some(bff.as_ref()),
            );
            rec.rope_f16_l2norm_q8_at(
                bx.as_ref(),
                bnw.as_ref(),
                c_rl2_q8.as_ref(),
                c_rl2_q8.device_addr().unwrap(),
                rows,
                nheads,
                hd,
                rope_dim,
                10_000.0,
                rf.as_ref(),
                3,
                1,
                1e-5,
                cap_rows,
                Some(bff.as_ref()),
            );
            rec.finish().unwrap();
            (
                download::<u8>(be, c_qkn_s.as_ref(), q8_bytes),
                download::<u8>(be, c_qkn_d.as_ref(), q8_bytes),
                download::<u8>(be, c_rq8.as_ref(), q8_bytes),
                download::<u16>(be, c_rl2.as_ref(), cap_elems)
                    .into_iter()
                    .map(|b| f16::from_bits(b).to_f32())
                    .collect::<Vec<f32>>(),
                download::<u8>(be, c_rl2_q8.as_ref(), q8_bytes),
            )
        };
        let (qkn_s32, qkn_d32, rq8_32, rl2_32, rl2q_32) = run(&be32);
        let (qkn_s64, qkn_d64, rq8_64, rl2_64, rl2q_64) = run(&be64);
        assert_eq!(qkn_s32, qkn_s64, "qk_norm_rope_q8_at hd={hd}");
        assert_eq!(qkn_d32, qkn_d64, "qk_norm_rope_q8_dyn_at hd={hd}");
        assert_eq!(rq8_32, rq8_64, "rope_f16_q8_at hd={hd}");
        assert_close(
            &format!("rope_f16_l2norm_at hd={hd}"),
            &rl2_32,
            &rl2_64,
            1e-3,
        );
        // Post-L2Norm reduction order differs slightly between 8x32 and 4x64; decode Q8 and compare.
        let deq_q8 = |raw: &[u8]| -> Vec<f32> {
            let mut out = vec![0.0f32; cap_elems];
            for blk in 0..cap_elems / 32 {
                let sb = cap_elems + blk * 2;
                let d = f16::from_bits(u16::from_le_bytes([raw[sb], raw[sb + 1]])).to_f32();
                for lane in 0..32 {
                    out[blk * 32 + lane] = (raw[blk * 32 + lane] as i8) as f32 * d;
                }
            }
            out
        };
        assert_close(
            &format!("rope_f16_l2norm_q8_at hd={hd}"),
            &deq_q8(&rl2q_32),
            &deq_q8(&rl2q_64),
            2e-2,
        );
    }
}

fn seeded_bf16_u16(seed: u64, n_elems: usize, scale: f32) -> Vec<u16> {
    seeded_f32(seed, n_elems, scale)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_bits())
        .collect()
}

fn seeded_u32(seed: u64, n: usize) -> Vec<u32> {
    let mut rng = rngr::Lcg64::new(seed);
    (0..n).map(|_| rng.next_u64() as u32).collect()
}

fn upload_bytes(be: &VulkanBackend, bytes: &[u8]) -> Box<dyn Buffer> {
    let buf = be.alloc(bytes.len().max(4), BufferUsage::Weights).unwrap();
    be.upload(buf.as_ref(), bytes).unwrap();
    buf
}

fn quantize_q8(
    be: &VulkanBackend,
    x: &[f32],
    rows: usize,
    in_f: usize,
) -> (Box<dyn Buffer>, Box<dyn Buffer>, Box<dyn Buffer>) {
    let bx = upload(be, x);
    let nblk = rows * (in_f / 32);
    let bqa = be.alloc(rows * in_f, BufferUsage::Activations).unwrap();
    let bda = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let bsa = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.quant_q8(
        bx.as_ref(),
        bqa.as_ref(),
        bda.as_ref(),
        bsa.as_ref(),
        rows,
        in_f,
    );
    rec.finish().unwrap();
    (bqa, bda, bsa)
}

#[test]
#[ignore = "requires a Vulkan GPU supporting both 32-lane and 64-lane subgroups"]
fn gemv_and_exl3_kernels_match_between_wave32_and_native_wave64() {
    let Some((be32, be64)) = open_pair() else {
        return;
    };

    // 1. native_gemv_bf16 (F16 & BF16: decode, residual, multi-row m=3, F16 wide m=10)
    {
        let (in_f, out_f) = (512usize, 37usize);
        let x1 = seeded_f32(2101, in_f, 0.75);
        let x3 = seeded_f32(2102, 3 * in_f, 0.75);
        let x10 = seeded_f32(2103, 10 * in_f, 0.75);
        let res = seeded_f32(2104, out_f, 0.5);
        let w_f16 = seeded_f16_u32(2105, out_f * in_f, 0.5);
        let w_bf16 = seeded_bf16_u16(2106, out_f * in_f, 0.5);
        let run = |be: &VulkanBackend| {
            let bw_f16 = upload(be, &w_f16);
            let bw_bf16 = upload(be, &w_bf16);
            let bx1 = upload(be, &x1);
            let bx3 = upload(be, &x3);
            let bx10 = upload(be, &x10);
            let bres = upload(be, &res);

            let yf16_1 = alloc_out(be, out_f * 4);
            let yf16_res = alloc_out(be, out_f * 4);
            let yf16_3 = alloc_out(be, 3 * out_f * 4);
            let yf16_10 = alloc_out(be, 10 * out_f * 4);
            let ybf16_1 = alloc_out(be, out_f * 4);
            let ybf16_res = alloc_out(be, out_f * 4);
            let ybf16_3 = alloc_out(be, 3 * out_f * 4);

            let rec = be.recorder().unwrap();
            rec.linear_native(
                DType::F16,
                bw_f16.as_ref(),
                0,
                bx1.as_ref(),
                yf16_1.as_ref(),
                1,
                in_f,
                out_f,
            );
            rec.linear_add_native(
                DType::F16,
                bw_f16.as_ref(),
                bx1.as_ref(),
                bres.as_ref(),
                yf16_res.as_ref(),
                1,
                in_f,
                out_f,
            );
            rec.linear_native_mrow(
                DType::F16,
                bw_f16.as_ref(),
                0,
                bx3.as_ref(),
                None,
                yf16_3.as_ref(),
                3,
                in_f,
                out_f,
            );
            rec.linear_native_mrow(
                DType::F16,
                bw_f16.as_ref(),
                0,
                bx10.as_ref(),
                None,
                yf16_10.as_ref(),
                10,
                in_f,
                out_f,
            );
            rec.linear_native(
                DType::Bf16,
                bw_bf16.as_ref(),
                0,
                bx1.as_ref(),
                ybf16_1.as_ref(),
                1,
                in_f,
                out_f,
            );
            rec.linear_add_native(
                DType::Bf16,
                bw_bf16.as_ref(),
                bx1.as_ref(),
                bres.as_ref(),
                ybf16_res.as_ref(),
                1,
                in_f,
                out_f,
            );
            rec.linear_native_mrow(
                DType::Bf16,
                bw_bf16.as_ref(),
                0,
                bx3.as_ref(),
                None,
                ybf16_3.as_ref(),
                3,
                in_f,
                out_f,
            );
            rec.finish().unwrap();
            (
                download::<f32>(be, yf16_1.as_ref(), out_f),
                download::<f32>(be, yf16_res.as_ref(), out_f),
                download::<f32>(be, yf16_3.as_ref(), 3 * out_f),
                download::<f32>(be, yf16_10.as_ref(), 10 * out_f),
                download::<f32>(be, ybf16_1.as_ref(), out_f),
                download::<f32>(be, ybf16_res.as_ref(), out_f),
                download::<f32>(be, ybf16_3.as_ref(), 3 * out_f),
            )
        };
        let (f1_32, fr_32, f3_32, f10_32, b1_32, br_32, b3_32) = run(&be32);
        let (f1_64, fr_64, f3_64, f10_64, b1_64, br_64, b3_64) = run(&be64);
        assert_close("native_gemv_bf16 f16 m=1", &f1_32, &f1_64, 1e-4);
        assert_close("native_gemv_bf16 f16 res", &fr_32, &fr_64, 1e-4);
        assert_close("native_gemv_bf16 f16 m=3", &f3_32, &f3_64, 1e-4);
        assert_close("native_gemv_bf16 f16 m=10", &f10_32, &f10_64, 1e-4);
        assert_close("native_gemv_bf16 bf16 m=1", &b1_32, &b1_64, 1e-4);
        assert_close("native_gemv_bf16 bf16 res", &br_32, &br_64, 1e-4);
        assert_close("native_gemv_bf16 bf16 m=3", &b3_32, &b3_64, 1e-4);
    }

    // 2. native_gemv_bf16_anyk (fast uvec4 path in_f=512 and odd fallback in_f=135)
    for in_f in [512usize, 135usize] {
        let (rows, out_f) = (2usize, 29usize);
        let x = seeded_f32(2200 + in_f as u64, rows * in_f, 0.75);
        let w = seeded_bf16_u16(2250 + in_f as u64, out_f * in_f, 0.5);
        let run = |be: &VulkanBackend| {
            let bw = upload(be, &w);
            let bx = upload(be, &x);
            let by = alloc_out(be, rows * out_f * 4);
            let rec = be.recorder().unwrap();
            rec.linear_bf16(bw.as_ref(), bx.as_ref(), by.as_ref(), rows, in_f, out_f);
            rec.finish().unwrap();
            download::<f32>(be, by.as_ref(), rows * out_f)
        };
        assert_close(
            &format!("native_gemv_bf16_anyk in_f={in_f}"),
            &run(&be32),
            &run(&be64),
            1e-4,
        );
    }

    // 3. native_gemv_kq_fma + native_gemv_kq_fma_mrow (Q4K & Q6K, nr=4 & nr=8, plain + res + mrow)
    for dtype in [DType::Q4K, DType::Q6K] {
        let (in_f, out_f, rows) = (512usize, 37usize, 5usize);
        let w_bytes = infr_testkit::synth_weight(dtype, out_f * in_f, 2301);
        let x = seeded_f32(2302, rows * in_f, 0.5);
        let res = seeded_f32(2303, out_f, 0.25);
        for nr in [4usize, 8usize] {
            let run = |be: &VulkanBackend| {
                let bw = upload_bytes(be, &w_bytes);
                let bx = upload(be, &x);
                let bres = upload(be, &res);
                let y1 = alloc_out(be, out_f * 4);
                let y1_res = alloc_out(be, out_f * 4);
                let ym = alloc_out(be, rows * out_f * 4);
                let rec = be.recorder().unwrap();
                rec.linear_kq_fma_nr(
                    dtype,
                    bw.as_ref(),
                    0,
                    bx.as_ref(),
                    None,
                    y1.as_ref(),
                    in_f,
                    out_f,
                    nr,
                );
                rec.linear_kq_fma_nr(
                    dtype,
                    bw.as_ref(),
                    0,
                    bx.as_ref(),
                    Some(bres.as_ref()),
                    y1_res.as_ref(),
                    in_f,
                    out_f,
                    nr,
                );
                rec.linear_kq_fma_mrow_nr(
                    dtype,
                    bw.as_ref(),
                    0,
                    bx.as_ref(),
                    ym.as_ref(),
                    rows,
                    in_f,
                    out_f,
                    nr,
                );
                rec.finish().unwrap();
                let v1 = download::<f32>(be, y1.as_ref(), out_f);
                let vr = download::<f32>(be, y1_res.as_ref(), out_f);
                let vm = download::<f32>(be, ym.as_ref(), rows * out_f);
                // Decode row 0 vs mrow row 0 must be bit-identical at every subgroup width.
                let bits1: Vec<u32> = v1.iter().map(|v| v.to_bits()).collect();
                let bitsm: Vec<u32> = vm[..out_f].iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    bits1, bitsm,
                    "kq_fma decode vs mrow row 0 mismatch ({dtype:?}, nr={nr})"
                );
                (v1, vr, vm)
            };
            let (v1_32, vr_32, vm_32) = run(&be32);
            let (v1_64, vr_64, vm_64) = run(&be64);
            assert_close(
                &format!("native_gemv_kq_fma {dtype:?} nr={nr}"),
                &v1_32,
                &v1_64,
                1e-4,
            );
            assert_close(
                &format!("native_gemv_kq_fma_res {dtype:?} nr={nr}"),
                &vr_32,
                &vr_64,
                1e-4,
            );
            assert_close(
                &format!("native_gemv_kq_fma_mrow {dtype:?} nr={nr}"),
                &vm_32,
                &vm_64,
                1e-4,
            );
        }
    }

    // 4. native_gemv_kq_warp + native_gemv_kq_warp_mrow (Q4K & Q6K, F32 + ExpInt8, nr=2 & nr=4)
    for dtype in [DType::Q4K, DType::Q6K] {
        let (in_f, out_f, rows) = (1024usize, 37usize, 5usize);
        let w_bytes = infr_testkit::synth_weight(dtype, out_f * in_f, 2401);
        let x = seeded_f32(2402, rows * in_f, 0.5);
        let res = seeded_f32(2403, out_f, 0.25);
        for nr in [2usize, 4usize] {
            let run = |be: &VulkanBackend| {
                let bw = upload_bytes(be, &w_bytes);
                let bx = upload(be, &x);
                let bres = upload(be, &res);
                let (bqa, bda, _bsa) = quantize_q8(be, &x, rows, in_f);
                let y1 = alloc_out(be, out_f * 4);
                let y1_res = alloc_out(be, out_f * 4);
                let ym = alloc_out(be, rows * out_f * 4);
                let y1_i8 = alloc_out(be, out_f * 4);
                let ym_i8 = alloc_out(be, rows * out_f * 4);
                let rec = be.recorder().unwrap();
                rec.linear_kq_warp_nr(
                    dtype,
                    bw.as_ref(),
                    0,
                    bx.as_ref(),
                    None,
                    y1.as_ref(),
                    in_f,
                    out_f,
                    nr,
                );
                rec.linear_kq_warp_nr(
                    dtype,
                    bw.as_ref(),
                    0,
                    bx.as_ref(),
                    Some(bres.as_ref()),
                    y1_res.as_ref(),
                    in_f,
                    out_f,
                    nr,
                );
                rec.linear_kq_warp_mrow_nr(
                    dtype,
                    bw.as_ref(),
                    0,
                    bx.as_ref(),
                    ym.as_ref(),
                    rows,
                    in_f,
                    out_f,
                    nr,
                );
                rec.linear_exp_kq_warp_i8_nr(
                    dtype,
                    bw.as_ref(),
                    0,
                    bqa.as_ref(),
                    bda.as_ref(),
                    None,
                    y1_i8.as_ref(),
                    in_f,
                    out_f,
                    nr,
                );
                rec.linear_exp_kq_warp_mrow_i8_nr(
                    dtype,
                    bw.as_ref(),
                    0,
                    bqa.as_ref(),
                    bda.as_ref(),
                    ym_i8.as_ref(),
                    rows,
                    in_f,
                    out_f,
                    nr,
                );
                rec.finish().unwrap();
                let v1 = download::<f32>(be, y1.as_ref(), out_f);
                let vr = download::<f32>(be, y1_res.as_ref(), out_f);
                let vm = download::<f32>(be, ym.as_ref(), rows * out_f);
                let vi1 = download::<f32>(be, y1_i8.as_ref(), out_f);
                let vim = download::<f32>(be, ym_i8.as_ref(), rows * out_f);
                assert_eq!(
                    v1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    vm[..out_f].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "kq_warp f32 decode vs mrow row 0 ({dtype:?}, nr={nr})"
                );
                assert_eq!(
                    vi1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    vim[..out_f].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "kq_warp i8 decode vs mrow row 0 ({dtype:?}, nr={nr})"
                );
                (v1, vr, vm, vi1, vim)
            };
            let (v1_32, vr_32, vm_32, vi1_32, vim_32) = run(&be32);
            let (v1_64, vr_64, vm_64, vi1_64, vim_64) = run(&be64);
            assert_close(
                &format!("native_gemv_kq_warp {dtype:?} nr={nr}"),
                &v1_32,
                &v1_64,
                5e-4,
            );
            assert_close(
                &format!("native_gemv_kq_warp_res {dtype:?} nr={nr}"),
                &vr_32,
                &vr_64,
                5e-4,
            );
            assert_close(
                &format!("native_gemv_kq_warp_mrow {dtype:?} nr={nr}"),
                &vm_32,
                &vm_64,
                5e-4,
            );
            assert_close(
                &format!("exp_native_gemv_kq_warp_i8 {dtype:?} nr={nr}"),
                &vi1_32,
                &vi1_64,
                5e-4,
            );
            assert_close(
                &format!("exp_native_gemv_kq_warp_mrow_i8 {dtype:?} nr={nr}"),
                &vim_32,
                &vim_64,
                5e-4,
            );
        }
    }

    // 5. native_mmv_id_multi (Q4K, Q6K, IQ4NL, MXFP4; shared and per-slot activations)
    for dtype in [DType::Q4K, DType::Q6K, DType::Iq4Nl, DType::Mxfp4] {
        let (n_experts, rows, n_used, in_f, out_f) = (4usize, 2usize, 2usize, 512usize, 37usize);
        let stride = out_f * in_f;
        let w_bytes = infr_testkit::synth_weight(dtype, n_experts * stride, 2501);
        let ids: Vec<u32> = vec![2, 0, 1, 3];
        let x_shared = seeded_f32(2502, rows * in_f, 0.5);
        let x_slot = seeded_f32(2503, rows * n_used * in_f, 0.5);
        for x_per_slot in [false, true] {
            let x_rows = if x_per_slot { rows * n_used } else { rows };
            let x_ref = if x_per_slot { &x_slot } else { &x_shared };
            let run = |be: &VulkanBackend| {
                let bw = upload_bytes(be, &w_bytes);
                let bids = upload(be, &ids);
                let (bqa, bda, bsa) = quantize_q8(be, x_ref, x_rows, in_f);
                let by = alloc_out(be, rows * n_used * out_f * 4);
                let rec = be.recorder().unwrap();
                rec.linear_mmv_id_multi(
                    dtype,
                    bw.as_ref(),
                    bqa.as_ref(),
                    bda.as_ref(),
                    bsa.as_ref(),
                    bids.as_ref(),
                    n_used,
                    stride,
                    x_per_slot,
                    by.as_ref(),
                    in_f,
                    out_f,
                    rows,
                );
                rec.finish().unwrap();
                download::<f32>(be, by.as_ref(), rows * n_used * out_f)
            };
            assert_close(
                &format!("native_mmv_id_multi {dtype:?} x_per_slot={x_per_slot}"),
                &run(&be32),
                &run(&be64),
                1e-4,
            );
        }
    }

    // 6. native_mmv_q2_warp + native_mmv_q2_warp_mrow (Q2_0 & TQ1_0, nr2 / k16_nr1 / k16_nr2)
    for mode in ["nr2", "k16_nr1", "k16_nr2"] {
        let mut cfg32 = infr_testkit::env_device_config();
        cfg32.kernels.vulkan.subgroup_width = Some(32);
        cfg32.kernels.vulkan.tune.pin("mmv_mw.q2_warp", mode);
        let Some(mbe32) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg32)))
        else {
            return;
        };
        let mut cfg64 = infr_testkit::env_device_config();
        cfg64.kernels.vulkan.subgroup_width = Some(64);
        cfg64.kernels.vulkan.tune.pin("mmv_mw.q2_warp", mode);
        let Some(mbe64) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg64)))
        else {
            return;
        };
        for dtype in [DType::Q2_0, DType::Tq1_0] {
            let (in_f, out_f, rows) = (1024usize, 37usize, 5usize);
            let w_bytes = infr_testkit::synth_weight(dtype, out_f * in_f, 2601);
            let x = seeded_f32(2602, rows * in_f, 0.5);
            let res = seeded_f32(2603, out_f, 0.25);
            let run = |be: &VulkanBackend| {
                let bw = upload_bytes(be, &w_bytes);
                let addr = bw.device_addr().unwrap();
                let bres = upload(be, &res);
                let (bqa, bda, _bsa) = quantize_q8(be, &x, rows, in_f);
                let y1 = alloc_out(be, out_f * 4);
                let y1_res = alloc_out(be, out_f * 4);
                let ym = alloc_out(be, rows * out_f * 4);
                let rec = be.recorder().unwrap();
                rec.linear_mmv_q2_warp_at(
                    dtype,
                    addr,
                    0,
                    bqa.as_ref(),
                    bda.as_ref(),
                    None,
                    y1.as_ref(),
                    in_f,
                    out_f,
                );
                rec.linear_mmv_q2_warp_at(
                    dtype,
                    addr,
                    0,
                    bqa.as_ref(),
                    bda.as_ref(),
                    Some(bres.as_ref()),
                    y1_res.as_ref(),
                    in_f,
                    out_f,
                );
                rec.linear_mmv_q2_warp_mrow_at(
                    dtype,
                    addr,
                    0,
                    bqa.as_ref(),
                    bda.as_ref(),
                    ym.as_ref(),
                    rows,
                    in_f,
                    out_f,
                );
                rec.finish().unwrap();
                let v1 = download::<f32>(be, y1.as_ref(), out_f);
                let vr = download::<f32>(be, y1_res.as_ref(), out_f);
                let vm = download::<f32>(be, ym.as_ref(), rows * out_f);
                assert_eq!(
                    v1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    vm[..out_f].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "q2_warp decode vs mrow row 0 ({dtype:?}, {mode})"
                );
                (v1, vr, vm)
            };
            let (v1_32, vr_32, vm_32) = run(&mbe32);
            let (v1_64, vr_64, vm_64) = run(&mbe64);
            if mode.starts_with("k16") {
                // Each 16-lane cluster runs the identical 16-lane loop and clustered-16 reduction.
                assert_eq!(
                    v1_32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    v1_64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "q2_warp {dtype:?} {mode} wave32 vs wave64 bit-identical"
                );
                assert_eq!(
                    vm_32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    vm_64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "q2_warp_mrow {dtype:?} {mode} wave32 vs wave64 bit-identical"
                );
            }
            assert_close(
                &format!("native_mmv_q2_warp {dtype:?} {mode}"),
                &v1_32,
                &v1_64,
                1e-4,
            );
            assert_close(
                &format!("native_mmv_q2_warp_res {dtype:?} {mode}"),
                &vr_32,
                &vr_64,
                1e-4,
            );
            assert_close(
                &format!("native_mmv_q2_warp_mrow {dtype:?} {mode}"),
                &vm_32,
                &vm_64,
                1e-4,
            );
        }
    }

    // 7. exl3_mmv (plain, res, mrow, rotated across warps ∈ {1, 2, 4} and splits ∈ {1, 2})
    {
        let (in_f, out_f, bits, rows) = (256usize, 128usize, 3usize, 3usize);
        let n_tiles = (in_f / 16) * (out_f / 16);
        let trellis = seeded_u32(2701, n_tiles * 8 * bits);
        let x1 = seeded_f32(2702, in_f, 0.5);
        let xm = seeded_f32(2703, rows * in_f, 0.5);
        let res = seeded_f32(2704, out_f, 0.25);
        let suh: Vec<f32> = seeded_f32(2705, in_f, 1.0)
            .into_iter()
            .map(|v| if v >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        let svh: Vec<f32> = seeded_f32(2706, out_f, 1.0)
            .into_iter()
            .map(|v| if v >= 0.0 { 1.0 / 128.0 } else { -1.0 / 128.0 })
            .collect();
        for warps in [1usize, 2, 4] {
            for splits in [1usize, 2] {
                let run = |be: &VulkanBackend| {
                    let bt = upload(be, &trellis);
                    let bx1 = upload(be, &x1);
                    let bxm = upload(be, &xm);
                    let bres = upload(be, &res);
                    let bsuh = upload(be, &suh);
                    let bsvh = upload(be, &svh);
                    let bp1 = alloc_out(be, splits * out_f * 4);
                    let bpm = alloc_out(be, splits * rows * out_f * 4);
                    let by1 = alloc_out(be, out_f * 4);
                    let by_res = alloc_out(be, out_f * 4);
                    let bym = alloc_out(be, rows * out_f * 4);
                    let by_rot = alloc_out(be, out_f * 4);
                    let rec = be.recorder().unwrap();
                    rec.exl3_mmv_warps(
                        bt.as_ref(),
                        bx1.as_ref(),
                        bp1.as_ref(),
                        by1.as_ref(),
                        in_f,
                        out_f,
                        bits,
                        splits,
                        warps,
                    )
                    .unwrap();
                    if splits == 1 {
                        rec.exl3_mmv_res_warps(
                            bt.as_ref(),
                            bx1.as_ref(),
                            bres.as_ref(),
                            by_res.as_ref(),
                            in_f,
                            out_f,
                            bits,
                            warps,
                        )
                        .unwrap();
                    }
                    rec.exl3_mmv_mrow_warps(
                        bt.as_ref(),
                        bxm.as_ref(),
                        None,
                        bpm.as_ref(),
                        bym.as_ref(),
                        rows,
                        in_f,
                        out_f,
                        bits,
                        splits,
                        warps,
                    )
                    .unwrap();
                    rec.exl3_mmv_rotated_warps(
                        bt.as_ref(),
                        bx1.as_ref(),
                        bsuh.as_ref(),
                        bp1.as_ref(),
                        bsvh.as_ref(),
                        by_rot.as_ref(),
                        in_f,
                        out_f,
                        bits,
                        splits,
                        warps,
                    )
                    .unwrap();
                    rec.finish().unwrap();
                    (
                        download::<u32>(be, by1.as_ref(), out_f),
                        if splits == 1 {
                            download::<u32>(be, by_res.as_ref(), out_f)
                        } else {
                            Vec::new()
                        },
                        download::<u32>(be, bym.as_ref(), rows * out_f),
                        download::<u32>(be, by_rot.as_ref(), out_f),
                    )
                };
                let (p32, r32, m32, h32) = run(&be32);
                let (p64, r64, m64, h64) = run(&be64);
                // Every 32-lane strip reduces 4-lane clusters identically at wave32 and wave64.
                assert_eq!(p32, p64, "exl3_mmv w={warps} s={splits}");
                assert_eq!(r32, r64, "exl3_mmv_res w={warps} s={splits}");
                assert_eq!(m32, m64, "exl3_mmv_mrow w={warps} s={splits}");
                assert_eq!(h32, h64, "exl3_mmv_rotated w={warps} s={splits}");
            }
        }
    }
}
