#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for fused `-DQ8` DeltaNet kernels (`deltanet_q8`,
//! `deltanet_strided_q8`, `deltanet_decode_q8`, `deltanet_decode_strided_q8`,
//! `deltanet_seq_split_q8`, `deltanet_chunked_split_q8`, `deltanet_chunked_q8`) against their
//! unfused counterparts followed by `quant_q8`, across contiguous/strided and tiled/grouped heads.

use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;

fn make_values(len: usize, seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut state = 0x9e37_79b9_7f4a_7c15 ^ seed;
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 32) as u32 as f64) / (u32::MAX as f64) * 2.0 - 1.0;
        out.push((u * 1.5) as f32);
    }
    out
}

fn download_bytes(be: &VulkanBackend, buf: &dyn infr_core::backend::Buffer, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    be.download(buf, &mut out).unwrap();
    out
}

#[derive(Clone, Copy)]
enum Variant {
    Serial,
    Decode,
    Seq,
    ChunkedSplit,
    Chunked,
}

#[expect(clippy::too_many_arguments, reason = "test shape parameters")]
fn check(
    be: &VulkanBackend,
    variant: Variant,
    rows: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    strided: bool,
    grouped_heads: bool,
) {
    let (keydim, vdim) = (nk * kd, nv * vd);
    let stride = if strided { 2 * keydim + vdim } else { 0 };
    let n = rows * vdim;
    let nblk = n / 32;
    let seed =
        (rows as u64) * 131 + (kd as u64) * 17 + u64::from(strided) + u64::from(grouped_heads) * 7;

    let q_data = make_values(rows * keydim, seed + 1);
    let k_data = make_values(rows * keydim, seed + 2);
    let v_data = make_values(rows * vdim, seed + 3);
    let blog_data = make_values(rows * nv, seed + 4);
    let alpha_data = make_values(rows * nv, seed + 5);
    let acoef_data: Vec<f32> = make_values(nv, seed + 6)
        .into_iter()
        .map(|x| -x.abs() - 0.1)
        .collect();
    let dtbias_data = make_values(nv, seed + 7);
    let state0 = make_values(nv * kd * vd, seed + 8);

    let up = |v: &[f32]| {
        let b = be.alloc(v.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };

    let (qb, kb, vb) = if strided {
        let mut packed = vec![0f32; rows * stride];
        for t in 0..rows {
            let row = t * stride;
            packed[row..row + keydim].copy_from_slice(&q_data[t * keydim..(t + 1) * keydim]);
            packed[row + keydim..row + 2 * keydim]
                .copy_from_slice(&k_data[t * keydim..(t + 1) * keydim]);
            packed[row + 2 * keydim..row + stride]
                .copy_from_slice(&v_data[t * vdim..(t + 1) * vdim]);
        }
        let pb = up(&packed);
        (pb, up(&[0.0]), up(&[0.0]))
    } else {
        (up(&q_data), up(&k_data), up(&v_data))
    };
    let (q_ref, k_ref, v_ref) = if strided {
        (qb.as_ref(), qb.as_ref(), qb.as_ref())
    } else {
        (qb.as_ref(), kb.as_ref(), vb.as_ref())
    };
    let blog_b = up(&blog_data);
    let alpha_b = up(&alpha_data);
    let acoef_b = up(&acoef_data);
    let dtbias_b = up(&dtbias_data);
    let state_ref = up(&state0);
    let state_got = up(&state0);

    let out_ref = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(n, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let out_got = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let qa_got = be.alloc(n, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let nchunk = rows.div_ceil(32);
    let kn_b = be
        .alloc(rows * keydim * 4, BufferUsage::Activations)
        .unwrap();
    let qn_b = be
        .alloc(rows * keydim * 4, BufferUsage::Activations)
        .unwrap();
    let bet_b = be.alloc(rows * nv * 4, BufferUsage::Activations).unwrap();
    let dec_b = be.alloc(rows * nv * 4, BufferUsage::Activations).unwrap();
    let dk_b = be
        .alloc(nchunk * nk * 1024 * 4, BufferUsage::Activations)
        .unwrap();
    let dq_b = be
        .alloc(nchunk * nk * 1024 * 4, BufferUsage::Activations)
        .unwrap();
    let bg_b = be
        .alloc(nchunk * nv * 32 * 4, BufferUsage::Activations)
        .unwrap();
    let gg_b = be
        .alloc(nchunk * nv * 32 * 4, BufferUsage::Activations)
        .unwrap();

    let eps = 1e-6f32;
    let rec = be.recorder().unwrap();
    match variant {
        Variant::Serial => {
            if strided {
                rec.deltanet_strided(
                    q_ref,
                    k_ref,
                    v_ref,
                    blog_b.as_ref(),
                    alpha_b.as_ref(),
                    acoef_b.as_ref(),
                    dtbias_b.as_ref(),
                    state_ref.as_ref(),
                    out_ref.as_ref(),
                    rows,
                    nv,
                    nk,
                    kd,
                    vd,
                    eps,
                    stride,
                    grouped_heads,
                );
                rec.quant_q8(
                    out_ref.as_ref(),
                    qa_ref.as_ref(),
                    d_ref.as_ref(),
                    s_ref.as_ref(),
                    rows,
                    vdim,
                );
                rec.deltanet_strided_q8(
                    q_ref,
                    k_ref,
                    v_ref,
                    blog_b.as_ref(),
                    alpha_b.as_ref(),
                    acoef_b.as_ref(),
                    dtbias_b.as_ref(),
                    state_got.as_ref(),
                    out_got.as_ref(),
                    qa_got.as_ref(),
                    d_got.as_ref(),
                    s_got.as_ref(),
                    rows,
                    nv,
                    nk,
                    kd,
                    vd,
                    eps,
                    stride,
                    grouped_heads,
                );
            } else {
                rec.deltanet(
                    q_ref,
                    k_ref,
                    v_ref,
                    blog_b.as_ref(),
                    alpha_b.as_ref(),
                    acoef_b.as_ref(),
                    dtbias_b.as_ref(),
                    state_ref.as_ref(),
                    out_ref.as_ref(),
                    rows,
                    nv,
                    nk,
                    kd,
                    vd,
                    eps,
                    grouped_heads,
                );
                rec.quant_q8(
                    out_ref.as_ref(),
                    qa_ref.as_ref(),
                    d_ref.as_ref(),
                    s_ref.as_ref(),
                    rows,
                    vdim,
                );
                rec.deltanet_q8(
                    q_ref,
                    k_ref,
                    v_ref,
                    blog_b.as_ref(),
                    alpha_b.as_ref(),
                    acoef_b.as_ref(),
                    dtbias_b.as_ref(),
                    state_got.as_ref(),
                    out_got.as_ref(),
                    qa_got.as_ref(),
                    d_got.as_ref(),
                    s_got.as_ref(),
                    rows,
                    nv,
                    nk,
                    kd,
                    vd,
                    eps,
                    grouped_heads,
                );
            }
        }
        Variant::Decode => {
            if strided {
                rec.deltanet_decode_strided(
                    q_ref,
                    k_ref,
                    v_ref,
                    blog_b.as_ref(),
                    alpha_b.as_ref(),
                    acoef_b.as_ref(),
                    dtbias_b.as_ref(),
                    state_ref.as_ref(),
                    out_ref.as_ref(),
                    nv,
                    nk,
                    kd,
                    vd,
                    eps,
                    grouped_heads,
                );
                rec.quant_q8(
                    out_ref.as_ref(),
                    qa_ref.as_ref(),
                    d_ref.as_ref(),
                    s_ref.as_ref(),
                    1,
                    vdim,
                );
                rec.deltanet_decode_strided_q8(
                    q_ref,
                    k_ref,
                    v_ref,
                    blog_b.as_ref(),
                    alpha_b.as_ref(),
                    acoef_b.as_ref(),
                    dtbias_b.as_ref(),
                    state_got.as_ref(),
                    out_got.as_ref(),
                    qa_got.as_ref(),
                    d_got.as_ref(),
                    s_got.as_ref(),
                    nv,
                    nk,
                    kd,
                    vd,
                    eps,
                    grouped_heads,
                );
            } else {
                rec.deltanet_decode(
                    q_ref,
                    k_ref,
                    v_ref,
                    blog_b.as_ref(),
                    alpha_b.as_ref(),
                    acoef_b.as_ref(),
                    dtbias_b.as_ref(),
                    state_ref.as_ref(),
                    out_ref.as_ref(),
                    nv,
                    nk,
                    kd,
                    vd,
                    eps,
                    grouped_heads,
                );
                rec.quant_q8(
                    out_ref.as_ref(),
                    qa_ref.as_ref(),
                    d_ref.as_ref(),
                    s_ref.as_ref(),
                    1,
                    vdim,
                );
                rec.deltanet_decode_q8(
                    q_ref,
                    k_ref,
                    v_ref,
                    blog_b.as_ref(),
                    alpha_b.as_ref(),
                    acoef_b.as_ref(),
                    dtbias_b.as_ref(),
                    state_got.as_ref(),
                    out_got.as_ref(),
                    qa_got.as_ref(),
                    d_got.as_ref(),
                    s_got.as_ref(),
                    nv,
                    nk,
                    kd,
                    vd,
                    eps,
                    grouped_heads,
                );
            }
        }
        Variant::Seq => {
            rec.deltanet_seq_split(
                q_ref,
                k_ref,
                v_ref,
                blog_b.as_ref(),
                alpha_b.as_ref(),
                acoef_b.as_ref(),
                dtbias_b.as_ref(),
                state_ref.as_ref(),
                out_ref.as_ref(),
                kn_b.as_ref(),
                qn_b.as_ref(),
                bet_b.as_ref(),
                dec_b.as_ref(),
                rows,
                nv,
                nk,
                kd,
                vd,
                eps,
                stride,
                grouped_heads,
            );
            rec.quant_q8(
                out_ref.as_ref(),
                qa_ref.as_ref(),
                d_ref.as_ref(),
                s_ref.as_ref(),
                rows,
                vdim,
            );
            rec.deltanet_seq_split_q8(
                q_ref,
                k_ref,
                v_ref,
                blog_b.as_ref(),
                alpha_b.as_ref(),
                acoef_b.as_ref(),
                dtbias_b.as_ref(),
                state_got.as_ref(),
                out_got.as_ref(),
                qa_got.as_ref(),
                d_got.as_ref(),
                s_got.as_ref(),
                kn_b.as_ref(),
                qn_b.as_ref(),
                bet_b.as_ref(),
                dec_b.as_ref(),
                rows,
                nv,
                nk,
                kd,
                vd,
                eps,
                stride,
                grouped_heads,
            );
        }
        Variant::ChunkedSplit => {
            rec.deltanet_chunked_split(
                q_ref,
                k_ref,
                v_ref,
                blog_b.as_ref(),
                alpha_b.as_ref(),
                acoef_b.as_ref(),
                dtbias_b.as_ref(),
                state_ref.as_ref(),
                out_ref.as_ref(),
                kn_b.as_ref(),
                qn_b.as_ref(),
                dk_b.as_ref(),
                dq_b.as_ref(),
                bg_b.as_ref(),
                gg_b.as_ref(),
                rows,
                nv,
                nk,
                kd,
                vd,
                eps,
                stride,
                grouped_heads,
            );
            rec.quant_q8(
                out_ref.as_ref(),
                qa_ref.as_ref(),
                d_ref.as_ref(),
                s_ref.as_ref(),
                rows,
                vdim,
            );
            rec.deltanet_chunked_split_q8(
                q_ref,
                k_ref,
                v_ref,
                blog_b.as_ref(),
                alpha_b.as_ref(),
                acoef_b.as_ref(),
                dtbias_b.as_ref(),
                state_got.as_ref(),
                out_got.as_ref(),
                qa_got.as_ref(),
                d_got.as_ref(),
                s_got.as_ref(),
                kn_b.as_ref(),
                qn_b.as_ref(),
                dk_b.as_ref(),
                dq_b.as_ref(),
                bg_b.as_ref(),
                gg_b.as_ref(),
                rows,
                nv,
                nk,
                kd,
                vd,
                eps,
                stride,
                grouped_heads,
            );
        }
        Variant::Chunked => {
            rec.deltanet_chunked(
                q_ref,
                k_ref,
                v_ref,
                blog_b.as_ref(),
                alpha_b.as_ref(),
                acoef_b.as_ref(),
                dtbias_b.as_ref(),
                state_ref.as_ref(),
                out_ref.as_ref(),
                rows,
                nv,
                nk,
                kd,
                vd,
                eps,
                stride,
                grouped_heads,
            );
            rec.quant_q8(
                out_ref.as_ref(),
                qa_ref.as_ref(),
                d_ref.as_ref(),
                s_ref.as_ref(),
                rows,
                vdim,
            );
            rec.deltanet_chunked_q8(
                q_ref,
                k_ref,
                v_ref,
                blog_b.as_ref(),
                alpha_b.as_ref(),
                acoef_b.as_ref(),
                dtbias_b.as_ref(),
                state_got.as_ref(),
                out_got.as_ref(),
                qa_got.as_ref(),
                d_got.as_ref(),
                s_got.as_ref(),
                rows,
                nv,
                nk,
                kd,
                vd,
                eps,
                stride,
                grouped_heads,
            );
        }
    }
    rec.finish().unwrap();

    let label = format!(
        "rows={rows} nv={nv} nk={nk} kd={kd} vd={vd} strided={strided} grouped={grouped_heads}"
    );
    assert_eq!(
        download_bytes(be, out_got.as_ref(), n * 4),
        download_bytes(be, out_ref.as_ref(), n * 4),
        "{label}: out bits differ"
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
    assert_eq!(
        download_bytes(be, state_got.as_ref(), nv * kd * vd * 4),
        download_bytes(be, state_ref.as_ref(), nv * kd * vd * 4),
        "{label}: state bits differ"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn deltanet_q8_matches_unfused_and_quant_q8_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(
        infr_testkit::env_config(),
    ))) else {
        return;
    };
    let mut nc_cfg = infr_testkit::env_config();
    nc_cfg.kernels.vulkan.coopmat = false;
    let be_nc =
        VulkanBackend::new_with(std::sync::Arc::new(nc_cfg)).expect("non-coopmat VulkanBackend");

    for strided in [false, true] {
        for grouped in [false, true] {
            check(&be, Variant::Serial, 3, 6, 2, 64, 64, strided, grouped);
            check(&be, Variant::Decode, 1, 6, 2, 128, 64, strided, grouped);
            check(&be, Variant::Seq, 5, 6, 2, 128, 64, strided, grouped);
            check(
                &be,
                Variant::ChunkedSplit,
                37,
                6,
                2,
                64,
                64,
                strided,
                grouped,
            );
            check(
                &be_nc,
                Variant::ChunkedSplit,
                37,
                6,
                2,
                120,
                64,
                strided,
                grouped,
            );
            if be.max_shared_memory_bytes() >= infr_vulkan::DELTANET_CHUNKED_SHARED_BYTES {
                check(&be, Variant::Chunked, 37, 6, 2, 64, 64, strided, grouped);
            }
        }
    }
}
