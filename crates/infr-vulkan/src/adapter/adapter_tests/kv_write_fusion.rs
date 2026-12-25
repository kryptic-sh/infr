//! Bit-identity parity for the fused KV-cache writes against the unfused producer + `WriteKv`
//! recorder sequences, in static and record-once (replay) decode.
#![allow(
    clippy::too_many_arguments,
    reason = "one test case's inputs and shape"
)]

use super::*;
use infr_core::config::VulkanCfg;
use infr_core::graph::AttnMask;

fn cache_bytes(dt: DType, elems: usize) -> usize {
    match dt {
        DType::F16 => elems * 2,
        DType::Q8_0 => elems + elems / 32 * 2,
        _ => panic!("unsupported cache dtype {dt:?}"),
    }
}

fn upf32(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
    let b = be.alloc(v.len() * 4, BufferUsage::Staging).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
    b
}

fn cache(be: &VulkanBackend, dt: DType, elems: usize) -> Box<dyn Buffer> {
    let bytes = cache_bytes(dt, elems).max(4);
    let b = be.alloc(bytes, BufferUsage::KvCache).unwrap();
    be.upload(b.as_ref(), &vec![0u8; bytes]).unwrap();
    b
}

fn read(be: &VulkanBackend, b: &dyn Buffer, bytes: usize) -> Vec<u8> {
    let mut v = vec![0u8; bytes];
    be.download(b, &mut v).unwrap();
    v
}

fn run(be: &VulkanBackend, f: impl FnOnce(&Recorder)) {
    let rec = be.recorder().unwrap();
    f(&rec);
    rec.finish().unwrap();
}

fn params(be: &VulkanBackend, pos: u32) -> Box<dyn Buffer> {
    let b = be.alloc(8, BufferUsage::Staging).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(&[pos, 0]))
        .unwrap();
    b
}

/// Fused Q8_0 K writes (QkNormRope and Rope) match the unfused f16 producer + `store_q8`, static
/// and record-once, with and without frequency factors and across a ring wrap.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn fused_q8_k_writes_are_bit_identical_to_producer_plus_store_q8() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (nheads, hd, cap_rows, theta, eps) = (2usize, 64usize, 4usize, 1e4f32, 1e-6f32);
    let stride = nheads * hd;
    let (rows, pos) = (2usize, 1usize);
    let n = rows * stride;
    let cap = cap_rows * stride;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let x = synth(n, 1);
    let nw: Vec<f32> = synth(hd, 2).iter().map(|v| v + 1.05).collect();
    let ff: Vec<f32> = (0..hd / 2)
        .map(|p| if p < hd / 4 { 1.0 } else { 1e30 })
        .collect();
    let bx = upf32(&be, &x);
    let bnw = upf32(&be, &nw);
    let bff = upf32(&be, &ff);
    let rf = be.rope_freq_table(theta, hd).unwrap();
    for qk_norm_rope in [true, false] {
        for with_ff in [false, true] {
            let ff_buf = with_ff.then(|| bff.as_ref());
            // Static: unfused producer into an f16 scratch, then store_q8.
            let scratch = cache(&be, DType::F16, n);
            let unfused = cache(&be, DType::Q8_0, cap);
            let addr = scratch.device_addr().unwrap();
            run(&be, |rec| {
                if qk_norm_rope {
                    rec.qk_norm_rope_at(
                        bx.as_ref(),
                        bnw.as_ref(),
                        scratch.as_ref(),
                        addr,
                        rows,
                        nheads,
                        hd,
                        hd,
                        theta,
                        &*rf,
                        pos,
                        0,
                        eps,
                        ff_buf,
                        0,
                        0,
                        0,
                    );
                } else {
                    rec.rope_f16_at(
                        bx.as_ref(),
                        scratch.as_ref(),
                        addr,
                        rows,
                        nheads,
                        hd,
                        hd,
                        theta,
                        &*rf,
                        pos,
                        0,
                        ff_buf,
                    );
                }
                rec.store_q8(
                    scratch.as_ref(),
                    unfused.as_ref(),
                    n,
                    pos * stride,
                    cap,
                    true,
                    0,
                );
            });
            let fused = cache(&be, DType::Q8_0, cap);
            let faddr = fused.device_addr().unwrap();
            run(&be, |rec| {
                if qk_norm_rope {
                    rec.qk_norm_rope_q8_at(
                        bx.as_ref(),
                        bnw.as_ref(),
                        fused.as_ref(),
                        faddr,
                        rows,
                        nheads,
                        hd,
                        hd,
                        theta,
                        &*rf,
                        pos,
                        pos,
                        eps,
                        cap_rows,
                        ff_buf,
                        0,
                        0,
                        0,
                    );
                } else {
                    rec.rope_f16_q8_at(
                        bx.as_ref(),
                        fused.as_ref(),
                        faddr,
                        rows,
                        nheads,
                        hd,
                        hd,
                        theta,
                        &*rf,
                        pos,
                        pos,
                        cap_rows,
                        ff_buf,
                    );
                }
            });
            assert_eq!(
                read(&be, unfused.as_ref(), cap + cap / 32 * 2),
                read(&be, fused.as_ref(), cap + cap / 32 * 2),
                "static qk_norm_rope={qk_norm_rope} ff={with_ff}"
            );
            // Dynamic (record-once) at a ring-wrapped position: pos % cap_rows = 1.
            let (dpos, dpos_r) = (5usize, 5usize % cap_rows);
            let bpar = params(&be, dpos as u32);
            let scratch1 = cache(&be, DType::F16, stride);
            let unfused1 = cache(&be, DType::Q8_0, cap);
            let addr1 = scratch1.device_addr().unwrap();
            run(&be, |rec| {
                if qk_norm_rope {
                    rec.qk_norm_rope_dyn_at(
                        bx.as_ref(),
                        bnw.as_ref(),
                        bpar.as_ref(),
                        ff_buf,
                        scratch1.as_ref(),
                        addr1,
                        1,
                        nheads,
                        hd,
                        hd,
                        theta,
                        &*rf,
                        0,
                        eps,
                        0,
                        0,
                        0,
                        0,
                    );
                } else {
                    rec.rope_f16_dyn_at(
                        bx.as_ref(),
                        bpar.as_ref(),
                        scratch1.as_ref(),
                        addr1,
                        1,
                        nheads,
                        hd,
                        hd,
                        theta,
                        &*rf,
                        0,
                        ff_buf,
                    );
                }
                rec.store_q8_dyn(
                    scratch1.as_ref(),
                    bpar.as_ref(),
                    unfused1.as_ref(),
                    stride,
                    cap,
                    true,
                );
            });
            let fused1 = cache(&be, DType::Q8_0, cap);
            let faddr1 = fused1.device_addr().unwrap();
            run(&be, |rec| {
                if qk_norm_rope {
                    rec.qk_norm_rope_q8_dyn_at(
                        bx.as_ref(),
                        bnw.as_ref(),
                        bpar.as_ref(),
                        ff_buf,
                        fused1.as_ref(),
                        faddr1,
                        1,
                        nheads,
                        hd,
                        hd,
                        theta,
                        &*rf,
                        1,
                        eps,
                        cap_rows,
                        0,
                        0,
                        0,
                    );
                } else {
                    rec.rope_f16_q8_dyn_at(
                        bx.as_ref(),
                        bpar.as_ref(),
                        fused1.as_ref(),
                        faddr1,
                        1,
                        nheads,
                        hd,
                        hd,
                        theta,
                        &*rf,
                        1,
                        cap_rows,
                        ff_buf,
                    );
                }
            });
            let want = read(&be, unfused1.as_ref(), cap + cap / 32 * 2);
            let got = read(&be, fused1.as_ref(), cap + cap / 32 * 2);
            assert_eq!(
                want, got,
                "dynamic qk_norm_rope={qk_norm_rope} ff={with_ff}"
            );
            // The write landed on row dpos_r, not row 0.
            let row_start = dpos_r * stride;
            assert!(
                got[row_start..row_start + stride].iter().any(|&b| b != 0),
                "dynamic fused write left row {dpos_r} empty"
            );
        }
    }
}

/// Fused V-side `QkNorm → WriteKv` matches `rmsnorm` + `store_f16`/`store_q8`, static and replay.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn fused_v_norm_writes_are_bit_identical_to_rmsnorm_plus_store() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (rows, nheads, hd, cap_rows, pos, eps) = (2usize, 2usize, 64usize, 8usize, 1usize, 1e-6);
    let stride = nheads * hd;
    let n = rows * stride;
    let rows_n = rows * nheads;
    let cap = cap_rows * stride;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 11 + salt) % 23) as f32 - 11.0) * 0.06)
            .collect()
    };
    let x = synth(n, 1);
    let w: Vec<f32> = synth(hd, 2).iter().map(|v| v + 1.02).collect();
    let bx = upf32(&be, &x);
    let bw = upf32(&be, &w);
    for dt in [DType::F16, DType::Q8_0] {
        // Static.
        let y = be.alloc(n * 4, BufferUsage::Activations).unwrap();
        let unfused = cache(&be, dt, cap);
        let caddr_u = unfused.device_addr().unwrap();
        run(&be, |rec| {
            rec.rmsnorm(bx.as_ref(), bw.as_ref(), y.as_ref(), rows_n, hd, eps);
            match dt {
                DType::F16 => {
                    rec.store_f16_off_at(y.as_ref(), unfused.as_ref(), caddr_u, n, pos * stride, 0)
                }
                _ => rec.store_q8(y.as_ref(), unfused.as_ref(), n, pos * stride, cap, false, 0),
            }
        });
        let fused = cache(&be, dt, cap);
        let caddr_f = fused.device_addr().unwrap();
        run(&be, |rec| match dt {
            DType::F16 => rec.rmsnorm_kv_f16_at(
                bx.as_ref(),
                bw.as_ref(),
                fused.as_ref(),
                caddr_f,
                rows_n,
                nheads,
                hd,
                eps,
                pos,
                cap_rows,
            ),
            _ => rec.rmsnorm_kv_q8_at(
                bx.as_ref(),
                bw.as_ref(),
                fused.as_ref(),
                caddr_f,
                rows_n,
                nheads,
                hd,
                eps,
                pos,
                cap_rows,
            ),
        });
        let bytes = cache_bytes(dt, cap);
        assert_eq!(
            read(&be, unfused.as_ref(), bytes),
            read(&be, fused.as_ref(), bytes),
            "static V-norm {dt:?}"
        );
        // Dynamic at a ring-wrapped position.
        let dpos = 10usize;
        let dpos_r = dpos % cap_rows;
        let bpar = params(&be, dpos as u32);
        let y1 = be.alloc(stride * 4, BufferUsage::Activations).unwrap();
        let unfused1 = cache(&be, dt, cap);
        let caddr_u1 = unfused1.device_addr().unwrap();
        run(&be, |rec| {
            rec.rmsnorm(bx.as_ref(), bw.as_ref(), y1.as_ref(), nheads, hd, eps);
            match dt {
                DType::F16 => rec.store_f16_dyn_at(
                    y1.as_ref(),
                    bpar.as_ref(),
                    unfused1.as_ref(),
                    caddr_u1,
                    stride,
                    cap_rows,
                ),
                _ => rec.store_q8_dyn(
                    y1.as_ref(),
                    bpar.as_ref(),
                    unfused1.as_ref(),
                    stride,
                    cap,
                    false,
                ),
            }
        });
        let fused1 = cache(&be, dt, cap);
        let caddr_f1 = fused1.device_addr().unwrap();
        run(&be, |rec| match dt {
            DType::F16 => rec.rmsnorm_kv_f16_dyn_at(
                bx.as_ref(),
                bw.as_ref(),
                bpar.as_ref(),
                fused1.as_ref(),
                caddr_f1,
                nheads,
                nheads,
                hd,
                eps,
                cap_rows,
            ),
            _ => rec.rmsnorm_kv_q8_dyn_at(
                bx.as_ref(),
                bw.as_ref(),
                bpar.as_ref(),
                fused1.as_ref(),
                caddr_f1,
                nheads,
                nheads,
                hd,
                eps,
                cap_rows,
            ),
        });
        assert_eq!(
            read(&be, unfused1.as_ref(), bytes),
            read(&be, fused1.as_ref(), bytes),
            "dynamic V-norm {dt:?}"
        );
        let row_bytes = match dt {
            DType::F16 => stride * 2,
            _ => stride,
        };
        let row_start = dpos_r * row_bytes;
        assert!(
            read(&be, fused1.as_ref(), bytes)[row_start..row_start + row_bytes]
                .iter()
                .any(|&b| b != 0),
            "dynamic V-norm left row {dpos_r} empty"
        );
    }
}

/// The fused post-RoPE L2-norm chain (Llama4 `Rope → QkNorm → WriteKv`) matches the unfused
/// rope + in-place `rmsnorm_f16` + f16 copy/store_q8, static and record-once.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn fused_llama4_l2norm_chain_is_bit_identical_to_unfused_chain() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (nheads, hd, cap_rows, theta, eps) = (2usize, 64usize, 4usize, 1e4f32, 1e-6f32);
    let stride = nheads * hd;
    let (rows, pos) = (2usize, 1usize);
    let n = rows * stride;
    let cap = cap_rows * stride;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let x = synth(n, 1);
    let w = vec![1.0f32; hd];
    let ff: Vec<f32> = (0..hd / 2)
        .map(|p| if p < hd / 4 { 1.0 } else { 1e30 })
        .collect();
    let bx = upf32(&be, &x);
    let bw = upf32(&be, &w);
    let bff = upf32(&be, &ff);
    let rf = be.rope_freq_table(theta, hd).unwrap();
    for dt in [DType::F16, DType::Q8_0] {
        for with_ff in [false, true] {
            let ff_buf = with_ff.then(|| bff.as_ref());
            // Static unfused chain.
            let scratch = cache(&be, DType::F16, n);
            let saddr = scratch.device_addr().unwrap();
            let unfused = cache(&be, dt, cap);
            run(&be, |rec| {
                rec.rope_f16_at(
                    bx.as_ref(),
                    scratch.as_ref(),
                    saddr,
                    rows,
                    nheads,
                    hd,
                    hd,
                    theta,
                    &*rf,
                    pos,
                    0,
                    ff_buf,
                );
                rec.rmsnorm_f16(
                    scratch.as_ref(),
                    bw.as_ref(),
                    scratch.as_ref(),
                    rows * nheads,
                    hd,
                    eps,
                );
                match dt {
                    DType::F16 => rec.copy(
                        scratch.as_ref(),
                        0,
                        unfused.as_ref(),
                        pos * stride * 2,
                        n * 2,
                    ),
                    _ => rec.store_q8(
                        scratch.as_ref(),
                        unfused.as_ref(),
                        n,
                        pos * stride,
                        cap,
                        true,
                        0,
                    ),
                }
            });
            let fused = cache(&be, dt, cap);
            let faddr = fused.device_addr().unwrap();
            run(&be, |rec| match dt {
                DType::F16 => rec.rope_f16_l2norm_at(
                    bx.as_ref(),
                    bw.as_ref(),
                    fused.as_ref(),
                    faddr,
                    rows,
                    nheads,
                    hd,
                    hd,
                    theta,
                    &*rf,
                    pos,
                    pos,
                    eps,
                    cap_rows,
                    ff_buf,
                ),
                _ => rec.rope_f16_l2norm_q8_at(
                    bx.as_ref(),
                    bw.as_ref(),
                    fused.as_ref(),
                    faddr,
                    rows,
                    nheads,
                    hd,
                    hd,
                    theta,
                    &*rf,
                    pos,
                    pos,
                    eps,
                    cap_rows,
                    ff_buf,
                ),
            });
            let bytes = cache_bytes(dt, cap);
            assert_eq!(
                read(&be, unfused.as_ref(), bytes),
                read(&be, fused.as_ref(), bytes),
                "static L2-norm chain {dt:?} ff={with_ff}"
            );
            // Dynamic at a ring-wrapped position.
            let (dpos, dpos_r) = (5usize, 1usize);
            let bpar = params(&be, dpos as u32);
            let scratch1 = cache(&be, DType::F16, stride);
            let saddr1 = scratch1.device_addr().unwrap();
            let unfused1 = cache(&be, dt, cap);
            run(&be, |rec| {
                rec.rope_f16_dyn_at(
                    bx.as_ref(),
                    bpar.as_ref(),
                    scratch1.as_ref(),
                    saddr1,
                    1,
                    nheads,
                    hd,
                    hd,
                    theta,
                    &*rf,
                    0,
                    ff_buf,
                );
                rec.rmsnorm_f16(
                    scratch1.as_ref(),
                    bw.as_ref(),
                    scratch1.as_ref(),
                    nheads,
                    hd,
                    eps,
                );
                match dt {
                    DType::F16 => rec.copy(
                        scratch1.as_ref(),
                        0,
                        unfused1.as_ref(),
                        dpos_r * stride * 2,
                        stride * 2,
                    ),
                    _ => rec.store_q8_dyn(
                        scratch1.as_ref(),
                        bpar.as_ref(),
                        unfused1.as_ref(),
                        stride,
                        cap,
                        true,
                    ),
                }
            });
            let fused1 = cache(&be, dt, cap);
            let faddr1 = fused1.device_addr().unwrap();
            run(&be, |rec| match dt {
                DType::F16 => rec.rope_f16_l2norm_dyn_at(
                    bx.as_ref(),
                    bpar.as_ref(),
                    bw.as_ref(),
                    fused1.as_ref(),
                    faddr1,
                    1,
                    nheads,
                    hd,
                    hd,
                    theta,
                    &*rf,
                    1,
                    eps,
                    cap_rows,
                    ff_buf,
                ),
                _ => rec.rope_f16_l2norm_q8_dyn_at(
                    bx.as_ref(),
                    bpar.as_ref(),
                    bw.as_ref(),
                    fused1.as_ref(),
                    faddr1,
                    1,
                    nheads,
                    hd,
                    hd,
                    theta,
                    &*rf,
                    1,
                    eps,
                    cap_rows,
                    ff_buf,
                ),
            });
            assert_eq!(
                read(&be, unfused1.as_ref(), bytes),
                read(&be, fused1.as_ref(), bytes),
                "dynamic L2-norm chain {dt:?} ff={with_ff}"
            );
            let row_bytes = match dt {
                DType::F16 => stride * 2,
                _ => stride,
            };
            assert!(
                read(&be, fused1.as_ref(), bytes)
                    [dpos_r * row_bytes..dpos_r * row_bytes + row_bytes]
                    .iter()
                    .any(|&b| b != 0),
                "dynamic L2-norm chain left row {dpos_r} empty"
            );
        }
    }
}

/// A Gemma4 `wv == None` graph's folded `Copy → QkNorm → WriteKv` writes the same V-cache bytes as
/// the unfused `Copy` + `QkNorm` + `WriteKv` sequence, in static and replay decode (f16 and Q8).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gemma4_copy_fold_v_norm_graph_matches_unfused_cache() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (nh, nkv, hd, cap_rows, eps) = (2usize, 1usize, 64usize, 4usize, 1e-6);
    let stride = nkv * hd;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + salt) % 17) as f32 - 8.0) * 0.07)
            .collect()
    };
    let xq = synth(nh * hd, 1);
    let wk = synth(hd, 2).iter().map(|v| v + 1.1).collect::<Vec<_>>();
    let kproj = synth(stride, 3);
    let w_ones = vec![1.0f32; hd];
    for dt in [DType::F16, DType::Q8_0] {
        for replay in [false, true] {
            let mut cfg: VulkanCfg = crate::test_config().kernels.vulkan;
            cfg.replay = replay;
            let mut full = crate::test_config();
            full.kernels.vulkan = cfg;
            let be = VulkanBackend::new_with(std::sync::Arc::new(full)).unwrap();
            let mut g = Graph::new();
            let kproj_i = g.input(TensorDesc::new(vec![stride], DType::F32));
            let w_i = g.weight(TensorDesc::new(vec![hd], DType::F32));
            let v = g.internal(TensorDesc::new(vec![stride], DType::F32));
            let xq_i = g.input(TensorDesc::new(vec![nh * hd], DType::F32));
            let wk_i = g.weight(TensorDesc::new(vec![hd], DType::F32));
            let pos = g.input(TensorDesc::new(vec![1], DType::I32));
            let q16 = g.internal(TensorDesc::new(vec![nh * hd], DType::F16));
            let kc = g.input(TensorDesc::new(vec![cap_rows * stride], dt));
            let vc = g.input(TensorDesc::new(vec![cap_rows * stride], dt));
            let out = g.output(TensorDesc::new(vec![nh * hd], DType::F32));
            g.push(Op::Copy {
                src: kproj_i,
                src_off: 0,
                dst: v,
                dst_off: 0,
                n: stride as u32,
            });
            g.push(Op::QkNorm {
                x: v,
                weight: Some(w_i),
                dst: v,
                rows: 1,
                n_head: nkv as u32,
                head_dim: hd as u32,
                eps,
                x_stride: 0,
            });
            g.push(Op::WriteKv {
                src: v,
                cache: vc,
                rows: 1,
                row_stride: stride as u32,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::QkNormRope {
                x: xq_i,
                weight: wk_i,
                positions: pos,
                dst: q16,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e4,
                eps,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            g.push(Op::Attention {
                q: q16,
                k_cache: kc,
                v_cache: vc,
                dst: out,
                rows: 1,
                kv_len: 2,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                mask: AttnMask::Causal,
                pos: 0,
                sinks: None,
                key_bias: None,
                comp: None,
            });
            let b_kproj = upf32(&be, &kproj);
            let b_w = upf32(&be, &w_ones);
            let b_xq = upf32(&be, &xq);
            let b_wk = upf32(&be, &wk);
            let b_pos = be.alloc(4, BufferUsage::Staging).unwrap();
            be.upload(b_pos.as_ref(), &0i32.to_le_bytes()).unwrap();
            let bytes = cache_bytes(dt, cap_rows * stride);
            let b_kc = be.alloc(bytes, BufferUsage::KvCache).unwrap();
            let b_vc = be.alloc(bytes, BufferUsage::KvCache).unwrap();
            be.upload(b_kc.as_ref(), &vec![0u8; bytes]).unwrap();
            be.upload(b_vc.as_ref(), &vec![0u8; bytes]).unwrap();
            let b_out = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
            let mut bind = Bindings::new();
            bind.bind(kproj_i, b_kproj.as_ref())
                .bind(w_i, b_w.as_ref())
                .bind(xq_i, b_xq.as_ref())
                .bind(wk_i, b_wk.as_ref())
                .bind(pos, b_pos.as_ref())
                .bind(kc, b_kc.as_ref())
                .bind(vc, b_vc.as_ref())
                .bind(out, b_out.as_ref());
            let plan = be.compile(&g).unwrap();
            be.execute(plan.as_ref(), &bind).unwrap();
            if replay {
                be.execute(plan.as_ref(), &bind).unwrap();
            }
            // Unfused reference: rmsnorm on the raw K projection, stored at each written row.
            let y = be.alloc(stride * 4, BufferUsage::Activations).unwrap();
            let ref_cache = cache(&be, dt, cap_rows * stride);
            run(&be, |rec| {
                rec.rmsnorm(b_kproj.as_ref(), b_w.as_ref(), y.as_ref(), nkv, hd, eps);
                match dt {
                    DType::F16 => rec.store_f16_off_at(
                        y.as_ref(),
                        ref_cache.as_ref(),
                        ref_cache.device_addr().unwrap(),
                        stride,
                        0,
                        0,
                    ),
                    _ => rec.store_q8(
                        y.as_ref(),
                        ref_cache.as_ref(),
                        stride,
                        0,
                        cap_rows * stride,
                        false,
                        0,
                    ),
                }
                if replay {
                    match dt {
                        DType::F16 => rec.store_f16_off_at(
                            y.as_ref(),
                            ref_cache.as_ref(),
                            ref_cache.device_addr().unwrap(),
                            stride,
                            stride,
                            0,
                        ),
                        _ => rec.store_q8(
                            y.as_ref(),
                            ref_cache.as_ref(),
                            stride,
                            stride,
                            cap_rows * stride,
                            false,
                            0,
                        ),
                    }
                }
            });
            let want = read(&be, ref_cache.as_ref(), bytes);
            let got = read(&be, b_vc.as_ref(), bytes);
            assert_eq!(got, want, "gemma4 copy-fold {dt:?} replay={replay}");
        }
    }
}

/// The Llama4 graph `Rope → QkNorm → WriteKv` chain writes the same K-cache bytes as the unfused
/// recorder chain in static and replay decode (f16 and Q8 caches).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn llama4_chain_graph_matches_unfused_cache() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (nh, nkv, hd, cap_rows, eps, theta) = (2usize, 1usize, 64usize, 4usize, 1e-6, 1e4f32);
    let stride = nkv * hd;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + salt) % 17) as f32 - 8.0) * 0.07)
            .collect()
    };
    let xk = synth(stride, 1);
    let xq = synth(nh * hd, 2);
    let vproj = synth(stride, 3);
    let w_ones = vec![1.0f32; hd];
    let rf = be.rope_freq_table(theta, hd).unwrap();
    for dt in [DType::F16, DType::Q8_0] {
        for replay in [false, true] {
            let mut cfg: VulkanCfg = crate::test_config().kernels.vulkan;
            cfg.replay = replay;
            let mut full = crate::test_config();
            full.kernels.vulkan = cfg;
            let be = VulkanBackend::new_with(std::sync::Arc::new(full)).unwrap();
            let mut g = Graph::new();
            let xk_i = g.input(TensorDesc::new(vec![stride], DType::F32));
            let xq_i = g.input(TensorDesc::new(vec![nh * hd], DType::F32));
            let vproj_i = g.input(TensorDesc::new(vec![stride], DType::F32));
            let w_i = g.weight(TensorDesc::new(vec![hd], DType::F32));
            let pos = g.input(TensorDesc::new(vec![1], DType::I32));
            let k16 = g.internal(TensorDesc::new(vec![stride], DType::F16));
            let q16 = g.internal(TensorDesc::new(vec![nh * hd], DType::F16));
            let kc = g.input(TensorDesc::new(vec![cap_rows * stride], dt));
            let vc = g.input(TensorDesc::new(vec![cap_rows * stride], dt));
            let out = g.output(TensorDesc::new(vec![nh * hd], DType::F32));
            g.push(Op::Rope {
                x: xk_i,
                positions: pos,
                dst: k16,
                rows: 1,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta,
                freq_factors: None,
                neox: false,
                backward: false,
                x_stride: 0,
                x_off: 0,
                bias: None,
            });
            g.push(Op::QkNorm {
                x: k16,
                weight: Some(w_i),
                dst: k16,
                rows: 1,
                n_head: nkv as u32,
                head_dim: hd as u32,
                eps,
                x_stride: 0,
            });
            g.push(Op::WriteKv {
                src: k16,
                cache: kc,
                rows: 1,
                row_stride: stride as u32,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::Rope {
                x: xq_i,
                positions: pos,
                dst: q16,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta,
                freq_factors: None,
                neox: false,
                backward: false,
                x_stride: 0,
                x_off: 0,
                bias: None,
            });
            g.push(Op::WriteKv {
                src: vproj_i,
                cache: vc,
                rows: 1,
                row_stride: stride as u32,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::Attention {
                q: q16,
                k_cache: kc,
                v_cache: vc,
                dst: out,
                rows: 1,
                kv_len: 2,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                mask: AttnMask::Causal,
                pos: 0,
                sinks: None,
                key_bias: None,
                comp: None,
            });
            let b_xk = upf32(&be, &xk);
            let b_xq = upf32(&be, &xq);
            let b_vproj = upf32(&be, &vproj);
            let b_w = upf32(&be, &w_ones);
            let b_pos = be.alloc(4, BufferUsage::Staging).unwrap();
            be.upload(b_pos.as_ref(), &0i32.to_le_bytes()).unwrap();
            let bytes = cache_bytes(dt, cap_rows * stride);
            let b_kc = be.alloc(bytes, BufferUsage::KvCache).unwrap();
            let b_vc = be.alloc(bytes, BufferUsage::KvCache).unwrap();
            be.upload(b_kc.as_ref(), &vec![0u8; bytes]).unwrap();
            be.upload(b_vc.as_ref(), &vec![0u8; bytes]).unwrap();
            let b_out = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
            let mut bind = Bindings::new();
            bind.bind(xk_i, b_xk.as_ref())
                .bind(xq_i, b_xq.as_ref())
                .bind(vproj_i, b_vproj.as_ref())
                .bind(w_i, b_w.as_ref())
                .bind(pos, b_pos.as_ref())
                .bind(kc, b_kc.as_ref())
                .bind(vc, b_vc.as_ref())
                .bind(out, b_out.as_ref());
            let plan = be.compile(&g).unwrap();
            be.execute(plan.as_ref(), &bind).unwrap();
            if replay {
                be.execute(plan.as_ref(), &bind).unwrap();
            }
            // Unfused recorder reference for rows 0 (and 1 on replay).
            let ref_cache = cache(&be, dt, cap_rows * stride);
            let scratch = cache(&be, DType::F16, stride);
            let saddr = scratch.device_addr().unwrap();
            for row in 0..if replay { 2 } else { 1 } {
                run(&be, |rec| {
                    rec.rope_f16_at(
                        b_xk.as_ref(),
                        scratch.as_ref(),
                        saddr,
                        1,
                        nkv,
                        hd,
                        hd,
                        theta,
                        &*rf,
                        row,
                        0,
                        None,
                    );
                    rec.rmsnorm_f16(
                        scratch.as_ref(),
                        b_w.as_ref(),
                        scratch.as_ref(),
                        nkv,
                        hd,
                        eps,
                    );
                    match dt {
                        DType::F16 => rec.copy(
                            scratch.as_ref(),
                            0,
                            ref_cache.as_ref(),
                            row * stride * 2,
                            stride * 2,
                        ),
                        _ => rec.store_q8(
                            scratch.as_ref(),
                            ref_cache.as_ref(),
                            stride,
                            row * stride,
                            cap_rows * stride,
                            true,
                            0,
                        ),
                    }
                });
            }
            assert_eq!(
                read(&be, b_kc.as_ref(), bytes),
                read(&be, ref_cache.as_ref(), bytes),
                "llama4 chain {dt:?} replay={replay}"
            );
        }
    }
}
