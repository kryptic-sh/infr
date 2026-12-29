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
    let Some(_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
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
    for dt in [DType::F16, DType::Q8_0] {
        for replay in [false, true] {
            let mut cfg: VulkanCfg = crate::test_config().kernels.vulkan;
            cfg.replay = replay;
            let mut full = crate::test_config();
            full.kernels.vulkan = cfg;
            let be = VulkanBackend::new_with(std::sync::Arc::new(full)).unwrap();
            let rf = be.rope_freq_table(theta, hd).unwrap();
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

/// A replayed fused `QkNormRope → WriteKv` into a ring cache, at a position past its rows,
/// writes row `pos % rows` with the unfused static rotation's bytes and leaves every other byte
/// alone: dense, fused-QKV and interleaved q+gate sources, with and without frequency factors,
/// f16 and Q8_0.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn replayed_qk_norm_rope_wraps_a_ring_cache() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (nh, nkv, hd, cap_rows, eps, theta) = (2usize, 2usize, 64usize, 4usize, 1e-6, 1e4f32);
    let rs = nkv * hd;
    let pos_val = cap_rows + 2;
    let row = pos_val % cap_rows;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + i * i + salt) % 31) as f32 - 15.0) * 0.07)
            .collect()
    };
    let w: Vec<f32> = synth(hd, 2).iter().map(|v| v + 1.5).collect();
    let ff: Vec<f32> = (0..hd / 2).map(|p| 1.0 + p as f32 * 0.25).collect();
    let b_w = upf32(&be, &w);
    let b_ff = upf32(&be, &ff);
    let b_q = upf32(&be, &synth(nh * hd, 3));
    let b_pos = be.alloc(4, BufferUsage::Staging).unwrap();
    be.upload(b_pos.as_ref(), &(pos_val as i32).to_le_bytes())
        .unwrap();
    // (x_off, x_stride, x_head_stride)
    let sources = [(0, 0, 0), (rs, 3 * rs, hd), (0, 2 * rs, 0)];
    for (x_off, x_stride, x_head_stride) in sources {
        let x = synth(x_stride.max(rs), 1);
        let head_stride = match (x_head_stride, x_stride) {
            (0, 0) => hd,
            (0, stride) => stride / nkv,
            (heads, _) => heads,
        };
        let packed: Vec<f32> = (0..nkv)
            .flat_map(|h| x[x_off + h * head_stride..][..hd].to_vec())
            .collect();
        let b_x = upf32(&be, &x);
        let b_packed = upf32(&be, &packed);
        for dt in [DType::F16, DType::Q8_0] {
            let mut unfactored = Vec::new();
            for with_ff in [false, true] {
                let what = format!(
                    "{dt:?} ff={with_ff} x_off={x_off} x_stride={x_stride} \
                     x_head_stride={x_head_stride}"
                );
                let bytes = cache_bytes(dt, cap_rows * rs);
                let prefill: Vec<u8> = (0..bytes).map(|i| (i * 7 + 3) as u8).collect();
                let patterned = || {
                    let b = be.alloc(bytes, BufferUsage::KvCache).unwrap();
                    be.upload(b.as_ref(), &prefill).unwrap();
                    b
                };

                // The unfused reference: rotate the packed copy into an f16 output, statically,
                // then store it at the wrapped row.
                let mut g = Graph::new();
                let x_i = g.input(TensorDesc::new(vec![rs], DType::F32));
                let w_i = g.weight(TensorDesc::new(vec![hd], DType::F32));
                let ff_i = with_ff.then(|| g.weight(TensorDesc::new(vec![hd / 2], DType::F32)));
                let pos = g.input(TensorDesc::new(vec![1], DType::I32));
                let dst = g.output(TensorDesc::new(vec![rs], DType::F16));
                g.push(Op::QkNormRope {
                    x: x_i,
                    weight: w_i,
                    positions: pos,
                    dst,
                    rows: 1,
                    n_head: nkv as u32,
                    head_dim: hd as u32,
                    rope_dim: hd as u32,
                    theta,
                    eps,
                    freq_factors: ff_i,
                    x_stride: 0,
                    x_off: 0,
                    x_head_stride: 0,
                });
                let y = be.alloc(rs * 2, BufferUsage::Activations).unwrap();
                let mut bind = Bindings::new();
                bind.bind(x_i, b_packed.as_ref())
                    .bind(w_i, b_w.as_ref())
                    .bind(pos, b_pos.as_ref())
                    .bind(dst, y.as_ref());
                if let Some(f) = ff_i {
                    bind.bind(f, b_ff.as_ref());
                }
                let plan = be.compile(&g).unwrap();
                be.execute(plan.as_ref(), &bind).unwrap();
                let ref_cache = patterned();
                run(&be, |rec| match dt {
                    DType::F16 => rec.copy(y.as_ref(), 0, ref_cache.as_ref(), row * rs * 2, rs * 2),
                    _ => rec.store_q8(
                        y.as_ref(),
                        ref_cache.as_ref(),
                        rs,
                        row * rs,
                        cap_rows * rs,
                        true,
                        0,
                    ),
                });
                let want = read(&be, ref_cache.as_ref(), bytes);
                assert_ne!(want, prefill, "{what}: the reference wrote nothing");
                if with_ff {
                    assert_ne!(want, unfactored, "{what}: the factors changed nothing");
                } else {
                    unfactored.clone_from(&want);
                }

                // The replayed decode step: the same rotation fused into the ring cache.
                let mut g = Graph::new();
                let x_i = g.input(TensorDesc::new(vec![x.len()], DType::F32));
                let w_i = g.weight(TensorDesc::new(vec![hd], DType::F32));
                let ff_i = with_ff.then(|| g.weight(TensorDesc::new(vec![hd / 2], DType::F32)));
                let pos = g.input(TensorDesc::new(vec![1], DType::I32));
                let q = g.input(TensorDesc::new(vec![nh * hd], DType::F32));
                let q16 = g.internal(TensorDesc::new(vec![nh * hd], DType::F16));
                let k16 = g.internal(TensorDesc::new(vec![rs], DType::F16));
                let kc = g.input(TensorDesc::new(vec![cap_rows * rs], dt));
                let vc = g.input(TensorDesc::new(vec![cap_rows * rs], dt));
                let out = g.output(TensorDesc::new(vec![nh * hd], DType::F32));
                g.push(Op::QkNormRope {
                    x: x_i,
                    weight: w_i,
                    positions: pos,
                    dst: k16,
                    rows: 1,
                    n_head: nkv as u32,
                    head_dim: hd as u32,
                    rope_dim: hd as u32,
                    theta,
                    eps,
                    freq_factors: ff_i,
                    x_stride: x_stride as u32,
                    x_off: x_off as u32,
                    x_head_stride: x_head_stride as u32,
                });
                g.push(Op::WriteKv {
                    src: k16,
                    cache: kc,
                    rows: 1,
                    row_stride: rs as u32,
                    pos: pos_val as u32,
                    src_off: 0,
                    src_stride: 0,
                    bias: None,
                });
                g.push(Op::Rope {
                    x: q,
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
                g.push(Op::Attention {
                    q: q16,
                    k_cache: kc,
                    v_cache: vc,
                    dst: out,
                    rows: 1,
                    kv_len: cap_rows as u32,
                    n_head: nh as u32,
                    n_kv: nkv as u32,
                    head_dim: hd as u32,
                    scale: 1.0 / (hd as f32).sqrt(),
                    mask: AttnMask::SlidingWindow(2),
                    pos: pos_val as u32,
                    sinks: None,
                    key_bias: None,
                    comp: None,
                });
                assert!(decode_eligible(&be, &g), "{what}: not the record-once path");
                let b_kc = patterned();
                let b_vc = patterned();
                let b_out = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
                let mut bind = Bindings::new();
                bind.bind(x_i, b_x.as_ref())
                    .bind(w_i, b_w.as_ref())
                    .bind(pos, b_pos.as_ref())
                    .bind(q, b_q.as_ref())
                    .bind(kc, b_kc.as_ref())
                    .bind(vc, b_vc.as_ref())
                    .bind(out, b_out.as_ref());
                if let Some(f) = ff_i {
                    bind.bind(f, b_ff.as_ref());
                }
                let plan = be.compile(&g).unwrap();
                let (res, grids) =
                    crate::recorder::capture_test_grids(|| be.execute(plan.as_ref(), &bind));
                res.unwrap();
                let kernel = match (dt, with_ff) {
                    (DType::F16, false) => "qk_norm_rope_dyn_bda",
                    (DType::F16, true) => "qk_norm_rope_dyn_ff_bda",
                    (_, false) => "qk_norm_rope_q8_dyn_bda",
                    (_, true) => "qk_norm_rope_q8_dyn_ff_bda",
                };
                assert!(
                    grids.iter().any(|&(k, _)| k == kernel),
                    "{what}: {kernel} did not record: {grids:?}"
                );
                assert_eq!(read(&be, b_kc.as_ref(), bytes), want, "{what}");
            }
        }
    }
}

/// Fused MLA `mla_kv_norm_rope_write` matches the unfused rmsnorm + rope + store_f16 chain.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn fused_mla_kv_norm_rope_write_matches_unfused_chain() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (rows, kv_lora, qk_rope, key_len, cap_rows, theta, eps) =
        (2usize, 8usize, 4usize, 12usize, 8usize, 1e4f32, 1e-6f32);
    let (cache_pos, rope_pos) = (2usize, 2usize);
    let n = rows * key_len;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 11 + salt) % 23) as f32 - 11.0) * 0.06)
            .collect()
    };
    let x = synth(n, 1);
    let w: Vec<f32> = synth(kv_lora, 2).iter().map(|v| v + 1.05).collect();
    let ff: Vec<f32> = (0..qk_rope / 2).map(|p| 1.0 + p as f32 * 0.3).collect();
    let bx = upf32(&be, &x);
    let bw = upf32(&be, &w);
    let bff = upf32(&be, &ff);
    let rf = be.rope_freq_table(theta, qk_rope).unwrap();
    let mut src_kv = vec![0f32; rows * kv_lora];
    let mut src_pe = vec![0f32; rows * qk_rope];
    for r in 0..rows {
        for j in 0..kv_lora {
            src_kv[r * kv_lora + j] = x[r * key_len + j];
        }
        for j in 0..qk_rope {
            src_pe[r * qk_rope + j] = x[r * key_len + kv_lora + j];
        }
    }
    let b_kv = upf32(&be, &src_kv);
    let b_pe = upf32(&be, &src_pe);
    let kv_out = be
        .alloc(rows * kv_lora * 4, BufferUsage::Activations)
        .unwrap();
    let pe_out = be
        .alloc(rows * qk_rope * 4, BufferUsage::Activations)
        .unwrap();
    for ff_buf in [None, Some(bff.as_ref())] {
        let unfused = cache(&be, DType::F16, cap_rows * key_len);
        run(&be, |rec| {
            rec.rmsnorm(
                b_kv.as_ref(),
                bw.as_ref(),
                kv_out.as_ref(),
                rows,
                kv_lora,
                eps,
            );
            rec.rope(
                b_pe.as_ref(),
                pe_out.as_ref(),
                rows,
                1,
                qk_rope,
                qk_rope,
                theta,
                &*rf,
                rope_pos,
                ff_buf,
                false,
                false,
            );
            for r in 0..rows {
                rec.store_f16_off(
                    kv_out.as_ref(),
                    unfused.as_ref(),
                    kv_lora,
                    (cache_pos + r) * key_len,
                    r * kv_lora,
                );
                rec.store_f16_off(
                    pe_out.as_ref(),
                    unfused.as_ref(),
                    qk_rope,
                    (cache_pos + r) * key_len + kv_lora,
                    r * qk_rope,
                );
            }
        });
        let fused = cache(&be, DType::F16, cap_rows * key_len);
        run(&be, |rec| {
            rec.mla_kv_norm_rope_write(
                bx.as_ref(),
                bw.as_ref(),
                &*rf,
                ff_buf,
                fused.as_ref(),
                rows,
                key_len,
                kv_lora,
                qk_rope,
                cache_pos,
                rope_pos,
                eps,
            );
        });
        let bytes = cache_bytes(DType::F16, cap_rows * key_len);
        assert_eq!(
            read(&be, unfused.as_ref(), bytes),
            read(&be, fused.as_ref(), bytes),
            "fused MLA key row ff={}",
            ff_buf.is_some()
        );
    }
}

/// Fused indexer `indexer_kv_write` matches layernorm + NEOX rope + store_f16.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn fused_indexer_kv_write_matches_unfused_chain() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (rows, hd, rd, cap_rows, theta, eps) = (2usize, 8usize, 4usize, 8usize, 1e4f32, 1e-6f32);
    let (cache_pos, rope_pos) = (2usize, 2usize);
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let x = synth(rows * hd, 1);
    let w: Vec<f32> = synth(hd, 2).iter().map(|v| v + 1.05).collect();
    let b: Vec<f32> = synth(hd, 3).iter().map(|v| v * 0.1).collect();
    let ff: Vec<f32> = (0..rd / 2).map(|p| 1.0 + p as f32 * 0.25).collect();
    let bx = upf32(&be, &x);
    let bw = upf32(&be, &w);
    let bb = upf32(&be, &b);
    let bff = upf32(&be, &ff);
    let rf = be.rope_freq_table(theta, rd).unwrap();
    for ff_buf in [None, Some(bff.as_ref())] {
        let ln = be.alloc(rows * hd * 4, BufferUsage::Activations).unwrap();
        let mid = be.alloc(rows * hd * 4, BufferUsage::Activations).unwrap();
        let unfused = cache(&be, DType::F16, cap_rows * hd);
        run(&be, |rec| {
            rec.layernorm(
                bx.as_ref(),
                bw.as_ref(),
                bb.as_ref(),
                ln.as_ref(),
                rows,
                hd,
                eps,
            );
            rec.rope(
                ln.as_ref(),
                mid.as_ref(),
                rows,
                1,
                hd,
                rd,
                theta,
                &*rf,
                rope_pos,
                ff_buf,
                true,
                false,
            );
            rec.store_f16_off(mid.as_ref(), unfused.as_ref(), rows * hd, cache_pos * hd, 0);
        });
        let fused = cache(&be, DType::F16, cap_rows * hd);
        run(&be, |rec| {
            rec.indexer_kv_write(
                bx.as_ref(),
                bw.as_ref(),
                bb.as_ref(),
                &*rf,
                ff_buf,
                fused.as_ref(),
                rows,
                hd,
                rd,
                cache_pos,
                rope_pos,
                eps,
            );
        });
        let bytes = cache_bytes(DType::F16, cap_rows * hd);
        assert_eq!(
            read(&be, unfused.as_ref(), bytes),
            read(&be, fused.as_ref(), bytes),
            "fused indexer key row ff={}",
            ff_buf.is_some()
        );
    }
}

/// Fused `rope_gain` matches recorder `rope` + `mul_vec` bit-for-bit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn fused_rope_gain_matches_rope_plus_mul_vec() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (rows, nh, hd, rd, theta, pos_off) = (2usize, 3usize, 8usize, 4usize, 1e4f32, 3usize);
    let n = rows * nh * hd;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + salt) % 19) as f32 - 9.0) * 0.07)
            .collect()
    };
    let x = synth(n, 1);
    let gain: Vec<f32> = synth(hd, 2).iter().map(|v| v + 1.15).collect();
    let ff: Vec<f32> = (0..rd / 2).map(|p| 1.0 + p as f32 * 0.2).collect();
    let bx = upf32(&be, &x);
    let bg = upf32(&be, &gain);
    let bff = upf32(&be, &ff);
    let rf = be.rope_freq_table(theta, rd).unwrap();
    for ff_buf in [None, Some(bff.as_ref())] {
        let mid = be.alloc(n * 4, BufferUsage::Activations).unwrap();
        run(&be, |rec| {
            rec.rope(
                bx.as_ref(),
                mid.as_ref(),
                rows,
                nh,
                hd,
                rd,
                theta,
                &*rf,
                pos_off,
                ff_buf,
                true,
                false,
            );
            rec.mul_vec(mid.as_ref(), bg.as_ref(), mid.as_ref(), rows * nh, hd);
        });
        let dst = be.alloc(n * 4, BufferUsage::Activations).unwrap();
        run(&be, |rec| {
            rec.rope_gain(
                bx.as_ref(),
                &*rf,
                ff_buf,
                bg.as_ref(),
                dst.as_ref(),
                rows,
                nh,
                hd,
                rd,
                theta,
                pos_off,
            );
        });
        assert_eq!(
            read(&be, mid.as_ref(), n * 4),
            read(&be, dst.as_ref(), n * 4),
            "fused rope_gain ff={}",
            ff_buf.is_some()
        );
    }
}

/// Fused `lightning_indexer_mask` writes the same top-k indices and mask as the pair.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn fused_lightning_indexer_mask_matches_indexer_plus_mask() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (rows, kv_len, nh, hd, top_k, cap_rows) = (2usize, 5usize, 2usize, 8usize, 3usize, 8usize);
    let scale = 0.5f32;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 5 + salt) % 17) as f32 - 8.0) * 0.09)
            .collect()
    };
    let bq = upf32(&be, &synth(rows * nh * hd, 1));
    let bw = upf32(&be, &synth(rows * nh, 2));
    let mut kbytes = vec![0u8; cap_rows * hd * 2];
    for (i, c) in kbytes.chunks_mut(2).enumerate() {
        let v = 0.25 + (i % 9) as f32 * 0.125;
        c.copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
    }
    let bk = cache(&be, DType::F16, cap_rows * hd);
    be.upload(bk.as_ref(), &kbytes).unwrap();
    let scores_u = be
        .alloc(rows * kv_len * 4, BufferUsage::Activations)
        .unwrap();
    let topk_u = be
        .alloc(rows * top_k * 4, BufferUsage::Activations)
        .unwrap();
    let mask_u = be
        .alloc(rows * kv_len * 4, BufferUsage::Activations)
        .unwrap();
    run(&be, |rec| {
        rec.lightning_indexer(
            bq.as_ref(),
            bk.as_ref(),
            bw.as_ref(),
            scores_u.as_ref(),
            topk_u.as_ref(),
            rows as u32,
            kv_len as u32,
            nh as u32,
            hd as u32,
            top_k as u32,
            scale,
            4,
            1,
        );
        rec.topk_mask(
            topk_u.as_ref(),
            mask_u.as_ref(),
            rows as u32,
            kv_len as u32,
            top_k as u32,
            1,
            4,
            false,
        );
    });
    let scores_f = be
        .alloc(rows * kv_len * 4, BufferUsage::Activations)
        .unwrap();
    let topk_f = be
        .alloc(rows * top_k * 4, BufferUsage::Activations)
        .unwrap();
    let mask_f = be
        .alloc(rows * kv_len * 4, BufferUsage::Activations)
        .unwrap();
    run(&be, |rec| {
        rec.lightning_indexer_mask(
            bq.as_ref(),
            bk.as_ref(),
            bw.as_ref(),
            scores_f.as_ref(),
            topk_f.as_ref(),
            mask_f.as_ref(),
            rows as u32,
            kv_len as u32,
            nh as u32,
            hd as u32,
            top_k as u32,
            scale,
            4,
            1,
            kv_len as u32,
            1,
            4,
            false,
        );
    });
    assert_eq!(
        read(&be, topk_u.as_ref(), rows * top_k * 4),
        read(&be, topk_f.as_ref(), rows * top_k * 4),
        "fused indexer top-k indices"
    );
    assert_eq!(
        read(&be, mask_u.as_ref(), rows * kv_len * 4),
        read(&be, mask_f.as_ref(), rows * kv_len * 4),
        "fused indexer mask"
    );
}

pub(super) type GraphCase = (
    Graph,
    Vec<(TensorId, Vec<u8>, BufferUsage)>,
    Vec<(TensorId, BufferUsage, usize)>,
);

fn case_f32_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

fn case_f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
        .collect()
}

fn case_i32_bytes(v: &[i32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

fn synth_vals(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 7 + salt * 13) % 19) as f32 - 9.0) * 0.07)
        .collect()
}

fn run_graph_case(
    be: &VulkanBackend,
    g: &Graph,
    inputs: &[(TensorId, Vec<u8>, BufferUsage)],
    outputs: &[(TensorId, BufferUsage, usize)],
) -> Vec<Vec<u8>> {
    let plan = be.compile(g).unwrap();
    let mut all: Vec<(TensorId, Box<dyn Buffer>, usize)> = Vec::new();
    for (id, bytes, usage) in inputs {
        let b = be.alloc(bytes.len().max(4), *usage).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        all.push((*id, b, bytes.len()));
    }
    let out_start = all.len();
    for &(id, usage, len) in outputs {
        let b = be.alloc(len.max(4), usage).unwrap();
        be.upload(b.as_ref(), &vec![0u8; len.max(4)]).unwrap();
        all.push((id, b, len));
    }
    let mut bind = Bindings::new();
    for (id, b, _) in &all {
        bind.bind(*id, b.as_ref());
    }
    be.execute(plan.as_ref(), &bind).unwrap();
    all[out_start..]
        .iter()
        .map(|(_, b, len)| read(be, b.as_ref(), *len))
        .collect()
}

pub(super) fn mla_kv_case(unfused: bool) -> GraphCase {
    let (rows, kv_lora, qk_rope, key_len, cap_rows, theta, eps) =
        (2usize, 8usize, 4usize, 12usize, 8usize, 1e4f32, 1e-6f32);
    let mut g = Graph::new();
    let hn = g.input(TensorDesc::new(vec![rows * 8], DType::F32));
    let wlin = g.weight(TensorDesc::new(vec![key_len, 8], DType::F16));
    let linear_out = g.internal(TensorDesc::new(vec![rows * key_len], DType::F32));
    let kv_cmpr = g.internal(TensorDesc::new(vec![rows * kv_lora], DType::F32));
    let kv_rope = g.internal(TensorDesc::new(vec![rows * qk_rope], DType::F32));
    let w = g.weight(TensorDesc::new(vec![kv_lora], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let cache = g.input(TensorDesc::new(vec![cap_rows * key_len], DType::F16));
    let (kl, lo, ro, r) = (key_len as u32, kv_lora as u32, qk_rope as u32, rows as u32);
    g.push(Op::Linear {
        x: hn,
        weight: wlin,
        dst: linear_out,
        m: r,
        in_f: 8,
        out_f: kl,
        w_off: 0,
    });
    let c0_src = if unfused {
        let tmp = g.internal(TensorDesc::new(vec![rows * key_len], DType::F32));
        g.push(Op::Copy {
            src: linear_out,
            src_off: 0,
            dst: tmp,
            dst_off: 0,
            n: (rows * key_len) as u32,
        });
        tmp
    } else {
        linear_out
    };
    g.push(Op::CopyStrided {
        src: c0_src,
        src_off: 0,
        src_stride: kl,
        dst: kv_cmpr,
        dst_off: 0,
        dst_stride: lo,
        rows: r,
        n: lo,
    });
    g.push(Op::RmsNorm {
        x: kv_cmpr,
        weight: w,
        dst: kv_cmpr,
        rows: r,
        dim: lo,
        eps,
    });
    g.push(Op::CopyStrided {
        src: kv_cmpr,
        src_off: 0,
        src_stride: lo,
        dst: linear_out,
        dst_off: 0,
        dst_stride: kl,
        rows: r,
        n: lo,
    });
    g.push(Op::CopyStrided {
        src: linear_out,
        src_off: lo,
        src_stride: kl,
        dst: kv_rope,
        dst_off: 0,
        dst_stride: ro,
        rows: r,
        n: ro,
    });
    g.push(Op::Rope {
        x: kv_rope,
        positions: pos,
        dst: kv_rope,
        rows: r,
        n_head: 1,
        head_dim: ro,
        rope_dim: ro,
        theta,
        freq_factors: None,
        neox: false,
        backward: false,
        x_stride: 0,
        x_off: 0,
        bias: None,
    });
    g.push(Op::CopyStrided {
        src: kv_rope,
        src_off: 0,
        src_stride: ro,
        dst: linear_out,
        dst_off: lo,
        dst_stride: kl,
        rows: r,
        n: ro,
    });
    g.push(Op::WriteKv {
        src: linear_out,
        cache,
        rows: r,
        row_stride: kl,
        pos: 2,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    let inputs = vec![
        (
            hn,
            case_f32_bytes(&synth_vals(rows * 8, 1)),
            BufferUsage::Activations,
        ),
        (
            wlin,
            case_f16_bytes(&synth_vals(key_len * 8, 2)),
            BufferUsage::Weights,
        ),
        (
            w,
            case_f32_bytes(
                &synth_vals(kv_lora, 3)
                    .iter()
                    .map(|v| v + 1.05)
                    .collect::<Vec<_>>(),
            ),
            BufferUsage::Weights,
        ),
        (pos, case_i32_bytes(&[2, 3]), BufferUsage::Activations),
    ];
    (
        g,
        inputs,
        vec![(cache, BufferUsage::KvCache, cap_rows * key_len * 2)],
    )
}

pub(super) fn indexer_kv_case(unfused: bool) -> GraphCase {
    let (rows, hd, rd, cap_rows, theta, eps) = (2usize, 8usize, 4usize, 8usize, 1e4f32, 1e-6f32);
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![rows * hd], DType::F32));
    let ix_k = g.internal(TensorDesc::new(vec![rows * hd], DType::F32));
    let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let b = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let cache = g.input(TensorDesc::new(vec![cap_rows * hd], DType::F16));
    let (r, h, d) = (rows as u32, hd as u32, rd as u32);
    g.push(Op::Copy {
        src,
        src_off: 0,
        dst: ix_k,
        dst_off: 0,
        n: r * h,
    });
    g.push(Op::LayerNorm {
        x: ix_k,
        weight: w,
        bias: b,
        dst: ix_k,
        rows: r,
        dim: h,
        eps,
    });
    let rope_x = if unfused {
        let tmp = g.internal(TensorDesc::new(vec![rows * hd], DType::F32));
        g.push(Op::Copy {
            src: ix_k,
            src_off: 0,
            dst: tmp,
            dst_off: 0,
            n: r * h,
        });
        tmp
    } else {
        ix_k
    };
    g.push(Op::Rope {
        x: rope_x,
        positions: pos,
        dst: rope_x,
        rows: r,
        n_head: 1,
        head_dim: h,
        rope_dim: d,
        theta,
        freq_factors: None,
        neox: true,
        backward: false,
        x_stride: 0,
        x_off: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: rope_x,
        cache,
        rows: r,
        row_stride: h,
        pos: 2,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    let inputs = vec![
        (
            src,
            case_f32_bytes(&synth_vals(rows * hd, 1)),
            BufferUsage::Activations,
        ),
        (
            w,
            case_f32_bytes(
                &synth_vals(hd, 2)
                    .iter()
                    .map(|v| v + 1.0)
                    .collect::<Vec<_>>(),
            ),
            BufferUsage::Weights,
        ),
        (
            b,
            case_f32_bytes(
                &synth_vals(hd, 3)
                    .iter()
                    .map(|v| v * 0.1)
                    .collect::<Vec<_>>(),
            ),
            BufferUsage::Weights,
        ),
        (pos, case_i32_bytes(&[2, 3]), BufferUsage::Activations),
    ];
    (
        g,
        inputs,
        vec![(cache, BufferUsage::KvCache, cap_rows * hd * 2)],
    )
}

fn rope_gain_case(unfused: bool) -> GraphCase {
    let (rows, nh, hd, rd, theta) = (2usize, 3usize, 8usize, 4usize, 1e4f32);
    let n = rows * nh * hd;
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![n], DType::F32));
    let ix_q = g.internal(TensorDesc::new(vec![n], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let gain = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let out = g.output(TensorDesc::new(vec![n], DType::F32));
    g.push(Op::Copy {
        src,
        src_off: 0,
        dst: ix_q,
        dst_off: 0,
        n: n as u32,
    });
    g.push(Op::Rope {
        x: ix_q,
        positions: pos,
        dst: ix_q,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rd as u32,
        theta,
        freq_factors: None,
        neox: true,
        backward: false,
        x_stride: 0,
        x_off: 0,
        bias: None,
    });
    let mul_x = if unfused {
        let tmp = g.internal(TensorDesc::new(vec![n], DType::F32));
        g.push(Op::Copy {
            src: ix_q,
            src_off: 0,
            dst: tmp,
            dst_off: 0,
            n: n as u32,
        });
        tmp
    } else {
        ix_q
    };
    g.push(Op::MulVec {
        x: mul_x,
        vec: gain,
        dst: ix_q,
        rows: (rows * nh) as u32,
        n: hd as u32,
    });
    g.push(Op::Copy {
        src: ix_q,
        src_off: 0,
        dst: out,
        dst_off: 0,
        n: n as u32,
    });
    let inputs = vec![
        (
            src,
            case_f32_bytes(&synth_vals(n, 1)),
            BufferUsage::Activations,
        ),
        (pos, case_i32_bytes(&[2, 3]), BufferUsage::Activations),
        (
            gain,
            case_f32_bytes(
                &synth_vals(hd, 2)
                    .iter()
                    .map(|v| v + 1.2)
                    .collect::<Vec<_>>(),
            ),
            BufferUsage::Weights,
        ),
    ];
    (g, inputs, vec![(out, BufferUsage::Readback, n * 4)])
}

fn indexer_mask_case(unfused: bool) -> GraphCase {
    let (rows, kv_len, nh, hd, top_k, cap_rows) = (2usize, 6usize, 2usize, 8usize, 3usize, 8usize);
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows * nh * hd], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![cap_rows * hd], DType::F16));
    let weights = g.input(TensorDesc::new(vec![rows * nh], DType::F32));
    let topk = g.internal(TensorDesc::new(vec![rows * top_k], DType::I32));
    let mask = g.internal(TensorDesc::new(vec![rows * kv_len], DType::F32));
    let out = g.output(TensorDesc::new(vec![rows * kv_len], DType::F32));
    g.push(Op::LightningIndexer {
        q,
        k_cache,
        weights,
        dst: topk,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        top_k: top_k as u32,
        scale: 0.5,
        pos: 3,
        block_ratio: 1,
    });
    if unfused {
        let dummy = g.internal(TensorDesc::new(vec![rows * nh], DType::F32));
        g.push(Op::Copy {
            src: weights,
            src_off: 0,
            dst: dummy,
            dst_off: 0,
            n: (rows * nh) as u32,
        });
    }
    g.push(Op::TopkMask {
        idx: topk,
        dst: mask,
        rows: rows as u32,
        kv_len: kv_len as u32,
        top_k: top_k as u32,
        block_ratio: 1,
        pos: 0,
        select_tail: false,
    });
    g.push(Op::Copy {
        src: mask,
        src_off: 0,
        dst: out,
        dst_off: 0,
        n: (rows * kv_len) as u32,
    });
    let inputs = vec![
        (
            q,
            case_f32_bytes(&synth_vals(rows * nh * hd, 1)),
            BufferUsage::Activations,
        ),
        (
            k_cache,
            case_f16_bytes(
                &(0..cap_rows * hd)
                    .map(|i| 0.25 + (i % 9) as f32 * 0.125)
                    .collect::<Vec<_>>(),
            ),
            BufferUsage::KvCache,
        ),
        (
            weights,
            case_f32_bytes(&synth_vals(rows * nh, 2)),
            BufferUsage::Activations,
        ),
    ];
    (
        g,
        inputs,
        vec![(out, BufferUsage::Readback, rows * kv_len * 4)],
    )
}

/// The fused DeepSeek graph chains run through `execute_static` (planning, arena and lowering) to
/// the same bytes as the unfused graphs built by breaking each fusion's adjacency.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn fused_mla_indexer_graph_matches_unfused_path() {
    let Some(be_fused) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(
        std::sync::Arc::new(crate::test_config()),
    )) else {
        return;
    };
    let be_ref =
        VulkanBackend::new_with(std::sync::Arc::new(crate::test_config())).expect("the GPU opened");
    for (name, fused, unfused) in [
        ("mla_kv_norm_rope", mla_kv_case(false), mla_kv_case(true)),
        (
            "indexer_kv_write",
            indexer_kv_case(false),
            indexer_kv_case(true),
        ),
        ("rope_gain", rope_gain_case(false), rope_gain_case(true)),
        (
            "lightning_indexer_mask",
            indexer_mask_case(false),
            indexer_mask_case(true),
        ),
    ] {
        let (g_f, in_f, out_f) = fused;
        let (g_u, in_u, out_u) = unfused;
        let got_f = run_graph_case(&be_fused, &g_f, &in_f, &out_f);
        let got_u = run_graph_case(&be_ref, &g_u, &in_u, &out_u);
        assert_eq!(
            got_f, got_u,
            "fused {name} graph differs from the unfused graph"
        );
        assert!(
            got_f.iter().any(|bytes| bytes.iter().any(|&b| b != 0)),
            "fused {name} graph wrote only zeros"
        );
    }
    let fused_names = be_fused.built_kernel_names();
    for k in [
        "mla_kv_norm_rope_write",
        "indexer_kv_write",
        "rope_gain",
        "lightning_indexer_mask",
    ] {
        assert!(
            fused_names.contains(&k),
            "fused graphs did not build {k}: {fused_names:?}"
        );
    }
    let ref_names = be_ref.built_kernel_names();
    for k in [
        "mla_kv_norm_rope_write",
        "indexer_kv_write",
        "rope_gain",
        "lightning_indexer_mask",
    ] {
        assert!(
            !ref_names.contains(&k),
            "unfused graphs built {k}: {ref_names:?}"
        );
    }
}
