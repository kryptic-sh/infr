//! Sliding-window ring KV cache (`Capabilities::kv_swa_ring`) parity tests: prefill across the
//! ring wrap boundary, multi-step decode wrapping past `cap_rows`, fused `Rope`/`QkNormRope` +
//! `WriteKv` ring writes, and record-once `_dyn` decode replay on an SWA ring cache.

use super::*;
use infr_core::budget::kv_fmt_bytes;

fn swa_ring_prefill_and_decode_for_dtype(dtype: DType, tol: f32) {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let cap_rows = 16usize;
    let window = 8usize;
    let rs = nkv * hd;
    let kv_bytes = kv_fmt_bytes(dtype, cap_rows * rs);

    // Persistent KV caches on both CPU and Metal across prefill + decode steps.
    let mut cpu_k = vec![0u8; kv_bytes];
    let mut cpu_v = vec![0u8; kv_bytes];
    let mtl_k = be.alloc(kv_bytes, BufferUsage::Activations).unwrap();
    let mtl_v = be.alloc(kv_bytes, BufferUsage::Activations).unwrap();
    be.upload(mtl_k.as_ref(), &cpu_k).unwrap();
    be.upload(mtl_v.as_ref(), &cpu_v).unwrap();

    // Steps:
    //   1. Prefill chunk 1: 10 rows at pos 0 (fills ring rows 0..10).
    //   2. Prefill chunk 2: 10 rows at pos 10 (wraps ring rows 10..16, 0..4).
    //   3. Single-row decode at pos 20..28 (wraps past cap_rows again).
    let steps: Vec<(usize, usize)> = [(0usize, 10usize), (10, 10)]
        .into_iter()
        .chain((20..28).map(|p| (p, 1)))
        .collect();

    for (step_idx, (pos, rows)) in steps.into_iter().enumerate() {
        let seed = 9000 + step_idx as u64 * 17;
        let q_vals = rand_f32(rows * nh * hd, seed);
        let k_vals = rand_f32(rows * rs, seed + 1);
        let v_vals = rand_f32(rows * rs, seed + 2);
        let kv_len = pos + rows;

        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let k_in = g.input(TensorDesc::new(vec![rows, rs], DType::F32));
        let v_in = g.input(TensorDesc::new(vec![rows, rs], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], dtype));
        let v_cache = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], dtype));
        let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::WriteKv {
            src: k_in,
            cache: k_cache,
            rows: rows as u32,
            row_stride: rs as u32,
            pos: pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: v_in,
            cache: v_cache,
            rows: rows as u32,
            row_stride: rs as u32,
            pos: pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Attention {
            q,
            k_cache,
            v_cache,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::SlidingWindow(window),
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });

        // CPU reference step (updating cpu_k / cpu_v in place).
        let cpu_plan = cpu.compile(&g).unwrap();
        let cb_q = cpu
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let cb_ki = cpu.alloc(rows * rs * 4, BufferUsage::Activations).unwrap();
        let cb_vi = cpu.alloc(rows * rs * 4, BufferUsage::Activations).unwrap();
        let cb_kc = cpu.alloc(kv_bytes, BufferUsage::Activations).unwrap();
        let cb_vc = cpu.alloc(kv_bytes, BufferUsage::Activations).unwrap();
        let cb_dst = cpu
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        cpu.upload(cb_q.as_ref(), &f32_bytes(&q_vals)).unwrap();
        cpu.upload(cb_ki.as_ref(), &f32_bytes(&k_vals)).unwrap();
        cpu.upload(cb_vi.as_ref(), &f32_bytes(&v_vals)).unwrap();
        cpu.upload(cb_kc.as_ref(), &cpu_k).unwrap();
        cpu.upload(cb_vc.as_ref(), &cpu_v).unwrap();
        let mut cbinds = Bindings::new();
        cbinds.bind(q, cb_q.as_ref());
        cbinds.bind(k_in, cb_ki.as_ref());
        cbinds.bind(v_in, cb_vi.as_ref());
        cbinds.bind(k_cache, cb_kc.as_ref());
        cbinds.bind(v_cache, cb_vc.as_ref());
        cbinds.bind(dst, cb_dst.as_ref());
        cpu.execute(cpu_plan.as_ref(), &cbinds).unwrap();
        cpu.sync().unwrap();
        cpu.download(cb_kc.as_ref(), &mut cpu_k).unwrap();
        cpu.download(cb_vc.as_ref(), &mut cpu_v).unwrap();
        let mut ref_bytes = vec![0u8; rows * nh * hd * 4];
        cpu.download(cb_dst.as_ref(), &mut ref_bytes).unwrap();
        let expected = bytemuck::cast_slice::<u8, f32>(&ref_bytes).to_vec();

        // Metal step (updating mtl_k / mtl_v in place).
        let mtl_plan = be.compile(&g).unwrap();
        let mb_q = be
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let mb_ki = be.alloc(rows * rs * 4, BufferUsage::Activations).unwrap();
        let mb_vi = be.alloc(rows * rs * 4, BufferUsage::Activations).unwrap();
        let mb_dst = be
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        be.upload(mb_q.as_ref(), &f32_bytes(&q_vals)).unwrap();
        be.upload(mb_ki.as_ref(), &f32_bytes(&k_vals)).unwrap();
        be.upload(mb_vi.as_ref(), &f32_bytes(&v_vals)).unwrap();
        let mut mbinds = Bindings::new();
        mbinds.bind(q, mb_q.as_ref());
        mbinds.bind(k_in, mb_ki.as_ref());
        mbinds.bind(v_in, mb_vi.as_ref());
        mbinds.bind(k_cache, mtl_k.as_ref());
        mbinds.bind(v_cache, mtl_v.as_ref());
        mbinds.bind(dst, mb_dst.as_ref());
        be.execute(mtl_plan.as_ref(), &mbinds).unwrap();
        be.sync().unwrap();
        let mut got_bytes = vec![0u8; rows * nh * hd * 4];
        be.download(mb_dst.as_ref(), &mut got_bytes).unwrap();
        let got = bytemuck::cast_slice::<u8, f32>(&got_bytes).to_vec();

        assert_close(
            &expected,
            &got,
            tol,
            &format!("SWA ring {dtype:?} step {step_idx} (pos={pos}, rows={rows})"),
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn swa_ring_prefill_and_decode_wrap_around_f16_matches_cpu() {
    swa_ring_prefill_and_decode_for_dtype(DType::F16, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn swa_ring_prefill_and_decode_wrap_around_q8_matches_cpu() {
    swa_ring_prefill_and_decode_for_dtype(DType::Q8_0, 1e-2);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn swa_ring_prefill_and_decode_wrap_around_f32_matches_cpu() {
    swa_ring_prefill_and_decode_for_dtype(DType::F32, 1e-4);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn swa_ring_fused_rope_kv_write_wrap_around_matches_cpu() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let cap_rows = 16usize;
    let window = 8usize;
    let rs = nkv * hd;
    let kv_bytes = cap_rows * rs * 2;

    let mut cpu_k = vec![0u8; kv_bytes];
    let mut cpu_v = vec![0u8; kv_bytes];
    let mtl_k = be.alloc(kv_bytes, BufferUsage::Activations).unwrap();
    let mtl_v = be.alloc(kv_bytes, BufferUsage::Activations).unwrap();
    be.upload(mtl_k.as_ref(), &cpu_k).unwrap();
    be.upload(mtl_v.as_ref(), &cpu_v).unwrap();

    // Exercise fused Rope -> WriteKv (f16) and QkNormRope -> WriteKv (f16) across pos 0..24.
    for pos in 0..24usize {
        let seed = 9500 + pos as u64 * 13;
        let q_raw = rand_f32(nh * hd, seed);
        let k_raw = rand_f32(rs, seed + 1);
        let v_raw = rand_f32(rs, seed + 2);
        let norm_w = rand_f32(hd, 9499);
        let use_qknorm = pos % 2 == 1;

        let mut g = Graph::new();
        let q_in = g.input(TensorDesc::new(vec![1, nh, hd], DType::F32));
        let k_in = g.input(TensorDesc::new(vec![1, nkv, hd], DType::F32));
        let v_in = g.input(TensorDesc::new(vec![1, rs], DType::F32));
        let positions = g.input(TensorDesc::new(vec![1], DType::I32));
        let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
        let q_rot = g.internal(TensorDesc::new(vec![1, nh, hd], DType::F32));
        let k_rot = g.internal(TensorDesc::new(vec![1, nkv, hd], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let v_cache = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![1, nh, hd], DType::F32));

        if use_qknorm {
            g.push(Op::QkNormRope {
                x: q_in,
                weight: w,
                positions,
                dst: q_rot,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e4,
                eps: 1e-6,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            g.push(Op::QkNormRope {
                x: k_in,
                weight: w,
                positions,
                dst: k_rot,
                rows: 1,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e4,
                eps: 1e-6,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
        } else {
            g.push(Op::Rope {
                x: q_in,
                positions,
                dst: q_rot,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e4,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                bias: None,
                neox: false,
                backward: false,
            });
            g.push(Op::Rope {
                x: k_in,
                positions,
                dst: k_rot,
                rows: 1,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e4,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                bias: None,
                neox: false,
                backward: false,
            });
        }
        g.push(Op::WriteKv {
            src: k_rot,
            cache: k_cache,
            rows: 1,
            row_stride: rs as u32,
            pos: pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: v_in,
            cache: v_cache,
            rows: 1,
            row_stride: rs as u32,
            pos: pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Attention {
            q: q_rot,
            k_cache,
            v_cache,
            dst,
            rows: 1,
            kv_len: (pos + 1) as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::SlidingWindow(window),
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });

        // CPU step.
        let cpu_plan = cpu.compile(&g).unwrap();
        let cb_q = cpu.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
        let cb_k = cpu.alloc(rs * 4, BufferUsage::Activations).unwrap();
        let cb_v = cpu.alloc(rs * 4, BufferUsage::Activations).unwrap();
        let cb_p = cpu.alloc(4, BufferUsage::Activations).unwrap();
        let cb_w = cpu.alloc(hd * 4, BufferUsage::Weights).unwrap();
        let cb_kc = cpu.alloc(kv_bytes, BufferUsage::Activations).unwrap();
        let cb_vc = cpu.alloc(kv_bytes, BufferUsage::Activations).unwrap();
        let cb_dst = cpu.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
        cpu.upload(cb_q.as_ref(), &f32_bytes(&q_raw)).unwrap();
        cpu.upload(cb_k.as_ref(), &f32_bytes(&k_raw)).unwrap();
        cpu.upload(cb_v.as_ref(), &f32_bytes(&v_raw)).unwrap();
        cpu.upload(cb_p.as_ref(), &i32_bytes(&[pos as i32]))
            .unwrap();
        cpu.upload(cb_w.as_ref(), &f32_bytes(&norm_w)).unwrap();
        cpu.upload(cb_kc.as_ref(), &cpu_k).unwrap();
        cpu.upload(cb_vc.as_ref(), &cpu_v).unwrap();
        let mut cbinds = Bindings::new();
        cbinds.bind(q_in, cb_q.as_ref());
        cbinds.bind(k_in, cb_k.as_ref());
        cbinds.bind(v_in, cb_v.as_ref());
        cbinds.bind(positions, cb_p.as_ref());
        cbinds.bind(w, cb_w.as_ref());
        cbinds.bind(k_cache, cb_kc.as_ref());
        cbinds.bind(v_cache, cb_vc.as_ref());
        cbinds.bind(dst, cb_dst.as_ref());
        cpu.execute(cpu_plan.as_ref(), &cbinds).unwrap();
        cpu.sync().unwrap();
        cpu.download(cb_kc.as_ref(), &mut cpu_k).unwrap();
        cpu.download(cb_vc.as_ref(), &mut cpu_v).unwrap();
        let mut ref_bytes = vec![0u8; nh * hd * 4];
        cpu.download(cb_dst.as_ref(), &mut ref_bytes).unwrap();
        let expected = bytemuck::cast_slice::<u8, f32>(&ref_bytes).to_vec();

        // Metal step.
        let mtl_plan = be.compile(&g).unwrap();
        let mb_q = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
        let mb_k = be.alloc(rs * 4, BufferUsage::Activations).unwrap();
        let mb_v = be.alloc(rs * 4, BufferUsage::Activations).unwrap();
        let mb_p = be.alloc(4, BufferUsage::Activations).unwrap();
        let mb_w = be.alloc(hd * 4, BufferUsage::Weights).unwrap();
        let mb_dst = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
        be.upload(mb_q.as_ref(), &f32_bytes(&q_raw)).unwrap();
        be.upload(mb_k.as_ref(), &f32_bytes(&k_raw)).unwrap();
        be.upload(mb_v.as_ref(), &f32_bytes(&v_raw)).unwrap();
        be.upload(mb_p.as_ref(), &i32_bytes(&[pos as i32])).unwrap();
        be.upload(mb_w.as_ref(), &f32_bytes(&norm_w)).unwrap();
        let mut mbinds = Bindings::new();
        mbinds.bind(q_in, mb_q.as_ref());
        mbinds.bind(k_in, mb_k.as_ref());
        mbinds.bind(v_in, mb_v.as_ref());
        mbinds.bind(positions, mb_p.as_ref());
        mbinds.bind(w, mb_w.as_ref());
        mbinds.bind(k_cache, mtl_k.as_ref());
        mbinds.bind(v_cache, mtl_v.as_ref());
        mbinds.bind(dst, mb_dst.as_ref());
        be.execute(mtl_plan.as_ref(), &mbinds).unwrap();
        be.sync().unwrap();
        let mut got_bytes = vec![0u8; nh * hd * 4];
        be.download(mb_dst.as_ref(), &mut got_bytes).unwrap();
        let got = bytemuck::cast_slice::<u8, f32>(&got_bytes).to_vec();

        assert_close(
            &expected,
            &got,
            1e-3,
            &format!("SWA ring fused Rope/QkNormRope pos={pos}"),
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn swa_ring_decode_tape_dyn_replay_wraps_past_cap_rows() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    // head_dim = 256 uses NSG=16 (512 threads), which fits within paravirtual CI caps too.
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let cap_rows = 16usize;
    let window = 8usize;
    let rs = nkv * hd;
    let kv_bytes = cap_rows * rs * 2;

    let build = |pos: u32| {
        let mut g = Graph::new();
        let q_in = g.input(TensorDesc::new(vec![1, nh, hd], DType::F32));
        let k_in = g.input(TensorDesc::new(vec![1, nkv, hd], DType::F32));
        let v_in = g.input(TensorDesc::new(vec![1, rs], DType::F32));
        let positions = g.input(TensorDesc::new(vec![1], DType::I32));
        let q_rot = g.internal(TensorDesc::new(vec![1, nh, hd], DType::F32));
        let k_rot = g.internal(TensorDesc::new(vec![1, nkv, hd], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let v_cache = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![1, nh, hd], DType::F32));
        g.push(Op::Rope {
            x: q_in,
            positions,
            dst: q_rot,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            bias: None,
            neox: false,
            backward: false,
        });
        g.push(Op::Rope {
            x: k_in,
            positions,
            dst: k_rot,
            rows: 1,
            n_head: nkv as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            bias: None,
            neox: false,
            backward: false,
        });
        g.push(Op::WriteKv {
            src: k_rot,
            cache: k_cache,
            rows: 1,
            row_stride: rs as u32,
            pos,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: v_in,
            cache: v_cache,
            rows: 1,
            row_stride: rs as u32,
            pos,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Attention {
            q: q_rot,
            k_cache,
            v_cache,
            dst,
            rows: 1,
            kv_len: pos + 1,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::SlidingWindow(window),
            pos,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        (g, q_in, k_in, v_in, positions, k_cache, v_cache, dst)
    };

    let (g_rec, q_in, k_in, v_in, positions, k_cache, v_cache, dst) = build(0);
    let plan = be.compile(&g_rec).unwrap();
    let mb_q = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    let mb_k = be.alloc(rs * 4, BufferUsage::Activations).unwrap();
    let mb_v = be.alloc(rs * 4, BufferUsage::Activations).unwrap();
    let mb_p = be.alloc(4, BufferUsage::Activations).unwrap();
    let mb_kc = be.alloc(kv_bytes, BufferUsage::Activations).unwrap();
    let mb_vc = be.alloc(kv_bytes, BufferUsage::Activations).unwrap();
    let mb_dst = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    let mut mbinds = Bindings::new();
    mbinds.bind(q_in, mb_q.as_ref());
    mbinds.bind(k_in, mb_k.as_ref());
    mbinds.bind(v_in, mb_v.as_ref());
    mbinds.bind(positions, mb_p.as_ref());
    mbinds.bind(k_cache, mb_kc.as_ref());
    mbinds.bind(v_cache, mb_vc.as_ref());
    mbinds.bind(dst, mb_dst.as_ref());

    let mut cpu_k = vec![0u8; kv_bytes];
    let mut cpu_v = vec![0u8; kv_bytes];

    be.observe_dispatches(true);
    for pos in 0..26u32 {
        let seed = 9800 + pos as u64 * 19;
        let qv = rand_f32(nh * hd, seed);
        let kv = rand_f32(rs, seed + 1);
        let vv = rand_f32(rs, seed + 2);

        be.upload(mb_q.as_ref(), &f32_bytes(&qv)).unwrap();
        be.upload(mb_k.as_ref(), &f32_bytes(&kv)).unwrap();
        be.upload(mb_v.as_ref(), &f32_bytes(&vv)).unwrap();
        be.upload(mb_p.as_ref(), &i32_bytes(&[pos as i32])).unwrap();
        be.execute(plan.as_ref(), &mbinds).unwrap();
        be.sync().unwrap();

        if pos == 0 {
            be.assert_kernel_dispatched("rope_f32_dyn");
            be.assert_kernel_dispatched("writekv_dyn_f16");
            be.assert_kernel_dispatched("attnvec_dyn_f16kv_hd256");
        } else if pos == 20 {
            be.assert_kernel_replayed("rope_f32_dyn");
            be.assert_kernel_replayed("writekv_dyn_f16");
            be.assert_kernel_replayed("attnvec_dyn_f16kv_hd256");
        }

        let mut got_bytes = vec![0u8; nh * hd * 4];
        be.download(mb_dst.as_ref(), &mut got_bytes).unwrap();
        let got = bytemuck::cast_slice::<u8, f32>(&got_bytes).to_vec();

        // CPU reference step.
        let (g_ref, cq, ck, cv, cp, ckc, cvc, cdst) = build(pos);
        let cplan = cpu.compile(&g_ref).unwrap();
        let cb_q = cpu.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
        let cb_k = cpu.alloc(rs * 4, BufferUsage::Activations).unwrap();
        let cb_v = cpu.alloc(rs * 4, BufferUsage::Activations).unwrap();
        let cb_p = cpu.alloc(4, BufferUsage::Activations).unwrap();
        let cb_kc = cpu.alloc(kv_bytes, BufferUsage::Activations).unwrap();
        let cb_vc = cpu.alloc(kv_bytes, BufferUsage::Activations).unwrap();
        let cb_dst = cpu.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
        cpu.upload(cb_q.as_ref(), &f32_bytes(&qv)).unwrap();
        cpu.upload(cb_k.as_ref(), &f32_bytes(&kv)).unwrap();
        cpu.upload(cb_v.as_ref(), &f32_bytes(&vv)).unwrap();
        cpu.upload(cb_p.as_ref(), &i32_bytes(&[pos as i32]))
            .unwrap();
        cpu.upload(cb_kc.as_ref(), &cpu_k).unwrap();
        cpu.upload(cb_vc.as_ref(), &cpu_v).unwrap();
        let mut cbinds = Bindings::new();
        cbinds.bind(cq, cb_q.as_ref());
        cbinds.bind(ck, cb_k.as_ref());
        cbinds.bind(cv, cb_v.as_ref());
        cbinds.bind(cp, cb_p.as_ref());
        cbinds.bind(ckc, cb_kc.as_ref());
        cbinds.bind(cvc, cb_vc.as_ref());
        cbinds.bind(cdst, cb_dst.as_ref());
        cpu.execute(cplan.as_ref(), &cbinds).unwrap();
        cpu.sync().unwrap();
        cpu.download(cb_kc.as_ref(), &mut cpu_k).unwrap();
        cpu.download(cb_vc.as_ref(), &mut cpu_v).unwrap();
        let mut ref_bytes = vec![0u8; nh * hd * 4];
        cpu.download(cb_dst.as_ref(), &mut ref_bytes).unwrap();
        let expected = bytemuck::cast_slice::<u8, f32>(&ref_bytes).to_vec();

        assert_close(
            &expected,
            &got,
            1e-3,
            &format!("SWA ring _dyn replay pos={pos}"),
        );
    }
    be.observe_dispatches(false);
}
