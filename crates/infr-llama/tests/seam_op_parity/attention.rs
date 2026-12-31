//! Attention: KV writes, sinks, key bias, one cache as K and V, the compressed segment.

use super::*;

/// FULL qwen35 attention core in ONE graph/command buffer: QkNormRope(K)→WriteKv (fused peephole,
/// f16 cache write at rows>1) + WriteKv(V) + Attention — all reading/writing the SAME kc/vc cache
/// buffers within a single execute. This is what the seam does but the isolated chain in
/// `norm_rope.rs` does NOT: it tests (a) the fused K-QkNormRope→cache write at rows>1 and (b) the
/// WriteKv→Attention read-after-write ordering inside one command buffer. If THIS diverges, the bug
/// is the in-buffer KV write→read handshake (barrier) or the fused K path at batched rows.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn qwen35_attention_reads_the_kv_rows_its_own_graph_writes() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nh, nkv, hd, rope_dim) = (15usize, 4usize, 2usize, 256usize, 64usize);
    let kv_len = rows;
    let mut g = Graph::new();
    let qx = g.input(f32d(rows * nh * hd));
    let kx = g.input(f32d(rows * nkv * hd));
    let vx = g.input(f32d(rows * nkv * hd));
    let qw = g.weight(f32d(hd));
    let kw = g.weight(f32d(hd));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let qa = g.internal(f32d(rows * nh * hd));
    // K-norm output is an F16 scratch → the Vulkan peephole fuses QkNormRope+WriteKv into a direct
    // cache write. (An F32 `ka` here reproduces the seam bug: f16 written into f32, then store_f16
    // reads it as f32 → garbage cache.)
    let ka = g.internal(TensorDesc::new(vec![rows * nkv * hd], DType::F16));
    let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
    let dst = g.output(f32d(rows * nh * hd));
    let qknr = |x, weight, dst, n_head| Op::QkNormRope {
        x,
        weight,
        positions: pos,
        dst,
        rows: rows as u32,
        n_head,
        head_dim: hd as u32,
        rope_dim: rope_dim as u32,
        theta: 1e7,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    };
    g.push(qknr(qx, qw, qa, nh as u32));
    g.push(qknr(kx, kw, ka, nkv as u32)); // fused with the next WriteKv by the peephole
    g.push(Op::WriteKv {
        src: ka,
        cache: kc,
        rows: rows as u32,
        row_stride: (nkv * hd) as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: vx,
        cache: vc,
        rows: rows as u32,
        row_stride: (nkv * hd) as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::Attention {
        q: qa,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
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
    let qi = synth(rows * nh * hd, 4);
    let ki = synth(rows * nkv * hd, 8);
    let vi = synth(rows * nkv * hd, 9);
    let qwi = synth(hd, 5).iter().map(|v| v + 1.0).collect::<Vec<_>>();
    let kwi = synth(hd, 6).iter().map(|v| v + 1.0).collect::<Vec<_>>();
    let posv: Vec<i32> = (0..rows as i32).collect();
    let out_len = rows * nh * hd;
    let cache_bytes = kv_len * nkv * hd * 2;
    let runner = |be: &dyn Backend| -> Vec<f32> {
        let plan = be.compile(&g).unwrap();
        let up = |data: &[f32], usage| {
            let b = be.alloc(data.len() * 4, usage).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(data)).unwrap();
            b
        };
        let qb = up(&qi, BufferUsage::Activations);
        let kb = up(&ki, BufferUsage::Activations);
        let vb = up(&vi, BufferUsage::Activations);
        let qwb = up(&qwi, BufferUsage::Weights);
        let kwb = up(&kwi, BufferUsage::Weights);
        let pbuf = be.alloc(posv.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(pbuf.as_ref(), bytemuck::cast_slice(&posv))
            .unwrap();
        let kcb = be.alloc(cache_bytes, BufferUsage::Activations).unwrap(); // zeroed
        let vcb = be.alloc(cache_bytes, BufferUsage::Activations).unwrap();
        let ob = be.alloc(out_len * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(qx, qb.as_ref());
        b.bind(kx, kb.as_ref());
        b.bind(vx, vb.as_ref());
        b.bind(qw, qwb.as_ref());
        b.bind(kw, kwb.as_ref());
        b.bind(pos, pbuf.as_ref());
        b.bind(kc, kcb.as_ref());
        b.bind(vc, vcb.as_ref());
        b.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).unwrap();
        let mut o = vec![0f32; out_len];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .unwrap();
        o
    };
    let c = runner(&cpu);
    let v = runner(&vk);
    let nan = v.iter().any(|x| x.is_nan());
    println!(
        "qwen35 attn-core(WriteKv) max_err={:e} vulkan_nan={nan}",
        maxerr(&c, &v)
    );
    assert!(
        !nan && maxerr(&c, &v) < 5e-2,
        "qwen35 attn core (WriteKv) diverges"
    );
}

/// CPU reference parity for encoder attention masks: [`AttnMask::BidirectionalSwa`] (ModernBERT
/// local SWA, `|j - i| <= w / 2`) and [`AttnMask::BidirectionalAlibi`] (JinaBERT v2 bidirectional
/// ALiBi, non-power-of-two head count `nh = 6` exercising both `m0` and `m1` head slopes).
#[test]
fn attention_symmetric_window_and_bidirectional_alibi_cpu_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nh, nkv, hd) = (6usize, 6usize, 2usize, 8usize);
    let kv_len = rows;
    let scale = 1.0 / (hd as f32).sqrt();
    let q_data = synth(rows * nh * hd, 41);
    let k_data = synth(kv_len * nkv * hd, 42);
    let v_data = synth(kv_len * nkv * hd, 43);

    let run_mask = |mask: AttnMask| -> Vec<f32> {
        let mut g = Graph::new();
        let q = g.input(f32d(rows * nh * hd));
        let kc = g.input(f32d(kv_len * nkv * hd));
        let vc = g.input(f32d(kv_len * nkv * hd));
        let dst = g.output(f32d(rows * nh * hd));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        run(
            &cpu,
            &g,
            &[(q, &q_data), (kc, &k_data), (vc, &v_data)],
            &[],
            dst,
            rows * nh * hd,
        )
    };

    // 1. BidirectionalSwa(2): query i attends j iff |j - i| <= 1.
    let got_swa = run_mask(AttnMask::BidirectionalSwa(2));
    let group = nh / nkv;
    let mut want_swa = vec![0.0f32; rows * nh * hd];
    for i in 0..rows {
        let lo = i.saturating_sub(1);
        let hi = (i + 2).min(kv_len);
        for h in 0..nh {
            let kvh = h / group;
            let qb = (i * nh + h) * hd;
            let sc: Vec<f64> = (lo..hi)
                .map(|j| {
                    let kb = (j * nkv + kvh) * hd;
                    (0..hd)
                        .map(|d| q_data[qb + d] as f64 * k_data[kb + d] as f64)
                        .sum::<f64>()
                        * scale as f64
                })
                .collect();
            let m = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let l: f64 = sc.iter().map(|&s| (s - m).exp()).sum();
            for (idx, &s) in sc.iter().enumerate() {
                let j = lo + idx;
                let p = (s - m).exp() / l;
                let vb = (j * nkv + kvh) * hd;
                for d in 0..hd {
                    want_swa[qb + d] += (p * v_data[vb + d] as f64) as f32;
                }
            }
        }
    }
    assert!(maxerr(&got_swa, &want_swa) < 1e-5);

    // 2. BidirectionalAlibi(max_bias = 8.0) with nh = 6 (n_head_log2 = 4).
    let max_bias = 8.0f32;
    let got_alibi = run_mask(AttnMask::BidirectionalAlibi {
        max_bias_bits: max_bias.to_bits(),
    });
    let n_head_log2 = 4.0f64;
    let m0 = 2.0f64.powf(-max_bias as f64 / n_head_log2);
    let m1 = 2.0f64.powf(-(max_bias as f64 * 0.5) / n_head_log2);
    let mut want_alibi = vec![0.0f32; rows * nh * hd];
    for i in 0..rows {
        for h in 0..nh {
            let kvh = h / group;
            let slope = if h < 4 {
                m0.powi((h + 1) as i32)
            } else {
                m1.powi((2 * (h - 4) + 1) as i32)
            };
            let qb = (i * nh + h) * hd;
            let sc: Vec<f64> = (0..kv_len)
                .map(|j| {
                    let kb = (j * nkv + kvh) * hd;
                    let dot = (0..hd)
                        .map(|d| q_data[qb + d] as f64 * k_data[kb + d] as f64)
                        .sum::<f64>()
                        * scale as f64;
                    dot - slope * (i.abs_diff(j) as f64)
                })
                .collect();
            let m = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let l: f64 = sc.iter().map(|&s| (s - m).exp()).sum();
            for (j, &s) in sc.iter().enumerate() {
                let p = (s - m).exp() / l;
                let vb = (j * nkv + kvh) * hd;
                for d in 0..hd {
                    want_alibi[qb + d] += (p * v_data[vb + d] as f64) as f32;
                }
            }
        }
    }
    assert!(maxerr(&got_alibi, &want_alibi) < 1e-5);

    // 3. BidirectionalLeftWindow(3): query at abs = pos + i attends j in [abs + 1 - 3, kv_len).
    let got_left = run_mask(AttnMask::BidirectionalLeftWindow(3));
    let mut want_left = vec![0.0f32; rows * nh * hd];
    for i in 0..rows {
        let lo = (i + 1).saturating_sub(3);
        let hi = kv_len;
        for h in 0..nh {
            let kvh = h / group;
            let qb = (i * nh + h) * hd;
            let sc: Vec<f64> = (lo..hi)
                .map(|j| {
                    let kb = (j * nkv + kvh) * hd;
                    (0..hd)
                        .map(|d| q_data[qb + d] as f64 * k_data[kb + d] as f64)
                        .sum::<f64>()
                        * scale as f64
                })
                .collect();
            let m = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let l: f64 = sc.iter().map(|&s| (s - m).exp()).sum();
            for (idx, &s) in sc.iter().enumerate() {
                let j = lo + idx;
                let p = (s - m).exp() / l;
                let vb = (j * nkv + kvh) * hd;
                for d in 0..hd {
                    want_left[qb + d] += (p * v_data[vb + d] as f64) as f32;
                }
            }
        }
    }
    assert!(maxerr(&got_left, &want_left) < 1e-5);
}

// ── Op::Attention sinks (deepseek4's attn_sinks) ─────────────────────────────────────────────

/// Hand-written softmax attention with per-head SINKS, in f64, from
/// `ggml_compute_forward_soft_max_f32`'s `src2` handling (llama.cpp `ggml/src/ggml-cpu/ops.cpp`):
///
/// ```text
/// m = max_j(score[j]);  if sinks: m = max(m, sink[h])
/// l = Σ_j exp(score[j] - m);  if sinks: l += exp(sink[h] - m)
/// out = Σ_j (exp(score[j] - m) / l) * V[j]
/// ```
///
/// `sink` is `None` for the plain softmax, `Some((s, extra_value))` otherwise: `extra_value` is the
/// deliberate WRONG variant — the sink also contributing a value row (`Σ` gains `exp(sink-m)/l *
/// V[extra]`), which is what "attention sinks" means in the register-token reading and is a
/// different function from the one llama.cpp implements. The correct call passes `None` for it.
#[expect(
    clippy::too_many_arguments,
    reason = "a host reference takes the op's inputs and shape one by one"
)]
fn attention_sinks_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    kv_len: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    scale: f32,
    pos: usize,
    sink: Option<(&[f32], Option<usize>)>,
) -> Vec<f32> {
    let group = n_head / n_kv;
    let mut out = vec![0f32; rows * n_head * hd];
    for ti in 0..rows {
        for h in 0..n_head {
            let kvh = h / group;
            let qb = (ti * n_head + h) * hd;
            let hi = (pos + ti + 1).min(kv_len);
            let sc: Vec<f64> = (0..hi)
                .map(|j| {
                    let kb = (j * n_kv + kvh) * hd;
                    (0..hd)
                        .map(|d| q[qb + d] as f64 * k[kb + d] as f64)
                        .sum::<f64>()
                        * scale as f64
                })
                .collect();
            let mut m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            if let Some((s, _)) = sink {
                m = m.max(s[h] as f64);
            }
            let mut l: f64 = sc.iter().map(|&s| (s - m).exp()).sum();
            if let Some((s, _)) = sink {
                l += (s[h] as f64 - m).exp();
            }
            for (j, &s) in sc.iter().enumerate() {
                let p = (s - m).exp() / l;
                let vb = (j * n_kv + kvh) * hd;
                for d in 0..hd {
                    out[qb + d] += (p * v[vb + d] as f64) as f32;
                }
            }
            // The wrong variant: the sink ALSO carries a value.
            if let Some((s, Some(extra))) = sink {
                let p = (s[h] as f64 - m).exp() / l;
                let vb = (extra * n_kv + kvh) * hd;
                for d in 0..hd {
                    out[qb + d] += (p * v[vb + d] as f64) as f32;
                }
            }
        }
    }
    out
}

/// `Op::Attention`'s sinks join the softmax MAX and DENOMINATOR only — never the numerator.
///
/// Two regimes, because they fail differently:
///
/// * **Dominant sink** (`+18`, far above every real score): every real key's weight collapses
///   toward `exp(-18)`, so the output is ~1e-8 of the sink-free one. This is the case that catches
///   "sink left out of the denominator" (which would return the sink-free output outright) and
///   "sink also contributes a value" (which would return ≈`V[0]`). Both wrong answers are asserted
///   to be far from the right one, so the test provably discriminates.
/// * **Negligible sink** (`-18`): `exp(sink - m) ≈ 0`, so the output must be the sink-free one to
///   within f32 noise. This is the case that catches a sink applied with the wrong sign or scaled
///   by `scale`.
///
/// q and the KV cache are f16 — the seam's real producer→consumer dtype flow, and what the Vulkan
/// `attn_kv` family reads (`attention_reads_the_f16_q_that_qk_norm_rope_writes` in `norm_rope.rs`
/// pins the same convention). The CPU interpreter converts them to f32 on load, so both backends
/// see identical values.
#[test]
fn attention_sinks_are_denominator_only() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nh, nkv, hd) = (3usize, 2usize, 1usize, 8usize);
    let kv_len = rows;
    let scale = 1.0 / (hd as f32).sqrt();
    let n_out = rows * nh * hd;

    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    let qf = to_f16(&synth(rows * nh * hd, 4));
    let kf = to_f16(&synth(kv_len * nkv * hd, 8));
    let vf = to_f16(&synth(kv_len * nkv * hd, 9));
    // The references must see the SAME f16-rounded values the kernels read.
    let (qd, kd, vd) = (deq(&qf), deq(&kf), deq(&vf));

    let build = |with_sinks: bool| {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows * nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let sk = g.weight(f32d(nh));
        let dst = g.output(f32d(n_out));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: with_sinks.then_some(sk),
            key_bias: None,
            comp: None,
        });
        (g, q, kc, vc, sk, dst)
    };

    // Bespoke runner: q/K/V are f16 BYTES, which `run` (f32 slices) cannot upload.
    let go = |be: &dyn Backend, sinks: Option<&[f32]>| -> Vec<f32> {
        let (g, q, kc, vc, sk, dst) = build(sinks.is_some());
        let plan = be.compile(&g).expect("compile");
        let up = |bytes: &[u8], usage| {
            let b = be.alloc(bytes.len(), usage).expect("alloc");
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let qb = up(&qf, BufferUsage::Activations);
        let kb = up(&kf, BufferUsage::KvCache);
        let vb = up(&vf, BufferUsage::KvCache);
        let sb = sinks.map(|s| up(bytemuck::cast_slice(s), BufferUsage::Weights));
        let ob = be.alloc(n_out * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref());
        b.bind(kc, kb.as_ref());
        b.bind(vc, vb.as_ref());
        if let Some(sb) = &sb {
            b.bind(sk, sb.as_ref());
        }
        b.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).expect("execute");
        let mut o = vec![0f32; n_out];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .unwrap();
        o
    };

    let r = |sink: Option<(&[f32], Option<usize>)>| {
        attention_sinks_ref(&qd, &kd, &vd, rows, kv_len, nh, nkv, hd, scale, 0, sink)
    };
    let no_sink = r(None);
    let dominant = vec![18.0f32; nh];
    let negligible = vec![-18.0f32; nh];
    let want_dom = r(Some((&dominant, None)));
    let want_neg = r(Some((&negligible, None)));
    // The two wrong answers, computed from the same reference with one clause changed.
    let dom_no_denom = no_sink.clone(); // sink dropped from the denominator
    let dom_with_value = r(Some((&dominant, Some(0)))); // sink also contributes V[0]

    let gap_denom = maxerr(&want_dom, &dom_no_denom);
    let gap_numer = maxerr(&want_dom, &dom_with_value);
    println!("Attention sinks: dominant-vs-no-denominator gap={gap_denom:e}");
    println!("Attention sinks: dominant-vs-sink-has-value gap={gap_numer:e}");
    assert!(
        gap_denom > 0.1,
        "input not well posed: dropping the sink from the denominator would pass (gap={gap_denom:e})"
    );
    assert!(
        gap_numer > 0.1,
        "input not well posed: giving the sink a value row would pass (gap={gap_numer:e})"
    );

    let check = |be: &dyn Backend, name: &str| {
        let plain = go(be, None);
        let e = maxerr(&plain, &no_sink);
        println!("Attention sinks({name}) none-vs-ref max_err={e:e}");
        assert!(e < 1e-3, "{name}: sink-free attention moved: max_err={e:e}");

        let dom = go(be, Some(&dominant));
        let e = maxerr(&dom, &want_dom);
        println!("Attention sinks({name}) dominant-vs-ref max_err={e:e}");
        assert!(e < 1e-4, "{name}: dominant sink wrong: max_err={e:e}");
        // ...and it is genuinely a different answer from both wrong variants on this backend.
        assert!(
            maxerr(&dom, &dom_no_denom) > 0.1,
            "{name}: dominant-sink output equals the sink-free one — the sink never reached the \
             denominator"
        );
        assert!(
            maxerr(&dom, &dom_with_value) > 0.1,
            "{name}: dominant-sink output equals the sink-has-a-value one — the sink is in the \
             numerator"
        );

        let neg = go(be, Some(&negligible));
        let e = maxerr(&neg, &want_neg);
        println!("Attention sinks({name}) negligible-vs-ref max_err={e:e}");
        assert!(e < 1e-3, "{name}: negligible sink wrong: max_err={e:e}");
        let e = maxerr(&neg, &no_sink);
        println!("Attention sinks({name}) negligible-vs-sinkless max_err={e:e}");
        assert!(
            e < 1e-4,
            "{name}: a sink 18 below the max changed the output: max_err={e:e}"
        );
    };
    check(&cpu, "cpu");
    if let Some(vk) = gpu() {
        check(&vk, "vulkan");
    }
}

// ── Op::Attention's optional key_bias (DeepSeek V4 CSA's top-k score mask) ────────────────────

/// Hand-written softmax attention with an additive per-(row, key) score BIAS and an optional
/// per-head SINK, in f64 — matching `Op::Attention::key_bias`'s contract: the bias joins the score
/// `q·K[j]*scale` BEFORE the softmax max (`sc[j] = q·K[j]*scale + bias[row,j]`), indexed by key
/// POSITION `j`. Sink combination follows `attention_sinks_ref` exactly (max first, then the
/// denominator, never the numerator) — CSA carries both on the same op at once.
#[expect(
    clippy::too_many_arguments,
    reason = "a host reference takes the op's inputs and shape one by one"
)]
fn attention_bias_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    kv_len: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    scale: f32,
    pos: usize,
    bias: Option<&[f32]>,
    sink: Option<&[f32]>,
) -> Vec<f32> {
    let group = n_head / n_kv;
    let mut out = vec![0f32; rows * n_head * hd];
    for ti in 0..rows {
        for h in 0..n_head {
            let kvh = h / group;
            let qb = (ti * n_head + h) * hd;
            let hi = (pos + ti + 1).min(kv_len);
            let sc: Vec<f64> = (0..hi)
                .map(|j| {
                    let kb = (j * n_kv + kvh) * hd;
                    let dot: f64 = (0..hd)
                        .map(|d| q[qb + d] as f64 * k[kb + d] as f64)
                        .sum::<f64>()
                        * scale as f64;
                    dot + bias.map_or(0.0, |b| b[ti * kv_len + j] as f64)
                })
                .collect();
            let mut m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            if let Some(s) = sink {
                m = m.max(s[h] as f64);
            }
            let mut l: f64 = sc.iter().map(|&s| (s - m).exp()).sum();
            if let Some(s) = sink {
                l += (s[h] as f64 - m).exp();
            }
            for (j, &s) in sc.iter().enumerate() {
                let p = (s - m).exp() / l;
                let vb = (j * n_kv + kvh) * hd;
                for d in 0..hd {
                    out[qb + d] += (p * v[vb + d] as f64) as f32;
                }
            }
        }
    }
    out
}

/// `Op::Attention::key_bias` matches the from-definition f64 reference, alone AND combined with
/// `sinks` on the SAME op — the actual DeepSeek V4 CSA shape, and the one a two-kernel design
/// (one kernel for sinks, a different one for key_bias) would silently get wrong: whichever kernel
/// runs would simply not apply the other field.
///
/// q and the KV cache are f16, matching the seam's real producer→consumer dtype flow (and what the
/// Vulkan `attn_kv` bias builds require — see the adapter's f16 check next to `key_bias`).
#[test]
fn attention_key_bias_matches_f64_reference_and_combines_with_sinks() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nh, nkv, hd) = (3usize, 2usize, 1usize, 8usize);
    let kv_len = rows;
    let scale = 1.0 / (hd as f32).sqrt();
    let n_out = rows * nh * hd;

    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    let qf = to_f16(&synth(rows * nh * hd, 34));
    let kf = to_f16(&synth(kv_len * nkv * hd, 38));
    let vf = to_f16(&synth(kv_len * nkv * hd, 39));
    let (qd, kd, vd) = (deq(&qf), deq(&kf), deq(&vf));

    // Moderate, distinct-per-(row,key) values — big enough to move the answer, nowhere near
    // dominating it (that case is `attention_key_bias_joins_before_the_max`, below).
    let bias: Vec<f32> = synth(rows * kv_len, 44).iter().map(|v| v * 3.0).collect();
    let sinks = vec![2.0f32, -5.0];

    let build = |with_bias: bool, with_sinks: bool| {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows * nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let kb = with_bias.then(|| g.input(f32d(rows * kv_len)));
        let sk = g.weight(f32d(nh));
        let dst = g.output(f32d(n_out));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: with_sinks.then_some(sk),
            key_bias: kb,
            comp: None,
        });
        (g, q, kc, vc, kb, sk, dst)
    };
    let go = |be: &dyn Backend, with_bias: bool, with_sinks: bool| -> Vec<f32> {
        let (g, q, kc, vc, kb, sk, dst) = build(with_bias, with_sinks);
        let plan = be.compile(&g).expect("compile");
        let up = |bytes: &[u8], usage| {
            let b = be.alloc(bytes.len(), usage).expect("alloc");
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let qb = up(&qf, BufferUsage::Activations);
        let kcb = up(&kf, BufferUsage::KvCache);
        let vcb = up(&vf, BufferUsage::KvCache);
        let ob = be.alloc(n_out * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref());
        b.bind(kc, kcb.as_ref());
        b.bind(vc, vcb.as_ref());
        b.bind(dst, ob.as_ref());
        let kbb = with_bias.then(|| up(bytemuck::cast_slice(&bias), BufferUsage::Activations));
        if let (Some(id), Some(buf)) = (kb, &kbb) {
            b.bind(id, buf.as_ref());
        }
        let skb = with_sinks.then(|| up(bytemuck::cast_slice(&sinks), BufferUsage::Weights));
        if let Some(buf) = &skb {
            b.bind(sk, buf.as_ref());
        }
        be.execute(plan.as_ref(), &b).expect("execute");
        let mut o = vec![0f32; n_out];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .unwrap();
        o
    };

    let want_bias_only = attention_bias_ref(
        &qd,
        &kd,
        &vd,
        rows,
        kv_len,
        nh,
        nkv,
        hd,
        scale,
        0,
        Some(&bias),
        None,
    );
    let want_sinks_only = attention_bias_ref(
        &qd,
        &kd,
        &vd,
        rows,
        kv_len,
        nh,
        nkv,
        hd,
        scale,
        0,
        None,
        Some(&sinks),
    );
    let want_both = attention_bias_ref(
        &qd,
        &kd,
        &vd,
        rows,
        kv_len,
        nh,
        nkv,
        hd,
        scale,
        0,
        Some(&bias),
        Some(&sinks),
    );
    // Well-posedness: bias-only, sinks-only and both-combined must be three genuinely different
    // answers, or a test passing against one says nothing about whether the op reads both fields.
    assert!(
        maxerr(&want_bias_only, &want_sinks_only) > 1e-2,
        "fixture not well posed"
    );
    assert!(
        maxerr(&want_both, &want_bias_only) > 1e-2,
        "fixture not well posed"
    );
    assert!(
        maxerr(&want_both, &want_sinks_only) > 1e-2,
        "fixture not well posed"
    );

    let check = |be: &dyn Backend, name: &str| {
        let got_bias = go(be, true, false);
        let e = maxerr(&got_bias, &want_bias_only);
        println!("Attention key_bias({name}) bias-only max_err={e:e}");
        assert!(
            e < 1e-2,
            "{name}: key_bias-only diverges from the f64 reference: max_err={e:e}"
        );

        let got_sinks = go(be, false, true);
        let e = maxerr(&got_sinks, &want_sinks_only);
        println!("Attention key_bias({name}) sinks-only (bias absent) max_err={e:e}");
        assert!(
            e < 1e-3,
            "{name}: sinks-only path moved when key_bias is None: max_err={e:e}"
        );

        let got_both = go(be, true, true);
        let e = maxerr(&got_both, &want_both);
        println!("Attention key_bias({name}) bias+sinks max_err={e:e}");
        assert!(
            e < 1e-2,
            "{name}: key_bias+sinks diverges from the f64 reference: max_err={e:e}"
        );
        // The specific injection this catches: key_bias silently ignored once sinks is also set.
        assert!(
            maxerr(&got_both, &got_sinks) > 1e-2,
            "{name}: key_bias made no difference once sinks was also present"
        );
    };
    check(&cpu, "cpu");
    if let Some(vk) = gpu() {
        check(&vk, "vulkan");
    }
}

/// A `-inf` bias row really removes the masked key — output equals attention restricted to the
/// keys that were NOT `-inf`'d — the same equivalence `mla_key_bias_removes_the_masked_keys`
/// checks for `Op::Mla`. `AttnMask::Canvas` isn't available here (the Vulkan sinks/key_bias build
/// refuses it — see the adapter's `Op::Attention` arm), so both runs use a single query row placed
/// at the LAST position of its own cache (`pos = kv_len - 1`), which makes ordinary `Causal`
/// attend the whole cache — equivalent to Canvas for a one-row query.
#[test]
fn attention_key_bias_removes_the_masked_keys() {
    let cpu = infr_cpu::CpuBackend::new();
    let (nh, nkv, hd) = (2usize, 1usize, 4usize);
    let scale = 1.0 / (hd as f32).sqrt();

    // Three logical keys; key 1 — the one the mask removes — is scaled up so it DOMINATES the
    // softmax: removing a key that barely contributed would make "the output changed" a tolerance
    // argument instead of an observation.
    let keys: Vec<Vec<f32>> = (0..3)
        .map(|j| {
            let s = if j == 1 { 4.0 } else { 1.0 };
            synth(nkv * hd, 50 + j).iter().map(|v| v * s).collect()
        })
        .collect();
    let vals: Vec<Vec<f32>> = (0..3).map(|j| synth(nkv * hd, 60 + j)).collect();
    let qv = synth(nh * hd, 70);
    let qf: Vec<u8> = qv
        .iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect();

    let run = |be: &dyn Backend,
               cache_keys: &[Vec<f32>],
               cache_vals: &[Vec<f32>],
               bias: Option<&[f32]>|
     -> Vec<f32> {
        let kv_len = cache_keys.len();
        let n_out = nh * hd;
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let kb = bias.map(|_| g.input(f32d(kv_len)));
        let dst = g.output(f32d(n_out));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::Causal,
            pos: (kv_len - 1) as u32,
            sinks: None,
            key_bias: kb,
            comp: None,
        });
        let to_f16 = |rows: &[Vec<f32>]| -> Vec<u8> {
            rows.iter()
                .flatten()
                .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                .collect()
        };
        let kf = to_f16(cache_keys);
        let vf = to_f16(cache_vals);
        let plan = be.compile(&g).unwrap();
        let up = |bytes: &[u8], usage| {
            let b = be.alloc(bytes.len(), usage).unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let qb = up(&qf, BufferUsage::Activations);
        let kcb = up(&kf, BufferUsage::KvCache);
        let vcb = up(&vf, BufferUsage::KvCache);
        let ob = be.alloc(n_out * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref());
        b.bind(kc, kcb.as_ref());
        b.bind(vc, vcb.as_ref());
        b.bind(dst, ob.as_ref());
        let bb = bias.map(|bv| {
            let buf = be.alloc(bv.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(buf.as_ref(), bytemuck::cast_slice(bv)).unwrap();
            buf
        });
        if let (Some(id), Some(buf)) = (kb, bb.as_ref()) {
            b.bind(id, buf.as_ref());
        }
        be.execute(plan.as_ref(), &b).unwrap();
        let mut o = vec![0f32; n_out];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .unwrap();
        o
    };

    let ninf = f32::NEG_INFINITY;

    // Which key the mask removes is not a free parameter: masking key 0 — the FIRST key a row
    // processes — is what separates the three backends' softmax formulations. A kernel that keeps
    // a RUNNING max seeded at `-inf` computes `exp(m - mnew)` as `exp(-inf - -inf)`, i.e. NaN, and
    // poisons the row's accumulators even once a selected key arrives; one that takes the row max
    // in a separate pass (the CPU arm) or seeds it finite (Vulkan's `-3.0e38`) cannot. Metal is
    // the online one, so this case is why its `#[ignore]`d parity test is worth running on CI.
    for masked_j in 0..3usize {
        let bias3: Vec<f32> = (0..3)
            .map(|j| if j == masked_j { ninf } else { 0.0 })
            .collect();
        let kept: Vec<usize> = (0..3).filter(|&j| j != masked_j).collect();
        let kept_keys: Vec<Vec<f32>> = kept.iter().map(|&j| keys[j].clone()).collect();
        let kept_vals: Vec<Vec<f32>> = kept.iter().map(|&j| vals[j].clone()).collect();

        for (name, be) in [("cpu", &cpu as &dyn Backend)]
            .into_iter()
            .chain(gpu().iter().map(|vk| ("vulkan", vk as &dyn Backend)))
        {
            let masked = run(be, &keys, &vals, Some(&bias3));
            assert!(
                masked.iter().all(|v| v.is_finite()),
                "{name}: masking key {masked_j} produced a non-finite output — a running-max \
                 softmax seeded at -inf hits `exp(-inf - -inf)` on an all-masked prefix\n  \
                 got={masked:?}"
            );
            let subset = run(be, &kept_keys, &kept_vals, None);
            let e = maxerr(&masked, &subset);
            println!("Attention key_bias {name}: masked j={masked_j} vs subset max_err={e:e}");
            assert!(
                e < 1e-3,
                "{name}: a -inf-masked key (j={masked_j}) still influenced the output \
                 (max_err={e:e})\n  masked={masked:?}\n  subset={subset:?}"
            );
            let unmasked = run(be, &keys, &vals, None);
            let d = maxerr(&masked, &unmasked);
            println!("Attention key_bias {name}: masked j={masked_j} vs unmasked max|Δ|={d:e}");
            assert!(
                d > 1e-3,
                "{name}: masking key {masked_j} changed nothing — key_bias is not reaching the \
                 kernel"
            );
        }
    }
}

/// The bias joins the score BEFORE the softmax max, not after it — `Op::Attention::key_bias`'s
/// doc says so explicitly, and getting it backwards is invisible at moderate bias values (softmax
/// is shift-invariant in EXACT arithmetic — subtracting the wrong-but-finite max cancels out of
/// the ratio). It only shows up once a bias is large enough that leaving it out of the max
/// overflows the f32 `exp` on the way to the (still mathematically well-defined) answer: a bias of
/// `95` on one key, scores otherwise O(1), makes `exp(bias_score - wrong_max) ≈ exp(94)`, far past
/// `f32::MAX`'s `exp(88.7)` — so the wrong ordering doesn't just skew the weights, it turns them
/// into `inf`/`NaN`. The correct ordering never does: shifting by the TRUE max keeps every exponent
/// `<= 0`.
#[test]
fn attention_key_bias_joins_before_the_max() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nh, nkv, hd) = (3usize, 2usize, 1usize, 8usize);
    let kv_len = rows;
    let scale = 1.0 / (hd as f32).sqrt();
    let n_out = rows * nh * hd;

    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    let qf = to_f16(&synth(rows * nh * hd, 84));
    let kf = to_f16(&synth(kv_len * nkv * hd, 88));
    let vf = to_f16(&synth(kv_len * nkv * hd, 89));
    let (qd, kd, vd) = (deq(&qf), deq(&kf), deq(&vf));

    // Row 2 is the only row that sees all 3 keys (causal); key 0 there gets the dominant bias.
    let mut bias = vec![0f32; rows * kv_len];
    bias[2 * kv_len] = 95.0;

    let build = |with_bias: bool| {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows * nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let kb = g.input(f32d(rows * kv_len));
        let dst = g.output(f32d(n_out));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: with_bias.then_some(kb),
            comp: None,
        });
        (g, q, kc, vc, kb, dst)
    };
    let go = |be: &dyn Backend, with_bias: bool| -> Vec<f32> {
        let (g, q, kc, vc, kb, dst) = build(with_bias);
        let plan = be.compile(&g).expect("compile");
        let up = |bytes: &[u8], usage| {
            let b = be.alloc(bytes.len(), usage).expect("alloc");
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let qb = up(&qf, BufferUsage::Activations);
        let kcb = up(&kf, BufferUsage::KvCache);
        let vcb = up(&vf, BufferUsage::KvCache);
        let ob = be.alloc(n_out * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref());
        b.bind(kc, kcb.as_ref());
        b.bind(vc, vcb.as_ref());
        b.bind(dst, ob.as_ref());
        let kbb = with_bias.then(|| up(bytemuck::cast_slice(&bias), BufferUsage::Activations));
        if let Some(buf) = &kbb {
            b.bind(kb, buf.as_ref());
        }
        be.execute(plan.as_ref(), &b).expect("execute");
        let mut o = vec![0f32; n_out];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .unwrap();
        o
    };

    let want = attention_bias_ref(
        &qd,
        &kd,
        &vd,
        rows,
        kv_len,
        nh,
        nkv,
        hd,
        scale,
        0,
        Some(&bias),
        None,
    );
    assert!(
        want.iter().all(|x| x.is_finite()),
        "fixture not well posed: the f64 reference itself is non-finite"
    );

    let check = |be: &dyn Backend, name: &str| {
        let got = go(be, true);
        assert!(
            got.iter().all(|x| x.is_finite()),
            "{name}: key_bias output has a non-finite value — the bias is joining AFTER the max \
             instead of before it, overflowing exp() on the dominant key: {got:?}"
        );
        let e = maxerr(&got, &want);
        println!("Attention key_bias({name}) before-max max_err={e:e}");
        assert!(
            e < 1e-1,
            "{name}: dominant-bias key_bias wrong: max_err={e:e}"
        );
    };
    check(&cpu, "cpu");
    if let Some(vk) = gpu() {
        check(&vk, "vulkan");
    }
}

/// `key_bias` indexes by absolute key POSITION `j`, never the ring-cache row `j % cap_rows` — the
/// one invariant `Op::Attention::key_bias`'s doc calls out by name. A ring cache only exists under
/// `AttnMask::SlidingWindow`, where the cache holds fewer physical rows than `kv_len` and
/// recycles them (row `r` holds whichever position last wrote it).
///
/// Setup: `window = cap_rows = 3`, `kv_len = 5`, a single query at `pos = 4`. Causally-visible
/// positions are `{2, 3, 4}`, which fill physical rows `{2, 0, 1}` respectively (position 3
/// overwrote row 0, position 4 overwrote row 1; position 2 still owns row 2). The bias array
/// covers all 5 logical positions with a DIFFERENT value at every index — position 3 gets `-inf`,
/// positions 0 and 1 (never attended, but aliased to rows 0 and 1 under the wrong indexing) get
/// large, easy-to-spot poison values instead of anything resembling `-inf`. Reading `bias[j]`
/// masks position 3 correctly; reading `bias[j % cap_rows]` instead reads the poison values at
/// `bias[0]`/`bias[1]` and never masks anything.
#[test]
fn attention_key_bias_indexed_by_key_position_not_ring_row() {
    let cpu = infr_cpu::CpuBackend::new();
    let (nh, nkv, hd) = (1usize, 1usize, 4usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let (kv_len, cap_rows, window, pos) = (5usize, 3usize, 3usize, 4usize);
    let n_out = nh * hd;

    let qv = synth(nh * hd, 90);
    let qf: Vec<u8> = qv
        .iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect();
    // One distinct K/V row per logical position 0..kv_len.
    let keys: Vec<Vec<f32>> = (0..kv_len).map(|j| synth(nkv * hd, 100 + j)).collect();
    let vals: Vec<Vec<f32>> = (0..kv_len).map(|j| synth(nkv * hd, 110 + j)).collect();
    let to_f16 = |rows: &[Vec<f32>]| -> Vec<u8> {
        rows.iter()
            .flatten()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    // Physical ring layout after positions 0..=4 have been written in order, cap_rows = 3:
    // row 0 <- position 3 (3 % 3 == 0), row 1 <- position 4 (4 % 3 == 1), row 2 <- position 2
    // (2 % 3 == 2, never overwritten by 3 or 4).
    let ring_keys = vec![keys[3].clone(), keys[4].clone(), keys[2].clone()];
    let ring_vals = vec![vals[3].clone(), vals[4].clone(), vals[2].clone()];
    let kf = to_f16(&ring_keys);
    let vf = to_f16(&ring_vals);

    // Poison at the aliased-but-unvisited indices 0/1; a real per-position mask at 2/3/4.
    let ninf = f32::NEG_INFINITY;
    let bias = [1000.0f32, -1000.0, 30.0, ninf, 50.0];

    let build = || {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![cap_rows * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap_rows * nkv * hd], DType::F16));
        let kb = g.input(f32d(kv_len));
        let dst = g.output(f32d(n_out));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::SlidingWindow(window),
            pos: pos as u32,
            sinks: None,
            key_bias: Some(kb),
            comp: None,
        });
        (g, q, kc, vc, kb, dst)
    };
    let go = |be: &dyn Backend| -> Vec<f32> {
        let (g, q, kc, vc, kb, dst) = build();
        let plan = be.compile(&g).expect("compile");
        let up = |bytes: &[u8], usage| {
            let b = be.alloc(bytes.len(), usage).expect("alloc");
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let qb = up(&qf, BufferUsage::Activations);
        let kcb = up(&kf, BufferUsage::KvCache);
        let vcb = up(&vf, BufferUsage::KvCache);
        let kbb = up(bytemuck::cast_slice(&bias), BufferUsage::Activations);
        let ob = be.alloc(n_out * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref());
        b.bind(kc, kcb.as_ref());
        b.bind(vc, vcb.as_ref());
        b.bind(kb, kbb.as_ref());
        b.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).expect("execute");
        let mut o = vec![0f32; n_out];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .unwrap();
        o
    };

    // Reference: the reduced 3-key problem at positions {2,3,4}, renumbered 0,1,2, biased by
    // {30, -inf, 50} — exactly what indexing by key POSITION should read out of `bias`.
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    let qd = deq(&qf);
    let kd: Vec<f32> = [keys[2].clone(), keys[3].clone(), keys[4].clone()].concat();
    let vd: Vec<f32> = [vals[2].clone(), vals[3].clone(), vals[4].clone()].concat();
    let bias_reduced = [30.0f32, ninf, 50.0];
    let want = attention_bias_ref(
        &qd,
        &kd,
        &vd,
        1,
        3,
        nh,
        nkv,
        hd,
        scale,
        2,
        Some(&bias_reduced),
        None,
    );

    let check = |be: &dyn Backend, name: &str| {
        let got = go(be);
        let e = maxerr(&got, &want);
        println!("Attention key_bias({name}) ring-cache max_err={e:e}");
        assert!(
            e < 1e-2,
            "{name}: key_bias is indexed by the ring row, not the key position: max_err={e:e}\n  \
             got={got:?}\n  want={want:?}"
        );
    };
    check(&cpu, "cpu");
    if let Some(vk) = gpu() {
        check(&vk, "vulkan");
    }
}

// ── One cache as both K and V (deepseek4's `build_attn_mha(q, k_all, k_all, …)`) ──────────────

/// One `Op::Attention` shape for [`attention_reads_one_cache_as_both_k_and_v`]: the caches are
/// written by `Op::WriteKv` inside the graph, so each backend quantizes them in its own layout
/// (Vulkan's Q8_0 is planar), and the query rows are the last `rows` of `kv_len`.
struct AliasCase {
    name: &'static str,
    dtype: DType,
    rows: usize,
    kv_len: usize,
    n_head: usize,
    hd: usize,
    sinks: bool,
}

/// How [`attention_alias_run`] binds the caches.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AliasMode {
    /// One cache, holding the K rows, bound to both sides.
    OneCache,
    /// Two caches, both written from the K rows.
    TwoEqual,
    /// Two caches: K rows in one, DIFFERENT V rows in the other.
    TwoDistinct,
}

/// The f16-rounded query of a case.
fn alias_q(case: &AliasCase) -> Vec<f32> {
    synth(case.rows * case.n_head * case.hd, 41)
        .iter()
        .map(|&x| half::f16::from_f32(x).to_f32())
        .collect()
}

/// Cache rows of a case: distinct per position and channel, `salt` picking the K or the V set.
fn alias_rows(case: &AliasCase, salt: usize) -> Vec<f32> {
    (0..case.kv_len * case.hd)
        .map(|i| ((i * 37 + 11 + salt * 23) % 61) as f32 / 30.0 - 1.0)
        .collect()
}

fn alias_sinks(case: &AliasCase) -> Vec<f32> {
    (0..case.n_head).map(|h| 0.5 + h as f32).collect()
}

/// Run `case` with its caches bound as `mode` says. Returns the attention output.
fn attention_alias_run(be: &dyn Backend, case: &AliasCase, mode: AliasMode) -> Vec<f32> {
    let (rows, kv_len, nh, hd) = (case.rows, case.kv_len, case.n_head, case.hd);
    let n_out = rows * nh * hd;
    let cache_elems = kv_len * hd;
    let alias = mode == AliasMode::OneCache;
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows * nh * hd], DType::F16));
    let ksrc = g.input(f32d(cache_elems));
    let vsrc = g.input(f32d(cache_elems));
    let kc = g.input(TensorDesc::new(vec![cache_elems], case.dtype));
    let vc = if alias {
        kc
    } else {
        g.input(TensorDesc::new(vec![cache_elems], case.dtype))
    };
    let sk = g.weight(f32d(nh));
    let dst = g.output(f32d(n_out));
    let writes = match mode {
        AliasMode::OneCache => vec![(ksrc, kc)],
        AliasMode::TwoEqual => vec![(ksrc, kc), (ksrc, vc)],
        AliasMode::TwoDistinct => vec![(ksrc, kc), (vsrc, vc)],
    };
    for (src, cache) in writes {
        g.push(Op::WriteKv {
            src,
            cache,
            rows: kv_len as u32,
            row_stride: hd as u32,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
    }
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: 1,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: (kv_len - rows) as u32,
        sinks: case.sinks.then_some(sk),
        key_bias: None,
        comp: None,
    });
    let plan = be.compile(&g).expect("compile");
    let up = |bytes: &[u8], usage| {
        let b = be.alloc(bytes.len(), usage).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let qf: Vec<u8> = alias_q(case)
        .iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect();
    let qb = up(&qf, BufferUsage::Activations);
    let kb_src = up(
        bytemuck::cast_slice(&alias_rows(case, 0)),
        BufferUsage::Activations,
    );
    let vb_src = up(
        bytemuck::cast_slice(&alias_rows(case, 1)),
        BufferUsage::Activations,
    );
    let cache_bytes = match case.dtype {
        DType::Q8_0 => cache_elems / 32 * 34,
        DType::F16 => cache_elems * 2,
        _ => cache_elems * 4,
    };
    let kb = be.alloc(cache_bytes, BufferUsage::KvCache).unwrap();
    let vb = be.alloc(cache_bytes, BufferUsage::KvCache).unwrap();
    let skb = up(
        bytemuck::cast_slice(&alias_sinks(case)),
        BufferUsage::Weights,
    );
    let ob = be.alloc(n_out * 4, BufferUsage::Readback).unwrap();
    let mut b = Bindings::new();
    b.bind(q, qb.as_ref());
    b.bind(ksrc, kb_src.as_ref());
    b.bind(vsrc, vb_src.as_ref());
    b.bind(kc, kb.as_ref());
    if !alias {
        b.bind(vc, vb.as_ref());
    }
    b.bind(sk, skb.as_ref());
    b.bind(dst, ob.as_ref());
    be.execute(plan.as_ref(), &b).expect("execute");
    let mut o = vec![0f32; n_out];
    be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
        .unwrap();
    o
}

/// **`Op::Attention` with `k_cache == v_cache`**, which is how deepseek4 stores its K=V row once.
/// Each case runs three ways on every backend:
///
/// * one cache bound to both sides, and two caches written from the same rows — BIT-identical,
///   since the values read are the same and only the binding differs;
/// * two caches holding DIFFERENT K and V rows — compared with an f64 reference over the f32
///   rows written (`attention_sinks_ref`), and required to differ from the aliased output. This
///   is the arm that catches a backend that reads its K cache as V whenever it can (the CPU
///   reusing K's values, the Vulkan prepass reusing K's scratch) without checking the two are
///   the same tensor.
///
/// The cases cover the shapes that take different paths: the sinks family (V4's own), a decode
/// row and a prefill block without sinks, and a Q8_0 prefill, which the Vulkan adapter expands
/// through its dequant prepass. The reference tolerance covers the f16 and Q8_0 rounding of the
/// cache; reading the wrong rows as V moves the output far past it.
///
/// A CPU arm that took a second guard on the aliased buffer deadlocks here instead of failing; the
/// timeout is the signal.
#[test]
fn attention_reads_one_cache_as_both_k_and_v() {
    let cases = [
        AliasCase {
            name: "f16 sinks prefill (deepseek4)",
            dtype: DType::F16,
            rows: 3,
            kv_len: 7,
            n_head: 2,
            hd: 48,
            sinks: true,
        },
        AliasCase {
            name: "f16 decode",
            dtype: DType::F16,
            rows: 1,
            kv_len: 40,
            n_head: 4,
            hd: 64,
            sinks: false,
        },
        AliasCase {
            name: "f16 prefill",
            dtype: DType::F16,
            rows: 9,
            kv_len: 24,
            n_head: 2,
            hd: 64,
            sinks: false,
        },
        AliasCase {
            name: "q8_0 prefill (dequant prepass)",
            dtype: DType::Q8_0,
            rows: 6,
            kv_len: 20,
            n_head: 2,
            hd: 64,
            sinks: false,
        },
    ];
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let cpu = infr_cpu::CpuBackend::new();
    let vk = gpu();
    let mut backends: Vec<(&str, &dyn Backend)> = vec![("cpu", &cpu)];
    if let Some(vk) = &vk {
        backends.push(("vulkan", vk));
    }
    for case in &cases {
        let sinks = alias_sinks(case);
        let want = attention_sinks_ref(
            &alias_q(case),
            &alias_rows(case, 0),
            &alias_rows(case, 1),
            case.rows,
            case.kv_len,
            case.n_head,
            1,
            case.hd,
            1.0 / (case.hd as f32).sqrt(),
            case.kv_len - case.rows,
            case.sinks.then_some((sinks.as_slice(), None)),
        );
        for &(be_name, be) in &backends {
            let name = format!("{be_name} {}", case.name);
            let one = attention_alias_run(be, case, AliasMode::OneCache);
            let two = attention_alias_run(be, case, AliasMode::TwoEqual);
            let distinct = attention_alias_run(be, case, AliasMode::TwoDistinct);
            assert!(
                one.iter().all(|v| v.is_finite()) && one.iter().any(|&v| v != 0.0),
                "{name}: degenerate output {one:?}"
            );
            assert_eq!(
                bits(&one),
                bits(&two),
                "{name}: one cache bound to both sides differs from two equal caches"
            );
            let e = maxerr(&distinct, &want);
            let gap = maxerr(&distinct, &one);
            println!("Attention K!=V ({name}) vs reference max_err={e:e}, vs K=V gap={gap:e}");
            assert!(
                e < 5e-3,
                "{name}: distinct K and V caches diverge from the reference ({e:e})"
            );
            assert!(
                gap > 0.1,
                "{name}: distinct V rows gave the K=V output (gap {gap:e}) — V was read from K"
            );
        }
        if let Some(vk) = &vk {
            let e = maxerr(
                &attention_alias_run(vk, case, AliasMode::OneCache),
                &attention_alias_run(&cpu, case, AliasMode::OneCache),
            );
            println!("Attention K=V ({}) cpu-vs-vulkan max_err={e:e}", case.name);
            assert!(e < 2e-3, "{}: cpu vs vulkan max_err={e:e}", case.name);
        }
    }
}

// ── Op::Attention's compressed segment (DeepSeek V4's CSA/HCA keys) ────────────────────────────

/// One two-segment attention case. The raw cache is a ring of `cap` rows (position `j` at row
/// `j % cap`) holding positions `0..pos + rows`; the compressed cache holds `len` committed rows
/// and [`COMP_SPARE_ROWS`] more that no visible key may read.
#[derive(Clone, Copy)]
struct CompCase {
    name: &'static str,
    rows: usize,
    pos: usize,
    cap: usize,
    /// Sliding window over the raw keys; 0 is causal.
    window: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    ratio: usize,
    len: usize,
    sinks: bool,
    bias: bool,
    /// The raw cache serves as both K and V, as on V4.
    alias: bool,
}

impl CompCase {
    /// A causal case with a full-context raw cache and `len` at the ubatch's widest visible count,
    /// which is what the V4 emit passes.
    fn new(
        name: &'static str,
        rows: usize,
        pos: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        ratio: usize,
    ) -> Self {
        Self {
            name,
            rows,
            pos,
            cap: pos + rows,
            window: 0,
            nh,
            nkv,
            hd,
            ratio,
            len: (pos + rows) / ratio,
            sinks: false,
            bias: false,
            alias: false,
        }
    }

    fn kv_len(&self) -> usize {
        self.pos + self.rows
    }

    fn mask(&self) -> AttnMask {
        if self.window > 0 {
            AttnMask::SlidingWindow(self.window)
        } else {
            AttnMask::Causal
        }
    }

    /// The first raw key row `t` attends.
    fn lo(&self, t: usize) -> usize {
        let abs = self.pos + t;
        if self.window > 0 && abs + 1 > self.window {
            abs + 1 - self.window
        } else {
            0
        }
    }

    fn scale(&self) -> f32 {
        1.0 / (self.hd as f32).sqrt()
    }
}

/// Compressed rows past `len` in every case's cache. They hold [`COMP_SPARE_VALUE`], far from
/// every real row, so a kernel that reads past `len` moves the output well past tolerance.
const COMP_SPARE_ROWS: usize = 3;
const COMP_SPARE_VALUE: f32 = 4.0;

/// The inputs of one [`CompCase`], every value already rounded through f16 where the op reads
/// f16 so the references see exactly what the kernels read.
struct CompData {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    /// `(len + COMP_SPARE_ROWS) * nkv * hd`.
    c: Vec<f32>,
    sinks: Vec<f32>,
    /// `[rows, len]`.
    bias: Vec<f32>,
}

/// Mixed-sign values in `[-1, 1)` from a multiplicative hash, rounded through f16. A hash rather
/// than [`synth`]'s short period, so no two cache rows of a wide head repeat each other.
fn comp_gen(n: usize, salt: u64) -> Vec<f32> {
    (0..n as u64)
        .map(|i| {
            let x = (i ^ (salt << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let u = ((x >> 40) as f32) / (1u64 << 24) as f32;
            half::f16::from_f32(2.0 * u - 1.0).to_f32()
        })
        .collect()
}

fn comp_data(c: &CompCase) -> CompData {
    let row = c.nkv * c.hd;
    let mut comp = comp_gen(c.len * row, 4);
    comp.resize((c.len + COMP_SPARE_ROWS) * row, COMP_SPARE_VALUE);
    let k = comp_gen(c.cap * row, 2);
    CompData {
        q: comp_gen(c.rows * c.nh * c.hd, 1),
        v: if c.alias {
            k.clone()
        } else {
            comp_gen(c.cap * row, 3)
        },
        k,
        c: comp,
        sinks: (0..c.nh).map(|h| [1.5, -0.5, 0.8, 2.5][h % 4]).collect(),
        // Finite offsets of both signs, and -inf (an unselected key) on a third of the keys.
        bias: (0..c.rows * c.len)
            .map(|i| {
                let (t, j) = (i / c.len.max(1), i % c.len.max(1));
                if (t + 2 * j) % 3 == 0 {
                    f32::NEG_INFINITY
                } else {
                    ((t * 7 + j * 3) % 5) as f32 * 0.25 - 0.5
                }
            })
            .collect(),
    }
}

/// The ways a two-segment attention can be wrong while still producing a plausible softmax, each
/// one clause of [`comp_ref`] changed. A case is only evidence against a variant when the
/// variant's output differs from the faithful one, which the tests assert before trusting it.
#[derive(Clone, Copy, PartialEq, Debug)]
enum CompVariant {
    Faithful,
    /// `ceil((abs + 1) / ratio)` blocks visible: a partial block shown early.
    Ceil,
    /// `abs / ratio`: the block a token completes hidden from that token.
    Early,
    /// The segment's bias ignored.
    NoBias,
    /// The sink in the max but not the denominator.
    NoSinkInDenominator,
    /// A compressed key's value read from the raw V cache instead of its own row.
    RawV,
    /// The visible count not clamped to `len`: rows past it read (the spare rows), unbiased.
    NoLenClamp,
}

fn dot64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}

/// `Op::Attention` with a compressed segment, from its definition, in f64: one softmax over the
/// raw keys `[lo, abs]`, the compressed keys `j < min(len, (abs + 1) / ratio)` scored
/// `q·c[j]*scale + bias[t, j]` with `c[j]` as their own value, and the per-head sink in the max
/// and the denominator only.
fn comp_ref(c: &CompCase, d: &CompData, var: CompVariant) -> Vec<f64> {
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    let group = nh / nkv;
    let scale = c.scale() as f64;
    let mut out = vec![0f64; c.rows * nh * hd];
    for t in 0..c.rows {
        let abs = c.pos + t;
        let n_vis = match var {
            CompVariant::Ceil => (abs + 1).div_ceil(c.ratio).min(c.len),
            CompVariant::Early => (abs / c.ratio).min(c.len),
            CompVariant::NoLenClamp => (abs + 1) / c.ratio,
            _ => ((abs + 1) / c.ratio).min(c.len),
        };
        for h in 0..nh {
            let kvh = h / group;
            let qr = &d.q[(t * nh + h) * hd..][..hd];
            let mut keys: Vec<(f64, &[f32])> = Vec::new();
            for j in c.lo(t)..=abs {
                let r = ((j % c.cap) * nkv + kvh) * hd;
                keys.push((dot64(qr, &d.k[r..r + hd]) * scale, &d.v[r..r + hd]));
            }
            for j in 0..n_vis {
                let r = (j * nkv + kvh) * hd;
                let mut s = dot64(qr, &d.c[r..r + hd]) * scale;
                if c.bias && var != CompVariant::NoBias && j < c.len {
                    s += d.bias[t * c.len + j] as f64;
                }
                let val = if var == CompVariant::RawV {
                    let rr = ((j % c.cap) * nkv + kvh) * hd;
                    &d.v[rr..rr + hd]
                } else {
                    &d.c[r..r + hd]
                };
                keys.push((s, val));
            }
            let sink = c.sinks.then(|| d.sinks[h] as f64);
            let mut m = keys.iter().map(|k| k.0).fold(f64::NEG_INFINITY, f64::max);
            if let Some(sv) = sink {
                m = m.max(sv);
            }
            let mut l: f64 = keys.iter().map(|k| (k.0 - m).exp()).sum();
            if let Some(sv) = sink
                && var != CompVariant::NoSinkInDenominator
            {
                l += (sv - m).exp();
            }
            let o = &mut out[(t * nh + h) * hd..][..hd];
            for (s, val) in keys {
                let p = (s - m).exp() / l;
                for (o, &v) in o.iter_mut().zip(val) {
                    *o += p * v as f64;
                }
            }
        }
    }
    out
}

/// `v` stored at a KV cache dtype the two-segment tests use.
fn cache_bytes(dt: DType, v: &[f32]) -> Vec<u8> {
    match dt {
        DType::F16 => f16_bytes(v),
        DType::F32 => bytemuck::cast_slice(v).to_vec(),
        DType::Bf16 => v
            .iter()
            .flat_map(|&x| half::bf16::from_f32(x).to_le_bytes())
            .collect(),
        other => panic!("no {other:?} cache in these tests"),
    }
}

/// Run the case's two-segment op on `be`; with `comp_on` false, the same op with `comp: None`
/// (the compressed cache then not even declared).
fn comp_run(be: &dyn Backend, c: &CompCase, d: &CompData, comp_on: bool) -> Vec<f32> {
    comp_run_at(be, c, d, comp_on, DType::F16)
}

/// [`comp_run`] with every cache at `dt`.
fn comp_run_at(be: &dyn Backend, c: &CompCase, d: &CompData, comp_on: bool, dt: DType) -> Vec<f32> {
    let n_out = c.rows * c.nh * c.hd;
    let row = c.nkv * c.hd;
    let mut g = Graph::new();
    let mut binds = Vec::new();
    let q = g.input(TensorDesc::new(vec![n_out], DType::F16));
    binds.push((q, f16_bytes(&d.q), BufferUsage::Activations));
    let kc = g.input(TensorDesc::new(vec![c.cap * row], dt));
    binds.push((kc, cache_bytes(dt, &d.k), BufferUsage::KvCache));
    let vc = if c.alias {
        kc
    } else {
        let vc = g.input(TensorDesc::new(vec![c.cap * row], dt));
        binds.push((vc, cache_bytes(dt, &d.v), BufferUsage::KvCache));
        vc
    };
    let sinks = c.sinks.then(|| {
        let sk = g.weight(f32d(c.nh));
        binds.push((
            sk,
            bytemuck::cast_slice(&d.sinks).to_vec(),
            BufferUsage::Weights,
        ));
        sk
    });
    let comp = comp_on.then(|| {
        let cache = g.input(TensorDesc::new(vec![d.c.len()], dt));
        binds.push((cache, cache_bytes(dt, &d.c), BufferUsage::KvCache));
        let bias = c.bias.then(|| {
            let cb = g.input(f32d(c.rows * c.len));
            binds.push((
                cb,
                bytemuck::cast_slice(&d.bias).to_vec(),
                BufferUsage::Activations,
            ));
            cb
        });
        CompSegment {
            cache,
            len: c.len as u32,
            ratio: c.ratio as u32,
            bias,
        }
    });
    let dst = g.output(f32d(n_out));
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: c.rows as u32,
        kv_len: c.kv_len() as u32,
        n_head: c.nh as u32,
        n_kv: c.nkv as u32,
        head_dim: c.hd as u32,
        scale: c.scale(),
        mask: c.mask(),
        pos: c.pos as u32,
        sinks,
        key_bias: None,
        comp,
    });
    exec_bytes(be, &g, &binds, dst, n_out)
}

/// The same attention as ONE segment, the way the reference builds it: one cache holding raw
/// positions `0..kv_len` then the `len` compressed rows, and an explicit `key_bias` carrying all
/// of the visibility (the raw window, the causal cut, the block rule and the segment's own bias).
/// A canvas over the whole cache makes the bias the only mask. CPU only: the Vulkan bias kernel
/// refuses a canvas.
fn comp_concat_run(be: &dyn Backend, c: &CompCase, d: &CompData) -> Vec<f32> {
    comp_concat_run_at(be, c, d, DType::F16)
}

/// [`comp_concat_run`] with both caches at `dt`.
fn comp_concat_run_at(be: &dyn Backend, c: &CompCase, d: &CompData, dt: DType) -> Vec<f32> {
    let (n_out, row, kv_len) = (c.rows * c.nh * c.hd, c.nkv * c.hd, c.kv_len());
    let total = kv_len + c.len;
    let gather = |src: &[f32]| -> Vec<f32> {
        let mut cat: Vec<f32> = (0..kv_len)
            .flat_map(|j| src[(j % c.cap) * row..][..row].iter().copied())
            .collect();
        cat.extend_from_slice(&d.c[..c.len * row]);
        cat
    };
    let mut kb = vec![f32::NEG_INFINITY; c.rows * total];
    for t in 0..c.rows {
        let abs = c.pos + t;
        kb[t * total + c.lo(t)..t * total + abs + 1].fill(0.0);
        for j in 0..((abs + 1) / c.ratio).min(c.len) {
            kb[t * total + kv_len + j] = if c.bias { d.bias[t * c.len + j] } else { 0.0 };
        }
    }
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![n_out], DType::F16));
    let kc = g.input(TensorDesc::new(vec![total * row], dt));
    let vc = g.input(TensorDesc::new(vec![total * row], dt));
    let bias = g.input(f32d(c.rows * total));
    let mut binds = vec![
        (q, f16_bytes(&d.q), BufferUsage::Activations),
        (kc, cache_bytes(dt, &gather(&d.k)), BufferUsage::KvCache),
        (vc, cache_bytes(dt, &gather(&d.v)), BufferUsage::KvCache),
        (
            bias,
            bytemuck::cast_slice(&kb).to_vec(),
            BufferUsage::Activations,
        ),
    ];
    let sinks = c.sinks.then(|| {
        let sk = g.weight(f32d(c.nh));
        binds.push((
            sk,
            bytemuck::cast_slice(&d.sinks).to_vec(),
            BufferUsage::Weights,
        ));
        sk
    });
    let dst = g.output(f32d(n_out));
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: c.rows as u32,
        kv_len: total as u32,
        n_head: c.nh as u32,
        n_kv: c.nkv as u32,
        head_dim: c.hd as u32,
        scale: c.scale(),
        mask: AttnMask::Canvas { lo: 0 },
        pos: c.pos as u32,
        sinks,
        key_bias: Some(bias),
        comp: None,
    });
    exec_bytes(be, &g, &binds, dst, n_out)
}

fn comp_cases() -> Vec<CompCase> {
    let mut v = Vec::new();
    // Prefill from position 0: rows 0-2 see no block, row 3 completes block 0 and row 7 block 1.
    let mut c = CompCase::new("csa prefill from 0, hd 48", 9, 0, 4, 2, 48, 4);
    (c.window, c.sinks, c.bias) = (4, true, true);
    v.push(c);
    // A raw ring shorter than the context, V4's one-cache K=V, block 15 completed at row 2.
    let mut c = CompCase::new("csa prefill on a raw ring, hd 48", 6, 61, 4, 2, 48, 4);
    (c.window, c.cap, c.sinks, c.alias) = (8, 13, true, true);
    v.push(c);
    let mut c = CompCase::new("csa prefill hd 512, no sinks, no bias", 4, 6, 4, 1, 512, 4);
    c.cap = 10;
    v.push(c);
    let mut c = CompCase::new("csa prefill hd 512, bias only", 3, 10, 4, 1, 512, 4);
    (c.window, c.bias) = (6, true);
    v.push(c);
    let mut c = CompCase::new("csa decode hd 48, bias only", 1, 40, 4, 2, 48, 4);
    (c.window, c.cap, c.bias) = (16, 16, true);
    v.push(c);
    let mut c = CompCase::new("csa decode hd 512, sinks and bias", 1, 202, 4, 1, 512, 4);
    (c.window, c.cap, c.sinks, c.bias) = (128, 128, true, true);
    v.push(c);
    // Row 2 (position 255) completes block 1.
    let mut c = CompCase::new("hca prefill across a block, hd 48", 5, 253, 4, 2, 48, 128);
    (c.window, c.cap, c.sinks) = (16, 20, true);
    v.push(c);
    let mut c = CompCase::new("hca decode hd 512", 1, 383, 4, 1, 512, 128);
    (c.window, c.cap, c.sinks, c.alias) = (128, 128, true, true);
    v.push(c);
    // Fewer committed rows than the last row could see: `len` cuts block 15 from rows 2-5, which
    // would otherwise read a spare row.
    let mut c = CompCase::new("len below the widest visible count", 6, 61, 4, 2, 48, 4);
    (c.window, c.cap, c.sinks) = (8, 13, true);
    c.len -= 1;
    v.push(c);
    // No block committed yet: the segment is empty.
    let mut c = CompCase::new("len 0", 3, 0, 4, 2, 48, 4);
    c.sinks = true;
    assert_eq!(c.len, 0);
    v.push(c);
    v
}

/// Smallest move a broken variant must make on a case before that case counts as evidence
/// against it.
const COMP_GAP: f64 = 1e-3;
/// CPU against the f64 definition.
const COMP_TOL: f64 = 1e-5;
/// Vulkan against the f64 definition (its scalar kernel sums in a different order).
const COMP_VK_TOL: f64 = 1e-4;

/// `Op::Attention`'s compressed segment equals the reference's construction — ONE attention
/// over the concatenated `[raw | compressed]` cache with the visibility in an explicit
/// `key_bias` — bit for bit on the CPU, and the f64 definition on CPU and Vulkan.
///
/// The case table covers prefill crossing block boundaries (so visibility differs per row),
/// decode, rows that see no block, an empty segment, a `len` below what the last rows could see,
/// a raw window shorter than the context (and a ring), with and without sinks and the segment
/// bias, head dims 48 and 512, and ratios 4 and 128. Every broken variant in [`CompVariant`] is asserted to move at least one case's output,
/// so passing here means the backends are not running any of them.
#[test]
fn attention_comp_segment_matches_concatenation_and_definition() {
    let cpu = infr_cpu::CpuBackend::new();
    let vk = gpu();
    let variants = [
        CompVariant::Ceil,
        CompVariant::Early,
        CompVariant::NoBias,
        CompVariant::NoSinkInDenominator,
        CompVariant::RawV,
        CompVariant::NoLenClamp,
    ];
    let mut exercised = vec![0usize; variants.len()];
    for c in comp_cases() {
        let name = c.name;
        let d = comp_data(&c);
        let want = comp_ref(&c, &d, CompVariant::Faithful);
        for (n, &var) in exercised.iter_mut().zip(&variants) {
            let gap = maxdiff64(&want, &comp_ref(&c, &d, var));
            if gap > COMP_GAP {
                *n += 1;
            }
            println!("comp {name}: {var:?} moves the output by {gap:e}");
        }

        let two = comp_run(&cpu, &c, &d, true);
        let cat = comp_concat_run(&cpu, &c, &d);
        assert_eq!(
            bits(&two),
            bits(&cat),
            "{name}: CPU two-segment attention is not the concatenated single segment, bit for bit"
        );
        let e = maxerr64(&two, &want);
        println!("comp {name}: cpu vs definition {e:e}");
        assert!(e < COMP_TOL, "{name}: CPU vs definition {e:e}");
        if c.len == 0 {
            assert_eq!(
                bits(&two),
                bits(&comp_run(&cpu, &c, &d, false)),
                "{name}: an empty segment changed the CPU output"
            );
        }

        if let Some(vk) = &vk {
            let got = comp_run(vk, &c, &d, true);
            let e = maxerr64(&got, &want);
            println!("comp {name}: vulkan vs definition {e:e}");
            assert!(e < COMP_VK_TOL, "{name}: Vulkan vs definition {e:e}");
            if c.len == 0 {
                let e = maxerr(&got, &comp_run(vk, &c, &d, false));
                assert!(
                    e < 1e-6,
                    "{name}: an empty segment moved the Vulkan output by {e:e}"
                );
            }
        }
    }
    for (n, var) in exercised.iter().zip(variants) {
        assert!(*n > 0, "no case distinguishes {var:?} from the definition");
    }
}

/// The host refuses the attention shapes no kernel can serve: [`check_attention`]'s rules, one
/// case per rule, each otherwise valid. Every refusal must name its own rule — checked on the
/// function itself and through execution on CPU and Vulkan — so deleting any one guard turns
/// exactly its case red, and an unrelated error cannot pass for it. The accepted op runs on both
/// backends as the control.
#[test]
fn every_unservable_attention_shape_is_refused_by_its_own_rule() {
    let c = CompCase::new("refusal", 2, 6, 2, 1, 8, 4);
    let (rows, kv_len) = (c.rows as u32, c.kv_len() as u32);
    // Declares the graph's tensors (all used by some case) and pushes `op(..)`.
    let build = |mk: &dyn Fn(&mut Graph) -> (Op, TensorId)| {
        let mut g = Graph::new();
        let (op, out) = mk(&mut g);
        g.push(op);
        (g, out)
    };
    struct Ids {
        q: TensorId,
        kc: TensorId,
        cache: TensorId,
        dst: TensorId,
    }
    let base = |g: &mut Graph, cache_desc: TensorDesc| Ids {
        q: g.input(TensorDesc::new(vec![2 * 2 * 8], DType::F16)),
        kc: g.input(TensorDesc::new(vec![c.cap * 8], DType::F16)),
        cache: g.input(cache_desc),
        dst: g.output(f32d(2 * 2 * 8)),
    };
    let attn = |ids: &Ids, mask, key_bias, comp| Op::Attention {
        q: ids.q,
        k_cache: ids.kc,
        v_cache: ids.kc,
        dst: ids.dst,
        rows,
        kv_len,
        n_head: 2,
        n_kv: 1,
        head_dim: 8,
        scale: c.scale(),
        mask,
        pos: 6,
        sinks: None,
        key_bias,
        comp,
    };
    let f16_rows = |n: usize| TensorDesc::new(vec![n * 8], DType::F16);
    let seg = |cache, bias| CompSegment {
        cache,
        len: 2,
        ratio: 4,
        bias,
    };
    // (rule, the text its refusal must contain, graph builder)
    type Mk<'a> = Box<dyn Fn(&mut Graph) -> (Op, TensorId) + 'a>;
    let accepted: Mk = Box::new(|g| {
        let ids = base(g, f16_rows(2));
        let b = g.input(f32d(2 * 2));
        let op = attn(&ids, AttnMask::Causal, None, Some(seg(ids.cache, Some(b))));
        (op, ids.dst)
    });
    let cases: Vec<(&str, &str, Mk)> = vec![
        (
            "ratio 0",
            "comp: ratio 0",
            Box::new(|g| {
                let ids = base(g, f16_rows(2));
                let s = CompSegment {
                    ratio: 0,
                    ..seg(ids.cache, None)
                };
                (attn(&ids, AttnMask::Causal, None, Some(s)), ids.dst)
            }),
        ),
        (
            "len past the cache rows",
            "rows but len is",
            Box::new(|g| {
                let ids = base(g, f16_rows(1));
                (
                    attn(&ids, AttnMask::Causal, None, Some(seg(ids.cache, None))),
                    ids.dst,
                )
            }),
        ),
        (
            "cache not whole rows",
            "not whole rows",
            Box::new(|g| {
                let ids = base(g, TensorDesc::new(vec![2 * 8 + 3], DType::F16));
                (
                    attn(&ids, AttnMask::Causal, None, Some(seg(ids.cache, None))),
                    ids.dst,
                )
            }),
        ),
        (
            "cache dtype differs from the raw cache",
            "every tier shares one cache dtype",
            Box::new(|g| {
                let ids = base(g, TensorDesc::new(vec![2 * 8], DType::F32));
                (
                    attn(&ids, AttnMask::Causal, None, Some(seg(ids.cache, None))),
                    ids.dst,
                )
            }),
        ),
        (
            "bias shorter than rows x len",
            "comp: the bias holds 3 elements",
            Box::new(|g| {
                let ids = base(g, f16_rows(2));
                let b = g.input(f32d(3));
                let op = attn(&ids, AttnMask::Causal, None, Some(seg(ids.cache, Some(b))));
                (op, ids.dst)
            }),
        ),
        (
            // A TopkMask run at a wider kv_len than the segment's len.
            "bias longer than rows x len",
            "comp: the bias holds 6 elements",
            Box::new(|g| {
                let ids = base(g, f16_rows(2));
                let b = g.input(f32d(2 * 3));
                let op = attn(&ids, AttnMask::Causal, None, Some(seg(ids.cache, Some(b))));
                (op, ids.dst)
            }),
        ),
        (
            "bias not f32",
            "comp: the bias must be F32",
            Box::new(|g| {
                let ids = base(g, f16_rows(2));
                let b = g.input(TensorDesc::new(vec![2 * 2], DType::F16));
                let op = attn(&ids, AttnMask::Causal, None, Some(seg(ids.cache, Some(b))));
                (op, ids.dst)
            }),
        ),
        (
            "a raw key_bias beside the segment",
            "key_bias is set too",
            Box::new(|g| {
                let ids = base(g, f16_rows(2));
                let kb = g.input(f32d(2 * kv_len as usize));
                let op = attn(&ids, AttnMask::Causal, Some(kb), Some(seg(ids.cache, None)));
                (op, ids.dst)
            }),
        ),
        (
            "a canvas mask",
            "AttnMask::Canvas",
            Box::new(|g| {
                let ids = base(g, f16_rows(2));
                let op = attn(
                    &ids,
                    AttnMask::Canvas { lo: 0 },
                    None,
                    Some(seg(ids.cache, None)),
                );
                (op, ids.dst)
            }),
        ),
        (
            "a raw key_bias longer than rows x kv_len",
            "key_bias: the bias holds",
            Box::new(|g| {
                let ids = base(g, f16_rows(2));
                let kb = g.input(f32d(2 * kv_len as usize + 1));
                (attn(&ids, AttnMask::Causal, Some(kb), None), ids.dst)
            }),
        ),
        (
            "a raw key_bias not f32",
            "key_bias: the bias must be F32",
            Box::new(|g| {
                let ids = base(g, f16_rows(2));
                let kb = g.input(TensorDesc::new(vec![2 * kv_len as usize], DType::F16));
                (attn(&ids, AttnMask::Causal, Some(kb), None), ids.dst)
            }),
        ),
    ];
    let cpu = infr_cpu::CpuBackend::new();
    let vk = gpu();
    let (g, out) = build(&*accepted);
    assert_eq!(check_attention(&g, &g.ops[0]), Ok(()));
    assert_eq!(exec_zeroed(&cpu, &g, out), Ok(()), "cpu: the control op");
    if let Some(vk) = &vk {
        assert_eq!(exec_zeroed(vk, &g, out), Ok(()), "vulkan: the control op");
    }
    for (what, rule, mk) in &cases {
        let (g, out) = build(&**mk);
        let err = check_attention(&g, &g.ops[0]).expect_err(what);
        println!("refusal ({what}): {err}");
        assert!(
            err.contains(rule),
            "{what}: refused for another reason: {err}"
        );
        let mut backends: Vec<(&str, &dyn Backend)> = vec![("cpu", &cpu)];
        if let Some(vk) = &vk {
            backends.push(("vulkan", vk));
        }
        for (name, be) in backends {
            let err = exec_zeroed(be, &g, out).expect_err(what);
            assert!(
                err.contains(rule),
                "{name}: {what}: refused for another reason: {err}"
            );
        }
    }
}

/// The paths V4's compressed attention takes at real lengths, on Vulkan (and CPU) against the f64
/// definition: more visible compressed keys than one kernel tile holds, so the online softmax
/// folds several compressed tiles; compressed values growing to several times the raw ones along
/// the cache, so each later tile raises the running max and must rescale the accumulator; a row
/// whose whole middle tile the bias masks to `-inf`; and a row whose EVERY compressed key is
/// masked (with no sink, the raw keys alone carry it). Head dims 64 and 512, with and without
/// sinks.
#[test]
fn compressed_attention_over_several_tiles_matches_the_definition() {
    // Rows at positions 9002 and 9003 see 2250 and 2251 blocks: three tiles of the kernel.
    const POS: usize = 9002;
    // The kernel's compressed tile; the masked tile of row 0 is the second one.
    const TILE: usize = 1024;
    let cpu = infr_cpu::CpuBackend::new();
    let vk = gpu();
    for hd in [64, 512] {
        for sinks in [false, true] {
            let mut c = CompCase::new("multi-tile", 2, POS, 2, 1, hd, 4);
            (c.window, c.cap, c.sinks, c.bias) = (128, 130, sinks, true);
            assert!(c.len > 2 * TILE, "the case must span three tiles");
            let mut d = comp_data(&c);
            // Grow the compressed rows to four times the raw scale toward the end of the cache.
            let row = c.nkv * c.hd;
            for (j, r) in d.c.chunks_mut(row).take(c.len).enumerate() {
                let grow = 1.0 + 3.0 * j as f32 / c.len as f32;
                for v in r {
                    *v = half::f16::from_f32(*v * grow).to_f32();
                }
            }
            for j in 0..c.len {
                d.bias[j] = if (TILE..2 * TILE).contains(&j) || j % 7 == 0 {
                    f32::NEG_INFINITY
                } else {
                    (j % 5) as f32 * 0.25 - 0.5
                };
                d.bias[c.len + j] = f32::NEG_INFINITY;
            }
            let name = format!("hd {hd}, sinks {sinks}");
            let want = comp_ref(&c, &d, CompVariant::Faithful);
            let gap = maxdiff64(&want, &comp_ref(&c, &d, CompVariant::NoBias));
            assert!(gap > COMP_GAP, "{name}: the bias does not bite ({gap:e})");
            let e = maxerr64(&comp_run(&cpu, &c, &d, true), &want);
            println!("multi-tile {name}: cpu vs definition {e:e}");
            assert!(e < COMP_TOL, "multi-tile {name}: CPU vs definition {e:e}");
            if let Some(vk) = &vk {
                let t = std::time::Instant::now();
                let got = comp_run(vk, &c, &d, true);
                let e = maxerr64(&got, &want);
                println!(
                    "multi-tile {name}: vulkan vs definition {e:e} ({:?})",
                    t.elapsed()
                );
                assert!(
                    e < COMP_VK_TOL,
                    "multi-tile {name}: Vulkan vs definition {e:e}"
                );
            }
        }
    }
}

/// The CPU attends only the compressed keys whose bias is finite, and converts only the cache
/// rows some query keeps: with most of a long segment masked it must give, bit for bit, what the
/// concatenated single segment gives (whose raw path scores and weighs every key, the masked ones
/// at exactly 0), and the f64 definition. Each query row keeps a different set — a sparse one
/// spread from the first block to the last visible one, kept keys interleaved one for one with
/// masked ones, one whose kept count leaves a partial group of keys, and one with every key
/// masked — so the rows the op converts are a union no single row's set describes. Two kv heads,
/// so a converted row holds both heads' halves. Caches at f16 and f32 (converted row by row) and
/// bf16 (converted as a prefix).
#[test]
fn attention_comp_segment_skips_masked_keys() {
    let cpu = infr_cpu::CpuBackend::new();
    for sinks in [false, true] {
        let mut c = CompCase::new("masked keys", 4, 4093, 4, 2, 64, 4);
        (c.window, c.cap, c.sinks, c.bias) = (64, 70, sinks, true);
        let mut d = comp_data(&c);
        let mut kept = [0usize; 4];
        for (t, kept) in kept.iter_mut().enumerate().take(c.rows) {
            let n_vis = (c.pos + t + 1) / c.ratio;
            for j in 0..c.len {
                let keep = match t {
                    0 => j % 97 == 0 || j + 1 == n_vis,
                    1 => j % 2 == 1,
                    2 => (500..507).contains(&j),
                    _ => false,
                };
                let b = &mut d.bias[t * c.len + j];
                if !keep {
                    *b = f32::NEG_INFINITY;
                } else if !b.is_finite() {
                    *b = 0.25;
                }
                *kept += usize::from(keep && j < n_vis);
            }
        }
        assert!(
            kept[0] > 4 && kept[0] * 20 < c.len,
            "row 0 keeps few: {kept:?}"
        );
        assert_eq!(kept[2] % 4, 3, "row 2 leaves a partial group");
        assert_eq!(kept[3], 0);
        let want = comp_ref(&c, &d, CompVariant::Faithful);
        let gap = maxdiff64(&want, &comp_ref(&c, &d, CompVariant::NoBias));
        assert!(
            gap > COMP_GAP,
            "sinks {sinks}: the bias does not bite ({gap:e})"
        );
        for dt in [DType::F16, DType::F32, DType::Bf16] {
            let name = format!("sinks {sinks}, {dt:?}");
            let two = comp_run_at(&cpu, &c, &d, true, dt);
            assert_eq!(
                bits(&two),
                bits(&comp_concat_run_at(&cpu, &c, &d, dt)),
                "{name}: skipping masked keys changed the output"
            );
            // The data is f16-exact, which bf16 is not.
            if dt != DType::Bf16 {
                let e = maxerr64(&two, &want);
                println!("masked keys {name}: cpu vs definition {e:e}");
                assert!(e < COMP_TOL, "masked keys {name}: CPU vs definition {e:e}");
            }
        }
    }
}

/// The V4 CSA chain end to end: `Op::LightningIndexer` (ratio 4) over the LID cache, its indices
/// expanded by `Op::TopkMask` into the segment's bias, then the two-segment `Op::Attention` —
/// against the same chain from the definitions (the indexer's f64 selection, a 0/-inf mask,
/// [`comp_ref`]). `top_k` is below every row's visible count, so the mask removes keys the
/// causal rule alone would show, which the test asserts moves the output.
#[test]
fn the_indexer_selection_masks_two_segment_attention_as_defined() {
    let cpu = infr_cpu::CpuBackend::new();
    // Positions 37..40 see 9, 9, 10, 10 blocks.
    let mut c = CompCase::new("chain", 4, 37, 4, 1, 48, 4);
    (c.window, c.sinks, c.bias) = (8, true, true);
    let (i_heads, i_hd, top_k) = (4usize, 8usize, 4usize);
    let i_scale = 1.0 / ((i_hd * i_heads) as f32).sqrt();
    let keys: Vec<Vec<f32>> = (0..c.len).map(|j| lidx_key_at(j, i_hd)).collect();
    let iq: Vec<f32> = (0..c.rows * i_heads * i_hd)
        .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) / 8.0)
        .collect();
    let iw: Vec<f32> = (0..c.rows * i_heads)
        .map(|i| (((i * 5 + 1) % 9) as f32 - 4.0) / 4.0)
        .collect();
    let (sel, scores) = lightning_indexer_ref(
        &iq, &keys, &iw, c.rows, i_heads, i_hd, c.len, top_k, i_scale, c.pos, c.ratio,
    );
    for (t, sc) in scores.iter().enumerate() {
        let hi = ((c.pos + t + 1) / c.ratio).min(c.len);
        assert!(top_k < hi, "row {t}: top_k must be below the visible count");
        assert_scores_separated(sc, hi, &format!("chain row {t}"));
    }
    let mut d = comp_data(&c);
    d.bias = vec![f32::NEG_INFINITY; c.rows * c.len];
    for t in 0..c.rows {
        for &j in &sel[t * top_k..][..top_k] {
            d.bias[t * c.len + j as usize] = 0.0;
        }
    }
    let want = comp_ref(&c, &d, CompVariant::Faithful);
    let gap = maxdiff64(&want, &comp_ref(&c, &d, CompVariant::NoBias));
    println!("chain: the top-k mask moves the output by {gap:e}");
    assert!(gap > COMP_GAP, "the top-k mask does not bite ({gap:e})");

    let n_out = c.rows * c.nh * c.hd;
    let mut g = Graph::new();
    let q_idx = g.input(f32d(iq.len()));
    let w_idx = g.input(f32d(iw.len()));
    let lid = g.input(TensorDesc::new(vec![c.len * i_hd], DType::F16));
    let idx = g.internal(TensorDesc::new(vec![c.rows * top_k], DType::I32));
    let bias = g.internal(f32d(c.rows * c.len));
    let q = g.input(TensorDesc::new(vec![n_out], DType::F16));
    let kc = g.input(TensorDesc::new(vec![d.k.len()], DType::F16));
    let vc = g.input(TensorDesc::new(vec![d.v.len()], DType::F16));
    let sk = g.weight(f32d(c.nh));
    let cache = g.input(TensorDesc::new(vec![d.c.len()], DType::F16));
    let dst = g.output(f32d(n_out));
    g.push(Op::LightningIndexer {
        q: q_idx,
        k_cache: lid,
        weights: w_idx,
        dst: idx,
        rows: c.rows as u32,
        kv_len: c.len as u32,
        n_head: i_heads as u32,
        head_dim: i_hd as u32,
        top_k: top_k as u32,
        scale: i_scale,
        pos: c.pos as u32,
        block_ratio: c.ratio as u32,
    });
    g.push(Op::TopkMask {
        idx,
        dst: bias,
        rows: c.rows as u32,
        kv_len: c.len as u32,
        top_k: top_k as u32,
        block_ratio: 1,
        pos: c.pos as u32,
        select_tail: false,
    });
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: c.rows as u32,
        kv_len: c.kv_len() as u32,
        n_head: c.nh as u32,
        n_kv: c.nkv as u32,
        head_dim: c.hd as u32,
        scale: c.scale(),
        mask: c.mask(),
        pos: c.pos as u32,
        sinks: Some(sk),
        key_bias: None,
        comp: Some(CompSegment {
            cache,
            len: c.len as u32,
            ratio: c.ratio as u32,
            bias: Some(bias),
        }),
    });
    let binds = [
        (
            q_idx,
            bytemuck::cast_slice(&iq).to_vec(),
            BufferUsage::Activations,
        ),
        (
            w_idx,
            bytemuck::cast_slice(&iw).to_vec(),
            BufferUsage::Activations,
        ),
        (lid, f16_bytes(&keys.concat()), BufferUsage::KvCache),
        (q, f16_bytes(&d.q), BufferUsage::Activations),
        (kc, f16_bytes(&d.k), BufferUsage::KvCache),
        (vc, f16_bytes(&d.v), BufferUsage::KvCache),
        (
            sk,
            bytemuck::cast_slice(&d.sinks).to_vec(),
            BufferUsage::Weights,
        ),
        (cache, f16_bytes(&d.c), BufferUsage::KvCache),
    ];
    let got = exec_bytes(&cpu, &g, &binds, dst, n_out);
    let e = maxerr64(&got, &want);
    println!("chain: cpu vs definition {e:e}");
    assert!(e < COMP_TOL, "chain: CPU vs definition {e:e}");
    if let Some(vk) = gpu() {
        let got = exec_bytes(&vk, &g, &binds, dst, n_out);
        let e = maxerr64(&got, &want);
        println!("chain: vulkan vs definition {e:e}");
        assert!(e < COMP_VK_TOL, "chain: Vulkan vs definition {e:e}");
    }
}

/// Fast-kernel `Op::Attention` with `sinks: Some(_)` across decode split-K, small-M partial
/// split-K, coopmat flash prefill (causal), non-FA prefill (SWA), and non-coopmat flash (`nc_fa`,
/// causal & SWA), with multiple KV heads, sliding/full mixes, non-trivial per-head sinks, and
/// both F16 and Q8_0 KV caches. Asserts parity against CPU AND that the fast kernels ran (never
/// falling back to scalar `attn_kv_sinks`).
#[cfg(vulkan_backend)]
#[test]
fn attention_sinks_fast_tiers_match_cpu_and_avoid_scalar_fallback() {
    let Some(vk) = gpu() else {
        return;
    };
    let mut cfg_nc = infr_core::config::Config::default();
    cfg_nc.kernels.vulkan.coopmat = false;
    let vk_nc = infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(cfg_nc))
        .expect("vulkan non-coopmat backend");
    let cpu = infr_cpu::CpuBackend::new();

    let (nh, nkv, hd) = (8usize, 2usize, 128usize);
    let kv_len = 256usize;
    let cap_rows = 320usize;
    let scale = 1.0 / (hd as f32).sqrt();
    // Distinct non-trivial per-head sinks: dominant positive, negative, and moderate.
    let sinks_vals: Vec<f32> = vec![4.0, -2.5, 1.25, 0.0, 3.5, -1.0, 2.25, -4.0];

    let k_raw = synth(kv_len * nkv * hd, 301);
    let v_raw = synth(kv_len * nkv * hd, 302);
    let mut k_pad = k_raw.clone();
    k_pad.resize(cap_rows * nkv * hd, 0.0);
    let mut v_pad = v_raw.clone();
    v_pad.resize(cap_rows * nkv * hd, 0.0);

    let run_attn = |be: &dyn Backend,
                    rows: usize,
                    pos: usize,
                    mask: AttnMask,
                    kv_dt: DType,
                    with_sinks: bool|
     -> Vec<f32> {
        let q_raw = synth(rows * nh * hd, 400 + rows);
        let q_f16 = f16_bytes(&q_raw);
        let mut g = Graph::new();
        // Use Internal padded tensors (populated via Copy from Input) so coopmat Flash and Nonfa
        // prefill tiers admit rows >= 64 just like the real model graph.
        let q_in = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F16));
        let q_int = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F16));
        g.push(Op::Copy {
            src: q_in,
            dst: q_int,
            src_off: 0,
            dst_off: 0,
            n: (rows * nh * hd) as u32,
        });
        let kc = g.input(TensorDesc::new(vec![cap_rows * nkv * hd], kv_dt));
        let vc = g.input(TensorDesc::new(vec![cap_rows * nkv * hd], kv_dt));
        let sk = with_sinks.then(|| g.weight(f32d(nh)));
        let dst_int = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        g.push(Op::Attention {
            q: q_int,
            k_cache: kc,
            v_cache: vc,
            dst: dst_int,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask,
            pos: pos as u32,
            sinks: sk,
            key_bias: None,
            comp: None,
        });
        g.push(Op::Copy {
            src: dst_int,
            dst,
            src_off: 0,
            dst_off: 0,
            n: (rows * nh * hd) as u32,
        });

        // Fill KV cache via WriteKv so Q8_0 planar layout matches the backend's own format.
        let mut wg = Graph::new();
        let kw_src = wg.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F32));
        let vw_src = wg.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F32));
        let kw_dst = wg.input(TensorDesc::new(vec![cap_rows * nkv * hd], kv_dt));
        let vw_dst = wg.input(TensorDesc::new(vec![cap_rows * nkv * hd], kv_dt));
        wg.push(Op::WriteKv {
            src: kw_src,
            cache: kw_dst,
            rows: kv_len as u32,
            row_stride: (nkv * hd) as u32,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        wg.push(Op::WriteKv {
            src: vw_src,
            cache: vw_dst,
            rows: kv_len as u32,
            row_stride: (nkv * hd) as u32,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        let wplan = be.compile(&wg).expect("compile write_kv");
        let ksb = be.alloc(k_raw.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(ksb.as_ref(), bytemuck::cast_slice(&k_raw))
            .unwrap();
        let vsb = be.alloc(v_raw.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(vsb.as_ref(), bytemuck::cast_slice(&v_raw))
            .unwrap();
        let kv_elems = cap_rows * nkv * hd;
        let kv_bytes = match kv_dt {
            DType::F16 => kv_elems * 2,
            DType::Q8_0 => kv_elems + (kv_elems / 32) * 2,
            _ => unreachable!(),
        };
        let kcb = be.alloc(kv_bytes, BufferUsage::KvCache).unwrap();
        let vcb = be.alloc(kv_bytes, BufferUsage::KvCache).unwrap();
        be.upload(kcb.as_ref(), &vec![0u8; kv_bytes]).unwrap();
        be.upload(vcb.as_ref(), &vec![0u8; kv_bytes]).unwrap();
        let mut wb = Bindings::new();
        wb.bind(kw_src, ksb.as_ref());
        wb.bind(vw_src, vsb.as_ref());
        wb.bind(kw_dst, kcb.as_ref());
        wb.bind(vw_dst, vcb.as_ref());
        be.execute(wplan.as_ref(), &wb).expect("execute write_kv");

        let plan = be.compile(&g).expect("compile attention");
        let qb = be.alloc(q_f16.len(), BufferUsage::Activations).unwrap();
        be.upload(qb.as_ref(), &q_f16).unwrap();
        let skb = sk.map(|_| {
            let b = be.alloc(nh * 4, BufferUsage::Weights).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(&sinks_vals))
                .unwrap();
            b
        });
        let ob = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
        let mut binds = Bindings::new();
        binds.bind(q_in, qb.as_ref());
        binds.bind(kc, kcb.as_ref());
        binds.bind(vc, vcb.as_ref());
        if let (Some(id), Some(buf)) = (sk, skb.as_ref()) {
            binds.bind(id, buf.as_ref());
        }
        binds.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &binds)
            .expect("execute attention");
        let mut out = vec![0f32; rows * nh * hd];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        out
    };

    let cases: &[(
        &str,
        &infr_vulkan::VulkanBackend,
        usize,
        usize,
        AttnMask,
        DType,
    )] = &[
        (
            "decode_f16_causal",
            &vk,
            1,
            kv_len - 1,
            AttnMask::Causal,
            DType::F16,
        ),
        (
            "decode_f16_swa",
            &vk,
            1,
            kv_len - 1,
            AttnMask::SlidingWindow(96),
            DType::F16,
        ),
        (
            "decode_q8_causal",
            &vk,
            1,
            kv_len - 1,
            AttnMask::Causal,
            DType::Q8_0,
        ),
        (
            "partial_m4_f16_causal",
            &vk,
            4,
            kv_len - 4,
            AttnMask::Causal,
            DType::F16,
        ),
        (
            "partial_m4_f16_swa",
            &vk,
            4,
            kv_len - 4,
            AttnMask::SlidingWindow(96),
            DType::F16,
        ),
        (
            "flash_m64_f16_causal",
            &vk,
            64,
            kv_len - 64,
            AttnMask::Causal,
            DType::F16,
        ),
        (
            "flash_m64_q8_causal",
            &vk,
            64,
            kv_len - 64,
            AttnMask::Causal,
            DType::Q8_0,
        ),
        (
            "nonfa_m64_f16_swa",
            &vk,
            64,
            kv_len - 64,
            AttnMask::SlidingWindow(96),
            DType::F16,
        ),
        (
            "ncfa_m64_f16_causal",
            &vk_nc,
            64,
            kv_len - 64,
            AttnMask::Causal,
            DType::F16,
        ),
        (
            "ncfa_m64_f16_swa",
            &vk_nc,
            64,
            kv_len - 64,
            AttnMask::SlidingWindow(96),
            DType::F16,
        ),
    ];

    for &(label, be_vk, rows, pos, mask, kv_dt) in cases {
        let want = run_attn(&cpu, rows, pos, mask, kv_dt, true);
        let want_no_sinks = run_attn(&cpu, rows, pos, mask, kv_dt, false);
        assert!(
            maxerr(&want, &want_no_sinks) > 1e-2,
            "{label}: sinks did not move CPU output"
        );
        let got = run_attn(be_vk, rows, pos, mask, kv_dt, true);
        let e = maxerr(&got, &want);
        println!("Attention fast sinks {label}: max_err={e:e}");
        let tol = if kv_dt == DType::Q8_0 { 4e-3 } else { 2e-3 };
        assert!(
            e < tol,
            "Attention fast sinks {label}: Vulkan vs CPU max_err={e:e} (tol {tol:e})"
        );
    }

    let built = vk.built_kernel_names();
    assert!(
        built.contains(&"attn_combine_sinks"),
        "expected fast split-K combine with sinks, got {built:?}"
    );
    assert!(
        built.contains(&"attn_flash_combine_sinks"),
        "expected fast flash combine with sinks, got {built:?}"
    );
    assert!(
        built.contains(&"attn_softmax_sinks"),
        "expected fast nonfa softmax with sinks, got {built:?}"
    );
    assert!(
        !built.iter().any(|k| k.starts_with("attn_kv")),
        "sinks fast tiers must not fall back to scalar attn_kv: {built:?}"
    );

    let built_nc = vk_nc.built_kernel_names();
    assert!(
        built_nc.contains(&"attn_nc_fa_hd128_sinks"),
        "expected fast nc_fa sinks kernel, got {built_nc:?}"
    );
    assert!(
        !built_nc.iter().any(|k| k.starts_with("attn_kv")),
        "nc_fa sinks must not fall back to scalar attn_kv: {built_nc:?}"
    );
}

/// Record-once decode replay for `Op::Attention { sinks: Some(_), .. }` (mixing a full causal
/// layer and a sliding-window layer with multiple KV heads) must be accepted by `decode_eligible`,
/// dispatch `attn_combine_live_sinks` (not scalar `attn_kv`), agree with CPU, and match
/// re-recorded static decode bit-for-bit across consecutive decode steps.
#[cfg(vulkan_backend)]
#[test]
fn attention_sinks_decode_replay_is_bit_identical_to_static() {
    let Some(vk_replay) = gpu() else {
        return;
    };
    let mut cfg_static = infr_core::config::Config::default();
    cfg_static.kernels.vulkan.replay = false;
    let vk_static = infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(cfg_static))
        .expect("vulkan static backend");
    let cpu = infr_cpu::CpuBackend::new();

    let (nh, nkv, hd) = (8usize, 2usize, 128usize);
    let cap_rows = 512usize;
    let start_pos = 196usize;
    let steps = 4usize;
    let scale = 1.0 / (hd as f32).sqrt();
    let sinks_full: Vec<f32> = vec![3.5, -2.0, 1.0, 0.5, 4.0, -1.5, 2.0, -3.0];
    let sinks_swa: Vec<f32> = vec![-1.0, 2.5, 0.0, 3.0, -2.5, 1.5, 4.5, -0.5];

    let k_init = synth(start_pos * nkv * hd, 501);
    let v_init = synth(start_pos * nkv * hd, 502);
    let mut k_pad = k_init.clone();
    k_pad.resize(cap_rows * nkv * hd, 0.0);
    let mut v_pad = v_init.clone();
    v_pad.resize(cap_rows * nkv * hd, 0.0);
    let k_init_f16 = f16_bytes(&k_pad);
    let v_init_f16 = f16_bytes(&v_pad);

    let build_step = |pos: usize| {
        let mut g = Graph::new();
        let q_in = g.input(f32d(nh * hd));
        let k_in = g.input(f32d(nkv * hd));
        let v_in = g.input(f32d(nkv * hd));
        let norm_w = g.weight(f32d(hd));
        let positions = g.input(TensorDesc::new(vec![1], DType::I32));
        let q_roped = g.internal(TensorDesc::new(vec![nh * hd], DType::F16));
        let k_roped_full = g.internal(TensorDesc::new(vec![nkv * hd], DType::F16));
        let k_roped_swa = g.internal(TensorDesc::new(vec![nkv * hd], DType::F16));
        let kc_full = g.input(TensorDesc::new(vec![cap_rows * nkv * hd], DType::F16));
        let vc_full = g.input(TensorDesc::new(vec![cap_rows * nkv * hd], DType::F16));
        let kc_swa = g.input(TensorDesc::new(vec![cap_rows * nkv * hd], DType::F16));
        let vc_swa = g.input(TensorDesc::new(vec![cap_rows * nkv * hd], DType::F16));
        let sk_full = g.weight(f32d(nh));
        let sk_swa = g.weight(f32d(nh));
        let out_full = g.internal(f32d(nh * hd));
        let out_swa = g.internal(f32d(nh * hd));
        let dst = g.output(f32d(nh * hd));
        g.push(Op::QkNormRope {
            x: q_in,
            weight: norm_w,
            positions,
            dst: q_roped,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 10000.0,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::QkNormRope {
            x: k_in,
            weight: norm_w,
            positions,
            dst: k_roped_full,
            rows: 1,
            n_head: nkv as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 10000.0,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::WriteKv {
            src: k_roped_full,
            cache: kc_full,
            rows: 1,
            row_stride: (nkv * hd) as u32,
            pos: pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: v_in,
            cache: vc_full,
            rows: 1,
            row_stride: (nkv * hd) as u32,
            pos: pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Attention {
            q: q_roped,
            k_cache: kc_full,
            v_cache: vc_full,
            dst: out_full,
            rows: 1,
            kv_len: (pos + 1) as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::Causal,
            pos: pos as u32,
            sinks: Some(sk_full),
            key_bias: None,
            comp: None,
        });
        g.push(Op::QkNormRope {
            x: k_in,
            weight: norm_w,
            positions,
            dst: k_roped_swa,
            rows: 1,
            n_head: nkv as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 10000.0,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::WriteKv {
            src: k_roped_swa,
            cache: kc_swa,
            rows: 1,
            row_stride: (nkv * hd) as u32,
            pos: pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: v_in,
            cache: vc_swa,
            rows: 1,
            row_stride: (nkv * hd) as u32,
            pos: pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Attention {
            q: q_roped,
            k_cache: kc_swa,
            v_cache: vc_swa,
            dst: out_swa,
            rows: 1,
            kv_len: (pos + 1) as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::SlidingWindow(96),
            pos: pos as u32,
            sinks: Some(sk_swa),
            key_bias: None,
            comp: None,
        });
        g.push(Op::Add {
            a: out_full,
            b: out_swa,
            dst,
            n: (nh * hd) as u32,
        });
        (
            g, q_in, k_in, v_in, norm_w, positions, kc_full, vc_full, kc_swa, vc_swa, sk_full,
            sk_swa, dst,
        )
    };

    let norm_w_vals = vec![1.0f32; hd];
    let run_seq = |be: &dyn Backend, reuse_plan: bool| -> Vec<Vec<f32>> {
        let kc_full_b = be.alloc(k_init_f16.len(), BufferUsage::KvCache).unwrap();
        let vc_full_b = be.alloc(v_init_f16.len(), BufferUsage::KvCache).unwrap();
        let kc_swa_b = be.alloc(k_init_f16.len(), BufferUsage::KvCache).unwrap();
        let vc_swa_b = be.alloc(v_init_f16.len(), BufferUsage::KvCache).unwrap();
        be.upload(kc_full_b.as_ref(), &k_init_f16).unwrap();
        be.upload(vc_full_b.as_ref(), &v_init_f16).unwrap();
        be.upload(kc_swa_b.as_ref(), &k_init_f16).unwrap();
        be.upload(vc_swa_b.as_ref(), &v_init_f16).unwrap();
        let norm_w_b = be.alloc(hd * 4, BufferUsage::Weights).unwrap();
        be.upload(norm_w_b.as_ref(), bytemuck::cast_slice(&norm_w_vals))
            .unwrap();
        let sk_full_b = be.alloc(nh * 4, BufferUsage::Weights).unwrap();
        let sk_swa_b = be.alloc(nh * 4, BufferUsage::Weights).unwrap();
        be.upload(sk_full_b.as_ref(), bytemuck::cast_slice(&sinks_full))
            .unwrap();
        be.upload(sk_swa_b.as_ref(), bytemuck::cast_slice(&sinks_swa))
            .unwrap();
        let qb = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
        let kb = be.alloc(nkv * hd * 4, BufferUsage::Activations).unwrap();
        let vb = be.alloc(nkv * hd * 4, BufferUsage::Activations).unwrap();
        let pos_b = be.alloc(4, BufferUsage::Activations).unwrap();
        let ob = be.alloc(nh * hd * 4, BufferUsage::Readback).unwrap();

        let (
            g0,
            q_in,
            k_in,
            v_in,
            norm_w,
            positions,
            kc_full,
            vc_full,
            kc_swa,
            vc_swa,
            sk_full,
            sk_swa,
            dst,
        ) = build_step(start_pos);
        let plan0 = reuse_plan.then(|| be.compile(&g0).expect("compile replay plan"));

        let mut outs = Vec::with_capacity(steps);
        for s in 0..steps {
            let pos = start_pos + s;
            let qv = synth(nh * hd, 600 + s);
            let kv = synth(nkv * hd, 700 + s);
            let vv = synth(nkv * hd, 800 + s);
            let pos_i32 = [pos as i32];
            be.upload(qb.as_ref(), bytemuck::cast_slice(&qv)).unwrap();
            be.upload(kb.as_ref(), bytemuck::cast_slice(&kv)).unwrap();
            be.upload(vb.as_ref(), bytemuck::cast_slice(&vv)).unwrap();
            be.upload(pos_b.as_ref(), bytemuck::cast_slice(&pos_i32))
                .unwrap();
            if let Some(plan) = plan0.as_ref() {
                let mut binds = Bindings::new();
                binds.bind(q_in, qb.as_ref());
                binds.bind(k_in, kb.as_ref());
                binds.bind(v_in, vb.as_ref());
                binds.bind(norm_w, norm_w_b.as_ref());
                binds.bind(positions, pos_b.as_ref());
                binds.bind(kc_full, kc_full_b.as_ref());
                binds.bind(vc_full, vc_full_b.as_ref());
                binds.bind(kc_swa, kc_swa_b.as_ref());
                binds.bind(vc_swa, vc_swa_b.as_ref());
                binds.bind(sk_full, sk_full_b.as_ref());
                binds.bind(sk_swa, sk_swa_b.as_ref());
                binds.bind(dst, ob.as_ref());
                be.execute(plan.as_ref(), &binds)
                    .expect("execute replay step");
            } else {
                let (
                    gs,
                    q_in,
                    k_in,
                    v_in,
                    norm_w,
                    positions,
                    kc_full,
                    vc_full,
                    kc_swa,
                    vc_swa,
                    sk_full,
                    sk_swa,
                    dst,
                ) = build_step(pos);
                let plan = be.compile(&gs).expect("compile static step");
                let mut binds = Bindings::new();
                binds.bind(q_in, qb.as_ref());
                binds.bind(k_in, kb.as_ref());
                binds.bind(v_in, vb.as_ref());
                binds.bind(norm_w, norm_w_b.as_ref());
                binds.bind(positions, pos_b.as_ref());
                binds.bind(kc_full, kc_full_b.as_ref());
                binds.bind(vc_full, vc_full_b.as_ref());
                binds.bind(kc_swa, kc_swa_b.as_ref());
                binds.bind(vc_swa, vc_swa_b.as_ref());
                binds.bind(sk_full, sk_full_b.as_ref());
                binds.bind(sk_swa, sk_swa_b.as_ref());
                binds.bind(dst, ob.as_ref());
                be.execute(plan.as_ref(), &binds)
                    .expect("execute static step");
            }
            let mut out = vec![0f32; nh * hd];
            be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            outs.push(out);
        }
        outs
    };

    let cpu_outs = run_seq(&cpu, false);
    let replay_outs = run_seq(&vk_replay, true);
    let static_outs = run_seq(&vk_static, false);

    assert_eq!(
        vk_replay.decode_refusal(),
        None,
        "sinks decode graph must be eligible for record-once replay"
    );
    let built = vk_replay.built_kernel_names();
    assert!(
        built.contains(&"attn_combine_live_sinks"),
        "expected replay attn_combine_live_sinks, got {built:?}"
    );
    assert!(
        !built.iter().any(|k| k.starts_with("attn_kv")),
        "replay sinks must not fall back to scalar attn_kv: {built:?}"
    );

    for s in 0..steps {
        let e = maxerr(&replay_outs[s], &cpu_outs[s]);
        println!("Attention sinks replay step {s}: vs CPU max_err={e:e}");
        assert!(e < 2e-3, "step {s}: replay vs CPU max_err={e:e}");
        let replay_bits: Vec<u32> = replay_outs[s].iter().map(|v| v.to_bits()).collect();
        let static_bits: Vec<u32> = static_outs[s].iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            replay_bits, static_bits,
            "step {s}: replay and static sinks decode must be bit-identical"
        );
    }
}

/// End-to-end GPU-vs-CPU parity for `Q4_0`, `IQ4_NL`, and `Q8_0` KV caches across:
/// - in-flash prefill dequant (`attn_flash.dequant = true`) at `hd = 128` and `hd = 256` with
///   zero `dequant_kv_*` / `dequant_q8_f16` prepass dispatches;
/// - record-once decode replay (`kv.inline_decode = true`) for `Q4_0` and `IQ4_NL` with
///   `decode_recordings() == 1` and zero `dequant_kv_*` prepass dispatches.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn quantized_kv_inline_decode_replay_and_flash_dequant_match_cpu() {
    use half::f16;
    use infr_core::{AttnMask, BufferUsage};
    use infr_cpu::CpuBackend;
    use infr_vulkan::VulkanBackend;
    let cpu = CpuBackend::new();
    let Some(base_vk) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    if !base_vk.capabilities().f16_coopmat() {
        eprintln!(
            "skip quantized_kv_inline_decode_replay_and_flash_dequant_match_cpu: no f16 coopmat"
        );
        return;
    }

    let mut cfg = infr_testkit::env_config();
    cfg.kernels.vulkan.replay = true;
    cfg.kernels.vulkan.tune.pin("kv.inline_decode", "true");
    cfg.kernels.vulkan.tune.pin("attn_flash.dequant", "true");
    cfg.kernels.vulkan.tune.pin("attn_flash.hd256", "true");
    let vk = VulkanBackend::new_with(std::sync::Arc::new(cfg)).expect("VulkanBackend");

    let vals = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i + 1) as f32) * 0.371 + (salt as f32) * 1.137).sin() * 0.5)
            .collect()
    };

    // 1. In-flash prefill dequant (Q4_0, IQ4_NL, Q8_0) at hd=128 and hd=256 against CPU.
    for hd in [128usize, 256usize] {
        let nh = 8usize;
        let nkv = 2usize;
        let rows = 64usize;
        let kv_len = 128usize;
        let cap_rows = 256usize;
        let qrow = nh * hd;
        let kvrow = nkv * hd;
        let q_f32 = vals(rows * qrow, 11 + hd);
        let q_f16: Vec<u16> = q_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let k_f32 = vals(kv_len * kvrow, 29 + hd);
        let v_f32 = vals(kv_len * kvrow, 47 + hd);
        let k_f16: Vec<u16> = k_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();

        for dt in [DType::Q4_0, DType::Iq4Nl, DType::Q8_0] {
            let blk_bytes = if dt == DType::Q8_0 { 34usize } else { 18usize };
            let mut g = Graph::new();
            let q_in = g.input(TensorDesc::new(vec![rows, qrow], DType::F16));
            let k_in = g.input(TensorDesc::new(vec![kv_len, kvrow], DType::F16));
            let v_in = g.input(TensorDesc::new(vec![kv_len, kvrow], DType::F32));
            let kc = g.input(TensorDesc::new(vec![cap_rows, kvrow], dt));
            let vc = g.input(TensorDesc::new(vec![cap_rows, kvrow], dt));
            let q_pad = g.internal(TensorDesc::new(vec![rows, qrow], DType::F16));
            let dst_int = g.internal(TensorDesc::new(vec![rows, qrow], DType::F32));
            let dst = g.output(TensorDesc::new(vec![rows, qrow], DType::F32));
            g.push(Op::Copy {
                src: q_in,
                src_off: 0,
                dst: q_pad,
                dst_off: 0,
                n: (rows * qrow) as u32,
            });
            g.push(Op::WriteKv {
                src: k_in,
                cache: kc,
                rows: kv_len as u32,
                row_stride: kvrow as u32,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::WriteKv {
                src: v_in,
                cache: vc,
                rows: kv_len as u32,
                row_stride: kvrow as u32,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::Attention {
                q: q_pad,
                k_cache: kc,
                v_cache: vc,
                dst: dst_int,
                rows: rows as u32,
                kv_len: kv_len as u32,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                mask: AttnMask::Causal,
                pos: (kv_len - rows) as u32,
                sinks: None,
                key_bias: None,
                comp: None,
            });
            g.push(Op::Copy {
                src: dst_int,
                src_off: 0,
                dst,
                dst_off: 0,
                n: (rows * qrow) as u32,
            });

            let run = |be: &dyn Backend| -> Vec<f32> {
                let qb = be.alloc(rows * qrow * 2, BufferUsage::Activations).unwrap();
                let kb = be
                    .alloc(kv_len * kvrow * 2, BufferUsage::Activations)
                    .unwrap();
                let vb = be
                    .alloc(kv_len * kvrow * 4, BufferUsage::Activations)
                    .unwrap();
                let cbytes = (cap_rows * kvrow / 32) * blk_bytes;
                let kcb = be.alloc(cbytes, BufferUsage::KvCache).unwrap();
                let vcb = be.alloc(cbytes, BufferUsage::KvCache).unwrap();
                let ob = be.alloc(rows * qrow * 4, BufferUsage::Readback).unwrap();
                be.upload(qb.as_ref(), bytemuck::cast_slice(&q_f16))
                    .unwrap();
                be.upload(kb.as_ref(), bytemuck::cast_slice(&k_f16))
                    .unwrap();
                be.upload(vb.as_ref(), bytemuck::cast_slice(&v_f32))
                    .unwrap();
                let plan = be.compile(&g).unwrap();
                let mut binds = Bindings::new();
                binds
                    .bind(q_in, qb.as_ref())
                    .bind(k_in, kb.as_ref())
                    .bind(v_in, vb.as_ref())
                    .bind(kc, kcb.as_ref())
                    .bind(vc, vcb.as_ref())
                    .bind(dst, ob.as_ref());
                be.execute(plan.as_ref(), &binds).unwrap();
                let mut out = vec![0f32; rows * qrow];
                be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
                    .unwrap();
                out
            };

            let cpu_out = run(&cpu);
            let vk_out = run(&vk);
            let err = maxerr(&vk_out, &cpu_out);
            println!("Flash dequant hd={hd} {dt:?}: max_err={err:e}");
            assert!(
                err < 2e-3,
                "Flash dequant hd={hd} {dt:?} vs CPU max_err={err:e}"
            );
        }
    }

    let built_after_flash = vk.built_kernel_names();
    assert!(
        !built_after_flash
            .iter()
            .any(|k| k.starts_with("dequant_kv_") || *k == "dequant_q8_f16"),
        "in-flash dequant must skip f16 prepass dispatches: {built_after_flash:?}"
    );

    // 2. Multi-step record-once decode replay for Q4_0 and IQ4_NL against CPU.
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 128usize;
    let cap_rows = 128usize;
    let steps = 4usize;
    for dt in [DType::Q4_0, DType::Iq4Nl] {
        let mut cfg_dec = infr_testkit::env_config();
        cfg_dec.kernels.vulkan.replay = true;
        cfg_dec.kernels.vulkan.tune.pin("kv.inline_decode", "true");
        let vk_dec = VulkanBackend::new_with(std::sync::Arc::new(cfg_dec)).expect("VulkanBackend");

        let build_step = |pos_val: u32| {
            let mut g = Graph::new();
            let q_in = g.input(TensorDesc::new(vec![1, nh * hd], DType::F32));
            let k_in = g.input(TensorDesc::new(vec![1, nkv * hd], DType::F32));
            let v_in = g.input(TensorDesc::new(vec![1, nkv * hd], DType::F32));
            let nw = g.weight(TensorDesc::new(vec![hd], DType::F32));
            let pos = g.input(TensorDesc::new(vec![1], DType::I32));
            let kc = g.input(TensorDesc::new(vec![cap_rows, nkv * hd], dt));
            let vc = g.input(TensorDesc::new(vec![cap_rows, nkv * hd], dt));
            let qa = g.internal(TensorDesc::new(vec![1, nh * hd], DType::F16));
            let ka = g.internal(TensorDesc::new(vec![1, nkv * hd], DType::F16));
            let dst = g.output(TensorDesc::new(vec![1, nh * hd], DType::F32));
            g.push(Op::QkNormRope {
                x: q_in,
                weight: nw,
                positions: pos,
                dst: qa,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e6,
                eps: 1e-6,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            g.push(Op::QkNormRope {
                x: k_in,
                weight: nw,
                positions: pos,
                dst: ka,
                rows: 1,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e6,
                eps: 1e-6,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            g.push(Op::WriteKv {
                src: ka,
                cache: kc,
                rows: 1,
                row_stride: (nkv * hd) as u32,
                pos: pos_val,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::WriteKv {
                src: v_in,
                cache: vc,
                rows: 1,
                row_stride: (nkv * hd) as u32,
                pos: pos_val,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::Attention {
                q: qa,
                k_cache: kc,
                v_cache: vc,
                dst,
                rows: 1,
                kv_len: pos_val + 1,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                mask: AttnMask::Causal,
                pos: pos_val,
                sinks: None,
                key_bias: None,
                comp: None,
            });
            (g, q_in, k_in, v_in, nw, pos, kc, vc, dst)
        };

        let run_seq = |be: &dyn Backend, reuse: bool| -> Vec<Vec<f32>> {
            let cbytes = (cap_rows * nkv * hd / 32) * 18;
            let qb = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
            let kb = be.alloc(nkv * hd * 4, BufferUsage::Activations).unwrap();
            let vb = be.alloc(nkv * hd * 4, BufferUsage::Activations).unwrap();
            let nwb = be.alloc(hd * 4, BufferUsage::Weights).unwrap();
            let posb = be.alloc(4, BufferUsage::Staging).unwrap();
            let kcb = be.alloc(cbytes, BufferUsage::KvCache).unwrap();
            let vcb = be.alloc(cbytes, BufferUsage::KvCache).unwrap();
            let ob = be.alloc(nh * hd * 4, BufferUsage::Readback).unwrap();
            be.upload(nwb.as_ref(), bytemuck::cast_slice(&vals(hd, 7)))
                .unwrap();
            let (g0, q0, k0, v0, nw0, p0, kc0, vc0, d0) = build_step(0);
            let plan0 = reuse.then(|| be.compile(&g0).unwrap());
            let mut outs = Vec::with_capacity(steps);
            for s in 0..steps {
                be.upload(qb.as_ref(), bytemuck::cast_slice(&vals(nh * hd, 100 + s)))
                    .unwrap();
                be.upload(kb.as_ref(), bytemuck::cast_slice(&vals(nkv * hd, 200 + s)))
                    .unwrap();
                be.upload(vb.as_ref(), bytemuck::cast_slice(&vals(nkv * hd, 300 + s)))
                    .unwrap();
                be.upload(posb.as_ref(), &(s as i32).to_le_bytes()).unwrap();
                if let Some(p) = plan0.as_ref() {
                    let mut binds = Bindings::new();
                    binds
                        .bind(q0, qb.as_ref())
                        .bind(k0, kb.as_ref())
                        .bind(v0, vb.as_ref())
                        .bind(nw0, nwb.as_ref())
                        .bind(p0, posb.as_ref())
                        .bind(kc0, kcb.as_ref())
                        .bind(vc0, vcb.as_ref())
                        .bind(d0, ob.as_ref());
                    be.execute(p.as_ref(), &binds).unwrap();
                } else {
                    let (gs, qs, ks, vs, nws, ps, kcs, vcs, ds) = build_step(s as u32);
                    let p = be.compile(&gs).unwrap();
                    let mut binds = Bindings::new();
                    binds
                        .bind(qs, qb.as_ref())
                        .bind(ks, kb.as_ref())
                        .bind(vs, vb.as_ref())
                        .bind(nws, nwb.as_ref())
                        .bind(ps, posb.as_ref())
                        .bind(kcs, kcb.as_ref())
                        .bind(vcs, vcb.as_ref())
                        .bind(ds, ob.as_ref());
                    be.execute(p.as_ref(), &binds).unwrap();
                }
                let mut out = vec![0f32; nh * hd];
                be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
                    .unwrap();
                outs.push(out);
            }
            outs
        };

        let cpu_outs = run_seq(&cpu, false);
        let vk_outs = run_seq(&vk_dec, true);
        assert_eq!(
            vk_dec.decode_refusal(),
            None,
            "{dt:?} must be replay-eligible"
        );
        assert_eq!(
            vk_dec.decode_recordings(),
            1,
            "{dt:?} must replay one recording across {steps} steps"
        );
        let built = vk_dec.built_kernel_names();
        assert!(
            !built.iter().any(|k| k.starts_with("dequant_kv_")),
            "{dt:?} inline decode replay must not dispatch dequant_kv_*: {built:?}"
        );
        for s in 0..steps {
            let err = maxerr(&vk_outs[s], &cpu_outs[s]);
            println!("Inline decode replay {dt:?} step {s}: max_err={err:e}");
            assert!(
                err < 2e-3,
                "Inline decode replay {dt:?} step {s} vs CPU max_err={err:e}"
            );
        }
    }
}

/// Vulkan-vs-CPU parity for bidirectional encoder/drafter attention masks:
/// `AttnMask::Canvas`, `AttnMask::BidirectionalSwa`, `AttnMask::BidirectionalLeftWindow`, and
/// `AttnMask::BidirectionalAlibi` (including non-power-of-two head counts, single-token
/// `rows == 1`, non-zero `pos`, and multi-tile `rows > 32`), exercising both `attn_nc_fa_bidir_*`
/// (FlashAttention) and `attn_kv_bidir` (`attn_nc_fa.enabled = false`).
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_bidirectional_swa_and_alibi_vulkan_parity() {
    let Some(vk_fa) = gpu() else {
        return;
    };
    let mut cfg_scalar = infr_testkit::env_config();
    cfg_scalar
        .kernels
        .vulkan
        .tune
        .pin("attn_nc_fa.enabled", "false");
    let vk_scalar = infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(cfg_scalar))
        .expect("vulkan backend with attn_nc_fa.enabled=false");
    let cpu = infr_cpu::CpuBackend::new();

    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };

    type BidirCase = (
        &'static str,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        AttnMask,
    );
    let cases: &[BidirCase] = &[
        ("canvas_1tok", 1, 1, 0, 4, 2, 8, AttnMask::Canvas { lo: 0 }),
        (
            "canvas_40tok_hd64",
            40,
            40,
            0,
            4,
            2,
            64,
            AttnMask::Canvas { lo: 0 },
        ),
        (
            "bidir_swa_w0",
            6,
            6,
            0,
            4,
            2,
            8,
            AttnMask::BidirectionalSwa(0),
        ),
        (
            "bidir_swa_w2",
            6,
            6,
            0,
            6,
            2,
            8,
            AttnMask::BidirectionalSwa(2),
        ),
        (
            "bidir_swa_w8_40tok",
            40,
            40,
            0,
            4,
            2,
            64,
            AttnMask::BidirectionalSwa(8),
        ),
        (
            "bidir_left_win_w0",
            6,
            6,
            0,
            4,
            2,
            8,
            AttnMask::BidirectionalLeftWindow(0),
        ),
        (
            "bidir_left_win_w3_pos2",
            4,
            6,
            2,
            4,
            2,
            8,
            AttnMask::BidirectionalLeftWindow(3),
        ),
        (
            "bidir_left_win_w8_40tok_pos5",
            40,
            45,
            5,
            4,
            2,
            64,
            AttnMask::BidirectionalLeftWindow(8),
        ),
        (
            "bidir_alibi_6h",
            6,
            6,
            0,
            6,
            6,
            8,
            AttnMask::BidirectionalAlibi {
                max_bias_bits: 8.0f32.to_bits(),
            },
        ),
        (
            "bidir_alibi_4h_40tok",
            40,
            40,
            0,
            4,
            2,
            64,
            AttnMask::BidirectionalAlibi {
                max_bias_bits: 8.0f32.to_bits(),
            },
        ),
    ];

    for &(tag, rows, kv_len, pos, nh, nkv, hd, mask) in cases {
        let scale = 1.0 / (hd as f32).sqrt();
        let qf = to_f16(&synth(rows * nh * hd, 51 + rows));
        let kf = to_f16(&synth(kv_len * nkv * hd, 53 + kv_len));
        let vf = to_f16(&synth(kv_len * nkv * hd, 57 + kv_len));
        let n_out = rows * nh * hd;

        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows * nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let dst = g.output(f32d(n_out));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask,
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });

        let exec = |be: &dyn Backend| -> Vec<f32> {
            let plan = be.compile(&g).expect("compile");
            let up = |bytes: &[u8], usage| {
                let b = be.alloc(bytes.len(), usage).expect("alloc");
                be.upload(b.as_ref(), bytes).unwrap();
                b
            };
            let qb = up(&qf, BufferUsage::Activations);
            let kcb = up(&kf, BufferUsage::KvCache);
            let vcb = up(&vf, BufferUsage::KvCache);
            let ob = be.alloc(n_out * 4, BufferUsage::Readback).unwrap();
            let mut b = Bindings::new();
            b.bind(q, qb.as_ref())
                .bind(kc, kcb.as_ref())
                .bind(vc, vcb.as_ref())
                .bind(dst, ob.as_ref());
            be.execute(plan.as_ref(), &b).expect("execute");
            let mut out = vec![0f32; n_out];
            be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            out
        };

        let cpu_out = exec(&cpu);
        let fa_out = exec(&vk_fa);
        let sc_out = exec(&vk_scalar);
        let err_fa = maxerr(&cpu_out, &fa_out);
        let err_sc = maxerr(&cpu_out, &sc_out);
        println!(
            "Bidir attention {tag} ({rows}x{nh}x{hd}): nc_fa_bidir max_err={err_fa:e}, scalar max_err={err_sc:e}"
        );
        assert!(
            err_fa < 2e-3,
            "{tag}: nc_fa_bidir diverges from CPU: {err_fa:e}"
        );
        assert!(
            err_sc < 2e-3,
            "{tag}: attn_kv_bidir diverges from CPU: {err_sc:e}"
        );
    }

    // Combining any bidirectional mask with `sinks` or `key_bias` must be explicitly refused
    // (neither `attn_nc_fa.comp -DBIDIR` nor `attn_kv.comp -DBIDIR` binds them).
    let (rows, kv_len, nh, nkv, hd) = (4usize, 4usize, 4usize, 2usize, 8usize);
    let scale = 1.0 / (hd as f32).sqrt();
    for mask in [
        AttnMask::Canvas { lo: 0 },
        AttnMask::BidirectionalSwa(2),
        AttnMask::BidirectionalLeftWindow(3),
        AttnMask::BidirectionalAlibi {
            max_bias_bits: 8.0f32.to_bits(),
        },
    ] {
        for (with_sinks, with_bias) in [(true, false), (false, true), (true, true)] {
            let mut g = Graph::new();
            let q = g.input(TensorDesc::new(vec![rows * nh * hd], DType::F16));
            let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
            let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
            let sk = with_sinks.then(|| g.weight(f32d(nh)));
            let kb = with_bias.then(|| g.input(f32d(rows * kv_len)));
            let dst = g.output(f32d(rows * nh * hd));
            g.push(Op::Attention {
                q,
                k_cache: kc,
                v_cache: vc,
                dst,
                rows: rows as u32,
                kv_len: kv_len as u32,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale,
                mask,
                pos: 0,
                sinks: sk,
                key_bias: kb,
                comp: None,
            });
            for (label, be) in [("nc_fa", &vk_fa), ("scalar", &vk_scalar)] {
                let err = exec_zeroed(be, &g, dst).expect_err(&format!(
                    "{label}: {mask:?} with sinks={with_sinks} key_bias={with_bias} must be refused"
                ));
                assert!(
                    err.to_string().contains("has no kernel"),
                    "{label}: unexpected error for {mask:?}: {err}"
                );
            }
        }
    }
}

/// DiffusionGemma canvas attention on Vulkan against the CPU reference: the Canvas mask over
/// `[lo, kv_len)` at the real DG shapes (256 canvas rows, 16 heads; the sliding-window layers
/// hd=256 over 8 KV heads, the global layers hd=512 over 2) and kv lengths 264, 1024 and 4096,
/// with the base `attn_nc_fa_bidir` builds and with the tiled Canvas builds forced on
/// (`attn_nc_fa.canvas_tile=true`). The tiled build is bit-identical to the base one
/// (`attention_prefill_nc_fa_bidir_tiled_is_bit_identical`), and the launch takes it only from
/// `attn_nc_fa.canvas_min_kv` keys on, which the 264 case exercises from both sides.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn diffusion_gemma_canvas_attention_vulkan_parity() {
    let backend = |tile: bool, min_kv: &str| -> Option<infr_vulkan::VulkanBackend> {
        let mut cfg = infr_testkit::env_config();
        cfg.kernels
            .vulkan
            .tune
            .pin("attn_nc_fa.canvas_tile", if tile { "true" } else { "false" });
        cfg.kernels
            .vulkan
            .tune
            .pin("attn_nc_fa.canvas_min_kv", min_kv);
        let be = infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(cfg)).ok()?;
        assert_eq!(be.tuning().attn_nc_fa_canvas_tile, tile);
        Some(be)
    };
    let (Some(vk_base), Some(vk_tiled)) = (backend(false, "0"), backend(true, "512")) else {
        return; // no GPU — self-skip
    };
    let cpu = infr_cpu::CpuBackend::new();
    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    // (rows, kv_len, nh, nkv, hd, lo): lo is 0 on the global layers and the last
    // `n_swa - 1 = 1023` prompt positions on the SWA layers (lo = 0 while P <= 1023).
    let cases: &[(usize, usize, usize, usize, usize, usize)] = &[
        (256, 264, 16, 8, 256, 0),
        (256, 1024, 16, 8, 256, 0),
        (256, 4096, 16, 8, 256, 2817),
        (256, 264, 16, 2, 512, 0),
        (256, 1024, 16, 2, 512, 0),
        (256, 4096, 16, 2, 512, 0),
    ];
    for &(rows, kv_len, nh, nkv, hd, lo) in cases {
        // DiffusionGemma pushes gemma-family attention scale 1.0.
        let scale = 1.0;
        let qf = to_f16(&synth(rows * nh * hd, 71 + rows));
        let kf = to_f16(&synth(kv_len * nkv * hd, 73 + kv_len));
        let vf = to_f16(&synth(kv_len * nkv * hd, 79 + kv_len));
        let n_out = rows * nh * hd;
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows * nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let dst = g.output(f32d(n_out));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::Canvas { lo },
            pos: (kv_len - rows) as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let exec = |be: &dyn Backend| -> Vec<f32> {
            let plan = be.compile(&g).expect("compile");
            let up = |bytes: &[u8], usage| {
                let b = be.alloc(bytes.len(), usage).expect("alloc");
                be.upload(b.as_ref(), bytes).unwrap();
                b
            };
            let qb = up(&qf, BufferUsage::Activations);
            let kcb = up(&kf, BufferUsage::KvCache);
            let vcb = up(&vf, BufferUsage::KvCache);
            let ob = be.alloc(n_out * 4, BufferUsage::Readback).unwrap();
            let mut b = Bindings::new();
            b.bind(q, qb.as_ref())
                .bind(kc, kcb.as_ref())
                .bind(vc, vcb.as_ref())
                .bind(dst, ob.as_ref());
            be.execute(plan.as_ref(), &b).expect("execute");
            let mut out = vec![0f32; n_out];
            be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            out
        };
        let cpu_out = exec(&cpu);
        let base_out = exec(&vk_base);
        let tiled_out = exec(&vk_tiled);
        let err_base = maxerr(&cpu_out, &base_out);
        let err_tiled = maxerr(&cpu_out, &tiled_out);
        let err_cross = maxerr(&base_out, &tiled_out);
        println!(
            "Canvas attention {rows}x{nh}/{nkv}x{hd} kv {kv_len} lo {lo}: base max_err={err_base:e}, \
             tiled max_err={err_tiled:e}, base-vs-tiled={err_cross:e}"
        );
        assert!(
            err_base < 2e-3,
            "{hd} kv {kv_len}: base nc_fa_bidir diverges from CPU: {err_base:e}"
        );
        assert!(
            err_tiled < 2e-3,
            "{hd} kv {kv_len}: tiled nc_fa_bidir diverges from CPU: {err_tiled:e}"
        );
        assert_eq!(
            err_cross, 0.0,
            "{hd} kv {kv_len}: the tiled Canvas build is not bit-identical to the base: {err_cross:e}"
        );
    }
    let tiled_built = vk_tiled.built_kernel_names();
    for name in ["attn_nc_fa_bidir_hd256_r64", "attn_nc_fa_bidir_hd512_r32"] {
        assert!(
            tiled_built.iter().any(|k| k == name),
            "tiled backend: {name} never ran: {tiled_built:?}"
        );
    }
    let base_built = vk_base.built_kernel_names();
    assert!(
        base_built.iter().any(|k| k == "attn_nc_fa_bidir_hd256")
            && base_built.iter().any(|k| k == "attn_nc_fa_bidir_hd512")
            && base_built
                .iter()
                .all(|k| !k.ends_with("_r64") && !k.ends_with("_r32")),
        "base backend builds: {base_built:?}"
    );
}
