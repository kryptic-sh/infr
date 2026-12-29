//! Recurrent ops: short convolution, head gates and DeltaNet state.

use super::*;

/// Does an in-place-mutated recurrent state Input PERSIST across `execute` calls? (Decode runs one
/// token per execute, carrying conv/SSM state in the bound buffer.) Runs Conv1dSilu twice reusing the
/// same state buffer on each backend; the 2nd output must match — if Vulkan doesn't persist the
/// in-place state write, its 2nd token diverges (the whole-model seam garble).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn state_persists_across_executes() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (cc, kernel) = (32usize, 4usize);
    let build = || {
        let mut g = Graph::new();
        let x = g.input(f32d(cc));
        let w = g.weight(f32d(cc * kernel));
        let state = g.input(f32d((kernel - 1) * cc));
        let dst = g.output(f32d(cc));
        g.push(Op::Conv1dSilu {
            x,
            weight: w,
            bias: None,
            state,
            dst,
            rows: 1,
            channels: cc as u32,
            kernel: kernel as u32,
        });
        (g, x, w, state, dst)
    };
    let wi = synth(cc * kernel, 7);
    let x1 = synth(cc, 10);
    let x2 = synth(cc, 11);
    // Second-token output when the SAME state buffer is reused across two executes.
    let second = |be: &dyn Backend| -> Vec<f32> {
        let (g, x, w, state, dst) = build();
        let plan = be.compile(&g).unwrap();
        let sbuf = be
            .alloc((kernel - 1) * cc * 4, BufferUsage::Activations)
            .unwrap(); // zeroed
        let wbuf = be.alloc(cc * kernel * 4, BufferUsage::Weights).unwrap();
        be.upload(wbuf.as_ref(), bytemuck::cast_slice(&wi)).unwrap();
        let xbuf = be.alloc(cc * 4, BufferUsage::Activations).unwrap();
        let obuf = be.alloc(cc * 4, BufferUsage::Readback).unwrap();
        let run1 = |xin: &[f32]| {
            be.upload(xbuf.as_ref(), bytemuck::cast_slice(xin)).unwrap();
            let mut b = Bindings::new();
            b.bind(x, xbuf.as_ref());
            b.bind(w, wbuf.as_ref());
            b.bind(state, sbuf.as_ref());
            b.bind(dst, obuf.as_ref());
            be.execute(plan.as_ref(), &b).unwrap();
        };
        run1(&x1);
        run1(&x2);
        let mut o = vec![0f32; cc];
        be.download(obuf.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .unwrap();
        o
    };
    let c = second(&cpu);
    let v = second(&vk);
    println!("state-persist 2nd-token max_err={:e}", maxerr(&c, &v));
    assert!(
        maxerr(&c, &v) < 1e-3,
        "recurrent state does NOT persist across executes on Vulkan"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn conv1d_silu_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, cc, kernel) = (4usize, 32usize, 4usize);
    let mut g = Graph::new();
    let x = g.input(f32d(rows * cc));
    let w = g.weight(f32d(cc * kernel));
    let state = g.input(f32d((kernel - 1) * cc)); // zeroed history (calloc)
    let dst = g.output(f32d(rows * cc));
    g.push(Op::Conv1dSilu {
        x,
        weight: w,
        bias: None,
        state,
        dst,
        rows: rows as u32,
        channels: cc as u32,
        kernel: kernel as u32,
    });
    let xi = synth(rows * cc, 6);
    let wi = synth(cc * kernel, 7);
    let st = vec![0f32; (kernel - 1) * cc];
    let c = run(
        &cpu,
        &g,
        &[(x, &xi), (state, &st)],
        &[(w, &wi)],
        dst,
        rows * cc,
    );
    let v = run(
        &vk,
        &g,
        &[(x, &xi), (state, &st)],
        &[(w, &wi)],
        dst,
        rows * cc,
    );
    println!("Conv1dSilu max_err={:e}", maxerr(&c, &v));
    assert!(maxerr(&c, &v) < 1e-3, "Conv1dSilu diverges");
}

/// LFM's gated short convolution on Vulkan against the CPU: one token and three tokens (the
/// token-serial kernel) and a prefill-sized batch (the two-pass kernel), each from a NONZERO
/// history so the carried state is read, and each scored on the output AND the history the op
/// leaves behind for the next call.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn shortconv_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (cc, kernel) = (96usize, 7usize);
    for rows in [1usize, 3, 37] {
        let mut g = Graph::new();
        let bcx = g.input(f32d(rows * 3 * cc));
        let w = g.weight(f32d(cc * kernel));
        let state = g.input(f32d((kernel - 1) * cc));
        let dst = g.output(f32d(rows * cc));
        g.push(Op::ShortConv {
            bcx,
            weight: w,
            state,
            dst,
            rows: rows as u32,
            channels: cc as u32,
            kernel: kernel as u32,
        });
        let xi = synth(rows * 3 * cc, 21);
        let wi = synth(cc * kernel, 22);
        let st = synth((kernel - 1) * cc, 23);
        let go = |be: &dyn Backend| {
            run_and_read(
                be,
                &g,
                &[(bcx, &xi), (state, &st)],
                &[(w, &wi)],
                dst,
                rows * cc,
                &[state],
            )
        };
        let (c, cs) = go(&cpu);
        let (v, vs) = go(&vk);
        let (out_err, state_err) = (maxerr(&c, &v), maxerr(&cs[0], &vs[0]));
        println!("ShortConv rows={rows} out max_err={out_err:e} state max_err={state_err:e}");
        assert!(out_err < 1e-4, "ShortConv rows={rows}: output diverges");
        assert!(state_err < 1e-5, "ShortConv rows={rows}: history diverges");
    }
}

/// LFM3's per-head sigmoid gate on Vulkan against the CPU, at the 1.7B model's head shape.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn head_gate_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nh, hd) = (5usize, 16usize, 128usize);
    let mut g = Graph::new();
    let x = g.input(f32d(rows * nh * hd));
    let gate = g.input(f32d(rows * nh));
    let dst = g.output(f32d(rows * nh * hd));
    g.push(Op::HeadGate {
        x,
        gate,
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
    });
    let xi = synth(rows * nh * hd, 31);
    let gi = synth(rows * nh, 32);
    let go = |be: &dyn Backend| run(be, &g, &[(x, &xi), (gate, &gi)], &[], dst, rows * nh * hd);
    let (c, v) = (go(&cpu), go(&vk));
    println!("HeadGate max_err={:e}", maxerr(&c, &v));
    assert!(maxerr(&c, &v) < 1e-5, "HeadGate diverges");

    // In place, as the runner applies it: on an internal activation that an earlier op wrote and a
    // later op reads, with `dst == x`.
    let n = rows * nh * hd;
    let mut g = Graph::new();
    let x = g.input(f32d(n));
    let gate = g.input(f32d(rows * nh));
    let attn = g.internal(f32d(n));
    let dst = g.output(f32d(n));
    g.push(Op::Copy {
        src: x,
        src_off: 0,
        dst: attn,
        dst_off: 0,
        n: n as u32,
    });
    g.push(Op::HeadGate {
        x: attn,
        gate,
        dst: attn,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
    });
    g.push(Op::Copy {
        src: attn,
        src_off: 0,
        dst,
        dst_off: 0,
        n: n as u32,
    });
    let go = |be: &dyn Backend| run(be, &g, &[(x, &xi), (gate, &gi)], &[], dst, n);
    let (ci, vi) = (go(&cpu), go(&vk));
    println!(
        "HeadGate in place max_err={:e} (cpu vs its out-of-place {:e})",
        maxerr(&c, &vi),
        maxerr(&c, &ci)
    );
    assert!(maxerr(&c, &ci) < 1e-6, "HeadGate in place moves the CPU");
    assert!(
        maxerr(&c, &vi) < 1e-5,
        "HeadGate in place diverges on Vulkan"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn deltanet_chunked_parity() {
    // rows ≥ 32 routes to the CHUNKED delta-rule kernel (deltanet_chunked.comp): qwen35-like dims,
    // GQA tiling, a NONZERO initial state (exercises the cross-chunk carry) and a partial last
    // chunk (130 = 4×32 + 2). The CPU oracle is the sequential recurrence.
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nv, nk, kd, vd) = (130usize, 8usize, 4usize, 128usize, 128usize);
    let mut g = Graph::new();
    let q = g.input(f32d(rows * nk * kd));
    let k = g.input(f32d(rows * nk * kd));
    let v = g.input(f32d(rows * nv * vd));
    let b = g.input(f32d(rows * nv));
    let a = g.input(f32d(rows * nv));
    let a_coef = g.weight(f32d(nv));
    let dt_bias = g.weight(f32d(nv));
    let state = g.input(f32d(nv * kd * vd));
    let dst = g.output(f32d(rows * nv * vd));
    g.push(Op::DeltaNet {
        q,
        k,
        v,
        b,
        a,
        a_coef,
        dt_bias,
        state,
        dst,
        rows: rows as u32,
        n_vhead: nv as u32,
        n_khead: nk as u32,
        head_k: kd as u32,
        head_v: vd as u32,
        eps: 1e-6,
        grouped_heads: false,
        src_stride: 0,
    });
    let (qi, ki, vi) = (
        synth(rows * nk * kd, 1),
        synth(rows * nk * kd, 2),
        synth(rows * nv * vd, 3),
    );
    let (bi, ai) = (synth(rows * nv, 4), synth(rows * nv, 5));
    // a_coef must be negative (log-decay scale); synth() is symmetric, so force sign.
    let aci: Vec<f32> = synth(nv, 8).iter().map(|x| -x.abs() - 0.1).collect();
    let dti = synth(nv, 9);
    let st = synth(nv * kd * vd, 10);
    let ins = [
        (q, &qi[..]),
        (k, &ki[..]),
        (v, &vi[..]),
        (b, &bi[..]),
        (a, &ai[..]),
        (state, &st[..]),
    ];
    let ws = [(a_coef, &aci[..]), (dt_bias, &dti[..])];
    let c = run(&cpu, &g, &ins, &ws, dst, rows * nv * vd);
    let vv = run(&vk, &g, &ins, &ws, dst, rows * nv * vd);
    let e = maxerr(&c, &vv);
    println!("DeltaNet-chunked rows={rows} max_err={e:e}");
    assert!(
        e < 1e-3,
        "chunked DeltaNet diverges from the sequential oracle"
    );
}

/// Strided DeltaNet over a packed `q|k|v` conv output row matches the packed-per-buffer graph on
/// both the CPU reference and Vulkan, in decode-style and chunked-prefill shapes.
fn deltanet_strided_case(vk: &dyn Backend, cpu: &dyn Backend, rows: usize, kd: usize, seed: usize) {
    let (nv, nk, vd) = (4usize, 2usize, 64usize);
    let (keydim, vdim) = (nk * kd, nv * vd);
    let stride = 2 * keydim + vdim;
    let q = synth(rows * keydim, seed);
    let k = synth(rows * keydim, seed + 1);
    let v = synth(rows * vdim, seed + 2);
    let mut src = vec![0f32; rows * stride];
    for t in 0..rows {
        let row = t * stride;
        src[row..row + keydim].copy_from_slice(&q[t * keydim..(t + 1) * keydim]);
        src[row + keydim..row + 2 * keydim].copy_from_slice(&k[t * keydim..(t + 1) * keydim]);
        src[row + 2 * keydim..row + stride].copy_from_slice(&v[t * vdim..(t + 1) * vdim]);
    }
    let b = synth(rows * nv, seed + 3);
    let a = synth(rows * nv, seed + 4);
    let aci: Vec<f32> = synth(nv, seed + 5).iter().map(|x| -x.abs() - 0.1).collect();
    let dti = synth(nv, seed + 6);
    let st = synth(nv * kd * vd, seed + 7);
    let mut g = Graph::new();
    let ts = g.input(f32d(rows * stride));
    let tb = g.input(f32d(rows * nv));
    let ta = g.input(f32d(rows * nv));
    let tw = g.weight(f32d(nv));
    let td = g.weight(f32d(nv));
    let tstate = g.input(f32d(nv * kd * vd));
    let dst = g.output(f32d(rows * vdim));
    g.push(Op::DeltaNet {
        q: ts,
        k: ts,
        v: ts,
        b: tb,
        a: ta,
        a_coef: tw,
        dt_bias: td,
        state: tstate,
        dst,
        rows: rows as u32,
        n_vhead: nv as u32,
        n_khead: nk as u32,
        head_k: kd as u32,
        head_v: vd as u32,
        eps: 1e-6,
        grouped_heads: false,
        src_stride: stride as u32,
    });
    let ins = [
        (ts, &src[..]),
        (tb, &b[..]),
        (ta, &a[..]),
        (tstate, &st[..]),
    ];
    let ws = [(tw, &aci[..]), (td, &dti[..])];
    let c = run_and_read(cpu, &g, &ins, &ws, dst, rows * vdim, &[tstate]);

    let mut gp = Graph::new();
    let tq = gp.input(f32d(rows * keydim));
    let tk = gp.input(f32d(rows * keydim));
    let tv = gp.input(f32d(rows * vdim));
    let tb2 = gp.input(f32d(rows * nv));
    let ta2 = gp.input(f32d(rows * nv));
    let tw2 = gp.weight(f32d(nv));
    let td2 = gp.weight(f32d(nv));
    let tstate2 = gp.input(f32d(nv * kd * vd));
    let dst2 = gp.output(f32d(rows * vdim));
    gp.push(Op::DeltaNet {
        q: tq,
        k: tk,
        v: tv,
        b: tb2,
        a: ta2,
        a_coef: tw2,
        dt_bias: td2,
        state: tstate2,
        dst: dst2,
        rows: rows as u32,
        n_vhead: nv as u32,
        n_khead: nk as u32,
        head_k: kd as u32,
        head_v: vd as u32,
        eps: 1e-6,
        grouped_heads: false,
        src_stride: 0,
    });
    let ins_p = [
        (tq, &q[..]),
        (tk, &k[..]),
        (tv, &v[..]),
        (tb2, &b[..]),
        (ta2, &a[..]),
        (tstate2, &st[..]),
    ];
    let ws_p = [(tw2, &aci[..]), (td2, &dti[..])];
    let cp = run_and_read(cpu, &gp, &ins_p, &ws_p, dst2, rows * vdim, &[tstate2]);
    assert!(
        maxerr(&c.0, &cp.0) == 0.0 && maxerr(&c.1[0], &cp.1[0]) == 0.0,
        "strided DeltaNet on the CPU differs from the packed graph"
    );
    let vk_out = run_and_read(vk, &g, &ins, &ws, dst, rows * vdim, &[tstate]);
    let e = maxerr(&cp.0, &vk_out.0);
    let es = maxerr(&cp.1[0], &vk_out.1[0]);
    println!("DeltaNet-strided rows={rows} kd={kd} out_err={e:e} state_err={es:e}");
    assert!(
        e < 1e-2 && es < 1e-2,
        "strided DeltaNet diverges from the packed CPU reference"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn deltanet_strided_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    // kd=128 takes the seq route; kd=64 takes chunked_split on a coopmat device or chunked otherwise.
    for (rows, kd, seed) in [(70usize, 128usize, 40), (70, 64, 50)] {
        deltanet_strided_case(&vk, &cpu, rows, kd, seed);
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn deltanet_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nv, nk, kd, vd) = (4usize, 4usize, 2usize, 16usize, 16usize);
    let mut g = Graph::new();
    let q = g.input(f32d(rows * nk * kd));
    let k = g.input(f32d(rows * nk * kd));
    let v = g.input(f32d(rows * nv * vd));
    let b = g.input(f32d(rows * nv));
    let a = g.input(f32d(rows * nv));
    let a_coef = g.weight(f32d(nv));
    let dt_bias = g.weight(f32d(nv));
    let state = g.input(f32d(nv * kd * vd)); // zeroed
    let dst = g.output(f32d(rows * nv * vd));
    g.push(Op::DeltaNet {
        q,
        k,
        v,
        b,
        a,
        a_coef,
        dt_bias,
        state,
        dst,
        rows: rows as u32,
        n_vhead: nv as u32,
        n_khead: nk as u32,
        head_k: kd as u32,
        head_v: vd as u32,
        eps: 1e-6,
        grouped_heads: false,
        src_stride: 0,
    });
    let (qi, ki, vi) = (
        synth(rows * nk * kd, 1),
        synth(rows * nk * kd, 2),
        synth(rows * nv * vd, 3),
    );
    let (bi, ai) = (synth(rows * nv, 4), synth(rows * nv, 5));
    let (aci, dti) = (synth(nv, 8), synth(nv, 9));
    let st = vec![0f32; nv * kd * vd];
    let ins = [
        (q, &qi[..]),
        (k, &ki[..]),
        (v, &vi[..]),
        (b, &bi[..]),
        (a, &ai[..]),
        (state, &st[..]),
    ];
    let ws = [(a_coef, &aci[..]), (dt_bias, &dti[..])];
    let c = run(&cpu, &g, &ins, &ws, dst, rows * nv * vd);
    let vv = run(&vk, &g, &ins, &ws, dst, rows * nv * vd);
    println!(
        "DeltaNet max_err={:e}\n cpu={:?}\n vk ={:?}",
        maxerr(&c, &vv),
        c,
        vv
    );
    assert!(maxerr(&c, &vv) < 1e-2, "DeltaNet diverges");
}

/// Grouped-head DeltaNet (`grouped_heads: true`, `kh = h / (nv / nk)`) matches the CPU reference
/// across all Vulkan tiers (decode, seq, chunked_split, chunked, serial fallback, and strided),
/// including non-power-of-two `nv / nk = 3`, and differs from `grouped_heads: false` (tiled).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn deltanet_grouped_parity() {
    let Some(_) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();

    // Cover every tier:
    // - rows=1, kd=128 -> deltanet_decode_grouped[_strided]
    // - rows=1, kd=16  -> deltanet_grouped[_strided]
    // - rows=70, kd=128, prefill_mode=seq -> deltanet_seq_grouped[_strided]
    // - rows=70, kd=128, prefill_mode=chunked_split -> deltanet_scan_grouped[_strided]
    // - rows=130, kd=128, prefill_mode=chunked -> deltanet_chunked_grouped[_strided]
    // - rows=70, kd=64, prefill_mode=chunked_split/chunked -> chunked_split or chunked
    struct GroupedCase {
        label: &'static str,
        mode: &'static str,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        strided: bool,
    }
    let case = |label, mode, rows, nv, nk, kd, vd, strided| GroupedCase {
        label,
        mode,
        rows,
        nv,
        nk,
        kd,
        vd,
        strided,
    };
    let cases = [
        case("decode-3x", "seq", 1, 6, 2, 128, 128, false),
        case("decode-3x-strided", "seq", 1, 6, 2, 128, 128, true),
        case("serial-3x", "seq", 1, 6, 2, 16, 16, false),
        case("serial-3x-strided", "seq", 1, 6, 2, 16, 16, true),
        case("seq-3x", "seq", 70, 6, 2, 128, 128, false),
        case("seq-3x-strided", "seq", 70, 6, 2, 128, 128, true),
        case(
            "chunked-split-3x",
            "chunked_split",
            70,
            6,
            2,
            128,
            128,
            false,
        ),
        case(
            "chunked-split-3x-strided",
            "chunked_split",
            70,
            6,
            2,
            128,
            128,
            true,
        ),
        case("chunked-3x", "chunked", 130, 6, 2, 128, 128, false),
        case("chunked-3x-strided", "chunked", 130, 6, 2, 128, 128, true),
        case("chunked-kd64-2x", "seq", 70, 8, 4, 64, 64, false),
        case("chunked-kd64-2x-strided", "seq", 70, 8, 4, 64, 64, true),
    ];

    for GroupedCase {
        label,
        mode,
        rows,
        nv,
        nk,
        kd,
        vd,
        strided,
    } in cases
    {
        let mut ec = infr_llama::EngineConfig::default();
        ec.kernels.vulkan.tune.pin("deltanet.prefill_mode", mode);
        let vk = infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(ec))
            .expect("vulkan backend with prefill_mode override");

        let (keydim, vdim) = (nk * kd, nv * vd);
        let q = synth(rows * keydim, 101);
        let k = synth(rows * keydim, 102);
        let v = synth(rows * vdim, 103);
        let b = synth(rows * nv, 104);
        let a = synth(rows * nv, 105);
        let aci: Vec<f32> = synth(nv, 106).iter().map(|x| -x.abs() - 0.1).collect();
        let dti = synth(nv, 107);
        let st = synth(nv * kd * vd, 108);

        let build = |grouped: bool| {
            let mut g = Graph::new();
            let tb = g.input(f32d(rows * nv));
            let ta = g.input(f32d(rows * nv));
            let tw = g.weight(f32d(nv));
            let td = g.weight(f32d(nv));
            let tstate = g.input(f32d(nv * kd * vd));
            let dst = g.output(f32d(rows * vdim));
            if strided {
                let stride = 2 * keydim + vdim;
                let ts = g.input(f32d(rows * stride));
                g.push(Op::DeltaNet {
                    q: ts,
                    k: ts,
                    v: ts,
                    b: tb,
                    a: ta,
                    a_coef: tw,
                    dt_bias: td,
                    state: tstate,
                    dst,
                    rows: rows as u32,
                    n_vhead: nv as u32,
                    n_khead: nk as u32,
                    head_k: kd as u32,
                    head_v: vd as u32,
                    eps: 1e-6,
                    grouped_heads: grouped,
                    src_stride: stride as u32,
                });
                (g, Some(ts), None, None, None, tb, ta, tw, td, tstate, dst)
            } else {
                let tq = g.input(f32d(rows * keydim));
                let tk = g.input(f32d(rows * keydim));
                let tv = g.input(f32d(rows * vdim));
                g.push(Op::DeltaNet {
                    q: tq,
                    k: tk,
                    v: tv,
                    b: tb,
                    a: ta,
                    a_coef: tw,
                    dt_bias: td,
                    state: tstate,
                    dst,
                    rows: rows as u32,
                    n_vhead: nv as u32,
                    n_khead: nk as u32,
                    head_k: kd as u32,
                    head_v: vd as u32,
                    eps: 1e-6,
                    grouped_heads: grouped,
                    src_stride: 0,
                });
                (
                    g,
                    None,
                    Some(tq),
                    Some(tk),
                    Some(tv),
                    tb,
                    ta,
                    tw,
                    td,
                    tstate,
                    dst,
                )
            }
        };

        let (g, ts, tq, tk, tv, tb, ta, tw, td, tstate, dst) = build(true);
        let mut src = Vec::new();
        let mut ins: Vec<(TensorId, &[f32])> = Vec::new();
        if let Some(ts) = ts {
            let stride = 2 * keydim + vdim;
            src.resize(rows * stride, 0.0);
            for t in 0..rows {
                let row = t * stride;
                src[row..row + keydim].copy_from_slice(&q[t * keydim..(t + 1) * keydim]);
                src[row + keydim..row + 2 * keydim]
                    .copy_from_slice(&k[t * keydim..(t + 1) * keydim]);
                src[row + 2 * keydim..row + stride].copy_from_slice(&v[t * vdim..(t + 1) * vdim]);
            }
            ins.push((ts, &src[..]));
        } else {
            ins.push((tq.unwrap(), &q[..]));
            ins.push((tk.unwrap(), &k[..]));
            ins.push((tv.unwrap(), &v[..]));
        }
        ins.push((tb, &b[..]));
        ins.push((ta, &a[..]));
        ins.push((tstate, &st[..]));
        let ws = [(tw, &aci[..]), (td, &dti[..])];

        let c = run_and_read(&cpu, &g, &ins, &ws, dst, rows * vdim, &[tstate]);
        let vv = run_and_read(&vk, &g, &ins, &ws, dst, rows * vdim, &[tstate]);
        let out_err = maxerr(&c.0, &vv.0);
        let state_err = maxerr(&c.1[0], &vv.1[0]);
        println!("DeltaNet-grouped {label}: out_err={out_err:e} state_err={state_err:e}");
        assert!(
            out_err < 1e-2 && state_err < 1e-2,
            "{label}: grouped DeltaNet diverges from CPU (out={out_err:e}, state={state_err:e})"
        );

        // Confirm grouped_heads=true actually selects the grouped kernel, not the tiled one.
        let (gt, ts2, tq2, tk2, tv2, tb2, ta2, tw2, td2, tstate2, dst2) = build(false);
        let mut ins2: Vec<(TensorId, &[f32])> = Vec::new();
        if let Some(ts2) = ts2 {
            ins2.push((ts2, &src[..]));
        } else {
            ins2.push((tq2.unwrap(), &q[..]));
            ins2.push((tk2.unwrap(), &k[..]));
            ins2.push((tv2.unwrap(), &v[..]));
        }
        ins2.push((tb2, &b[..]));
        ins2.push((ta2, &a[..]));
        ins2.push((tstate2, &st[..]));
        let vt = run(
            &vk,
            &gt,
            &ins2,
            &[(tw2, &aci[..]), (td2, &dti[..])],
            dst2,
            rows * vdim,
        );
        assert!(
            maxerr(&vv.0, &vt) > 1e-3,
            "{label}: grouped and tiled outputs did not diverge ({:e})",
            maxerr(&vv.0, &vt)
        );
    }
}

/// Kimi Delta Attention (`Op::Kda`) matches the CPU reference across all Vulkan tiers (decode,
/// serial fallback, seq, chunked), contiguous and strided, with and without `gate_lower_bound`,
/// plus multi-step prefill -> decode state continuity.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kda_parity() {
    let Some(_) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();

    struct KdaCase {
        label: &'static str,
        mode: &'static str,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        strided: bool,
        lb: Option<f32>,
        expected_kernels: &'static [&'static str],
    }
    let case = |label, mode, rows, nv, nk, kd, vd, strided, lb, expected_kernels| KdaCase {
        label,
        mode,
        rows,
        nv,
        nk,
        kd,
        vd,
        strided,
        lb,
        expected_kernels,
    };
    let cases = [
        case(
            "decode-unbounded",
            "seq",
            1,
            4,
            2,
            128,
            128,
            false,
            None,
            &["kda_decode"],
        ),
        case(
            "decode-unbounded-strided",
            "seq",
            1,
            4,
            2,
            128,
            128,
            true,
            None,
            &["kda_decode_strided"],
        ),
        case(
            "decode-bounded",
            "seq",
            1,
            4,
            2,
            128,
            128,
            false,
            Some(-5.0),
            &["kda_decode"],
        ),
        case(
            "decode-bounded-strided",
            "seq",
            1,
            4,
            2,
            128,
            128,
            true,
            Some(-5.0),
            &["kda_decode_strided"],
        ),
        case("serial-kd16", "seq", 1, 4, 2, 16, 16, false, None, &["kda"]),
        case(
            "serial-kd16-strided-lb",
            "seq",
            1,
            4,
            2,
            16,
            16,
            true,
            Some(-0.5),
            &["kda_strided"],
        ),
        case(
            "seq-unbounded",
            "seq",
            70,
            4,
            2,
            128,
            128,
            false,
            None,
            &["deltanet_norm", "kda_gates_seq", "kda_seq"],
        ),
        case(
            "seq-unbounded-strided",
            "seq",
            70,
            4,
            2,
            128,
            128,
            true,
            None,
            &["deltanet_norm_strided", "kda_gates_seq", "kda_seq_strided"],
        ),
        case(
            "seq-bounded",
            "seq",
            70,
            4,
            2,
            128,
            128,
            false,
            Some(-5.0),
            &["deltanet_norm", "kda_gates_seq", "kda_seq"],
        ),
        case(
            "seq-bounded-strided",
            "seq",
            70,
            4,
            2,
            128,
            128,
            true,
            Some(-5.0),
            &["deltanet_norm_strided", "kda_gates_seq", "kda_seq_strided"],
        ),
        case(
            "chunked-kd128-unbounded",
            "chunked",
            37,
            4,
            2,
            128,
            128,
            false,
            None,
            &["kda_chunked"],
        ),
        case(
            "chunked-kd128-bounded-strided",
            "chunked",
            37,
            4,
            2,
            128,
            128,
            true,
            Some(-5.0),
            &["kda_chunked_strided"],
        ),
        case(
            "chunked-kd64-unbounded",
            "seq",
            37,
            4,
            2,
            64,
            64,
            false,
            None,
            &["kda_chunked"],
        ),
        case(
            "chunked-kd64-bounded-strided",
            "seq",
            37,
            4,
            2,
            64,
            64,
            true,
            Some(-0.5),
            &["kda_chunked_strided"],
        ),
    ];

    for KdaCase {
        label,
        mode,
        rows,
        nv,
        nk,
        kd,
        vd,
        strided,
        lb,
        expected_kernels,
    } in cases
    {
        let mut ec = infr_llama::EngineConfig::default();
        ec.kernels.vulkan.tune.pin("deltanet.prefill_mode", mode);
        ec.prof.ops = std::env::var_os("INFR_PROF_OPS").is_some();
        let vk = infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(ec))
            .expect("vulkan backend with prefill_mode override");

        let (keydim, vdim) = (nk * kd, nv * vd);
        let q = synth(rows * keydim, 201);
        let k = synth(rows * keydim, 202);
        let v = synth(rows * vdim, 203);
        let b = synth(rows * nv, 204);
        let a = synth(rows * nv * kd, 205);
        let aci: Vec<f32> = synth(nv, 206).iter().map(|x| -x.abs() - 0.1).collect();
        let dti = synth(nv * kd, 207);
        let st = synth(nv * kd * vd, 208);

        let build = |gate_lower_bound: Option<f32>| {
            let mut g = Graph::new();
            let tb = g.input(f32d(rows * nv));
            let ta = g.input(f32d(rows * nv * kd));
            let tw = g.weight(f32d(nv));
            let td = g.weight(f32d(nv * kd));
            let tstate = g.input(f32d(nv * kd * vd));
            let dst = g.output(f32d(rows * vdim));
            if strided {
                let stride = 2 * keydim + vdim;
                let ts = g.input(f32d(rows * stride));
                g.push(Op::Kda {
                    q: ts,
                    k: ts,
                    v: ts,
                    b: tb,
                    a: ta,
                    a_coef: tw,
                    dt_bias: td,
                    state: tstate,
                    dst,
                    rows: rows as u32,
                    n_vhead: nv as u32,
                    n_khead: nk as u32,
                    head_k: kd as u32,
                    head_v: vd as u32,
                    eps: 1e-6,
                    gate_lower_bound,
                    src_stride: stride as u32,
                });
                (g, Some(ts), None, None, None, tb, ta, tw, td, tstate, dst)
            } else {
                let tq = g.input(f32d(rows * keydim));
                let tk = g.input(f32d(rows * keydim));
                let tv = g.input(f32d(rows * vdim));
                g.push(Op::Kda {
                    q: tq,
                    k: tk,
                    v: tv,
                    b: tb,
                    a: ta,
                    a_coef: tw,
                    dt_bias: td,
                    state: tstate,
                    dst,
                    rows: rows as u32,
                    n_vhead: nv as u32,
                    n_khead: nk as u32,
                    head_k: kd as u32,
                    head_v: vd as u32,
                    eps: 1e-6,
                    gate_lower_bound,
                    src_stride: 0,
                });
                (
                    g,
                    None,
                    Some(tq),
                    Some(tk),
                    Some(tv),
                    tb,
                    ta,
                    tw,
                    td,
                    tstate,
                    dst,
                )
            }
        };

        let (g, ts, tq, tk, tv, tb, ta, tw, td, tstate, dst) = build(lb);
        let mut src = Vec::new();
        let mut ins: Vec<(TensorId, &[f32])> = Vec::new();
        if let Some(ts) = ts {
            let stride = 2 * keydim + vdim;
            src.resize(rows * stride, 0.0);
            for t in 0..rows {
                let row = t * stride;
                src[row..row + keydim].copy_from_slice(&q[t * keydim..(t + 1) * keydim]);
                src[row + keydim..row + 2 * keydim]
                    .copy_from_slice(&k[t * keydim..(t + 1) * keydim]);
                src[row + 2 * keydim..row + stride].copy_from_slice(&v[t * vdim..(t + 1) * vdim]);
            }
            ins.push((ts, &src[..]));
        } else {
            ins.push((tq.unwrap(), &q[..]));
            ins.push((tk.unwrap(), &k[..]));
            ins.push((tv.unwrap(), &v[..]));
        }
        ins.push((tb, &b[..]));
        ins.push((ta, &a[..]));
        ins.push((tstate, &st[..]));
        let ws = [(tw, &aci[..]), (td, &dti[..])];

        let c = run_and_read(&cpu, &g, &ins, &ws, dst, rows * vdim, &[tstate]);
        let vv = run_and_read(&vk, &g, &ins, &ws, dst, rows * vdim, &[tstate]);
        let out_err = maxerr(&c.0, &vv.0);
        let state_err = maxerr(&c.1[0], &vv.1[0]);
        let built = vk.built_kernel_names();
        println!("Kda {label}: out_err={out_err:e} state_err={state_err:e} kernels={built:?}");
        for &want in expected_kernels {
            assert!(
                built.contains(&want),
                "{label}: expected kernel {want:?} in built kernels {built:?}"
            );
        }
        assert!(
            out_err < 1e-2 && state_err < 1e-2,
            "{label}: KDA diverges from CPU (out={out_err:e}, state={state_err:e})"
        );

        // Confirm gate_lower_bound actually changes the output when toggled.
        if lb.is_some() && !strided && rows == 1 {
            let (g_unb, _, tq2, tk2, tv2, tb2, ta2, tw2, td2, tstate2, dst2) = build(None);
            let ins2 = [
                (tq2.unwrap(), &q[..]),
                (tk2.unwrap(), &k[..]),
                (tv2.unwrap(), &v[..]),
                (tb2, &b[..]),
                (ta2, &a[..]),
                (tstate2, &st[..]),
            ];
            let vu = run(
                &vk,
                &g_unb,
                &ins2,
                &[(tw2, &aci[..]), (td2, &dti[..])],
                dst2,
                rows * vdim,
            );
            assert!(
                maxerr(&vv.0, &vu) > 1e-4,
                "{label}: bounded and unbounded KDA outputs did not diverge ({:e})",
                maxerr(&vv.0, &vu)
            );
        }
    }

    // Multi-step state continuity: prefill (rows=37) followed by 3 single-token decode steps
    // carrying the same persistent state buffer on both seq and chunked prefill routes.
    for (label, mode, kd, vd) in [
        ("seq-to-decode-kd128", "seq", 128usize, 128usize),
        ("chunked-to-decode-kd64", "chunked", 64usize, 64usize),
    ] {
        let mut ec = infr_llama::EngineConfig::default();
        ec.kernels.vulkan.tune.pin("deltanet.prefill_mode", mode);
        let vk =
            infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(ec)).expect("vulkan backend");
        let (nv, nk, pre_rows, dec_steps) = (4usize, 2usize, 37usize, 3usize);
        let (keydim, vdim) = (nk * kd, nv * vd);
        let total = pre_rows + dec_steps;
        let q_all = synth(total * keydim, 301);
        let k_all = synth(total * keydim, 302);
        let v_all = synth(total * vdim, 303);
        let b_all = synth(total * nv, 304);
        let a_all = synth(total * nv * kd, 305);
        let aci: Vec<f32> = synth(nv, 306).iter().map(|x| -x.abs() - 0.1).collect();
        let dti = synth(nv * kd, 307);
        let st0 = synth(nv * kd * vd, 308);
        let lb = Some(-5.0f32);

        let build_kda = |rows: usize| {
            let mut g = Graph::new();
            let tq = g.input(f32d(rows * keydim));
            let tk = g.input(f32d(rows * keydim));
            let tv = g.input(f32d(rows * vdim));
            let tb = g.input(f32d(rows * nv));
            let ta = g.input(f32d(rows * nv * kd));
            let tw = g.weight(f32d(nv));
            let td = g.weight(f32d(nv * kd));
            let tstate = g.input(f32d(nv * kd * vd));
            let dst = g.output(f32d(rows * vdim));
            g.push(Op::Kda {
                q: tq,
                k: tk,
                v: tv,
                b: tb,
                a: ta,
                a_coef: tw,
                dt_bias: td,
                state: tstate,
                dst,
                rows: rows as u32,
                n_vhead: nv as u32,
                n_khead: nk as u32,
                head_k: kd as u32,
                head_v: vd as u32,
                eps: 1e-6,
                gate_lower_bound: lb,
                src_stride: 0,
            });
            (g, tq, tk, tv, tb, ta, tw, td, tstate, dst)
        };

        let run_continuity = |be: &dyn Backend| -> (Vec<f32>, Vec<f32>) {
            let (gp, pq, pk, pv, pb, pa, pw, pd, pst, pdst) = build_kda(pre_rows);
            let (gd, dq, dk, dv, db, da, dw, dd, dst_st, ddst) = build_kda(1);
            let pp = be.compile(&gp).unwrap();
            let pd_plan = be.compile(&gd).unwrap();

            let up = |usage: BufferUsage, slice: &[f32]| {
                let buf = be.alloc(slice.len() * 4, usage).unwrap();
                be.upload(buf.as_ref(), bytemuck::cast_slice(slice))
                    .unwrap();
                buf
            };
            let sbuf = up(BufferUsage::Activations, &st0);
            let wbuf = up(BufferUsage::Weights, &aci);
            let dbuf = up(BufferUsage::Weights, &dti);

            let q_pre = up(BufferUsage::Activations, &q_all[..pre_rows * keydim]);
            let k_pre = up(BufferUsage::Activations, &k_all[..pre_rows * keydim]);
            let v_pre = up(BufferUsage::Activations, &v_all[..pre_rows * vdim]);
            let b_pre = up(BufferUsage::Activations, &b_all[..pre_rows * nv]);
            let a_pre = up(BufferUsage::Activations, &a_all[..pre_rows * nv * kd]);
            let o_pre = be
                .alloc(pre_rows * vdim * 4, BufferUsage::Readback)
                .unwrap();
            let mut bp = Bindings::new();
            bp.bind(pq, q_pre.as_ref())
                .bind(pk, k_pre.as_ref())
                .bind(pv, v_pre.as_ref())
                .bind(pb, b_pre.as_ref())
                .bind(pa, a_pre.as_ref())
                .bind(pw, wbuf.as_ref())
                .bind(pd, dbuf.as_ref())
                .bind(pst, sbuf.as_ref())
                .bind(pdst, o_pre.as_ref());
            be.execute(pp.as_ref(), &bp).unwrap();

            let q_dec = be.alloc(keydim * 4, BufferUsage::Activations).unwrap();
            let k_dec = be.alloc(keydim * 4, BufferUsage::Activations).unwrap();
            let v_dec = be.alloc(vdim * 4, BufferUsage::Activations).unwrap();
            let b_dec = be.alloc(nv * 4, BufferUsage::Activations).unwrap();
            let a_dec = be.alloc(nv * kd * 4, BufferUsage::Activations).unwrap();
            let o_dec = be.alloc(vdim * 4, BufferUsage::Readback).unwrap();
            let mut bd = Bindings::new();
            bd.bind(dq, q_dec.as_ref())
                .bind(dk, k_dec.as_ref())
                .bind(dv, v_dec.as_ref())
                .bind(db, b_dec.as_ref())
                .bind(da, a_dec.as_ref())
                .bind(dw, wbuf.as_ref())
                .bind(dd, dbuf.as_ref())
                .bind(dst_st, sbuf.as_ref())
                .bind(ddst, o_dec.as_ref());

            let mut last_out = vec![0f32; vdim];
            for s in 0..dec_steps {
                let t = pre_rows + s;
                be.upload(
                    q_dec.as_ref(),
                    bytemuck::cast_slice(&q_all[t * keydim..(t + 1) * keydim]),
                )
                .unwrap();
                be.upload(
                    k_dec.as_ref(),
                    bytemuck::cast_slice(&k_all[t * keydim..(t + 1) * keydim]),
                )
                .unwrap();
                be.upload(
                    v_dec.as_ref(),
                    bytemuck::cast_slice(&v_all[t * vdim..(t + 1) * vdim]),
                )
                .unwrap();
                be.upload(
                    b_dec.as_ref(),
                    bytemuck::cast_slice(&b_all[t * nv..(t + 1) * nv]),
                )
                .unwrap();
                be.upload(
                    a_dec.as_ref(),
                    bytemuck::cast_slice(&a_all[t * nv * kd..(t + 1) * nv * kd]),
                )
                .unwrap();
                be.execute(pd_plan.as_ref(), &bd).unwrap();
                be.download(o_dec.as_ref(), bytemuck::cast_slice_mut(&mut last_out))
                    .unwrap();
            }
            let mut final_st = vec![0f32; nv * kd * vd];
            be.download(sbuf.as_ref(), bytemuck::cast_slice_mut(&mut final_st))
                .unwrap();
            (last_out, final_st)
        };

        let (c_out, c_st) = run_continuity(&cpu);
        let (v_out, v_st) = run_continuity(&vk);
        let (oe, se) = (maxerr(&c_out, &v_out), maxerr(&c_st, &v_st));
        println!("Kda continuity {label}: out_err={oe:e} state_err={se:e}");
        assert!(
            oe < 1e-2 && se < 1e-2,
            "{label}: KDA state continuity diverges (out={oe:e}, state={se:e})"
        );
    }
}

/// Biased `Op::Conv1dSilu { bias: Some(_) }` across token-serial (`rows = 1, 2`) and two-pass
/// parallel batch (`rows = 16`) routes from a non-zero initial state, verifying both output and
/// updated conv history against CPU.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn conv1d_silu_bias_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (cc, kernel) = (64usize, 4usize);
    for rows in [1usize, 2, 16] {
        let mut g = Graph::new();
        let x = g.input(f32d(rows * cc));
        let w = g.weight(f32d(cc * kernel));
        let bias = g.weight(f32d(cc));
        let state = g.input(f32d((kernel - 1) * cc));
        let dst = g.output(f32d(rows * cc));
        g.push(Op::Conv1dSilu {
            x,
            weight: w,
            bias: Some(bias),
            state,
            dst,
            rows: rows as u32,
            channels: cc as u32,
            kernel: kernel as u32,
        });
        let xi = synth(rows * cc, 201 + rows);
        let wi = synth(cc * kernel, 202);
        let bi = synth(cc, 203);
        let st = synth((kernel - 1) * cc, 204);
        let go = |be: &dyn Backend| {
            run_and_read(
                be,
                &g,
                &[(x, &xi), (state, &st)],
                &[(w, &wi), (bias, &bi)],
                dst,
                rows * cc,
                &[state],
            )
        };
        let (c, cs) = go(&cpu);
        let (v, vs) = go(&vk);
        let (out_err, state_err) = (maxerr(&c, &v), maxerr(&cs[0], &vs[0]));
        println!("Conv1dSilu+bias rows={rows} out_err={out_err:e} state_err={state_err:e}");
        assert!(
            out_err < 1e-4,
            "Conv1dSilu+bias rows={rows} output diverges"
        );
        assert!(
            state_err < 1e-5,
            "Conv1dSilu+bias rows={rows} state diverges"
        );
    }
}

/// `Op::Mamba2` parity across all kernel tiers:
/// - `d_state = 8` / `64` (register-resident `mamba2`),
/// - `d_state = 128` (pinned-32 0-LDS `mamba2_d128`),
/// - `d_state = 300` (streaming `ds > 256` fallback).
///
/// Covers decode (`rows = 1`), multi-row prefill, and multi-step state continuity
/// (splitting 10 tokens into `6 + 3 + 1` reusing one persistent state buffer).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mamba2_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();

    for (label, rows, nh, hd, ds, ng) in [
        ("decode-ds8", 1usize, 4usize, 8usize, 8usize, 2usize),
        ("prefill-ds8", 11, 4, 8, 8, 2),
        ("decode-ds64", 1, 8, 16, 64, 2),
        ("prefill-ds64", 9, 8, 16, 64, 2),
        ("decode-ds128-fast", 1, 8, 16, 128, 2),
        ("prefill-ds128-fast", 17, 8, 16, 128, 2),
        ("prefill-ds300-stream", 5, 4, 4, 300, 2),
    ] {
        let mut g = Graph::new();
        let x = g.input(f32d(rows * nh * hd));
        let b = g.input(f32d(rows * ng * ds));
        let c = g.input(f32d(rows * ng * ds));
        let dt = g.input(f32d(rows * nh));
        let a = g.weight(f32d(nh));
        let d = g.weight(f32d(nh));
        let dt_bias = g.weight(f32d(nh));
        let state = g.input(f32d(nh * hd * ds));
        let dst = g.output(f32d(rows * nh * hd));
        g.push(Op::Mamba2 {
            x,
            b,
            c,
            dt,
            a,
            d,
            dt_bias,
            state,
            dst,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            d_state: ds as u32,
            n_group: ng as u32,
        });
        let xi = synth(rows * nh * hd, 301 + ds);
        let bi = synth(rows * ng * ds, 302 + ds);
        let ci = synth(rows * ng * ds, 303 + ds);
        let dti = synth(rows * nh, 304 + ds);
        let ai: Vec<f32> = (0..nh).map(|h| -0.6 - 0.1 * h as f32).collect();
        let di: Vec<f32> = (0..nh).map(|h| 0.35 + 0.15 * h as f32).collect();
        let dtbi: Vec<f32> = (0..nh).map(|h| -1.2 + 0.5 * h as f32).collect();
        let sti = synth(nh * hd * ds, 305 + ds);
        let go = |be: &dyn Backend| {
            run_and_read(
                be,
                &g,
                &[(x, &xi), (b, &bi), (c, &ci), (dt, &dti), (state, &sti)],
                &[(a, &ai), (d, &di), (dt_bias, &dtbi)],
                dst,
                rows * nh * hd,
                &[state],
            )
        };
        let (co, cs) = go(&cpu);
        let (vo, vs) = go(&vk);
        let (out_err, state_err) = (maxerr(&co, &vo), maxerr(&cs[0], &vs[0]));
        println!("Mamba2 {label}: out_err={out_err:e} state_err={state_err:e}");
        assert!(
            out_err < 1e-4 && state_err < 1e-4,
            "Mamba2 {label} diverges: out={out_err:e} state={state_err:e}"
        );
    }

    // State continuity across chunked prefill + decode (6 + 3 + 1 == 10 tokens) on `mamba2_d128`.
    let (total, nh, hd, ds, ng) = (10usize, 4usize, 8usize, 128usize, 2usize);
    let xi = synth(total * nh * hd, 401);
    let bi = synth(total * ng * ds, 402);
    let ci = synth(total * ng * ds, 403);
    let dti = synth(total * nh, 404);
    let ai: Vec<f32> = (0..nh).map(|h| -0.7 - 0.1 * h as f32).collect();
    let di: Vec<f32> = (0..nh).map(|h| 0.5 + 0.1 * h as f32).collect();
    let dtbi: Vec<f32> = (0..nh).map(|h| -0.8 + 0.4 * h as f32).collect();
    let st0 = synth(nh * hd * ds, 405);

    let run_chunks = |be: &dyn Backend, chunks: &[usize]| -> (Vec<f32>, Vec<f32>) {
        let sbuf = be
            .alloc(nh * hd * ds * 4, BufferUsage::Activations)
            .unwrap();
        be.upload(sbuf.as_ref(), bytemuck::cast_slice(&st0))
            .unwrap();
        let abuf = be.alloc(nh * 4, BufferUsage::Weights).unwrap();
        be.upload(abuf.as_ref(), bytemuck::cast_slice(&ai)).unwrap();
        let dbuf = be.alloc(nh * 4, BufferUsage::Weights).unwrap();
        be.upload(dbuf.as_ref(), bytemuck::cast_slice(&di)).unwrap();
        let dtbbuf = be.alloc(nh * 4, BufferUsage::Weights).unwrap();
        be.upload(dtbbuf.as_ref(), bytemuck::cast_slice(&dtbi))
            .unwrap();

        let mut all_out = Vec::with_capacity(total * nh * hd);
        let mut off = 0usize;
        for &r in chunks {
            let mut g = Graph::new();
            let x = g.input(f32d(r * nh * hd));
            let b = g.input(f32d(r * ng * ds));
            let c = g.input(f32d(r * ng * ds));
            let dt = g.input(f32d(r * nh));
            let a = g.weight(f32d(nh));
            let d = g.weight(f32d(nh));
            let dt_bias = g.weight(f32d(nh));
            let state = g.input(f32d(nh * hd * ds));
            let dst = g.output(f32d(r * nh * hd));
            g.push(Op::Mamba2 {
                x,
                b,
                c,
                dt,
                a,
                d,
                dt_bias,
                state,
                dst,
                rows: r as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                d_state: ds as u32,
                n_group: ng as u32,
            });
            let plan = be.compile(&g).unwrap();
            let xb = be.alloc(r * nh * hd * 4, BufferUsage::Activations).unwrap();
            be.upload(
                xb.as_ref(),
                bytemuck::cast_slice(&xi[off * nh * hd..(off + r) * nh * hd]),
            )
            .unwrap();
            let bb = be.alloc(r * ng * ds * 4, BufferUsage::Activations).unwrap();
            be.upload(
                bb.as_ref(),
                bytemuck::cast_slice(&bi[off * ng * ds..(off + r) * ng * ds]),
            )
            .unwrap();
            let cb = be.alloc(r * ng * ds * 4, BufferUsage::Activations).unwrap();
            be.upload(
                cb.as_ref(),
                bytemuck::cast_slice(&ci[off * ng * ds..(off + r) * ng * ds]),
            )
            .unwrap();
            let dtb = be.alloc(r * nh * 4, BufferUsage::Activations).unwrap();
            be.upload(
                dtb.as_ref(),
                bytemuck::cast_slice(&dti[off * nh..(off + r) * nh]),
            )
            .unwrap();
            let ob = be.alloc(r * nh * hd * 4, BufferUsage::Readback).unwrap();
            let mut bind = Bindings::new();
            bind.bind(x, xb.as_ref())
                .bind(b, bb.as_ref())
                .bind(c, cb.as_ref())
                .bind(dt, dtb.as_ref())
                .bind(a, abuf.as_ref())
                .bind(d, dbuf.as_ref())
                .bind(dt_bias, dtbbuf.as_ref())
                .bind(state, sbuf.as_ref())
                .bind(dst, ob.as_ref());
            be.execute(plan.as_ref(), &bind).unwrap();
            let mut chunk_out = vec![0f32; r * nh * hd];
            be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut chunk_out))
                .unwrap();
            all_out.extend_from_slice(&chunk_out);
            off += r;
        }
        let mut final_st = vec![0f32; nh * hd * ds];
        be.download(sbuf.as_ref(), bytemuck::cast_slice_mut(&mut final_st))
            .unwrap();
        (all_out, final_st)
    };

    let (whole_out, whole_st) = run_chunks(&vk, &[total]);
    let (chunk_out, chunk_st) = run_chunks(&vk, &[6, 3, 1]);
    let (cpu_out, cpu_st) = run_chunks(&cpu, &[total]);
    assert_eq!(
        whole_out, chunk_out,
        "Mamba2 chunked prefill + decode must be bit-identical to whole-batch on Vulkan"
    );
    assert_eq!(
        whole_st, chunk_st,
        "Mamba2 chunked final state must be bit-identical to whole-batch on Vulkan"
    );
    assert!(
        maxerr(&cpu_out, &chunk_out) < 1e-4 && maxerr(&cpu_st, &chunk_st) < 1e-4,
        "Mamba2 chunked diverges from CPU"
    );
}
