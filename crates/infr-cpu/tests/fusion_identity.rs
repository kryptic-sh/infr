//! Bit-exact (`to_bits()`) parity between fused (`kernels.cpu.fuse = true`) and unfused
//! (`kernels.cpu.fuse = false`) CPU execution across all supported SIMD tiers and thread counts.
//!
//! Every test builds a graph exercising one or more CPU fusion patterns (or their live-range /
//! reference / f32-reader safety guards), runs it with fusion on and off, and asserts every
//! output tensor matches bit-for-bit.

use std::sync::Arc;

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::config::Config;
use infr_core::graph::{Activation, Graph, MoeGating, Op};
use infr_core::simd::SimdTier;
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_cpu::CpuBackend;
use infr_testkit::synth_weight;

const THREADS: [usize; 3] = [1, 3, 7];

fn val(seed: u64, i: usize) -> f32 {
    let h = (i as u64 + 1)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(seed.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    let h = (h ^ (h >> 29)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((h >> 40) % 2048) as f32 / 512.0 - 2.0
}

fn vals(seed: u64, n: usize) -> Vec<f32> {
    (0..n).map(|i| val(seed, i)).collect()
}

/// Activations with massive-activation spikes (> 16× the rest of the 256-element block) on select
/// rows so `Q8::hi` / `HiBatch` is exercised alongside fused residual additions.
fn spiky_vals(seed: u64, rows: usize, dim: usize) -> Vec<f32> {
    let mut v = vals(seed, rows * dim);
    for r in 0..rows {
        if r % 2 == 0 && dim >= 256 {
            v[r * dim + 5] = 48.0 + r as f32;
            v[r * dim + 17] = -39.5;
        }
    }
    v
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_f32(be: &CpuBackend, buf: &dyn infr_core::backend::Buffer, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    be.download(buf, &mut raw).expect("download");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

struct Case {
    name: String,
    g: Graph,
    bound: Vec<(TensorId, Vec<u8>)>,
    outputs: Vec<(TensorId, usize)>,
    reference: bool,
}

impl Case {
    fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            g: Graph::new(),
            bound: Vec::new(),
            outputs: Vec::new(),
            reference: false,
        }
    }

    fn input_f32(&mut self, shape: Vec<usize>, data: Vec<f32>) -> TensorId {
        let id = self.g.input(TensorDesc::new(shape, DType::F32));
        self.bound.push((id, f32_bytes(&data)));
        id
    }

    fn weight(&mut self, shape: Vec<usize>, dt: DType, seed: u32) -> TensorId {
        let n: usize = shape.iter().product();
        let bytes = synth_weight(dt, n, seed);
        let id = self.g.weight(TensorDesc::new(shape, dt));
        self.bound.push((id, bytes));
        id
    }

    fn weight_f32(&mut self, shape: Vec<usize>, data: Vec<f32>) -> TensorId {
        let id = self.g.weight(TensorDesc::new(shape, DType::F32));
        self.bound.push((id, f32_bytes(&data)));
        id
    }

    fn push_copy(&mut self, src: TensorId, dst: TensorId, n: usize) {
        self.g.push(Op::Copy {
            src,
            dst,
            n: n as u32,
            src_off: 0,
            dst_off: 0,
        });
    }

    fn output(&mut self, shape: Vec<usize>) -> TensorId {
        let n: usize = shape.iter().product();
        let id = self.g.output(TensorDesc::new(shape, DType::F32));
        self.outputs.push((id, n));
        id
    }
}

fn run_case(pool: &rayon::ThreadPool, case: &Case, tier: SimdTier, fuse: bool) -> Vec<Vec<u32>> {
    let mut cfg = Config::default();
    cfg.kernels.cpu.max_tier = Some(tier);
    cfg.kernels.cpu.fuse = fuse;
    cfg.kernels.cpu.reference = case.reference;
    let be = CpuBackend::new_with(Arc::new(cfg));
    let plan = be.compile(&case.g).expect("compile");

    let mut bufs: Vec<(TensorId, Box<dyn infr_core::backend::Buffer>)> = Vec::new();
    for (id, bytes) in &case.bound {
        let b = be
            .alloc(bytes.len(), BufferUsage::Weights)
            .expect("alloc bound");
        be.upload(b.as_ref(), bytes).expect("upload");
        bufs.push((*id, b));
    }
    for &(id, n) in &case.outputs {
        let b = be
            .alloc(n * 4, BufferUsage::Readback)
            .expect("alloc output");
        bufs.push((id, b));
    }
    let mut bindings = Bindings::new();
    for (id, b) in &bufs {
        bindings.bind(*id, b.as_ref());
    }
    pool.install(|| be.execute(plan.as_ref(), &bindings).expect("execute"));

    case.outputs
        .iter()
        .map(|&(id, n)| {
            let b = bufs.iter().find(|(tid, _)| *tid == id).unwrap().1.as_ref();
            read_f32(&be, b, n).into_iter().map(f32::to_bits).collect()
        })
        .collect()
}

fn linear_add_case(
    dt: DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    dst_is_a: bool,
    in_place: bool,
    reference: bool,
) -> Case {
    let mut c = Case::new(format!(
        "linear_add_{dt:?}_m{m}_in{in_f}_out{out_f}_a{dst_is_a}_ip{in_place}_ref{reference}"
    ));
    c.reference = reference;
    let x = c.input_f32(vec![m, in_f], spiky_vals(11, m, in_f));
    let w = c.weight(vec![out_f, in_f], dt, 22);
    let res = c.input_f32(vec![m, out_f], vals(33, m * out_f));
    let sub = c.g.internal(TensorDesc::new(vec![m, out_f], DType::F32));
    let out = c.output(vec![m, out_f]);
    c.g.push(Op::Linear {
        x,
        weight: w,
        dst: sub,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let (a, b) = if dst_is_a { (sub, res) } else { (res, sub) };
    if in_place {
        c.g.push(Op::Add {
            a,
            b,
            dst: res,
            n: (m * out_f) as u32,
        });
        c.push_copy(res, out, m * out_f);
    } else {
        c.g.push(Op::Add {
            a,
            b,
            dst: out,
            n: (m * out_f) as u32,
        });
    }
    c
}

fn add_rms_norm_chain_case(m: usize, dim: usize, quant_only: bool, in_place_a: bool) -> Case {
    let mut c = Case::new(format!(
        "add_rms_norm_m{m}_d{dim}_qo{quant_only}_ipa{in_place_a}"
    ));
    let a = c.input_f32(vec![m, dim], spiky_vals(41, m, dim));
    let b = c.input_f32(vec![m, dim], vals(42, m * dim));
    let nw = c.weight_f32(vec![dim], vals(43, dim));
    let wq = c.weight(vec![32, dim], DType::Q4K, 44);
    let wk = c.weight(vec![32, dim], DType::Q6K, 45);
    let wv = c.weight(vec![32, dim], DType::Q5_0, 46);
    let add_dst = if in_place_a {
        a
    } else {
        c.g.internal(TensorDesc::new(vec![m, dim], DType::F32))
    };
    let hn = c.g.internal(TensorDesc::new(vec![m, dim], DType::F32));
    let out_q = c.output(vec![m, 32]);
    let out_k = c.output(vec![m, 32]);
    let out_v = c.output(vec![m, 32]);
    let out_add = c.output(vec![m, dim]);

    c.g.push(Op::Add {
        a,
        b,
        dst: add_dst,
        n: (m * dim) as u32,
    });
    c.g.push(Op::RmsNorm {
        x: add_dst,
        weight: nw,
        dst: hn,
        rows: m as u32,
        dim: dim as u32,
        eps: 1e-5,
    });
    c.g.push(Op::Linear {
        x: hn,
        weight: wq,
        dst: out_q,
        m: m as u32,
        in_f: dim as u32,
        out_f: 32,
        w_off: 0,
    });
    c.g.push(Op::Linear {
        x: hn,
        weight: wk,
        dst: out_k,
        m: m as u32,
        in_f: dim as u32,
        out_f: 32,
        w_off: 0,
    });
    c.g.push(Op::Linear {
        x: hn,
        weight: wv,
        dst: out_v,
        m: m as u32,
        in_f: dim as u32,
        out_f: 32,
        w_off: 0,
    });
    if !quant_only {
        let out_raw = c.output(vec![m, dim]);
        c.push_copy(hn, out_raw, m * dim);
    }
    c.push_copy(add_dst, out_add, m * dim);
    c
}

fn rms_norm_add_case(m: usize, dim: usize, dst_is_a: bool, live_after: bool) -> Case {
    let mut c = Case::new(format!(
        "rms_norm_add_m{m}_d{dim}_a{dst_is_a}_live{live_after}"
    ));
    let hidden = c.input_f32(vec![m, dim], vals(51, m * dim));
    let sub_in = c.input_f32(vec![m, dim], vals(52, m * dim));
    let nw = c.weight_f32(vec![dim], vals(53, dim));
    let sub = c.g.internal(TensorDesc::new(vec![m, dim], DType::F32));
    let out = c.output(vec![m, dim]);
    c.push_copy(sub_in, sub, m * dim);
    c.g.push(Op::RmsNorm {
        x: sub,
        weight: nw,
        dst: sub,
        rows: m as u32,
        dim: dim as u32,
        eps: 1e-6,
    });
    let (a, b) = if dst_is_a {
        (sub, hidden)
    } else {
        (hidden, sub)
    };
    c.g.push(Op::Add {
        a,
        b,
        dst: hidden,
        n: (m * dim) as u32,
    });
    c.push_copy(hidden, out, m * dim);
    if live_after {
        let out_sub = c.output(vec![m, dim]);
        c.push_copy(sub, out_sub, m * dim);
    }
    c
}

fn gated_act_linear_case(m: usize, nff: usize, fused_gu: bool, quant_only: bool) -> Case {
    let mut c = Case::new(format!(
        "gated_act_m{m}_nff{nff}_fused{fused_gu}_qo{quant_only}"
    ));
    let act_out = c.g.internal(TensorDesc::new(vec![m, nff], DType::F32));
    if fused_gu {
        let gu = c.input_f32(vec![m, 2 * nff], vals(61, m * 2 * nff));
        c.g.push(Op::GatedActFused {
            gu,
            dst: act_out,
            rows: m as u32,
            nff: nff as u32,
            act: Activation::Silu,
            swiglu_clamp: None,
        });
    } else {
        let gate = c.input_f32(vec![m, nff], vals(62, m * nff));
        let up = c.input_f32(vec![m, nff], vals(63, m * nff));
        c.g.push(Op::GatedAct {
            gate,
            up,
            dst: act_out,
            rows: m as u32,
            nff: nff as u32,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
    }
    let w_down = c.weight(vec![19, nff], DType::Q4K, 64);
    let out = c.output(vec![m, 19]);
    c.g.push(Op::Linear {
        x: act_out,
        weight: w_down,
        dst: out,
        m: m as u32,
        in_f: nff as u32,
        out_f: 19,
        w_off: 0,
    });
    if !quant_only {
        let out_raw = c.output(vec![m, nff]);
        c.push_copy(act_out, out_raw, m * nff);
    }
    c
}

fn cache_invalidation_and_sibling_reuse_case(m: usize, dim: usize) -> Case {
    let mut c = Case::new(format!("cache_invalidation_m{m}_d{dim}"));
    let x = c.input_f32(vec![m, dim], vals(71, m * dim));
    let w1 = c.weight(vec![16, dim], DType::Q4K, 72);
    let w2 = c.weight(vec![16, dim], DType::Q6K, 73);
    let w3 = c.weight(vec![16, dim], DType::Q4K, 74);
    let out1 = c.output(vec![m, 16]);
    let out2 = c.output(vec![m, 16]);
    let out3 = c.output(vec![m, 16]);
    // Sibling reads populate and reuse `q8_cache[x]`.
    c.g.push(Op::Linear {
        x,
        weight: w1,
        dst: out1,
        m: m as u32,
        in_f: dim as u32,
        out_f: 16,
        w_off: 0,
    });
    c.g.push(Op::Linear {
        x,
        weight: w2,
        dst: out2,
        m: m as u32,
        in_f: dim as u32,
        out_f: 16,
        w_off: 0,
    });
    // Mutating `x` MUST invalidate `q8_cache[x]` before `w3` reads it.
    c.g.push(Op::Scale {
        x,
        dst: x,
        s: 0.5,
        n: (m * dim) as u32,
    });
    c.g.push(Op::Linear {
        x,
        weight: w3,
        dst: out3,
        m: m as u32,
        in_f: dim as u32,
        out_f: 16,
        w_off: 0,
    });
    c
}

fn moe_ffn_add_case(m: usize, router_dt: DType, dst_is_a: bool, in_place: bool) -> Case {
    let ne = 256usize;
    let n_expert = 4usize;
    let n_used = 2usize;
    let nffx = 256usize;
    let mut c = Case::new(format!(
        "moe_ffn_add_m{m}_rdt{router_dt:?}_a{dst_is_a}_ip{in_place}"
    ));
    let hidden = c.input_f32(vec![m, ne], spiky_vals(81, m, ne));
    let nw = c.weight_f32(vec![ne], vals(82, ne));
    let hn = c.g.internal(TensorDesc::new(vec![m, ne], DType::F32));
    let router = c.weight(vec![n_expert, ne], router_dt, 83);
    let gate_exps = c.weight(vec![n_expert, 2 * nffx, ne], DType::Q4K, 84);
    let down_exps = c.weight(vec![n_expert, ne, nffx], DType::Q4K, 85);
    let moe_dst = c.g.internal(TensorDesc::new(vec![m, ne], DType::F32));
    let out = c.output(vec![m, ne]);

    c.g.push(Op::RmsNorm {
        x: hidden,
        weight: nw,
        dst: hn,
        rows: m as u32,
        dim: ne as u32,
        eps: 1e-5,
    });
    c.g.push(Op::MoeFfn {
        x: hn,
        router_x: hn,
        router,
        gate_exps,
        up_exps: gate_exps,
        down_exps,
        in_scale: None,
        down_scale: None,
        fused_gate_up: true,
        ungated: false,
        router_ne: 0,
        dst: moe_dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nffx as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating: MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        expert_ids: None,
        swiglu_clamp: None,
    });
    let (a, b) = if dst_is_a {
        (moe_dst, hidden)
    } else {
        (hidden, moe_dst)
    };
    if in_place {
        c.g.push(Op::Add {
            a,
            b,
            dst: hidden,
            n: (m * ne) as u32,
        });
        c.push_copy(hidden, out, m * ne);
    } else {
        c.g.push(Op::Add {
            a,
            b,
            dst: out,
            n: (m * ne) as u32,
        });
    }
    c
}

fn live_range_guard_linear_add_case() -> Case {
    let (m, in_f, out_f) = (2, 256, 16);
    let mut c = Case::new("live_range_guard_linear_add");
    let x = c.input_f32(vec![m, in_f], vals(91, m * in_f));
    let w = c.weight(vec![out_f, in_f], DType::Q4K, 92);
    let res = c.input_f32(vec![m, out_f], vals(93, m * out_f));
    let sub = c.g.internal(TensorDesc::new(vec![m, out_f], DType::F32));
    let out_sum = c.output(vec![m, out_f]);
    let out_sub = c.output(vec![m, out_f]);
    c.g.push(Op::Linear {
        x,
        weight: w,
        dst: sub,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    c.g.push(Op::Add {
        a: res,
        b: sub,
        dst: out_sum,
        n: (m * out_f) as u32,
    });
    // `sub` is still read after `Add`, so `Linear + Add` MUST NOT elide `sub`.
    c.push_copy(sub, out_sub, m * out_f);
    c
}

fn nan_operand_order_case(dst_is_a: bool) -> Case {
    let (m, in_f, out_f) = (1, 16, 8);
    let mut c = Case::new(format!("nan_operand_order_a{dst_is_a}"));
    let mut x = vec![1.0f32; in_f];
    x[0] = f32::from_bits(0x7fc0_1234);
    let x_id = c.input_f32(vec![m, in_f], x);
    let w_id = c.weight_f32(vec![out_f, in_f], vec![1.0f32; out_f * in_f]);
    let res_id = c.input_f32(vec![m, out_f], vec![f32::from_bits(0x7fc0_5678); out_f]);
    let sub = c.g.internal(TensorDesc::new(vec![m, out_f], DType::F32));
    let out = c.output(vec![m, out_f]);
    c.g.push(Op::Linear {
        x: x_id,
        weight: w_id,
        dst: sub,
        m: 1,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let (a, b) = if dst_is_a {
        (sub, res_id)
    } else {
        (res_id, sub)
    };
    c.g.push(Op::Add {
        a,
        b,
        dst: out,
        n: out_f as u32,
    });
    c
}

fn signed_zero_linear_add_case(dst_is_a: bool) -> Case {
    let (m, in_f, out_f) = (1, 16, 8);
    let mut c = Case::new(format!("signed_zero_linear_add_a{dst_is_a}"));
    let x_id = c.input_f32(vec![m, in_f], vec![-0.0f32; in_f]);
    let w_id = c.weight_f32(vec![out_f, in_f], vec![0.0f32; out_f * in_f]);
    let res_id = c.input_f32(vec![m, out_f], vec![-0.0f32; out_f]);
    let sub = c.g.internal(TensorDesc::new(vec![m, out_f], DType::F32));
    let out = c.output(vec![m, out_f]);
    c.g.push(Op::Linear {
        x: x_id,
        weight: w_id,
        dst: sub,
        m: 1,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let (a, b) = if dst_is_a {
        (sub, res_id)
    } else {
        (res_id, sub)
    };
    c.g.push(Op::Add {
        a,
        b,
        dst: out,
        n: out_f as u32,
    });
    c
}

fn moe_shared_expert_add_case(rows: usize, n: usize, gate: bool, dst_is_a: bool) -> Case {
    let mut c = Case::new(format!(
        "moe_shared_expert_add_r{rows}_n{n}_gate{gate}_a{dst_is_a}"
    ));
    let moe = c.input_f32(vec![rows, n], vals(41, rows * n));
    let shexp = c.input_f32(vec![rows, n], vals(43, rows * n));
    let gate_id = gate.then(|| c.input_f32(vec![rows], vals(47, rows)));
    let res = c.input_f32(vec![rows, n], vals(53, rows * n));
    let sub = c.g.internal(TensorDesc::new(vec![rows, n], DType::F32));
    let out = c.output(vec![rows, n]);
    c.g.push(Op::MoeSharedExpertAdd {
        moe,
        shexp,
        gate: gate_id,
        dst: sub,
        rows: rows as u32,
        n: n as u32,
    });
    let (a, b) = if dst_is_a { (sub, res) } else { (res, sub) };
    c.g.push(Op::Add {
        a,
        b,
        dst: out,
        n: (rows * n) as u32,
    });
    c
}

#[test]
fn fused_matches_unfused_bit_identically_across_tiers_and_threads() {
    let _guard = infr_core::simd::SimdTierGuard::new();
    let mut cases: Vec<Case> = Vec::new();

    // 1. Linear + Add across decode and prefill (including packed VNNI m=19 + tail rows + spiky HiBatch).
    for &m in &[1, 2, 5, 19] {
        cases.push(linear_add_case(DType::Q4K, m, 256, 19, false, true, false));
        cases.push(linear_add_case(DType::Q4K, m, 256, 19, true, false, false));
        cases.push(linear_add_case(DType::Q6K, m, 256, 13, false, true, false));
        cases.push(linear_add_case(DType::Q5_0, m, 128, 13, false, true, false));
        cases.push(linear_add_case(DType::F16, m, 64, 13, true, true, false));
    }
    // Reference mode safety with Linear + Add.
    cases.push(linear_add_case(DType::Q4K, 1, 256, 16, false, true, true));
    cases.push(linear_add_case(DType::Q4K, 5, 256, 16, true, false, true));

    // 2. Add + RmsNorm -> Q/K/V split Linears (QuantOnly and F32AndQuant, in-place and out-of-place).
    for &m in &[1, 5] {
        cases.push(add_rms_norm_chain_case(m, 256, true, true));
        cases.push(add_rms_norm_chain_case(m, 256, false, false));
    }

    // 3. RmsNorm + Add (sandwich norm) + live-range guard.
    for &m in &[1, 5] {
        cases.push(rms_norm_add_case(m, 128, false, false));
        cases.push(rms_norm_add_case(m, 128, true, false));
        cases.push(rms_norm_add_case(m, 128, false, true));
    }

    // 4. GatedAct / GatedActFused -> Linear (QuantOnly and F32AndQuant).
    for &m in &[1, 5] {
        cases.push(gated_act_linear_case(m, 256, false, true));
        cases.push(gated_act_linear_case(m, 256, true, true));
        cases.push(gated_act_linear_case(m, 256, true, false));
    }

    // 5. Sibling Q8 cache reuse & invalidation on overwrite.
    cases.push(cache_invalidation_and_sibling_reuse_case(1, 256));
    cases.push(cache_invalidation_and_sibling_reuse_case(5, 256));

    // 6. MoeFfn + Add (QuantOnly router+experts and F32AndQuant F16 router + Q4K experts).
    for &m in &[1, 5] {
        cases.push(moe_ffn_add_case(m, DType::Q4K, false, true));
        cases.push(moe_ffn_add_case(m, DType::F16, true, false));
    }
    // Shared-expert combine + residual Add, gated (qwen35moe) and plain (llama4).
    for rows in [1usize, 4] {
        for n in [64usize, 128] {
            for gate in [true, false] {
                for dst_is_a in [true, false] {
                    cases.push(moe_shared_expert_add_case(rows, n, gate, dst_is_a));
                }
            }
        }
    }

    // 7. Live-range guard, NaN propagation, and signed-zero preservation.
    cases.push(live_range_guard_linear_add_case());
    cases.push(nan_operand_order_case(true));
    cases.push(nan_operand_order_case(false));
    cases.push(signed_zero_linear_add_case(true));
    cases.push(signed_zero_linear_add_case(false));

    let tiers: Vec<SimdTier> = SimdTier::ALL
        .into_iter()
        .filter(|t| t.supported())
        .collect();
    assert!(!tiers.is_empty(), "at least Scalar must be supported");

    for &threads in &THREADS {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool");
        for &tier in &tiers {
            for case in &cases {
                let unfused = run_case(&pool, case, tier, false);
                let fused = run_case(&pool, case, tier, true);
                assert_eq!(
                    fused, unfused,
                    "fusion bit mismatch in case {} at tier {:?}, threads={threads}",
                    case.name, tier
                );
            }
        }
    }
}
