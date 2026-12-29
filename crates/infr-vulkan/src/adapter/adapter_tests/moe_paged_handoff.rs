//! Opt-in GPU-resident paged-MoE decode handoff (`moe.paged_decode_handoff`): full-hit decode
//! matches the synchronous path bit-for-bit (no router readback), and a forced miss rolls the
//! forward's state back and falls back to the synchronous `execute_static` path with KV cache,
//! recurrent state and output all identical to the reference run.

use super::quant_blocks::q8_0;
use super::*;
use crate::PagedHandoffCounts;
use crate::pager::{ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role, buffer_identity};
use infr_core::config::{TuneEntry, TuneLevel};
use std::sync::Arc;

const NE: usize = 32;
const NFF: usize = 32;
const N_EXPERT: usize = 4;
const N_USED: usize = 2;
const NH: usize = 2;
const NKV: usize = 1;
const HD: usize = 128;
const KVROWS: usize = 4;
const CONV_K: usize = 4;

struct Ids {
    x_attn: TensorId,
    kw: TensorId,
    pos: TensorId,
    vx: TensorId,
    kc: TensorId,
    vc: TensorId,
    attn_y: TensorId,
    mx: TensorId,
    cw: TensorId,
    state: TensorId,
    router: TensorId,
    gate_exps: TensorId,
    up_exps: TensorId,
    down_exps: TensorId,
    y: TensorId,
}

struct Weights {
    kw: Box<dyn Buffer>,
    cw: Box<dyn Buffer>,
    router: Box<dyn Buffer>,
    placeholder_gate: Box<dyn Buffer>,
    placeholder_up: Box<dyn Buffer>,
    placeholder_down: Box<dyn Buffer>,
}

/// Byte contents of the persistent buffers a run starts from (KV caches and recurrent state) and
/// the per-run inputs/outputs. Cloned fresh for every run so two runs start from one state.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Initial {
    x_attn: Vec<u8>,
    vx: Vec<u8>,
    mx: Vec<u8>,
    state: Vec<u8>,
    kc: Vec<u8>,
    vc: Vec<u8>,
    pos: Vec<u8>,
}

/// Everything one decode step leaves in the buffers the tests compare: both graph outputs, both
/// KV caches and the recurrent conv state.
#[derive(PartialEq, Eq, Debug)]
struct Observed {
    y: Vec<u8>,
    attn_y: Vec<u8>,
    kc: Vec<u8>,
    vc: Vec<u8>,
    state: Vec<u8>,
}

struct Harness {
    g: Graph,
    ids: Ids,
    weights: Weights,
    initial: Initial,
}

fn f(i: usize, s: f32) -> f32 {
    (i as f32 * s).sin() * 0.5
}

fn build_graph(kv_dtype: DType) -> (Graph, Ids) {
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let x_attn = g.input(f32d(NH * HD));
    let kw = g.weight(f32d(HD));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let vx = g.input(f32d(NKV * HD));
    let kc = g.input(TensorDesc::new(vec![KVROWS * NKV * HD], kv_dtype));
    let vc = g.input(TensorDesc::new(vec![KVROWS * NKV * HD], kv_dtype));
    let qk = g.internal(f32d(NH * HD));
    let attn_y = g.output(f32d(NH * HD));
    g.push(Op::QkNormRope {
        x: x_attn,
        weight: kw,
        positions: pos,
        dst: qk,
        rows: 1,
        n_head: NH as u32,
        head_dim: HD as u32,
        rope_dim: HD as u32,
        theta: 1e6,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    g.push(Op::WriteKv {
        src: qk,
        cache: kc,
        rows: 1,
        row_stride: (NKV * HD) as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: vx,
        cache: vc,
        rows: 1,
        row_stride: (NKV * HD) as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::Attention {
        q: qk,
        k_cache: kc,
        v_cache: vc,
        dst: attn_y,
        rows: 1,
        kv_len: 1,
        n_head: NH as u32,
        n_kv: NKV as u32,
        head_dim: HD as u32,
        scale: 1.0 / (HD as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });

    let mx = g.input(f32d(NE));
    let cw = g.weight(f32d(NE * CONV_K));
    let state = g.input(f32d((CONV_K - 1) * NE));
    let conv = g.internal(f32d(NE));
    g.push(Op::Conv1dSilu {
        x: mx,
        weight: cw,
        bias: None,
        state,
        dst: conv,
        rows: 1,
        channels: NE as u32,
        kernel: CONV_K as u32,
    });
    let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::Q8_0));
    let gate_exps = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q8_0));
    let up_exps = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q8_0));
    let down_exps = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], DType::Q8_0));
    let y = g.output(f32d(NE));
    g.push(Op::MoeFfn {
        x: conv,
        router_x: conv,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        dst: y,
        ne: NE as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: NFF as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating: infr_core::graph::MoeGating::Softmax,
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
        swiglu_clamp: None,
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    });
    (
        g,
        Ids {
            x_attn,
            kw,
            pos,
            vx,
            kc,
            vc,
            attn_y,
            mx,
            cw,
            state,
            router,
            gate_exps,
            up_exps,
            down_exps,
            y,
        },
    )
}

fn alloc_upload(be: &VulkanBackend, bytes: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
    let b = be
        .alloc(bytes.len().max(4), usage)
        .expect("buffer allocation");
    be.upload(b.as_ref(), bytes).expect("buffer upload");
    b
}

fn kv_bytes(v: &[f32], kv_dtype: DType) -> Vec<u8> {
    match kv_dtype {
        DType::F16 => v
            .iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect(),
        DType::Q8_0 => {
            // Planar Q8_0 KV layout: `cap` int8 codes followed by `cap / 32` f16 scales.
            let mut codes = Vec::with_capacity(v.len());
            let mut scales = Vec::with_capacity((v.len() / 32) * 2);
            for blk in v.as_chunks::<32>().0 {
                let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let d = amax / 127.0;
                let inv = if amax > 0.0 { 1.0 / d } else { 0.0 };
                for &x in blk {
                    let q = (x * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                    codes.push(q as u8);
                }
                scales.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            }
            codes.extend_from_slice(&scales);
            codes
        }
        other => panic!("unsupported test kv_dtype {other:?}"),
    }
}

impl Harness {
    fn new(be: &VulkanBackend, kv_dtype: DType) -> Self {
        let (g, ids) = build_graph(kv_dtype);
        let router_f: Vec<f32> = (0..N_EXPERT * NE)
            .map(|i| f(i, 0.037) + (i / NE) as f32 * 0.35 + 0.1)
            .collect();
        let gate_f: Vec<f32> = (0..N_EXPERT * NFF * NE)
            .map(|i| f(i, 0.017) * 0.3)
            .collect();
        let up_f: Vec<f32> = (0..N_EXPERT * NFF * NE)
            .map(|i| f(i, 0.023) * 0.3)
            .collect();
        let down_f: Vec<f32> = (0..N_EXPERT * NE * NFF)
            .map(|i| f(i, 0.029) * 0.3)
            .collect();
        let router = q8_0(&router_f);
        let gate = q8_0(&gate_f);
        let up = q8_0(&up_f);
        let down = q8_0(&down_f);

        let kw_data: Vec<f32> = (0..HD).map(|i| 1.0 + f(i, 0.03) * 0.1).collect();
        let cw_data: Vec<f32> = (0..NE * CONV_K).map(|i| f(i, 0.07) * 0.2 + 0.05).collect();
        let x_attn: Vec<f32> = (0..NH * HD).map(|i| f(i, 0.11) * 0.1 + 0.05).collect();
        let vx: Vec<f32> = (0..NKV * HD).map(|i| f(i, 0.13) * 0.2 - 0.05).collect();
        let mx: Vec<f32> = (0..NE).map(|i| f(i, 0.15) * 0.1 + 0.05).collect();
        let state: Vec<f32> = (0..(CONV_K - 1) * NE)
            .map(|i| f(i, 0.19) * 0.2 - 0.03)
            .collect();
        let kc_f: Vec<f32> = (0..KVROWS * NKV * HD).map(|i| f(i, 0.21) * 0.2).collect();
        let vc_f: Vec<f32> = (0..KVROWS * NKV * HD).map(|i| f(i, 0.25) * 0.2).collect();

        let weights = Weights {
            kw: alloc_upload(be, bytemuck::cast_slice(&kw_data), BufferUsage::Weights),
            cw: alloc_upload(be, bytemuck::cast_slice(&cw_data), BufferUsage::Weights),
            router: alloc_upload(be, &router, BufferUsage::Weights),
            placeholder_gate: be.alloc_uninit(4, BufferUsage::Weights).unwrap(),
            placeholder_up: be.alloc_uninit(4, BufferUsage::Weights).unwrap(),
            placeholder_down: be.alloc_uninit(4, BufferUsage::Weights).unwrap(),
        };

        let pools = [Role::Gate, Role::Up, Role::Down]
            .into_iter()
            .map(|role| MoePoolSpec {
                role,
                slot_bytes: gate.len() / N_EXPERT,
                n_slots: N_USED,
                host: None,
            })
            .collect();
        be.init_moe_pager(MoePagerLayout {
            n_blocks: N_EXPERT,
            pools,
            ring_bytes: 0,
        })
        .expect("init paged MoE session");
        let sources: [(Role, &[u8], &dyn Buffer); 3] = [
            (Role::Gate, &gate, weights.placeholder_gate.as_ref()),
            (Role::Up, &up, weights.placeholder_up.as_ref()),
            (Role::Down, &down, weights.placeholder_down.as_ref()),
        ];
        for (role, bank, placeholder) in sources {
            be.register_paged_expert(
                role,
                buffer_identity(placeholder),
                ExpertSource {
                    bytes: ExpertBytes::Mmap(Arc::new(bank.to_vec())),
                    stride_bytes: bank.len() / N_EXPERT,
                    layer_base: 0,
                },
                N_EXPERT,
            )
            .expect("register paged expert bank");
        }

        let initial = Initial {
            x_attn: bytemuck::cast_slice(&x_attn).to_vec(),
            vx: bytemuck::cast_slice(&vx).to_vec(),
            mx: bytemuck::cast_slice(&mx).to_vec(),
            state: bytemuck::cast_slice(&state).to_vec(),
            kc: kv_bytes(&kc_f, kv_dtype),
            vc: kv_bytes(&vc_f, kv_dtype),
            pos: 0i32.to_le_bytes().to_vec(),
        };
        Self {
            g,
            ids,
            weights,
            initial,
        }
    }

    fn run(&self, be: &VulkanBackend, plan: &dyn Plan) -> Observed {
        let i = &self.initial;
        let x_attn = alloc_upload(be, &i.x_attn, BufferUsage::Activations);
        let vx = alloc_upload(be, &i.vx, BufferUsage::Activations);
        let pos = alloc_upload(be, &i.pos, BufferUsage::Staging);
        let kc = alloc_upload(be, &i.kc, BufferUsage::KvCache);
        let vc = alloc_upload(be, &i.vc, BufferUsage::KvCache);
        let mx = alloc_upload(be, &i.mx, BufferUsage::Activations);
        let state = alloc_upload(be, &i.state, BufferUsage::Activations);
        let attn_y = be.alloc(NH * HD * 4, BufferUsage::Readback).unwrap();
        let y = be.alloc(NE * 4, BufferUsage::Readback).unwrap();
        let ids = &self.ids;
        let w = &self.weights;
        let mut b = Bindings::new();
        b.bind(ids.x_attn, x_attn.as_ref())
            .bind(ids.kw, w.kw.as_ref())
            .bind(ids.pos, pos.as_ref())
            .bind(ids.vx, vx.as_ref())
            .bind(ids.kc, kc.as_ref())
            .bind(ids.vc, vc.as_ref())
            .bind(ids.attn_y, attn_y.as_ref())
            .bind(ids.mx, mx.as_ref())
            .bind(ids.cw, w.cw.as_ref())
            .bind(ids.state, state.as_ref())
            .bind(ids.router, w.router.as_ref())
            .bind(ids.gate_exps, w.placeholder_gate.as_ref())
            .bind(ids.up_exps, w.placeholder_up.as_ref())
            .bind(ids.down_exps, w.placeholder_down.as_ref())
            .bind(ids.y, y.as_ref());
        be.execute(plan, &b).expect("execute decode step");
        let read = |buf: &dyn Buffer, len: usize| -> Vec<u8> {
            let mut out = vec![0u8; len];
            be.download(buf, &mut out).expect("download");
            out
        };
        Observed {
            y: read(y.as_ref(), NE * 4),
            attn_y: read(attn_y.as_ref(), NH * HD * 4),
            kc: read(kc.as_ref(), i.kc.len()),
            vc: read(vc.as_ref(), i.vc.len()),
            state: read(state.as_ref(), i.state.len()),
        }
    }
}

fn backend(handoff: bool) -> Option<VulkanBackend> {
    let mut cfg = crate::test_config();
    if handoff {
        cfg.kernels.vulkan.tune.entries.push(TuneEntry {
            key: "moe.paged_decode_handoff".into(),
            value: "true".into(),
            level: TuneLevel::Cli,
        });
    }
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
}

fn check_paged_moe_decode_handoff(kv_dtype: DType) {
    let Some(be_hit) = backend(true) else {
        return; // no GPU — self-skip
    };
    let be_ref = backend(false).expect("the GPU found above");
    let h_ref = Harness::new(&be_ref, kv_dtype);
    let plan_ref = be_ref.compile(&h_ref.g).expect("compile reference");
    let want = h_ref.run(&be_ref, plan_ref.as_ref());
    assert!(want.y.iter().any(|&b| b != 0), "reference output is empty");

    let h_hit = Harness::new(&be_hit, kv_dtype);
    let plan_hit = be_hit.compile(&h_hit.g).expect("compile handoff");
    assert_eq!(
        be_hit.paged_handoff_counts(),
        PagedHandoffCounts::default(),
        "opt-in counters must start at zero"
    );

    // Forced miss: the routed experts are not resident yet (2 of 4 slots per pool).
    let drain_miss_start = be_hit.segment_cuts().drain;
    let miss = h_hit.run(&be_hit, plan_hit.as_ref());
    let c = be_hit.paged_handoff_counts();
    assert_eq!(
        (c.attempts, c.hits, c.misses),
        (1, 0, 1),
        "first step must be one speculative attempt that misses and rolls back ({kv_dtype:?})"
    );
    assert_eq!(
        (c.idm_indirect, c.idm_direct),
        (3, 3),
        "the speculative attempt gates its 3 id-GEMVs indirectly and the fallback runs the \
         synchronous direct arm ({kv_dtype:?})"
    );
    assert!(
        be_hit.segment_cuts().drain > drain_miss_start,
        "the miss fallback did not take the synchronous router-readback path ({kv_dtype:?})"
    );
    assert_eq!(
        miss, want,
        "forced-miss fallback diverged from execute_static (output/KV/conv state, {kv_dtype:?})"
    );

    // Full hit: the routed experts staged by the fallback are resident while the unrouted ones
    // are still absent, so the layer is still not wholly resident and takes the hit-check path.
    let drain_hit_start = be_hit.segment_cuts().drain;
    let hit = h_hit.run(&be_hit, plan_hit.as_ref());
    let c = be_hit.paged_handoff_counts();
    assert_eq!(
        (c.attempts, c.hits, c.misses),
        (2, 1, 1),
        "second step must be one speculative attempt that hits ({kv_dtype:?})"
    );
    assert_eq!(
        (c.idm_indirect, c.idm_direct),
        (6, 3),
        "the full hit must gate its id-GEMVs indirectly and record no direct GEMVs ({kv_dtype:?})"
    );
    assert_eq!(
        be_hit.segment_cuts().drain,
        drain_hit_start,
        "the full hit blocked for a router readback ({kv_dtype:?})"
    );
    assert_eq!(
        hit, want,
        "full-hit output/KV/conv state differs from the synchronous path bit-for-bit ({kv_dtype:?})"
    );
    assert!(
        be_hit.built_kernel_names().contains(&"moe_paged_hit"),
        "the hit-check kernel was never built ({kv_dtype:?})"
    );
}

/// Full-hit decode takes the GPU hit-check + indirect id-GEMV path without a router readback
/// (`segment_cuts().drain` unchanged) and matches the synchronous path bit for bit; a forced miss
/// (routed experts not resident yet) falls back to the synchronous path with output, both KV
/// caches and the conv state identical to the reference (no double-advance).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn paged_moe_decode_handoff_full_hit_and_forced_miss_match_execute_static() {
    check_paged_moe_decode_handoff(DType::F16);
}

/// Planar `Q8_0` KV caches snapshot both their int8 code rows and f16 scale rows so a forced miss
/// rolls both regions back cleanly and a full hit runs with zero router readbacks.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn paged_moe_decode_handoff_q8_0_kv_full_hit_and_forced_miss_match_execute_static() {
    check_paged_moe_decode_handoff(DType::Q8_0);
}
