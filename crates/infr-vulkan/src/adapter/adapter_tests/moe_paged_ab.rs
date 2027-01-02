//! Whole-layer A/B ReBAR prefill streaming: bit-identical parity against the per-expert
//! `touch_all` path over a multi-layer Q8_0 MoE sequence, for both `ExpertBytes::Mmap` and
//! bounded-RAM `ExpertBytes::Host` sources, plus recorder/session assertions that the A/B path is
//! the one taken and that it bypasses the per-expert LUT kernels.
//!
//! Scope is Q8_0. On f32 activations the non-paged `linear_native_id_multi_at` may select a
//! subgroup or cooperative-vector build on Q6_K/Q5_K/F16, while the paged LUT path builds the tree
//! kernel, so parity is only expected on dtypes whose non-paged build is the tree kernel. On int8
//! activations both paths run the multi-row `native_mmv_idm_*` kernel, an `_sg16` build of it
//! where the device takes one.

use super::quant_blocks::q8_0;
use super::*;
use crate::pager::{ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role, buffer_identity};
use infr_core::blockio::{BlockDesc, BlockExtent, BlockIo};
use infr_core::error::Result as CoreResult;
use infr_core::hostpager::HostPager;
use std::sync::Arc;

const LAYERS: usize = 3;
const NE: usize = 256;
const NFF: usize = 256;

#[derive(Clone, Copy)]
enum SourceMode {
    Mmap,
    Host,
}

struct BankIo(Vec<u8>);

impl BlockIo for BankIo {
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> CoreResult<()> {
        let mut off = 0;
        for e in &desc.extents {
            let at = e.offset as usize;
            dst[off..off + e.len].copy_from_slice(&self.0[at..at + e.len]);
            off += e.len;
        }
        Ok(())
    }
}

struct Model {
    graph: Graph,
    x: TensorId,
    router: TensorId,
    layers: Vec<[TensorId; 3]>,
    y: TensorId,
    rows: usize,
    n_expert: usize,
    x_data: Vec<f32>,
    router_q: Vec<u8>,
    /// `banks[layer][role]`, roles gate/up/down, each a whole stacked Q8_0 bank.
    banks: Vec<[Vec<u8>; 3]>,
}

fn build_model(rows: usize, n_expert: usize, n_used: usize) -> Model {
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * NE)
        .map(|i| f(i, 0.037) + (i / NE) as f32 * 0.15)
        .collect();
    let router_q = q8_0(&router);
    let mut banks = Vec::with_capacity(LAYERS);
    for layer in 0..LAYERS {
        let seed = 0.017 + layer as f32 * 0.004;
        let gate: Vec<f32> = (0..n_expert * NFF * NE).map(|i| f(i, seed) * 0.3).collect();
        let up: Vec<f32> = (0..n_expert * NFF * NE)
            .map(|i| f(i, seed + 0.006) * 0.3)
            .collect();
        let down: Vec<f32> = (0..n_expert * NE * NFF)
            .map(|i| f(i, seed + 0.012) * 0.3)
            .collect();
        banks.push([q8_0(&gate), q8_0(&up), q8_0(&down)]);
    }
    let x_data: Vec<f32> = (0..rows * NE).map(|i| f(i, 0.11) * 0.1 + 0.05).collect();

    let mut graph = Graph::new();
    let x = graph.input(TensorDesc::new(vec![rows, NE], DType::F32));
    let router = graph.weight(TensorDesc::new(vec![n_expert, NE], DType::Q8_0));
    let mut layers = Vec::with_capacity(LAYERS);
    let mut prev = x;
    for layer in 0..LAYERS {
        let gi = graph.weight(TensorDesc::new(vec![n_expert, NFF, NE], DType::Q8_0));
        let ui = graph.weight(TensorDesc::new(vec![n_expert, NFF, NE], DType::Q8_0));
        let di = graph.weight(TensorDesc::new(vec![n_expert, NE, NFF], DType::Q8_0));
        let desc = TensorDesc::new(vec![rows, NE], DType::F32);
        let moe_dst = if layer + 1 == LAYERS {
            graph.output(desc)
        } else {
            graph.internal(desc)
        };
        graph.push(Op::MoeFfn {
            x: prev,
            router_x: prev,
            router,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: moe_dst,
            ne: NE as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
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
        // Residual between layers: without it the decaying expert activations over three
        // tiny-weight layers drive layer 2's int8 activation scale under the f16 subnormal
        // floor. The last layer stays the graph output so the nonzero check covers the MoE path.
        prev = if layer + 1 == LAYERS {
            moe_dst
        } else {
            let res = graph.internal(TensorDesc::new(vec![rows, NE], DType::F32));
            graph.push(Op::Add {
                a: prev,
                b: moe_dst,
                dst: res,
                n: (rows * NE) as u32,
            });
            res
        };
        layers.push([gi, ui, di]);
    }
    Model {
        graph,
        x,
        router,
        layers,
        y: prev,
        rows,
        n_expert,
        x_data,
        router_q,
        banks,
    }
}

struct Leg {
    out: Vec<f32>,
    built: Vec<&'static str>,
    enabled: bool,
    layers_streamed: u64,
    lut_windows: u64,
    host_reads: u64,
}

fn has_kernel(built: &[&str], names: &[&str]) -> bool {
    built.iter().any(|k| names.contains(k))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

fn host_tiers(model: &Model, n_expert: usize, stride: usize) -> Vec<Arc<HostPager>> {
    (0..3)
        .map(|role| {
            let mut pool_bytes = Vec::with_capacity(LAYERS * model.banks[0][role].len());
            for layer in &model.banks {
                pool_bytes.extend_from_slice(&layer[role]);
            }
            let io = Arc::new(BankIo(pool_bytes));
            let host = HostPager::new(1, stride, io).expect("host tier");
            for l in 0..LAYERS {
                for e in 0..n_expert {
                    let id = (l * n_expert + e) as u32;
                    host.register(BlockDesc {
                        id,
                        extents: vec![BlockExtent {
                            offset: id as u64 * stride as u64,
                            len: stride,
                        }],
                    })
                    .expect("host block");
                }
            }
            Arc::new(host)
        })
        .collect()
}

fn run_leg(
    be_: &VulkanBackend,
    model: &Model,
    plan: &dyn Plan,
    source: SourceMode,
    whole_layer_ring: bool,
) -> Leg {
    let n_expert = model.n_expert;
    let stride = model.banks[0][0].len() / n_expert;
    let layer_bytes: usize = model.banks[0].iter().map(Vec::len).sum();
    let ring_bytes = if whole_layer_ring {
        2 * layer_bytes
    } else {
        2 * stride
    };
    let hosts = matches!(source, SourceMode::Host).then(|| host_tiers(model, n_expert, stride));
    let roles = [Role::Gate, Role::Up, Role::Down];
    let pools: Vec<MoePoolSpec> = roles
        .into_iter()
        .enumerate()
        .map(|(r, role)| MoePoolSpec {
            role,
            slot_bytes: stride,
            n_slots: n_expert,
            host: hosts.as_ref().map(|h| Arc::clone(&h[r])),
        })
        .collect();
    be_.init_moe_pager(MoePagerLayout {
        n_blocks: LAYERS * n_expert,
        pools,
        ring_bytes,
    })
    .expect("init_moe_pager");
    let mut placeholders = Vec::with_capacity(LAYERS * 3);
    for (l, layer) in model.banks.iter().enumerate() {
        for (r, bank) in layer.iter().enumerate() {
            let placeholder = be_.alloc_uninit(4, BufferUsage::Weights).unwrap();
            let bytes = match source {
                SourceMode::Mmap => {
                    ExpertBytes::Mmap(Arc::new(bank.clone()) as Arc<dyn AsRef<[u8]> + Send + Sync>)
                }
                SourceMode::Host => ExpertBytes::Host,
            };
            be_.register_paged_expert(
                roles[r],
                buffer_identity(placeholder.as_ref()),
                ExpertSource {
                    bytes,
                    stride_bytes: stride,
                    layer_base: (l * n_expert) as u32,
                },
                n_expert,
            )
            .expect("register_paged_expert");
            placeholders.push(placeholder);
        }
    }
    let xb = be_
        .alloc(model.x_data.len() * 4, BufferUsage::Activations)
        .unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&model.x_data))
        .unwrap();
    let rb = be_
        .alloc(model.router_q.len(), BufferUsage::Weights)
        .unwrap();
    be_.upload(rb.as_ref(), &model.router_q).unwrap();
    let yb = be_
        .alloc(model.rows * NE * 4, BufferUsage::Activations)
        .unwrap();
    let mut bind = Bindings::new();
    bind.bind(model.x, xb.as_ref());
    bind.bind(model.router, rb.as_ref());
    for (layer, ids) in model.layers.iter().enumerate() {
        for (role, tid) in ids.iter().enumerate() {
            bind.bind(*tid, placeholders[layer * 3 + role].as_ref());
        }
    }
    bind.bind(model.y, yb.as_ref());
    be_.execute(plan, &bind).unwrap();
    let mut out = vec![0f32; model.rows * NE];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut out))
        .unwrap();
    let (enabled, layers_streamed, lut_windows, host_reads) = {
        let guard = be_.moe_pager().lock().unwrap();
        let sess = guard.as_ref().expect("paged session");
        let host_reads = sess
            .pool_stats()
            .iter()
            .filter_map(|(_, _, h)| h.as_ref())
            .map(|h| h.reads)
            .sum();
        (
            sess.layer_stream_enabled(),
            sess.layer_stream_layers(),
            sess.lut_windows(),
            host_reads,
        )
    };
    Leg {
        out,
        built: be_.built_kernel_names(),
        enabled,
        layers_streamed,
        lut_windows,
        host_reads,
    }
}

/// Whole-layer A/B ReBAR prefill over a three-layer Q8_0 MoE sequence matches the existing
/// per-expert `touch_all` path bit for bit for both mmap and host-tier sources. The A/B legs must
/// drive the non-LUT `_xp` expert GEMMs, stream every layer through a ring half (`layers_streamed
/// == LAYERS`) and write no LUT windows; the fallback legs must build the paged `_xpg` kernel,
/// stream no layer, and write one LUT window per (layer, role).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn whole_layer_ab_prefill_matches_touch_all_across_mmap_and_host_modes() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    if !be_.caps().i8_dot {
        infr_testkit::note_skip(
            &"whole_layer_ab_prefill_matches_touch_all_across_mmap_and_host_modes: no int8 dot \
             here",
        );
        return;
    }
    let (rows, n_expert, n_used) = (16usize, 4usize, 2usize);
    let model = build_model(rows, n_expert, n_used);
    let plan = be_.compile(&model.graph).unwrap();
    let xp = ["native_gemm_mmq_q8_0_xp", "native_gemm_mmq_q8_0_xp32"];
    let xpg = ["native_gemm_mmq_q8_0_xpg", "native_gemm_mmq_q8_0_xpg32"];
    let host_reads_want = (LAYERS * n_expert * 3) as u64;

    let ab_mmap = run_leg(&be_, &model, plan.as_ref(), SourceMode::Mmap, true);
    if !ab_mmap.enabled {
        infr_testkit::note_skip(
            &"whole_layer_ab_prefill_matches_touch_all_across_mmap_and_host_modes: no \
             device-local host-visible staging ring here",
        );
        return;
    }
    assert_eq!(
        ab_mmap.layers_streamed, LAYERS as u64,
        "the whole-layer A/B path did not stage every layer"
    );
    assert_eq!(
        ab_mmap.lut_windows, 0,
        "the whole-layer A/B path still wrote per-role LUT windows"
    );
    assert_eq!(ab_mmap.host_reads, 0, "mmap source read the host tier");
    assert!(
        has_kernel(&ab_mmap.built, &xp),
        "whole-layer A/B prefill did not build a non-LUT expert kernel: {:?}",
        ab_mmap.built
    );
    assert!(
        !has_kernel(&ab_mmap.built, &xpg),
        "whole-layer A/B prefill built a paged LUT expert kernel: {:?}",
        ab_mmap.built
    );
    assert!(ab_mmap.out.iter().all(|v| v.is_finite()));
    assert!(ab_mmap.out.iter().any(|&v| v != 0.0));

    let ab_host = run_leg(&be_, &model, plan.as_ref(), SourceMode::Host, true);
    assert_eq!(ab_host.layers_streamed, LAYERS as u64);
    assert_eq!(ab_host.lut_windows, 0);
    assert_eq!(
        ab_host.host_reads, host_reads_want,
        "host-tier whole-layer A/B prefill did not read every expert through the tier"
    );
    assert_eq!(
        bits(&ab_host.out),
        bits(&ab_mmap.out),
        "whole-layer A/B host-tier prefill output differs from the mmap source"
    );

    let built_before_fallback = be_.built_kernel_names();
    let fb_mmap = run_leg(&be_, &model, plan.as_ref(), SourceMode::Mmap, false);
    assert_eq!(
        fb_mmap.layers_streamed, 0,
        "a layer too large for one ring half still took the whole-layer A/B path"
    );
    assert_eq!(
        fb_mmap.lut_windows,
        (LAYERS * 3) as u64,
        "the per-expert fallback did not write one LUT window per layer and role"
    );
    assert_eq!(
        bits(&fb_mmap.out),
        bits(&ab_mmap.out),
        "whole-layer A/B mmap prefill output is not bit-identical to the per-expert touch_all path"
    );
    let newly_built: Vec<&'static str> = fb_mmap
        .built
        .iter()
        .copied()
        .filter(|k| !built_before_fallback.contains(k))
        .collect();
    assert!(
        has_kernel(&newly_built, &xpg),
        "the per-expert fallback did not build the paged LUT expert kernel; new kernels: \
         {newly_built:?}"
    );

    let fb_host = run_leg(&be_, &model, plan.as_ref(), SourceMode::Host, false);
    assert_eq!(fb_host.layers_streamed, 0);
    assert_eq!(fb_host.lut_windows, (LAYERS * 3) as u64);
    assert_eq!(fb_host.host_reads, host_reads_want);
    assert_eq!(
        bits(&fb_host.out),
        bits(&fb_mmap.out),
        "whole-layer A/B host-tier prefill output is not bit-identical to the per-expert path"
    );
}

/// The small-m id-GEMV arm's whole-layer A/B path matches its per-expert `touch_all` counterpart
/// bit for bit, using the non-paged id-GEMV kernel instead of the `_paged` LUT twin: the int8
/// `native_mmv_idm_*` pair with `moe.int8_experts` on, the f32 `native_idm_*` pair with it off.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn whole_layer_ab_small_m_prefill_matches_touch_all() {
    for int8 in [false, true] {
        let value = if int8 { "true" } else { "false" };
        let cfg = Arc::new(infr_testkit::gpu_env::env_config_with_tune(&[(
            "moe.int8_experts",
            value,
        )]));
        let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(cfg)) else {
            return; // no GPU — self-skip
        };
        let (rows, n_expert, n_used) = (4usize, 2usize, 2usize);
        let model = build_model(rows, n_expert, n_used);
        let plan = be_.compile(&model.graph).unwrap();
        if int8 && !be_.tuning().int8_dot_active(be_.caps()) {
            infr_testkit::note_skip(
                &"whole_layer_ab_small_m_prefill_matches_touch_all: no int8 dot here, so no int8 \
                 id-GEMV leg",
            );
            continue;
        }
        let (non_paged, paged): (&[&str], &[&str]) = if int8 {
            (
                &["native_mmv_idm_q8_0", "native_mmv_idm_q8_0_sg16"],
                &[
                    "native_mmv_idm_q8_0_paged",
                    "native_mmv_idm_q8_0_paged_sg16",
                ],
            )
        } else {
            (&["native_idm_q8_0"], &["native_idm_q8_0_paged"])
        };

        let ab = run_leg(&be_, &model, plan.as_ref(), SourceMode::Mmap, true);
        if !ab.enabled {
            infr_testkit::note_skip(
                &"whole_layer_ab_small_m_prefill_matches_touch_all: no device-local host-visible \
                 staging ring here",
            );
            return;
        }
        assert_eq!(ab.layers_streamed, LAYERS as u64);
        assert_eq!(ab.lut_windows, 0);
        assert!(ab.out.iter().all(|v| v.is_finite()));
        assert!(ab.out.iter().any(|&v| v != 0.0));
        assert!(
            has_kernel(&ab.built, non_paged),
            "whole-layer A/B small-m prefill did not build the non-paged id-GEMV: {:?}",
            ab.built
        );
        assert!(
            !has_kernel(&ab.built, paged),
            "whole-layer A/B small-m prefill built the paged LUT id-GEMV: {:?}",
            ab.built
        );
        let built_before_fallback = be_.built_kernel_names();
        let fb = run_leg(&be_, &model, plan.as_ref(), SourceMode::Mmap, false);
        assert_eq!(fb.layers_streamed, 0);
        assert_eq!(fb.lut_windows, (LAYERS * 3) as u64);
        assert_eq!(
            bits(&fb.out),
            bits(&ab.out),
            "whole-layer A/B small-m prefill output is not bit-identical to the per-expert path"
        );
        let newly_built: Vec<&'static str> = fb
            .built
            .iter()
            .copied()
            .filter(|k| !built_before_fallback.contains(k))
            .collect();
        assert!(
            has_kernel(&newly_built, paged),
            "the per-expert small-m fallback did not build the paged LUT id-GEMV; new kernels: \
             {newly_built:?}"
        );
        // Neither path may mix the two: `fb.built` holds every kernel of both legs.
        let ran = |prefix: &str| fb.built.iter().any(|k| k.starts_with(prefix));
        assert_eq!(
            (ran("native_mmv_idm_"), ran("native_idm_")),
            (int8, !int8),
            "moe.int8_experts={value} built the wrong id-GEMV: {:?}",
            fb.built
        );
    }
}
