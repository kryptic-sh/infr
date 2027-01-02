//! GPU parity tests for paged MoE (`paged_moe.rs` and `paged_handoff.rs`):
//! - `Activation::SwigluOai` with router and per-expert gate/up/down biases across decode,
//!   small-M int8, and batched paged routes (split and fused gate/up, with optional residual).
//! - Multi-row (`rows > 1`) paged int8 `dp4a` id-GEMV (`native_mmv_idm_*_paged`) and fused
//!   activation Q8 quantization (`fuses_act_q8`) across all covered small-M int8 dtypes.
//! - Speculative paged-MoE decode handoff (`moe.paged_decode_handoff`) with planar `Q8_0` KV
//!   caches: forced-miss rollback and zero-drain full hit.

use super::*;
use infr_vulkan::VulkanBackend;
use infr_vulkan::pager::{
    ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role, buffer_identity,
};
use std::sync::Arc;

fn vk_backend(pins: &[(&str, &str)]) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::env_config();
    for &(k, v) in pins {
        cfg.kernels.vulkan.tune.pin(k, v);
    }
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
}

fn alloc_upload(
    be: &dyn Backend,
    bytes: &[u8],
    usage: BufferUsage,
) -> Box<dyn infr_core::backend::Buffer> {
    let b = be.alloc(bytes.len().max(4), usage).expect("alloc");
    be.upload(b.as_ref(), bytes).expect("upload");
    b
}

struct PagedPlaceholders {
    gate: Box<dyn infr_core::backend::Buffer>,
    up: Option<Box<dyn infr_core::backend::Buffer>>,
    down: Box<dyn infr_core::backend::Buffer>,
}

/// Register `gate`, optional `up`, and `down` expert banks with a freshly initialized MoE pager
/// on `vk`, returning the placeholder buffers to bind in `Bindings`.
fn install_paged_banks(
    vk: &VulkanBackend,
    n_expert: usize,
    n_slots_per_pool: usize,
    gate: &[u8],
    up: Option<&[u8]>,
    down: &[u8],
) -> PagedPlaceholders {
    let mut pools = vec![
        MoePoolSpec {
            role: Role::Gate,
            slot_bytes: gate.len() / n_expert,
            n_slots: n_slots_per_pool,
            host: None,
        },
        MoePoolSpec {
            role: Role::Down,
            slot_bytes: down.len() / n_expert,
            n_slots: n_slots_per_pool,
            host: None,
        },
    ];
    if let Some(u) = up {
        pools.push(MoePoolSpec {
            role: Role::Up,
            slot_bytes: u.len() / n_expert,
            n_slots: n_slots_per_pool,
            host: None,
        });
    }
    vk.init_moe_pager(MoePagerLayout {
        n_blocks: n_expert,
        pools,
        ring_bytes: 0,
    })
    .expect("init moe pager");
    let ph_gate = vk.alloc(4, BufferUsage::Weights).expect("ph gate");
    let ph_down = vk.alloc(4, BufferUsage::Weights).expect("ph down");
    vk.register_paged_expert(
        Role::Gate,
        buffer_identity(ph_gate.as_ref()),
        ExpertSource {
            bytes: ExpertBytes::Mmap(Arc::new(gate.to_vec())),
            stride_bytes: gate.len() / n_expert,
            layer_base: 0,
        },
        n_expert,
    )
    .expect("register gate");
    vk.register_paged_expert(
        Role::Down,
        buffer_identity(ph_down.as_ref()),
        ExpertSource {
            bytes: ExpertBytes::Mmap(Arc::new(down.to_vec())),
            stride_bytes: down.len() / n_expert,
            layer_base: 0,
        },
        n_expert,
    )
    .expect("register down");
    let ph_up = up.map(|u| {
        let ph = vk.alloc(4, BufferUsage::Weights).expect("ph up");
        vk.register_paged_expert(
            Role::Up,
            buffer_identity(ph.as_ref()),
            ExpertSource {
                bytes: ExpertBytes::Mmap(Arc::new(u.to_vec())),
                stride_bytes: u.len() / n_expert,
                layer_base: 0,
            },
            n_expert,
        )
        .expect("register up");
        ph
    });
    PagedPlaceholders {
        gate: ph_gate,
        up: ph_up,
        down: ph_down,
    }
}

fn fuse_gate_up_bytes(gate: &[u8], up: &[u8], n_expert: usize) -> Vec<u8> {
    let g_step = gate.len() / n_expert;
    let u_step = up.len() / n_expert;
    let mut out = Vec::with_capacity(gate.len() + up.len());
    for e in 0..n_expert {
        out.extend_from_slice(&gate[e * g_step..(e + 1) * g_step]);
        out.extend_from_slice(&up[e * u_step..(e + 1) * u_step]);
    }
    out
}

fn synth_quant_bank(dt: DType, n_elems: usize, seed: u32) -> Vec<u8> {
    let mut bytes = infr_testkit::synth_weight(dt, n_elems, seed);
    if dt == DType::Q4K {
        let spec = infr_core::decode_spec::block_spec(dt);
        for blk in bytes.chunks_mut(spec.block_bytes) {
            spec.write_scales(blk, 5e-3, 5e-3);
        }
    }
    bytes
}

/// Paged `Op::MoeFfn` with `Activation::SwigluOai`, `router_b`, `gate_exps_b`, `up_exps_b`, and
/// `down_exps_b` matches the CPU reference across decode (`rows = 1`), small-M int8 (`rows = 3`),
/// and batched (`rows = 16`) routes, for both split and fused gate/up and with residual `Add`
/// fusion.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn paged_swiglu_oai_and_biases_match_cpu() {
    let Some(probe) = vk_backend(&[]) else {
        return;
    };
    let i8_dot = probe.capabilities().i8_dot;
    drop(probe);

    let cpu = infr_cpu::CpuBackend::reference();
    let (ne, nff, n_expert, n_used) = (256usize, 256usize, 6usize, 2usize);
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.02 + (i / ne) as f32 * 0.01)
        .collect();
    let router_b: Vec<f32> = (0..n_expert)
        .map(|e| ((e * 5 + 3) % n_expert) as f32 * 0.45 - 0.8)
        .collect();
    let gate_b: Vec<f32> = (0..n_expert * nff)
        .map(|i| 0.4 * ((i / nff) as f32 - 2.5) + 0.05 * ((i % nff) % 7) as f32)
        .collect();
    let up_b: Vec<f32> = (0..n_expert * nff)
        .map(|i| -0.35 * ((i / nff) as f32 - 2.5) + 0.04 * ((i % nff) % 5) as f32)
        .collect();
    let down_b: Vec<f32> = (0..n_expert * ne)
        .map(|i| 0.5 * ((i / ne) as f32 - 2.5) + 0.06 * ((i % ne) % 9) as f32)
        .collect();

    for dt in [DType::Q4K, DType::Mxfp4] {
        let gate_bytes = synth_quant_bank(dt, n_expert * nff * ne, 41);
        let up_bytes = synth_quant_bank(dt, n_expert * nff * ne, 42);
        let down_bytes = synth_quant_bank(dt, n_expert * ne * nff, 43);
        let fused_bytes = fuse_gate_up_bytes(&gate_bytes, &up_bytes, n_expert);

        for (rows, fused, residual) in [
            (1usize, false, false),
            (3usize, false, false),
            (3usize, true, true),
            (16usize, false, true),
            (16usize, true, false),
        ] {
            let x_data: Vec<f32> = (0..rows * ne)
                .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.03)
                .collect();
            let res_data: Vec<f32> = (0..rows * ne)
                .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
                .collect();

            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
            let r_w = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
            let gu_rows = if fused { 2 * nff } else { nff };
            let g_w = g.weight(TensorDesc::new(vec![n_expert, gu_rows, ne], dt));
            let u_w = if fused {
                g_w
            } else {
                g.weight(TensorDesc::new(vec![n_expert, nff, ne], dt))
            };
            let d_w = g.weight(TensorDesc::new(vec![n_expert, ne, nff], dt));
            let rb = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
            let gb = g.weight(TensorDesc::new(vec![n_expert * nff], DType::F32));
            let ub = g.weight(TensorDesc::new(vec![n_expert * nff], DType::F32));
            let db = g.weight(TensorDesc::new(vec![n_expert * ne], DType::F32));
            let moe_dst = if residual {
                g.internal(TensorDesc::new(vec![rows, ne], DType::F32))
            } else {
                g.output(TensorDesc::new(vec![rows, ne], DType::F32))
            };
            g.push(Op::MoeFfn {
                x,
                router_x: x,
                router: r_w,
                gate_exps: g_w,
                up_exps: u_w,
                down_exps: d_w,
                in_scale: None,
                down_scale: None,
                fused_gate_up: fused,
                ungated: false,
                router_ne: 0,
                dst: moe_dst,
                ne: ne as u32,
                n_expert: n_expert as u32,
                n_used: n_used as u32,
                n_ff_exp: nff as u32,
                scale: 1.0,
                act: Activation::SwigluOai,
                gating: MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                ep_band: None,
                exp_probs_b: None,
                router_b: Some(rb),
                gate_exps_b: Some(gb),
                up_exps_b: Some(ub),
                down_exps_b: Some(db),
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                swiglu_clamp: None,
                expert_ids: None,
            });
            let (res_tid, dst) = if residual {
                let res = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
                let out = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
                g.push(Op::Add {
                    a: moe_dst,
                    b: res,
                    dst: out,
                    n: (rows * ne) as u32,
                });
                (Some(res), out)
            } else {
                (None, moe_dst)
            };

            // CPU reference.
            let mut cpu_binds = vec![
                (
                    x,
                    bytemuck::cast_slice(&x_data).to_vec(),
                    BufferUsage::Activations,
                ),
                (
                    r_w,
                    bytemuck::cast_slice(&router).to_vec(),
                    BufferUsage::Weights,
                ),
                (
                    g_w,
                    if fused {
                        fused_bytes.clone()
                    } else {
                        gate_bytes.clone()
                    },
                    BufferUsage::Weights,
                ),
                (d_w, down_bytes.clone(), BufferUsage::Weights),
                (
                    rb,
                    bytemuck::cast_slice(&router_b).to_vec(),
                    BufferUsage::Weights,
                ),
                (
                    gb,
                    bytemuck::cast_slice(&gate_b).to_vec(),
                    BufferUsage::Weights,
                ),
                (
                    ub,
                    bytemuck::cast_slice(&up_b).to_vec(),
                    BufferUsage::Weights,
                ),
                (
                    db,
                    bytemuck::cast_slice(&down_b).to_vec(),
                    BufferUsage::Weights,
                ),
            ];
            if !fused {
                cpu_binds.push((u_w, up_bytes.clone(), BufferUsage::Weights));
            }
            if let Some(res) = res_tid {
                cpu_binds.push((
                    res,
                    bytemuck::cast_slice(&res_data).to_vec(),
                    BufferUsage::Activations,
                ));
            }
            let want = exec_bytes(&cpu, &g, &cpu_binds, dst, rows * ne);

            // Paged Vulkan.
            let Some(vk) = vk_backend(&[("moe.small_m", "8")]) else {
                return;
            };
            let ph = install_paged_banks(
                &vk,
                n_expert,
                n_expert,
                if fused { &fused_bytes } else { &gate_bytes },
                (!fused).then_some(up_bytes.as_slice()),
                &down_bytes,
            );
            let plan = vk.compile(&g).expect("compile paged swiglu_oai");
            let xb = alloc_upload(&vk, bytemuck::cast_slice(&x_data), BufferUsage::Activations);
            let rwb = alloc_upload(&vk, bytemuck::cast_slice(&router), BufferUsage::Weights);
            let rbb = alloc_upload(&vk, bytemuck::cast_slice(&router_b), BufferUsage::Weights);
            let gbb = alloc_upload(&vk, bytemuck::cast_slice(&gate_b), BufferUsage::Weights);
            let ubb = alloc_upload(&vk, bytemuck::cast_slice(&up_b), BufferUsage::Weights);
            let dbb = alloc_upload(&vk, bytemuck::cast_slice(&down_b), BufferUsage::Weights);
            let resb = res_tid.map(|_| {
                alloc_upload(
                    &vk,
                    bytemuck::cast_slice(&res_data),
                    BufferUsage::Activations,
                )
            });
            let yb = vk
                .alloc(rows * ne * 4, BufferUsage::Readback)
                .expect("alloc y");
            let mut b = Bindings::new();
            b.bind(x, xb.as_ref())
                .bind(r_w, rwb.as_ref())
                .bind(g_w, ph.gate.as_ref())
                .bind(d_w, ph.down.as_ref())
                .bind(rb, rbb.as_ref())
                .bind(gb, gbb.as_ref())
                .bind(ub, ubb.as_ref())
                .bind(db, dbb.as_ref())
                .bind(dst, yb.as_ref());
            if let Some(ref pu) = ph.up {
                b.bind(u_w, pu.as_ref());
            }
            if let (Some(res), Some(buf)) = (res_tid, resb.as_ref()) {
                b.bind(res, buf.as_ref());
            }
            vk.execute(plan.as_ref(), &b)
                .expect("execute paged swiglu_oai");
            let mut got = vec![0f32; rows * ne];
            vk.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .expect("download");

            let err = maxerr(&want, &got);
            let max_mag = want.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let tol = (max_mag * 2e-2).max(5e-2);
            println!(
                "paged SwigluOai {dt:?} rows={rows} fused={fused} res={residual}: \
                 max_err={err:e} (max_mag={max_mag:e}, tol={tol:e})"
            );
            assert!(
                err < tol,
                "paged SwigluOai {dt:?} rows={rows} fused={fused} res={residual} diverged: \
                 max_err={err:e} >= tol={tol:e}"
            );

            let built = vk.built_kernel_names();
            assert!(
                built.contains(&"moe_topk_router_bias"),
                "router bias kernel missing: {built:?}"
            );
            let batched = rows > 8 && i8_dot;
            if batched {
                assert!(
                    built.contains(&"moe_bucket_scatter_ids"),
                    "batched paged SwigluOai missed moe_bucket_scatter_ids: {built:?}"
                );
                let want_red = if residual {
                    "moe_scatter_reduce_bias_res"
                } else {
                    "moe_scatter_reduce_bias"
                };
                assert!(built.contains(&want_red), "missing {want_red}: {built:?}");
                assert!(
                    built
                        .iter()
                        .any(|k| k.contains("_xpg") || k.contains("_xp")),
                    "expected batched paged expert GEMM (_xpg or whole-layer _xp): {built:?}"
                );
            } else {
                let want_acc = if residual {
                    "moe_accumulate_bias_res"
                } else {
                    "moe_accumulate_bias"
                };
                assert!(built.contains(&want_acc), "missing {want_acc}: {built:?}");
                if rows > 1 && i8_dot {
                    let want_act = if fused {
                        "swiglu_oai_mul_fused_q8"
                    } else {
                        "swiglu_oai_mul_q8"
                    };
                    assert!(
                        built.contains(&want_act),
                        "small-M paged rows={rows} missed fused act_q8 {want_act}: {built:?}"
                    );
                    assert!(
                        built
                            .iter()
                            .any(|k| k.starts_with("native_mmv_idm_") && k.contains("_paged")),
                        "small-M paged rows={rows} did not dispatch native_mmv_idm_*_paged: {built:?}"
                    );
                }
            }
        }
    }
}

/// Multi-row (`rows = 4`) paged MoE dispatches `native_mmv_idm_<fmt>_paged` and fuses activation
/// Q8 quantization (`fuses_act_q8`) across all seven small-M int8 formats, matching the CPU
/// reference.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn paged_small_m_int8_and_fuses_act_q8_match_cpu() {
    let Some(probe) = vk_backend(&[]) else {
        return;
    };
    if !probe.capabilities().i8_dot {
        infr_testkit::note_skip(&"device lacks i8_dot");
        return;
    }
    drop(probe);

    let cpu = infr_cpu::CpuBackend::reference();
    let (ne, nff, n_expert, n_used, rows) = (256usize, 256usize, 6usize, 2usize, 4usize);
    let x_data: Vec<f32> = (0..rows * ne)
        .map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.04)
        .collect();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| (((i * 19 + 1) % 23) as f32 - 11.0) * 0.02 + (i / ne) as f32 * 0.015)
        .collect();

    for (dt, stem, fused, act) in [
        (
            DType::Q4K,
            "native_mmv_idm_q4k_paged",
            false,
            Activation::Silu,
        ),
        (
            DType::Q5K,
            "native_mmv_idm_q5k_paged",
            false,
            Activation::Silu,
        ),
        (
            DType::Mxfp4,
            "native_mmv_idm_mxfp4_paged",
            true,
            Activation::Silu,
        ),
        (
            DType::Q6K,
            "native_mmv_idm_q6k_paged",
            true,
            Activation::Gelu,
        ),
        (
            DType::Q8_0,
            "native_mmv_idm_q8_0_paged",
            false,
            Activation::Silu,
        ),
        (
            DType::Q4_0,
            "native_mmv_idm_q4_0_paged",
            false,
            Activation::Silu,
        ),
        (
            DType::Iq4Nl,
            "native_mmv_idm_iq4nl_paged",
            true,
            Activation::Silu,
        ),
    ] {
        let gate_bytes = synth_quant_bank(dt, n_expert * nff * ne, 51);
        let up_bytes = synth_quant_bank(dt, n_expert * nff * ne, 52);
        let down_bytes = synth_quant_bank(dt, n_expert * ne * nff, 53);
        let fused_bytes = fuse_gate_up_bytes(&gate_bytes, &up_bytes, n_expert);

        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let r_w = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let gu_rows = if fused { 2 * nff } else { nff };
        let g_w = g.weight(TensorDesc::new(vec![n_expert, gu_rows, ne], dt));
        let u_w = if fused {
            g_w
        } else {
            g.weight(TensorDesc::new(vec![n_expert, nff, ne], dt))
        };
        let d_w = g.weight(TensorDesc::new(vec![n_expert, ne, nff], dt));
        let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router: r_w,
            gate_exps: g_w,
            up_exps: u_w,
            down_exps: d_w,
            in_scale: None,
            down_scale: None,
            fused_gate_up: fused,
            ungated: false,
            router_ne: 0,
            dst,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act,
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
            swiglu_clamp: None,
            expert_ids: None,
        });

        let mut cpu_binds = vec![
            (
                x,
                bytemuck::cast_slice(&x_data).to_vec(),
                BufferUsage::Activations,
            ),
            (
                r_w,
                bytemuck::cast_slice(&router).to_vec(),
                BufferUsage::Weights,
            ),
            (
                g_w,
                if fused {
                    fused_bytes.clone()
                } else {
                    gate_bytes.clone()
                },
                BufferUsage::Weights,
            ),
            (d_w, down_bytes.clone(), BufferUsage::Weights),
        ];
        if !fused {
            cpu_binds.push((u_w, up_bytes.clone(), BufferUsage::Weights));
        }
        let want = exec_bytes(&cpu, &g, &cpu_binds, dst, rows * ne);

        let Some(vk) = vk_backend(&[("moe.small_m", "8")]) else {
            return;
        };
        let ph = install_paged_banks(
            &vk,
            n_expert,
            n_expert,
            if fused { &fused_bytes } else { &gate_bytes },
            (!fused).then_some(up_bytes.as_slice()),
            &down_bytes,
        );
        let plan = vk.compile(&g).expect("compile paged small-m int8");
        let xb = alloc_upload(&vk, bytemuck::cast_slice(&x_data), BufferUsage::Activations);
        let rwb = alloc_upload(&vk, bytemuck::cast_slice(&router), BufferUsage::Weights);
        let yb = vk
            .alloc(rows * ne * 4, BufferUsage::Readback)
            .expect("alloc y");
        let mut b = Bindings::new();
        b.bind(x, xb.as_ref())
            .bind(r_w, rwb.as_ref())
            .bind(g_w, ph.gate.as_ref())
            .bind(d_w, ph.down.as_ref())
            .bind(dst, yb.as_ref());
        if let Some(ref pu) = ph.up {
            b.bind(u_w, pu.as_ref());
        }
        vk.execute(plan.as_ref(), &b)
            .expect("execute paged small-m int8");
        let mut got = vec![0f32; rows * ne];
        vk.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .expect("download");

        let err = maxerr(&want, &got);
        let max_mag = want.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let tol = (max_mag * 2e-2).max(5e-2);
        println!(
            "paged small-M int8 {dt:?} fused={fused} act={act:?}: \
             max_err={err:e} (max_mag={max_mag:e}, tol={tol:e})"
        );
        assert!(
            err < tol,
            "paged small-M int8 {dt:?} diverged: max_err={err:e} >= tol={tol:e}"
        );

        let built = vk.built_kernel_names();
        assert!(
            built.iter().any(|k| k.starts_with(stem)),
            "expected {stem} in built kernels: {built:?}"
        );
        let want_act = match (act, fused) {
            (Activation::Silu, false) => "silu_mul_q8",
            (Activation::Silu, true) => "silu_mul_fused_q8",
            (Activation::Gelu, true) => "gelu_mul_fused_q8",
            _ => unreachable!(),
        };
        assert!(
            built.contains(&want_act),
            "expected fused act_q8 kernel {want_act} in built kernels: {built:?}"
        );
    }
}

/// Speculative paged-MoE decode handoff (`moe.paged_decode_handoff`) with planar `Q8_0` KV caches:
/// forced miss rolls back both the int8 code and f16 scale rows of the KV caches and matches the
/// synchronous path bit-for-bit, and the subsequent full hit runs with zero router readbacks.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn paged_decode_handoff_q8_0_kv_matches_synchronous() {
    let Some(vk_hit) = vk_backend(&[("moe.paged_decode_handoff", "true")]) else {
        return;
    };
    let Some(vk_ref) = vk_backend(&[("moe.paged_decode_handoff", "false")]) else {
        return;
    };

    let (nh, nkv, hd, kv_rows) = (2usize, 1usize, 128usize, 4usize);
    let (ne, nff, n_expert, n_used) = (64usize, 64usize, 4usize, 2usize);
    let mut g = Graph::new();
    let x_attn = g.input(f32d(nh * hd));
    let kw = g.weight(f32d(hd));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let vx = g.input(f32d(nkv * hd));
    let kc = g.input(TensorDesc::new(vec![kv_rows * nkv * hd], DType::Q8_0));
    let vc = g.input(TensorDesc::new(vec![kv_rows * nkv * hd], DType::Q8_0));
    let qk = g.internal(f32d(nh * hd));
    let attn_y = g.output(f32d(nh * hd));
    g.push(Op::QkNormRope {
        x: x_attn,
        weight: kw,
        positions: pos,
        dst: qk,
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
    g.push(Op::WriteKv {
        src: qk,
        cache: kc,
        rows: 1,
        row_stride: (nkv * hd) as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: vx,
        cache: vc,
        rows: 1,
        row_stride: (nkv * hd) as u32,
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
    let mx = g.input(f32d(ne));
    let r_w = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
    let g_w = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let u_w = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let d_w = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
    let moe_y = g.output(f32d(ne));
    g.push(Op::MoeFfn {
        x: mx,
        router_x: mx,
        router: r_w,
        gate_exps: g_w,
        up_exps: u_w,
        down_exps: d_w,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst: moe_y,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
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
        swiglu_clamp: None,
        expert_ids: None,
    });

    let kw_data: Vec<f32> = (0..hd)
        .map(|i| 1.0 + (i as f32 * 0.03).sin() * 0.1)
        .collect();
    let x_attn_data = synth(nh * hd, 71);
    let vx_data = synth(nkv * hd, 72);
    let mx_data = synth(ne, 73);
    let pos_bytes = 0i32.to_le_bytes();
    let kv_elems = kv_rows * nkv * hd;
    let kv_init: Vec<u8> = (0..kv_elems + (kv_elems / 32) * 2)
        .map(|i| ((i * 7 + 3) & 0xFF) as u8)
        .collect();
    let router_bytes = synth_quant_bank(DType::Q8_0, n_expert * ne, 74);
    let gate_bytes = synth_quant_bank(DType::Q8_0, n_expert * nff * ne, 75);
    let up_bytes = synth_quant_bank(DType::Q8_0, n_expert * nff * ne, 76);
    let down_bytes = synth_quant_bank(DType::Q8_0, n_expert * ne * nff, 77);

    let run_step = |vk: &VulkanBackend,
                    plan: &dyn infr_core::backend::Plan,
                    ph_g: &dyn infr_core::backend::Buffer,
                    ph_u: &dyn infr_core::backend::Buffer,
                    ph_d: &dyn infr_core::backend::Buffer| {
        let xb = alloc_upload(
            vk,
            bytemuck::cast_slice(&x_attn_data),
            BufferUsage::Activations,
        );
        let kwb = alloc_upload(vk, bytemuck::cast_slice(&kw_data), BufferUsage::Weights);
        let pb = alloc_upload(vk, &pos_bytes, BufferUsage::Staging);
        let vxb = alloc_upload(vk, bytemuck::cast_slice(&vx_data), BufferUsage::Activations);
        let kcb = alloc_upload(vk, &kv_init, BufferUsage::KvCache);
        let vcb = alloc_upload(vk, &kv_init, BufferUsage::KvCache);
        let mxb = alloc_upload(vk, bytemuck::cast_slice(&mx_data), BufferUsage::Activations);
        let rwb = alloc_upload(vk, &router_bytes, BufferUsage::Weights);
        let ayb = vk.alloc(nh * hd * 4, BufferUsage::Readback).expect("ay");
        let myb = vk.alloc(ne * 4, BufferUsage::Readback).expect("my");
        let mut b = Bindings::new();
        b.bind(x_attn, xb.as_ref())
            .bind(kw, kwb.as_ref())
            .bind(pos, pb.as_ref())
            .bind(vx, vxb.as_ref())
            .bind(kc, kcb.as_ref())
            .bind(vc, vcb.as_ref())
            .bind(attn_y, ayb.as_ref())
            .bind(mx, mxb.as_ref())
            .bind(r_w, rwb.as_ref())
            .bind(g_w, ph_g)
            .bind(u_w, ph_u)
            .bind(d_w, ph_d)
            .bind(moe_y, myb.as_ref());
        vk.execute(plan, &b).expect("execute q8_0 kv handoff");
        let dl = |buf: &dyn infr_core::backend::Buffer, n: usize| {
            let mut v = vec![0u8; n];
            vk.download(buf, &mut v).expect("download");
            v
        };
        (
            dl(ayb.as_ref(), nh * hd * 4),
            dl(myb.as_ref(), ne * 4),
            dl(kcb.as_ref(), kv_init.len()),
            dl(vcb.as_ref(), kv_init.len()),
        )
    };

    // Only `n_used` slots per pool so the layer is never wholly resident (forces handoff path).
    let ref_ph = install_paged_banks(
        &vk_ref,
        n_expert,
        n_used,
        &gate_bytes,
        Some(&up_bytes),
        &down_bytes,
    );
    let plan_ref = vk_ref.compile(&g).expect("compile ref");
    let want = run_step(
        &vk_ref,
        plan_ref.as_ref(),
        ref_ph.gate.as_ref(),
        ref_ph.up.as_ref().unwrap().as_ref(),
        ref_ph.down.as_ref(),
    );

    let hit_ph = install_paged_banks(
        &vk_hit,
        n_expert,
        n_used,
        &gate_bytes,
        Some(&up_bytes),
        &down_bytes,
    );
    let plan_hit = vk_hit.compile(&g).expect("compile hit");

    // Step 1: forced miss — rolls back Q8_0 KV codes + scales and matches synchronous bit-for-bit.
    let miss = run_step(
        &vk_hit,
        plan_hit.as_ref(),
        hit_ph.gate.as_ref(),
        hit_ph.up.as_ref().unwrap().as_ref(),
        hit_ph.down.as_ref(),
    );
    let c = vk_hit.paged_handoff_counts();
    assert_eq!((c.attempts, c.hits, c.misses), (1, 0, 1));
    assert_eq!(miss, want, "Q8_0 KV handoff forced miss diverged");

    // Step 2: full hit — zero router readback drains, bit-for-bit identical.
    let drains_before = vk_hit.segment_cuts().drain;
    let hit = run_step(
        &vk_hit,
        plan_hit.as_ref(),
        hit_ph.gate.as_ref(),
        hit_ph.up.as_ref().unwrap().as_ref(),
        hit_ph.down.as_ref(),
    );
    let c = vk_hit.paged_handoff_counts();
    assert_eq!((c.attempts, c.hits, c.misses), (2, 1, 1));
    assert_eq!(
        vk_hit.segment_cuts().drain,
        drains_before,
        "Q8_0 KV full hit must not drain for router readback"
    );
    assert_eq!(hit, want, "Q8_0 KV handoff full hit diverged");
}
