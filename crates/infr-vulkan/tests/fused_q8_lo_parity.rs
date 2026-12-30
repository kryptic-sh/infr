#![cfg(not(target_os = "macos"))]
//! Bit-exact GPU parity and end-to-end adapter fusion tests for the fused two-code `*_q8_lo`
//! producers (`-DQ8 -DACT_LO` on `rmsnorm.comp`, `add_rmsnorm.comp`, `silu_mul.comp`, and
//! `silu_mul_fused.comp`).
//!
//! Run:
//!   `cargo test -p infr-vulkan --release --test fused_q8_lo_parity -- --ignored --nocapture`

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::graph::{Activation, SwigluClamp};
use infr_core::{DType, Graph, Op, TensorDesc};
use infr_vulkan::{ActBias, GateUp, Q8Out, VulkanBackend};
use std::sync::Arc;

fn submit(be: &VulkanBackend, f: impl FnOnce(&infr_vulkan::Recorder<'_>)) {
    let rec = be.recorder().unwrap();
    f(&rec);
    rec.finish().unwrap();
}

fn gpu_backend() -> Option<VulkanBackend> {
    let cfg = infr_testkit::gpu_env::env_config();
    infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg)))
}

fn nc_mmq_lo_backend(fuse_rmsnorm: bool) -> Option<VulkanBackend> {
    let fuse_str = if fuse_rmsnorm { "true" } else { "false" };
    let mut cfg = infr_testkit::gpu_env::env_config_with_tune(&[
        ("gemm.mmq_lo", "true"),
        ("rmsnorm.fuse_q8", fuse_str),
    ]);
    cfg.kernels.vulkan.coopmat = false;
    infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg)))
}

fn synth_f32(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u32).wrapping_mul(2654435761).wrapping_add(seed);
            let f = ((x >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
            // Mix magnitudes including spikes and tiny subnormal-scale blocks to exercise
            // `f16_read_ceil` and `quant_lo_rem`.
            let scale = match (i / 32) % 6 {
                0 => 1e-4,
                1 => 0.1,
                2 => 3.5,
                3 => 40.0,
                4 => 0.0,
                _ => 1.0,
            };
            let spike = if i % 32 == 7 { 25.0 } else { 1.0 };
            f * scale * spike
        })
        .collect()
}

fn upload_f32(be: &VulkanBackend, data: &[f32]) -> Box<dyn infr_core::backend::Buffer> {
    let buf = be.alloc(data.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(buf.as_ref(), bytemuck::cast_slice(data)).unwrap();
    buf
}

struct Q8LoBufs {
    qa: Box<dyn infr_core::backend::Buffer>,
    dact: Box<dyn infr_core::backend::Buffer>,
    sact: Box<dyn infr_core::backend::Buffer>,
    qlo: Box<dyn infr_core::backend::Buffer>,
    slo: Box<dyn infr_core::backend::Buffer>,
}

#[derive(Debug, PartialEq, Eq)]
struct Q8LoHost {
    qa: Vec<u8>,
    dact: Vec<u16>,
    sact: Vec<i16>,
    qlo: Vec<u8>,
    slo: Vec<u32>,
}

impl Q8LoBufs {
    fn new(be: &VulkanBackend, rows: usize, dim: usize) -> Self {
        let n = rows * dim;
        let nblk = rows * (dim / 32);
        Self {
            qa: be.alloc(n, BufferUsage::Readback).unwrap(),
            dact: be.alloc(nblk * 2, BufferUsage::Readback).unwrap(),
            sact: be.alloc(nblk * 2, BufferUsage::Readback).unwrap(),
            qlo: be.alloc(n, BufferUsage::Readback).unwrap(),
            slo: be.alloc(nblk * 4, BufferUsage::Readback).unwrap(),
        }
    }

    fn download(&self, be: &VulkanBackend, rows: usize, dim: usize) -> Q8LoHost {
        let n = rows * dim;
        let nblk = rows * (dim / 32);
        let mut qa = vec![0u8; n];
        let mut dact = vec![0u16; nblk];
        let mut sact = vec![0i16; nblk];
        let mut qlo = vec![0u8; n];
        let mut slo = vec![0u32; nblk];
        be.download(self.qa.as_ref(), &mut qa).unwrap();
        be.download(self.dact.as_ref(), bytemuck::cast_slice_mut(&mut dact))
            .unwrap();
        be.download(self.sact.as_ref(), bytemuck::cast_slice_mut(&mut sact))
            .unwrap();
        be.download(self.qlo.as_ref(), &mut qlo).unwrap();
        be.download(self.slo.as_ref(), bytemuck::cast_slice_mut(&mut slo))
            .unwrap();
        Q8LoHost {
            qa,
            dact,
            sact,
            qlo,
            slo,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "test assertion helper comparing reference and fused output buffers"
)]
fn assert_q8_lo_bit_exact(
    label: &str,
    be: &VulkanBackend,
    rows: usize,
    dim: usize,
    y_ref: &dyn infr_core::backend::Buffer,
    y_fused: &dyn infr_core::backend::Buffer,
    ref_q: &Q8LoBufs,
    fused_q: &Q8LoBufs,
) {
    let n = rows * dim;
    let mut yr = vec![0u32; n];
    let mut yf = vec![0u32; n];
    be.download(y_ref, bytemuck::cast_slice_mut(&mut yr))
        .unwrap();
    be.download(y_fused, bytemuck::cast_slice_mut(&mut yf))
        .unwrap();
    assert_eq!(yr, yf, "{label}: f32 output y differs");
    let r = ref_q.download(be, rows, dim);
    let f = fused_q.download(be, rows, dim);
    assert_eq!(r.qa, f.qa, "{label}: qa differs");
    assert_eq!(r.dact, f.dact, "{label}: dact differs");
    assert_eq!(r.sact, f.sact, "{label}: sact differs");
    assert_eq!(r.qlo, f.qlo, "{label}: qlo differs");
    assert_eq!(r.slo, f.slo, "{label}: slo differs");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn fused_q8_lo_producers_are_bit_identical_to_unfused_plus_quant_q8_lo() {
    let Some(be) = gpu_backend() else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let rows = 17usize;
    let dim = 512usize;
    let n = rows * dim;
    let eps = 1e-5f32;

    let x_buf = upload_f32(&be, &synth_f32(n, 1));
    let b_buf = upload_f32(&be, &synth_f32(n, 2));
    let w_buf = upload_f32(&be, &synth_f32(dim, 3));
    let z_buf = upload_f32(&be, &synth_f32(n, 4));
    let gu_buf = upload_f32(&be, &synth_f32(rows * 2 * dim, 5));

    // 1. rmsnorm_q8_lo
    {
        let y_ref = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let y_fus = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let q_ref = Q8LoBufs::new(&be, rows, dim);
        let q_fus = Q8LoBufs::new(&be, rows, dim);
        submit(&be, |rec| {
            rec.rmsnorm(
                x_buf.as_ref(),
                w_buf.as_ref(),
                y_ref.as_ref(),
                rows,
                dim,
                eps,
            );
            rec.quant_q8_lo(
                y_ref.as_ref(),
                q_ref.qa.as_ref(),
                q_ref.dact.as_ref(),
                q_ref.sact.as_ref(),
                q_ref.qlo.as_ref(),
                q_ref.slo.as_ref(),
                rows,
                dim,
            );
            rec.rmsnorm_q8_lo(
                x_buf.as_ref(),
                w_buf.as_ref(),
                y_fus.as_ref(),
                q_fus.qa.as_ref(),
                q_fus.dact.as_ref(),
                q_fus.sact.as_ref(),
                q_fus.qlo.as_ref(),
                q_fus.slo.as_ref(),
                rows,
                dim,
                eps,
            );
        });
        assert_q8_lo_bit_exact(
            "rmsnorm_q8_lo",
            &be,
            rows,
            dim,
            y_ref.as_ref(),
            y_fus.as_ref(),
            &q_ref,
            &q_fus,
        );
    }

    // 2. rmsnorm_gate_q8_lo
    {
        let y_ref = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let y_fus = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let q_ref = Q8LoBufs::new(&be, rows, dim);
        let q_fus = Q8LoBufs::new(&be, rows, dim);
        submit(&be, |rec| {
            rec.rmsnorm_gate(
                x_buf.as_ref(),
                w_buf.as_ref(),
                z_buf.as_ref(),
                y_ref.as_ref(),
                rows,
                dim,
                eps,
            );
            rec.quant_q8_lo(
                y_ref.as_ref(),
                q_ref.qa.as_ref(),
                q_ref.dact.as_ref(),
                q_ref.sact.as_ref(),
                q_ref.qlo.as_ref(),
                q_ref.slo.as_ref(),
                rows,
                dim,
            );
            rec.rmsnorm_gate_q8_lo(
                x_buf.as_ref(),
                w_buf.as_ref(),
                z_buf.as_ref(),
                y_fus.as_ref(),
                q_fus.qa.as_ref(),
                q_fus.dact.as_ref(),
                q_fus.sact.as_ref(),
                q_fus.qlo.as_ref(),
                q_fus.slo.as_ref(),
                rows,
                dim,
                eps,
            );
        });
        assert_q8_lo_bit_exact(
            "rmsnorm_gate_q8_lo",
            &be,
            rows,
            dim,
            y_ref.as_ref(),
            y_fus.as_ref(),
            &q_ref,
            &q_fus,
        );
    }

    // 3. add_rmsnorm_q8_lo
    {
        let res_ref = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let res_fus = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let y_ref = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let y_fus = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let q_ref = Q8LoBufs::new(&be, rows, dim);
        let q_fus = Q8LoBufs::new(&be, rows, dim);
        submit(&be, |rec| {
            rec.add_rmsnorm(
                x_buf.as_ref(),
                b_buf.as_ref(),
                w_buf.as_ref(),
                res_ref.as_ref(),
                y_ref.as_ref(),
                rows,
                dim,
                eps,
            );
            rec.quant_q8_lo(
                y_ref.as_ref(),
                q_ref.qa.as_ref(),
                q_ref.dact.as_ref(),
                q_ref.sact.as_ref(),
                q_ref.qlo.as_ref(),
                q_ref.slo.as_ref(),
                rows,
                dim,
            );
            rec.add_rmsnorm_q8_lo(
                x_buf.as_ref(),
                b_buf.as_ref(),
                w_buf.as_ref(),
                res_fus.as_ref(),
                y_fus.as_ref(),
                q_fus.qa.as_ref(),
                q_fus.dact.as_ref(),
                q_fus.sact.as_ref(),
                q_fus.qlo.as_ref(),
                q_fus.slo.as_ref(),
                rows,
                dim,
                eps,
            );
        });
        let mut rr = vec![0u32; n];
        let mut rf = vec![0u32; n];
        be.download(res_ref.as_ref(), bytemuck::cast_slice_mut(&mut rr))
            .unwrap();
        be.download(res_fus.as_ref(), bytemuck::cast_slice_mut(&mut rf))
            .unwrap();
        assert_eq!(rr, rf, "add_rmsnorm_q8_lo: residual differs");
        assert_q8_lo_bit_exact(
            "add_rmsnorm_q8_lo",
            &be,
            rows,
            dim,
            y_ref.as_ref(),
            y_fus.as_ref(),
            &q_ref,
            &q_fus,
        );
    }

    // 4. silu_mul_q8_lo (unclamped, pre-act clamp, post-act clamp)
    for (label, clamp) in [
        ("silu_mul_q8_lo", None),
        ("silu_mul_q8_lo_pre_clamp", Some(SwigluClamp::PreAct(7.0))),
        ("silu_mul_q8_post_clamp_lo", Some(SwigluClamp::PostAct(7.0))),
    ] {
        let y_ref = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let y_fus = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let q_ref = Q8LoBufs::new(&be, rows, dim);
        let q_fus = Q8LoBufs::new(&be, rows, dim);
        submit(&be, |rec| {
            rec.silu_mul(x_buf.as_ref(), b_buf.as_ref(), y_ref.as_ref(), n, clamp);
            rec.quant_q8_lo(
                y_ref.as_ref(),
                q_ref.qa.as_ref(),
                q_ref.dact.as_ref(),
                q_ref.sact.as_ref(),
                q_ref.qlo.as_ref(),
                q_ref.slo.as_ref(),
                rows,
                dim,
            );
            rec.silu_mul_q8_lo(
                x_buf.as_ref(),
                b_buf.as_ref(),
                y_fus.as_ref(),
                q_fus.qa.as_ref(),
                q_fus.dact.as_ref(),
                q_fus.sact.as_ref(),
                q_fus.qlo.as_ref(),
                q_fus.slo.as_ref(),
                n,
                clamp,
            );
        });
        assert_q8_lo_bit_exact(
            label,
            &be,
            rows,
            dim,
            y_ref.as_ref(),
            y_fus.as_ref(),
            &q_ref,
            &q_fus,
        );
    }

    // 5. gelu_mul_q8_lo & gelu_erf_mul_q8_lo
    for (label, erf) in [("gelu_mul_q8_lo", false), ("gelu_erf_mul_q8_lo", true)] {
        let y_ref = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let y_fus = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let q_ref = Q8LoBufs::new(&be, rows, dim);
        let q_fus = Q8LoBufs::new(&be, rows, dim);
        submit(&be, |rec| {
            if erf {
                rec.gelu_erf_mul_off(
                    x_buf.as_ref(),
                    b_buf.as_ref(),
                    0,
                    0,
                    dim,
                    0,
                    dim,
                    0,
                    y_ref.as_ref(),
                    n,
                );
                rec.gelu_erf_mul_q8_lo(
                    x_buf.as_ref(),
                    b_buf.as_ref(),
                    0,
                    0,
                    dim,
                    0,
                    dim,
                    0,
                    y_fus.as_ref(),
                    q_fus.qa.as_ref(),
                    q_fus.dact.as_ref(),
                    q_fus.sact.as_ref(),
                    q_fus.qlo.as_ref(),
                    q_fus.slo.as_ref(),
                    n,
                );
            } else {
                rec.gelu_mul_off(
                    x_buf.as_ref(),
                    b_buf.as_ref(),
                    0,
                    0,
                    dim,
                    0,
                    dim,
                    0,
                    y_ref.as_ref(),
                    n,
                );
                rec.gelu_mul_q8_lo(
                    x_buf.as_ref(),
                    b_buf.as_ref(),
                    0,
                    0,
                    dim,
                    0,
                    dim,
                    0,
                    y_fus.as_ref(),
                    q_fus.qa.as_ref(),
                    q_fus.dact.as_ref(),
                    q_fus.sact.as_ref(),
                    q_fus.qlo.as_ref(),
                    q_fus.slo.as_ref(),
                    n,
                );
            }
            rec.quant_q8_lo(
                y_ref.as_ref(),
                q_ref.qa.as_ref(),
                q_ref.dact.as_ref(),
                q_ref.sact.as_ref(),
                q_ref.qlo.as_ref(),
                q_ref.slo.as_ref(),
                rows,
                dim,
            );
        });
        assert_q8_lo_bit_exact(
            label,
            &be,
            rows,
            dim,
            y_ref.as_ref(),
            y_fus.as_ref(),
            &q_ref,
            &q_fus,
        );
    }

    // 6. situ_mul_q8_lo
    {
        let y_ref = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let y_fus = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let q_ref = Q8LoBufs::new(&be, rows, dim);
        let q_fus = Q8LoBufs::new(&be, rows, dim);
        submit(&be, |rec| {
            rec.situ_mul(x_buf.as_ref(), b_buf.as_ref(), y_ref.as_ref(), n, 2.0, 4.0);
            rec.quant_q8_lo(
                y_ref.as_ref(),
                q_ref.qa.as_ref(),
                q_ref.dact.as_ref(),
                q_ref.sact.as_ref(),
                q_ref.qlo.as_ref(),
                q_ref.slo.as_ref(),
                rows,
                dim,
            );
            rec.situ_mul_q8_lo(
                x_buf.as_ref(),
                b_buf.as_ref(),
                y_fus.as_ref(),
                q_fus.qa.as_ref(),
                q_fus.dact.as_ref(),
                q_fus.sact.as_ref(),
                q_fus.qlo.as_ref(),
                q_fus.slo.as_ref(),
                n,
                2.0,
                4.0,
            );
        });
        assert_q8_lo_bit_exact(
            "situ_mul_q8_lo",
            &be,
            rows,
            dim,
            y_ref.as_ref(),
            y_fus.as_ref(),
            &q_ref,
            &q_fus,
        );
    }

    // 7. silu_mul_fused_q8_lo (unclamped, pre-act clamp, post-act clamp)
    for (label, clamp) in [
        ("silu_mul_fused_q8_lo", None),
        (
            "silu_mul_fused_q8_lo_pre_clamp",
            Some(SwigluClamp::PreAct(7.0)),
        ),
        (
            "silu_mul_fused_q8_post_clamp_lo",
            Some(SwigluClamp::PostAct(7.0)),
        ),
    ] {
        let y_ref = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let y_fus = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let q_ref = Q8LoBufs::new(&be, rows, dim);
        let q_fus = Q8LoBufs::new(&be, rows, dim);
        submit(&be, |rec| {
            rec.silu_mul_fused(gu_buf.as_ref(), y_ref.as_ref(), rows, dim, clamp);
            rec.quant_q8_lo(
                y_ref.as_ref(),
                q_ref.qa.as_ref(),
                q_ref.dact.as_ref(),
                q_ref.sact.as_ref(),
                q_ref.qlo.as_ref(),
                q_ref.slo.as_ref(),
                rows,
                dim,
            );
            rec.silu_mul_fused_q8_lo(
                gu_buf.as_ref(),
                y_fus.as_ref(),
                q_fus.qa.as_ref(),
                q_fus.dact.as_ref(),
                q_fus.sact.as_ref(),
                q_fus.qlo.as_ref(),
                q_fus.slo.as_ref(),
                rows,
                dim,
                clamp,
            );
        });
        assert_q8_lo_bit_exact(
            label,
            &be,
            rows,
            dim,
            y_ref.as_ref(),
            y_fus.as_ref(),
            &q_ref,
            &q_fus,
        );
    }

    // 8. gelu_mul_fused_q8_lo, gelu_erf_mul_fused_q8_lo, situ_mul_fused_q8_lo, swiglu_oai_mul_fused_q8_lo
    for (label, erf) in [
        ("gelu_mul_fused_q8_lo", false),
        ("gelu_erf_mul_fused_q8_lo", true),
    ] {
        let y_ref = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let y_fus = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let q_ref = Q8LoBufs::new(&be, rows, dim);
        let q_fus = Q8LoBufs::new(&be, rows, dim);
        submit(&be, |rec| {
            if erf {
                rec.gelu_erf_mul_fused(gu_buf.as_ref(), y_ref.as_ref(), rows, dim, None);
                rec.gelu_erf_mul_fused_q8_lo(
                    gu_buf.as_ref(),
                    y_fus.as_ref(),
                    q_fus.qa.as_ref(),
                    q_fus.dact.as_ref(),
                    q_fus.sact.as_ref(),
                    q_fus.qlo.as_ref(),
                    q_fus.slo.as_ref(),
                    rows,
                    dim,
                    None,
                );
            } else {
                rec.gelu_mul_fused(gu_buf.as_ref(), y_ref.as_ref(), rows, dim, None);
                rec.gelu_mul_fused_q8_lo(
                    gu_buf.as_ref(),
                    y_fus.as_ref(),
                    q_fus.qa.as_ref(),
                    q_fus.dact.as_ref(),
                    q_fus.sact.as_ref(),
                    q_fus.qlo.as_ref(),
                    q_fus.slo.as_ref(),
                    rows,
                    dim,
                    None,
                );
            }
            rec.quant_q8_lo(
                y_ref.as_ref(),
                q_ref.qa.as_ref(),
                q_ref.dact.as_ref(),
                q_ref.sact.as_ref(),
                q_ref.qlo.as_ref(),
                q_ref.slo.as_ref(),
                rows,
                dim,
            );
        });
        assert_q8_lo_bit_exact(
            label,
            &be,
            rows,
            dim,
            y_ref.as_ref(),
            y_fus.as_ref(),
            &q_ref,
            &q_fus,
        );
    }
    {
        let y_ref = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let y_fus = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let q_ref = Q8LoBufs::new(&be, rows, dim);
        let q_fus = Q8LoBufs::new(&be, rows, dim);
        submit(&be, |rec| {
            rec.situ_mul_fused(gu_buf.as_ref(), y_ref.as_ref(), rows, dim, 2.0, 4.0);
            rec.quant_q8_lo(
                y_ref.as_ref(),
                q_ref.qa.as_ref(),
                q_ref.dact.as_ref(),
                q_ref.sact.as_ref(),
                q_ref.qlo.as_ref(),
                q_ref.slo.as_ref(),
                rows,
                dim,
            );
            rec.situ_mul_fused_q8_lo(
                gu_buf.as_ref(),
                y_fus.as_ref(),
                q_fus.qa.as_ref(),
                q_fus.dact.as_ref(),
                q_fus.sact.as_ref(),
                q_fus.qlo.as_ref(),
                q_fus.slo.as_ref(),
                rows,
                dim,
                2.0,
                4.0,
            );
        });
        assert_q8_lo_bit_exact(
            "situ_mul_fused_q8_lo",
            &be,
            rows,
            dim,
            y_ref.as_ref(),
            y_fus.as_ref(),
            &q_ref,
            &q_fus,
        );
    }

    // 9. swiglu_oai_mul_q8_lo (split) & swiglu_oai_mul_fused_q8_lo (fused), both with non-None
    //    per-expert gate/up biases and `row_expert` mapping.
    {
        let n_experts = 4usize;
        let gate_b = upload_f32(&be, &synth_f32(n_experts * dim, 6));
        let up_b = upload_f32(&be, &synth_f32(n_experts * dim, 7));
        let row_expert_data: Vec<u32> = (0..rows).map(|r| (r % n_experts) as u32).collect();
        let row_expert = be.alloc(rows * 4, BufferUsage::Activations).unwrap();
        be.upload(row_expert.as_ref(), bytemuck::cast_slice(&row_expert_data))
            .unwrap();
        let bias = ActBias {
            gate: Some(gate_b.as_ref()),
            up: Some(up_b.as_ref()),
            row_expert: Some(row_expert.as_ref()),
        };

        for (label, gate_up) in [
            (
                "swiglu_oai_mul_q8_lo",
                GateUp::Split(x_buf.as_ref(), b_buf.as_ref()),
            ),
            ("swiglu_oai_mul_fused_q8_lo", GateUp::Fused(gu_buf.as_ref())),
        ] {
            let y_ref = be.alloc(n * 4, BufferUsage::Readback).unwrap();
            let y_fus = be.alloc(n * 4, BufferUsage::Readback).unwrap();
            let q_ref = Q8LoBufs::new(&be, rows, dim);
            let q_fus = Q8LoBufs::new(&be, rows, dim);
            submit(&be, |rec| {
                rec.swiglu_oai_mul(gate_up, bias, y_ref.as_ref(), None, rows, dim)
                    .unwrap();
                rec.quant_q8_lo(
                    y_ref.as_ref(),
                    q_ref.qa.as_ref(),
                    q_ref.dact.as_ref(),
                    q_ref.sact.as_ref(),
                    q_ref.qlo.as_ref(),
                    q_ref.slo.as_ref(),
                    rows,
                    dim,
                );
                rec.swiglu_oai_mul_q8_lo(
                    gate_up,
                    bias,
                    y_fus.as_ref(),
                    Q8Out {
                        qa: q_fus.qa.as_ref(),
                        dact: q_fus.dact.as_ref(),
                        sact: q_fus.sact.as_ref(),
                    },
                    q_fus.qlo.as_ref(),
                    q_fus.slo.as_ref(),
                    rows,
                    dim,
                )
                .unwrap();
            });
            assert_q8_lo_bit_exact(
                label,
                &be,
                rows,
                dim,
                y_ref.as_ref(),
                y_fus.as_ref(),
                &q_ref,
                &q_fus,
            );
        }
    }
    println!("all 15 direct recorder *_q8_lo shaders matched unfused + quant_q8_lo bit-for-bit");
}

#[test]
#[ignore = "requires a Vulkan GPU with int8 dot"]
fn adapter_fuses_q8_lo_producers_and_eliminates_standalone_quant_q8_lo() {
    let Some(be_fused) = nc_mmq_lo_backend(true) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !be_fused.capabilities().i8_dot {
        infr_testkit::note_skip(&"no int8 dot on this device");
        return;
    }
    let m = 48usize;
    let dim = 512usize;
    let out_f = 128usize;

    // Build a graph covering RmsNorm -> Linear, Add+RmsNorm -> Linear,
    // GatedActFused(Gelu) -> Linear, and GatedAct(Silu) -> Linear.
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, dim], DType::F32));
    let res_in = g.input(TensorDesc::new(vec![m, dim], DType::F32));
    let w_norm = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let w_lin = g.weight(TensorDesc::new(vec![out_f, dim], DType::Q4K));
    let gu_in = g.input(TensorDesc::new(vec![m, 2 * dim], DType::F32));
    let gate_in = g.input(TensorDesc::new(vec![m, dim], DType::F32));
    let up_in = g.input(TensorDesc::new(vec![m, dim], DType::F32));

    let n0 = g.internal(TensorDesc::new(vec![m, dim], DType::F32));
    let y0 = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    let sum1 = g.internal(TensorDesc::new(vec![m, dim], DType::F32));
    let n1 = g.internal(TensorDesc::new(vec![m, dim], DType::F32));
    let y1 = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    let act2 = g.internal(TensorDesc::new(vec![m, dim], DType::F32));
    let y2 = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    let act3 = g.internal(TensorDesc::new(vec![m, dim], DType::F32));
    let y3 = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    let act4 = g.internal(TensorDesc::new(vec![m, dim], DType::F32));
    let y4 = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    let act5 = g.internal(TensorDesc::new(vec![m, dim], DType::F32));
    let y5 = g.output(TensorDesc::new(vec![m, out_f], DType::F32));

    g.push(Op::RmsNorm {
        x,
        weight: w_norm,
        dst: n0,
        rows: m as u32,
        dim: dim as u32,
        eps: 1e-5,
    });
    g.push(Op::Linear {
        x: n0,
        weight: w_lin,
        dst: y0,
        m: m as u32,
        in_f: dim as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: x,
        b: res_in,
        dst: sum1,
        n: (m * dim) as u32,
    });
    g.push(Op::RmsNorm {
        x: sum1,
        weight: w_norm,
        dst: n1,
        rows: m as u32,
        dim: dim as u32,
        eps: 1e-5,
    });
    g.push(Op::Linear {
        x: n1,
        weight: w_lin,
        dst: y1,
        m: m as u32,
        in_f: dim as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::GatedActFused {
        gu: gu_in,
        dst: act2,
        rows: m as u32,
        nff: dim as u32,
        act: Activation::Gelu,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: act2,
        weight: w_lin,
        dst: y2,
        m: m as u32,
        in_f: dim as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::GatedAct {
        gate: gate_in,
        up: up_in,
        dst: act3,
        rows: m as u32,
        nff: dim as u32,
        act: Activation::Silu,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: act3,
        weight: w_lin,
        dst: y3,
        m: m as u32,
        in_f: dim as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::GatedAct {
        gate: gate_in,
        up: up_in,
        dst: act4,
        rows: m as u32,
        nff: dim as u32,
        act: Activation::SwigluOai,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: act4,
        weight: w_lin,
        dst: y4,
        m: m as u32,
        in_f: dim as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::GatedActFused {
        gu: gu_in,
        dst: act5,
        rows: m as u32,
        nff: dim as u32,
        act: Activation::SwigluOai,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: act5,
        weight: w_lin,
        dst: y5,
        m: m as u32,
        in_f: dim as u32,
        out_f: out_f as u32,
        w_off: 0,
    });

    let x_data = synth_f32(m * dim, 10);
    let res_data = synth_f32(m * dim, 11);
    let wn_data = synth_f32(dim, 12);
    let gu_data = synth_f32(m * 2 * dim, 13);
    let gate_data = synth_f32(m * dim, 14);
    let up_data = synth_f32(m * dim, 15);
    let wb = infr_testkit::synth_weight(DType::Q4K, out_f * dim, 16);

    let run = |be: &VulkanBackend| {
        be.record_precision();
        let plan = be.compile(&g).expect("compile");
        let xb = upload_f32(be, &x_data);
        let rb = upload_f32(be, &res_data);
        let wnb = upload_f32(be, &wn_data);
        let gub = upload_f32(be, &gu_data);
        let gb = upload_f32(be, &gate_data);
        let ub = upload_f32(be, &up_data);
        let wl = be.alloc(wb.len(), BufferUsage::Weights).unwrap();
        be.upload(wl.as_ref(), &wb).unwrap();
        let o0 = be.alloc(m * out_f * 4, BufferUsage::Readback).unwrap();
        let o1 = be.alloc(m * out_f * 4, BufferUsage::Readback).unwrap();
        let o2 = be.alloc(m * out_f * 4, BufferUsage::Readback).unwrap();
        let o3 = be.alloc(m * out_f * 4, BufferUsage::Readback).unwrap();
        let o4 = be.alloc(m * out_f * 4, BufferUsage::Readback).unwrap();
        let o5 = be.alloc(m * out_f * 4, BufferUsage::Readback).unwrap();
        let mut binds = Bindings::new();
        binds.bind(x, xb.as_ref());
        binds.bind(res_in, rb.as_ref());
        binds.bind(w_norm, wnb.as_ref());
        binds.bind(w_lin, wl.as_ref());
        binds.bind(gu_in, gub.as_ref());
        binds.bind(gate_in, gb.as_ref());
        binds.bind(up_in, ub.as_ref());
        binds.bind(y0, o0.as_ref());
        binds.bind(y1, o1.as_ref());
        binds.bind(y2, o2.as_ref());
        binds.bind(y3, o3.as_ref());
        binds.bind(y4, o4.as_ref());
        binds.bind(y5, o5.as_ref());
        be.execute(plan.as_ref(), &binds).expect("execute");
        let report = be.precision();
        let mut outs = [
            vec![0u32; m * out_f],
            vec![0u32; m * out_f],
            vec![0u32; m * out_f],
            vec![0u32; m * out_f],
            vec![0u32; m * out_f],
            vec![0u32; m * out_f],
        ];
        be.download(o0.as_ref(), bytemuck::cast_slice_mut(&mut outs[0]))
            .unwrap();
        be.download(o1.as_ref(), bytemuck::cast_slice_mut(&mut outs[1]))
            .unwrap();
        be.download(o2.as_ref(), bytemuck::cast_slice_mut(&mut outs[2]))
            .unwrap();
        be.download(o3.as_ref(), bytemuck::cast_slice_mut(&mut outs[3]))
            .unwrap();
        be.download(o4.as_ref(), bytemuck::cast_slice_mut(&mut outs[4]))
            .unwrap();
        be.download(o5.as_ref(), bytemuck::cast_slice_mut(&mut outs[5]))
            .unwrap();
        (outs, be.built_kernel_names(), report)
    };

    let (outs_fused, built_fused, report_fused) = run(&be_fused);
    let inconsistent: Vec<_> = report_fused.inconsistent().collect();
    assert!(
        inconsistent.is_empty(),
        "fused q8_lo precision report has inconsistent dispatches: {inconsistent:?}"
    );
    let untagged: Vec<_> = report_fused.untagged().collect();
    assert!(
        untagged.is_empty(),
        "fused q8_lo precision report has untagged dispatches: {untagged:?}"
    );
    for want in [
        "rmsnorm_q8_lo",
        "add_rmsnorm_q8_lo",
        "gelu_mul_fused_q8_lo",
        "silu_mul_q8_lo",
        "swiglu_oai_mul_q8_lo",
        "swiglu_oai_mul_fused_q8_lo",
    ] {
        assert!(
            built_fused.contains(&want),
            "expected fused `{want}` in built kernels ({built_fused:?})"
        );
    }
    assert!(
        !built_fused.contains(&"quant_q8_lo"),
        "standalone `quant_q8_lo` should be eliminated when all producers fuse ({built_fused:?})"
    );

    // Compare against unfused rmsnorm (`rmsnorm.fuse_q8 = false`): y0 and y1 must be bit-exact.
    let be_unfused = nc_mmq_lo_backend(false).expect("Vulkan device");
    let (outs_unfused, built_unfused, _) = run(&be_unfused);
    assert!(
        built_unfused.contains(&"quant_q8_lo"),
        "unfused rmsnorm run should build standalone `quant_q8_lo` ({built_unfused:?})"
    );
    assert_eq!(
        outs_fused[0], outs_unfused[0],
        "RmsNorm->Linear output differs"
    );
    assert_eq!(
        outs_fused[1], outs_unfused[1],
        "Add+RmsNorm->Linear output differs"
    );
    println!(
        "adapter fused *_q8_lo graph matched unfused bit-for-bit with zero standalone quant_q8_lo"
    );
}
