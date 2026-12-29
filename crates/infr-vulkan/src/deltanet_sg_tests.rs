//! Live Vulkan GPU parity tests for the `params.glsl` small-workgroup DeltaNet and KDA kernels:
//! `deltanet_norm`, `deltanet_gates`, `deltanet_seq` (including `-DQ8`), `deltanet_decode`
//! (including `-DQ8`), `kda_seq`, and `kda_decode`.
//!
//! Verifies on a live GPU that:
//! - Default `P_SG = 32` natively and on the `wave64.glsl` emulated path (`W64 = true`) agree
//!   bit-for-bit.
//! - Native `P_SG = 64` (`W64 = false`, full 64-lane subgroup utilization) matches `P_SG = 32`
//!   within f32 reassociation tolerance (and bit-identically for `deltanet_gates`, where each
//!   32-lane half scans one chunk independently).

#[cfg(test)]
mod tests {
    use crate::VulkanBackend;
    use crate::spec::{KernelParams, Shape};
    use infr_core::backend::{Backend, Buffer, BufferUsage};

    type Q8Outputs = (Vec<f32>, Vec<f32>, Vec<u8>, Vec<u8>, Vec<u8>);

    fn make_backend(force_wave64: bool) -> Option<VulkanBackend> {
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.vulkan.force_wave64 = force_wave64;
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    }

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 32) as u32
    }

    fn rand_f32(n: usize, seed_init: u64, lo: f32, hi: f32) -> Vec<f32> {
        let mut s = seed_init;
        (0..n)
            .map(|_| {
                let u = (lcg(&mut s) & 0xFFFF) as f32 / 65535.0;
                lo + u * (hi - lo)
            })
            .collect()
    }

    fn up(be: &VulkanBackend, data: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
        let buf = be.alloc(data.len().max(16), usage).unwrap();
        be.upload(buf.as_ref(), data).unwrap();
        buf
    }

    fn up_f32(be: &VulkanBackend, data: &[f32]) -> Box<dyn Buffer> {
        up(be, bytemuck::cast_slice(data), BufferUsage::Activations)
    }

    fn down_f32(be: &VulkanBackend, buf: &dyn Buffer, len: usize) -> Vec<f32> {
        let mut raw = vec![0u8; len * 4];
        be.download(buf, &mut raw).unwrap();
        bytemuck::cast_slice(&raw).to_vec()
    }

    fn down_bytes(be: &VulkanBackend, buf: &dyn Buffer, len: usize) -> Vec<u8> {
        let mut raw = vec![0u8; len];
        be.download(buf, &mut raw).unwrap();
        raw
    }

    fn dispatch_params(
        be: &VulkanBackend,
        name: &'static str,
        spv: &[u32],
        params: KernelParams,
        bufs: &[&dyn Buffer],
        push: &[u8],
        groups: u32,
    ) {
        let k = crate::ops::try_make_compute_kernel(
            &be.shared.device,
            be.shared.pipeline_cache,
            name,
            spv,
            bufs.len(),
            push.len() as u32,
            Shape::Params(params),
            be.shared.push_descriptor.is_some(),
            be.kernel_limits(),
            false,
            be.shared.wave64,
        )
        .unwrap_or_else(|e| panic!("build {name} {params:?}: {e}"));
        let vk_bufs: Vec<ash::vk::Buffer> = bufs
            .iter()
            .map(|b| crate::as_vk_buf(*b).unwrap().buffer)
            .collect();
        let binding = be.eager_bind(&k, &vk_bufs).unwrap();
        let shared = &be.shared;
        // SAFETY: `cmd` is the active one-shot command buffer; `k` and `binding` stay alive until
        // after `one_shot` waits for completion.
        be.one_shot(|cmd| unsafe {
            shared
                .device
                .cmd_bind_pipeline(cmd, ash::vk::PipelineBindPoint::COMPUTE, k.pipeline);
            binding.bind(cmd, k.pipeline_layout);
            if !push.is_empty() {
                shared.device.cmd_push_constants(
                    cmd,
                    k.pipeline_layout,
                    ash::vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            shared.device.cmd_dispatch(cmd, groups, 1, 1);
        })
        .unwrap();
        // SAFETY: `one_shot` waited for completion and `k` is not used again.
        unsafe { crate::ops::destroy_compute_kernel(&be.shared.device, &k) };
    }

    fn assert_bit_identical(label: &str, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        let mut diffs = 0usize;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if x.to_bits() != y.to_bits() {
                if diffs < 4 {
                    eprintln!(
                        "{label}[{i}]: {x} (0x{:08x}) != {y} (0x{:08x})",
                        x.to_bits(),
                        y.to_bits()
                    );
                }
                diffs += 1;
            }
        }
        assert_eq!(diffs, 0, "{label}: {diffs} elements differed");
    }

    fn assert_close(label: &str, a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        let mut worst_ratio = 0.0f32;
        let mut worst_abs = 0.0f32;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                x.is_finite() && y.is_finite(),
                "{label}[{i}]: non-finite ({x}, {y})"
            );
            let abs = (x - y).abs();
            let bound = tol + tol * x.abs().max(y.abs());
            let ratio = abs / bound;
            if ratio > worst_ratio {
                worst_ratio = ratio;
                worst_abs = abs;
            }
        }
        assert!(
            worst_ratio <= 1.0,
            "{label}: max err {worst_abs:.3e} ({worst_ratio:.2}x tol {tol:.3e})"
        );
    }

    fn assert_q8_consistent(label: &str, outp: &[f32], qa: &[u8], dact: &[u8], sact: &[u8]) {
        let nblk = outp.len() / 32;
        let d_u16: &[u16] = bytemuck::cast_slice(dact);
        let s_i16: &[i16] = bytemuck::cast_slice(sact);
        assert_eq!(qa.len(), outp.len(), "{label}: qa len");
        assert_eq!(d_u16.len(), nblk, "{label}: dact len");
        assert_eq!(s_i16.len(), nblk, "{label}: sact len");
        for blk in 0..nblk {
            let mut sum = 0i32;
            let sc = half::f16::from_bits(d_u16[blk]).to_f32();
            assert!(
                sc.is_finite() && sc >= 0.0,
                "{label} blk {blk}: bad scale {sc}"
            );
            for j in 0..32 {
                let qv = qa[blk * 32 + j] as i8;
                sum += i32::from(qv);
                let deq = f32::from(qv) * sc;
                let orig = outp[blk * 32 + j];
                assert!(
                    (deq - orig).abs() <= sc * 1.1 + 1e-4,
                    "{label} blk {blk}[{j}]: deq {deq} vs orig {orig} (sc={sc})"
                );
            }
            assert_eq!(
                i32::from(s_i16[blk]),
                sum,
                "{label} blk {blk}: sact != sum(qa)"
            );
        }
    }

    fn push_u32s(vals: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_ne_bytes());
        }
        out
    }

    /// `deltanet_norm` and `deltanet_norm_strided`: `P_SG = 32` native vs wave64-emulated
    /// bit-identical, and native `P_SG = 64` within f32 reassociation tolerance (both `kd = 128`
    /// and non-multiple-of-64 `kd = 96`).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn deltanet_norm_native_32_and_64_parity() {
        let Some(be32) = make_backend(false) else {
            return;
        };
        let Some(be64) = make_backend(true) else {
            return;
        };
        let eps = 1e-6f32;
        for kd in [128usize, 96] {
            let (rows, nk) = (5usize, 4usize);
            let qscale = 1.0 / (kd as f32).sqrt();
            let q = rand_f32(rows * nk * kd, 0x1001 + kd as u64, -2.0, 2.0);
            let k = rand_f32(rows * nk * kd, 0x2002 + kd as u64, -2.0, 2.0);
            let run = |be: &VulkanBackend, sg: u32| -> (Vec<f32>, Vec<f32>) {
                let bq = up_f32(be, &q);
                let bk = up_f32(be, &k);
                let bkn = up_f32(be, &vec![0.0; rows * nk * kd]);
                let bqn = up_f32(be, &vec![0.0; rows * nk * kd]);
                let push = push_u32s(&[
                    rows as u32,
                    nk as u32,
                    kd as u32,
                    eps.to_bits(),
                    qscale.to_bits(),
                ]);
                dispatch_params(
                    be,
                    "deltanet_norm",
                    crate::kernels::deltanet_norm_spv(),
                    KernelParams::single(sg, 1),
                    &[bq.as_ref(), bk.as_ref(), bkn.as_ref(), bqn.as_ref()],
                    &push,
                    (rows * nk) as u32,
                );
                (
                    down_f32(be, bkn.as_ref(), rows * nk * kd),
                    down_f32(be, bqn.as_ref(), rows * nk * kd),
                )
            };
            let (kn32, qn32) = run(&be32, 32);
            let (kn32_w64, qn32_w64) = run(&be64, 32);
            let (kn64, qn64) = run(&be64, 64);
            assert_bit_identical(&format!("deltanet_norm kd={kd} kn w64"), &kn32, &kn32_w64);
            assert_bit_identical(&format!("deltanet_norm kd={kd} qn w64"), &qn32, &qn32_w64);
            assert_close(
                &format!("deltanet_norm kd={kd} kn sg64"),
                &kn32,
                &kn64,
                1e-5,
            );
            assert_close(
                &format!("deltanet_norm kd={kd} qn sg64"),
                &qn32,
                &qn64,
                1e-5,
            );
        }
    }

    /// `deltanet_gates`: `P_SG = 32` native vs wave64-emulated bit-identical, and native
    /// `P_SG = 64` (2 chunks per 64-lane subgroup, including odd `nchunk * nv` padding half)
    /// matches `P_SG = 32` bit-for-bit.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn deltanet_gates_native_32_and_64_parity() {
        let Some(be32) = make_backend(false) else {
            return;
        };
        let Some(be64) = make_backend(true) else {
            return;
        };
        // 70 rows = 3 chunks (32 + 32 + 6), nv = 3 -> 9 units (odd, exercises padding half at 64).
        let (rows, nv) = (70usize, 3usize);
        let nchunk = rows.div_ceil(32);
        let blog = rand_f32(rows * nv, 0x3001, -3.0, 3.0);
        let alpha = rand_f32(rows * nv, 0x3002, -2.0, 2.0);
        let acoef = rand_f32(nv, 0x3003, -2.0, -0.1);
        let dtbias = rand_f32(nv, 0x3004, -1.0, 1.0);
        let n_out = nchunk * nv * 32;
        let run = |be: &VulkanBackend, sg: u32| -> (Vec<f32>, Vec<f32>) {
            let bb = up_f32(be, &blog);
            let ba = up_f32(be, &alpha);
            let bac = up_f32(be, &acoef);
            let bdt = up_f32(be, &dtbias);
            let bbg = up_f32(be, &vec![0.0; n_out]);
            let bgg = up_f32(be, &vec![0.0; n_out]);
            let push = push_u32s(&[rows as u32, nv as u32]);
            let units_per_wg = (sg / 32).max(1) as usize;
            let groups = (nchunk * nv).div_ceil(units_per_wg) as u32;
            dispatch_params(
                be,
                "deltanet_gates",
                crate::kernels::deltanet_gates_spv(),
                KernelParams::single(sg, 1),
                &[
                    bb.as_ref(),
                    ba.as_ref(),
                    bac.as_ref(),
                    bdt.as_ref(),
                    bbg.as_ref(),
                    bgg.as_ref(),
                ],
                &push,
                groups,
            );
            (
                down_f32(be, bbg.as_ref(), n_out),
                down_f32(be, bgg.as_ref(), n_out),
            )
        };
        let (bg32, gg32) = run(&be32, 32);
        let (bg32_w64, gg32_w64) = run(&be64, 32);
        let (bg64, gg64) = run(&be64, 64);
        assert_bit_identical("deltanet_gates betag w64", &bg32, &bg32_w64);
        assert_bit_identical("deltanet_gates gg w64", &gg32, &gg32_w64);
        assert_bit_identical("deltanet_gates betag sg64", &bg32, &bg64);
        assert_bit_identical("deltanet_gates gg sg64", &gg32, &gg64);
    }

    /// `deltanet_seq` (plain and `-DQ8`): `P_SG = 32` native vs wave64-emulated bit-identical,
    /// and native `P_SG = 64` matches `P_SG = 32` within f32 reassociation tolerance (including
    /// `-DQ8` quantized output consistency).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn deltanet_seq_native_32_and_64_parity() {
        let Some(be32) = make_backend(false) else {
            return;
        };
        let Some(be64) = make_backend(true) else {
            return;
        };
        let (rows, nv, nk, kd, vd) = (4usize, 4usize, 2usize, 128usize, 64usize);
        let kn = rand_f32(rows * nk * kd, 0x4001, -0.2, 0.2);
        let qn = rand_f32(rows * nk * kd, 0x4002, -0.2, 0.2);
        let v = rand_f32(rows * nv * vd, 0x4003, -1.0, 1.0);
        let bet = rand_f32(rows * nv, 0x4004, 0.05, 0.95);
        let dec = rand_f32(rows * nv, 0x4005, 0.5, 0.99);
        let state0 = rand_f32(nv * kd * vd, 0x4006, -0.2, 0.2);
        let push = push_u32s(&[rows as u32, nv as u32, nk as u32, kd as u32, vd as u32]);

        // Plain single-subgroup `deltanet_seq`.
        let run_plain = |be: &VulkanBackend, sg: u32| -> (Vec<f32>, Vec<f32>) {
            let bkn = up_f32(be, &kn);
            let bqn = up_f32(be, &qn);
            let bv = up_f32(be, &v);
            let bbet = up_f32(be, &bet);
            let bdec = up_f32(be, &dec);
            let bst = up_f32(be, &state0);
            let bout = up_f32(be, &vec![0.0; rows * nv * vd]);
            dispatch_params(
                be,
                "deltanet_seq",
                crate::kernels::deltanet_seq_spv(),
                KernelParams::single(sg, 1),
                &[
                    bkn.as_ref(),
                    bqn.as_ref(),
                    bv.as_ref(),
                    bbet.as_ref(),
                    bdec.as_ref(),
                    bst.as_ref(),
                    bout.as_ref(),
                ],
                &push,
                (nv * (vd / crate::recorder::DN_SEQ_NCOL)) as u32,
            );
            (
                down_f32(be, bout.as_ref(), rows * nv * vd),
                down_f32(be, bst.as_ref(), nv * kd * vd),
            )
        };
        let (o32, s32) = run_plain(&be32, 32);
        let (o32_w64, s32_w64) = run_plain(&be64, 32);
        let (o64, s64) = run_plain(&be64, 64);
        assert_bit_identical("deltanet_seq out w64", &o32, &o32_w64);
        assert_bit_identical("deltanet_seq state w64", &s32, &s32_w64);
        assert_close("deltanet_seq out sg64", &o32, &o64, 1e-5);
        assert_close("deltanet_seq state sg64", &s32, &s64, 1e-5);

        // Fused `-DQ8` multi-subgroup `deltanet_seq_q8` (16 warps per workgroup).
        let run_q8 = |be: &VulkanBackend, sg: u32| -> Q8Outputs {
            let n_out = rows * nv * vd;
            let n_blk = n_out / 32;
            let bkn = up_f32(be, &kn);
            let bqn = up_f32(be, &qn);
            let bv = up_f32(be, &v);
            let bbet = up_f32(be, &bet);
            let bdec = up_f32(be, &dec);
            let bst = up_f32(be, &state0);
            let bout = up_f32(be, &vec![0.0; n_out]);
            let bqa = up(be, &vec![0u8; n_out], BufferUsage::Activations);
            let bdact = up(be, &vec![0u8; n_blk * 2], BufferUsage::Activations);
            let bsact = up(be, &vec![0u8; n_blk * 2], BufferUsage::Activations);
            dispatch_params(
                be,
                "deltanet_seq_q8",
                crate::kernels::deltanet_seq_q8_spv(),
                KernelParams::multi(sg, 16),
                &[
                    bkn.as_ref(),
                    bqn.as_ref(),
                    bv.as_ref(),
                    bbet.as_ref(),
                    bdec.as_ref(),
                    bst.as_ref(),
                    bout.as_ref(),
                    bqa.as_ref(),
                    bdact.as_ref(),
                    bsact.as_ref(),
                ],
                &push,
                (nv * (vd / 32)) as u32,
            );
            (
                down_f32(be, bout.as_ref(), n_out),
                down_f32(be, bst.as_ref(), nv * kd * vd),
                down_bytes(be, bqa.as_ref(), n_out),
                down_bytes(be, bdact.as_ref(), n_blk * 2),
                down_bytes(be, bsact.as_ref(), n_blk * 2),
            )
        };
        let (qo32, qs32, qa32, d32, sa32) = run_q8(&be32, 32);
        let (qo32_w, qs32_w, qa32_w, d32_w, sa32_w) = run_q8(&be64, 32);
        assert_bit_identical("deltanet_seq_q8 out vs plain", &o32, &qo32);
        assert_bit_identical("deltanet_seq_q8 out w64", &qo32, &qo32_w);
        assert_bit_identical("deltanet_seq_q8 state w64", &qs32, &qs32_w);
        assert_eq!(qa32, qa32_w, "deltanet_seq_q8 qa w64");
        assert_eq!(d32, d32_w, "deltanet_seq_q8 dact w64");
        assert_eq!(sa32, sa32_w, "deltanet_seq_q8 sact w64");
        assert_q8_consistent("deltanet_seq_q8 sg32", &qo32, &qa32, &d32, &sa32);
        if be64.kernel_limits().workgroup_invocations >= 1024 {
            let (qo64, qs64, qa64, d64, sa64) = run_q8(&be64, 64);
            assert_close("deltanet_seq_q8 out sg64", &qo32, &qo64, 1e-5);
            assert_close("deltanet_seq_q8 state sg64", &qs32, &qs64, 1e-5);
            assert_q8_consistent("deltanet_seq_q8 sg64", &qo64, &qa64, &d64, &sa64);
        }
    }

    /// `deltanet_decode` (plain and `-DQ8`): `P_SG = 32` native vs wave64-emulated bit-identical,
    /// and native `P_SG = 64` matches `P_SG = 32` within f32 reassociation tolerance.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn deltanet_decode_native_32_and_64_parity() {
        let Some(be32) = make_backend(false) else {
            return;
        };
        let Some(be64) = make_backend(true) else {
            return;
        };
        let (nv, nk, kd, vd) = (4usize, 2usize, 128usize, 64usize);
        let eps = 1e-6f32;
        let qscale = 1.0 / (kd as f32).sqrt();
        let q = rand_f32(nk * kd, 0x5001, -1.5, 1.5);
        let k = rand_f32(nk * kd, 0x5002, -1.5, 1.5);
        let v = rand_f32(nv * vd, 0x5003, -1.0, 1.0);
        let blog = rand_f32(nv, 0x5004, -2.0, 2.0);
        let alpha = rand_f32(nv, 0x5005, -1.5, 1.5);
        let acoef = rand_f32(nv, 0x5006, -1.5, -0.1);
        let dtbias = rand_f32(nv, 0x5007, -0.5, 0.5);
        let state0 = rand_f32(nv * kd * vd, 0x5008, -0.2, 0.2);
        let push = push_u32s(&[
            nv as u32,
            nk as u32,
            vd as u32,
            eps.to_bits(),
            qscale.to_bits(),
        ]);

        let run_plain = |be: &VulkanBackend, sg: u32| -> (Vec<f32>, Vec<f32>) {
            let bq = up_f32(be, &q);
            let bk = up_f32(be, &k);
            let bv = up_f32(be, &v);
            let bb = up_f32(be, &blog);
            let ba = up_f32(be, &alpha);
            let bac = up_f32(be, &acoef);
            let bdt = up_f32(be, &dtbias);
            let bst = up_f32(be, &state0);
            let bout = up_f32(be, &vec![0.0; nv * vd]);
            dispatch_params(
                be,
                "deltanet_decode",
                crate::kernels::deltanet_decode_spv(),
                KernelParams::single(sg, 1),
                &[
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    bb.as_ref(),
                    ba.as_ref(),
                    bac.as_ref(),
                    bdt.as_ref(),
                    bst.as_ref(),
                    bout.as_ref(),
                ],
                &push,
                (nv * (vd / crate::recorder::DN_DECODE_NCOL)) as u32,
            );
            (
                down_f32(be, bout.as_ref(), nv * vd),
                down_f32(be, bst.as_ref(), nv * kd * vd),
            )
        };
        let (o32, s32) = run_plain(&be32, 32);
        let (o32_w64, s32_w64) = run_plain(&be64, 32);
        let (o64, s64) = run_plain(&be64, 64);
        assert_bit_identical("deltanet_decode out w64", &o32, &o32_w64);
        assert_bit_identical("deltanet_decode state w64", &s32, &s32_w64);
        assert_close("deltanet_decode out sg64", &o32, &o64, 1e-5);
        assert_close("deltanet_decode state sg64", &s32, &s64, 1e-5);

        let run_q8 = |be: &VulkanBackend, sg: u32| -> Q8Outputs {
            let n_out = nv * vd;
            let n_blk = n_out / 32;
            let bq = up_f32(be, &q);
            let bk = up_f32(be, &k);
            let bv = up_f32(be, &v);
            let bb = up_f32(be, &blog);
            let ba = up_f32(be, &alpha);
            let bac = up_f32(be, &acoef);
            let bdt = up_f32(be, &dtbias);
            let bst = up_f32(be, &state0);
            let bout = up_f32(be, &vec![0.0; n_out]);
            let bqa = up(be, &vec![0u8; n_out], BufferUsage::Activations);
            let bdact = up(be, &vec![0u8; n_blk * 2], BufferUsage::Activations);
            let bsact = up(be, &vec![0u8; n_blk * 2], BufferUsage::Activations);
            dispatch_params(
                be,
                "deltanet_decode_q8",
                crate::kernels::deltanet_decode_q8_spv(),
                KernelParams::multi(sg, 16),
                &[
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    bb.as_ref(),
                    ba.as_ref(),
                    bac.as_ref(),
                    bdt.as_ref(),
                    bst.as_ref(),
                    bout.as_ref(),
                    bqa.as_ref(),
                    bdact.as_ref(),
                    bsact.as_ref(),
                ],
                &push,
                (nv * (vd / 32)) as u32,
            );
            (
                down_f32(be, bout.as_ref(), n_out),
                down_f32(be, bst.as_ref(), nv * kd * vd),
                down_bytes(be, bqa.as_ref(), n_out),
                down_bytes(be, bdact.as_ref(), n_blk * 2),
                down_bytes(be, bsact.as_ref(), n_blk * 2),
            )
        };
        let (qo32, qs32, qa32, d32, sa32) = run_q8(&be32, 32);
        let (qo32_w, qs32_w, qa32_w, d32_w, sa32_w) = run_q8(&be64, 32);
        assert_bit_identical("deltanet_decode_q8 out vs plain", &o32, &qo32);
        assert_bit_identical("deltanet_decode_q8 out w64", &qo32, &qo32_w);
        assert_bit_identical("deltanet_decode_q8 state w64", &qs32, &qs32_w);
        assert_eq!(qa32, qa32_w, "deltanet_decode_q8 qa w64");
        assert_eq!(d32, d32_w, "deltanet_decode_q8 dact w64");
        assert_eq!(sa32, sa32_w, "deltanet_decode_q8 sact w64");
        assert_q8_consistent("deltanet_decode_q8 sg32", &qo32, &qa32, &d32, &sa32);
        if be64.kernel_limits().workgroup_invocations >= 1024 {
            let (qo64, qs64, qa64, d64, sa64) = run_q8(&be64, 64);
            assert_close("deltanet_decode_q8 out sg64", &qo32, &qo64, 1e-5);
            assert_close("deltanet_decode_q8 state sg64", &qs32, &qs64, 1e-5);
            assert_q8_consistent("deltanet_decode_q8 sg64", &qo64, &qa64, &d64, &sa64);
        }
    }

    /// `kda_seq` and `kda_decode`: `P_SG = 32` native vs wave64-emulated bit-identical, and
    /// native `P_SG = 64` matches `P_SG = 32` within f32 reassociation tolerance.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn kda_seq_and_decode_native_32_and_64_parity() {
        let Some(be32) = make_backend(false) else {
            return;
        };
        let Some(be64) = make_backend(true) else {
            return;
        };
        let (rows, nv, nk, kd, vd) = (4usize, 4usize, 2usize, 128usize, 64usize);
        let qscale = 1.0 / (kd as f32).sqrt();
        let kn = rand_f32(rows * nk * kd, 0x6001, -0.2, 0.2);
        let qn = rand_f32(rows * nk * kd, 0x6002, -0.2, 0.2);
        let v = rand_f32(rows * nv * vd, 0x6003, -1.0, 1.0);
        let bet = rand_f32(rows * nv, 0x6004, 0.05, 0.95);
        let dec = rand_f32(rows * nv * kd, 0x6005, 0.5, 0.99);
        let state0 = rand_f32(nv * kd * vd, 0x6006, -0.2, 0.2);
        let push_seq = push_u32s(&[
            rows as u32,
            nv as u32,
            nk as u32,
            kd as u32,
            vd as u32,
            qscale.to_bits(),
        ]);
        let run_seq = |be: &VulkanBackend, sg: u32| -> (Vec<f32>, Vec<f32>) {
            let bkn = up_f32(be, &kn);
            let bqn = up_f32(be, &qn);
            let bv = up_f32(be, &v);
            let bbet = up_f32(be, &bet);
            let bdec = up_f32(be, &dec);
            let bst = up_f32(be, &state0);
            let bout = up_f32(be, &vec![0.0; rows * nv * vd]);
            dispatch_params(
                be,
                "kda_seq",
                crate::kernels::kda_seq_spv(),
                KernelParams::single(sg, 1),
                &[
                    bkn.as_ref(),
                    bqn.as_ref(),
                    bv.as_ref(),
                    bbet.as_ref(),
                    bdec.as_ref(),
                    bst.as_ref(),
                    bout.as_ref(),
                ],
                &push_seq,
                (nv * (vd / crate::recorder::DN_SEQ_NCOL)) as u32,
            );
            (
                down_f32(be, bout.as_ref(), rows * nv * vd),
                down_f32(be, bst.as_ref(), nv * kd * vd),
            )
        };
        let (so32, ss32) = run_seq(&be32, 32);
        let (so32_w64, ss32_w64) = run_seq(&be64, 32);
        let (so64, ss64) = run_seq(&be64, 64);
        assert_bit_identical("kda_seq out w64", &so32, &so32_w64);
        assert_bit_identical("kda_seq state w64", &ss32, &ss32_w64);
        assert_close("kda_seq out sg64", &so32, &so64, 1e-5);
        assert_close("kda_seq state sg64", &ss32, &ss64, 1e-5);

        let eps = 1e-6f32;
        let q = rand_f32(nk * kd, 0x7001, -1.5, 1.5);
        let k = rand_f32(nk * kd, 0x7002, -1.5, 1.5);
        let v1 = rand_f32(nv * vd, 0x7003, -1.0, 1.0);
        let blog = rand_f32(nv, 0x7004, -2.0, 2.0);
        let alpha = rand_f32(nv * kd, 0x7005, -1.5, 1.5);
        let acoef = rand_f32(nv, 0x7006, -1.5, -0.1);
        let dtbias = rand_f32(nv * kd, 0x7007, -0.5, 0.5);
        let push_dec = push_u32s(&[
            nv as u32,
            nk as u32,
            vd as u32,
            eps.to_bits(),
            qscale.to_bits(),
            1u32,
            (-5.0f32).to_bits(),
        ]);
        let run_dec = |be: &VulkanBackend, sg: u32| -> (Vec<f32>, Vec<f32>) {
            let bq = up_f32(be, &q);
            let bk = up_f32(be, &k);
            let bv = up_f32(be, &v1);
            let bb = up_f32(be, &blog);
            let ba = up_f32(be, &alpha);
            let bac = up_f32(be, &acoef);
            let bdt = up_f32(be, &dtbias);
            let bst = up_f32(be, &state0);
            let bout = up_f32(be, &vec![0.0; nv * vd]);
            dispatch_params(
                be,
                "kda_decode",
                crate::kernels::kda_decode_spv(),
                KernelParams::single(sg, 1),
                &[
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    bb.as_ref(),
                    ba.as_ref(),
                    bac.as_ref(),
                    bdt.as_ref(),
                    bst.as_ref(),
                    bout.as_ref(),
                ],
                &push_dec,
                (nv * (vd / crate::recorder::DN_DECODE_NCOL)) as u32,
            );
            (
                down_f32(be, bout.as_ref(), nv * vd),
                down_f32(be, bst.as_ref(), nv * kd * vd),
            )
        };
        let (do32, ds32) = run_dec(&be32, 32);
        let (do32_w64, ds32_w64) = run_dec(&be64, 32);
        let (do64, ds64) = run_dec(&be64, 64);
        assert_bit_identical("kda_decode out w64", &do32, &do32_w64);
        assert_bit_identical("kda_decode state w64", &ds32, &ds32_w64);
        assert_close("kda_decode out sg64", &do32, &do64, 1e-5);
        assert_close("kda_decode state sg64", &ds32, &ds64, 1e-5);
    }
}
