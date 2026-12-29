//! Live Vulkan GPU parity tests for the `params.glsl` norm, softmax, and quantizer kernels:
//! `rmsnorm`, `add_rmsnorm`, `act_quant`, `layernorm`, `softmax`, `quant_q8`, `store_q8`, and
//! `quant_f8_row`.
//!
//! Verifies on a live GPU that:
//! - Default `P_SG = 32` natively and on the `wave64.glsl` emulated path (`W64 = true`) agree
//!   bit-for-bit.
//! - Native `P_SG = 64` (`W64 = false`, full 64-lane subgroup utilization) matches `P_SG = 32`
//!   bit-for-bit where the reduction is exact or cluster-32 (`act_quant`, `quant_q8*`, `store_q8*`,
//!   and `quant_q8` at alternate blocks-per-workgroup counts) and within f32 reassociation
//!   tolerance where a 64-lane reduction regroups the row sum (`rmsnorm*`, `add_rmsnorm*`,
//!   `layernorm`, `softmax*`).

#[cfg(test)]
mod tests {
    use crate::VulkanBackend;
    use crate::spec::{KernelParams, Shape};
    use infr_core::backend::{Backend, Buffer, BufferUsage};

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

    fn rand_f32(n: usize, seed_init: u64) -> Vec<f32> {
        let mut s = seed_init;
        (0..n)
            .map(|_| ((lcg(&mut s) & 0xFFFF) as f32 / 32768.0 - 1.0) * 1.5)
            .collect()
    }

    fn up(be: &VulkanBackend, data: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
        let buf = be.alloc(data.len().max(16), usage).unwrap();
        be.upload(buf.as_ref(), data).unwrap();
        buf
    }

    fn up_f32(be: &VulkanBackend, data: &[f32], usage: BufferUsage) -> Box<dyn Buffer> {
        up(be, bytemuck::cast_slice(data), usage)
    }

    fn down_bytes(be: &VulkanBackend, buf: &dyn Buffer, len: usize) -> Vec<u8> {
        let mut raw = vec![0u8; len];
        be.download(buf, &mut raw).unwrap();
        raw
    }

    fn down_f32(be: &VulkanBackend, buf: &dyn Buffer, len: usize) -> Vec<f32> {
        let raw = down_bytes(be, buf, len * 4);
        bytemuck::cast_slice(&raw).to_vec()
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
        // SAFETY: `one_shot` completed and `k` is not used again.
        unsafe { crate::ops::destroy_compute_kernel(&be.shared.device, &k) };
    }

    fn assert_f32_exact(label: &str, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}[{i}]: {x} ({:#010x}) != {y} ({:#010x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    fn assert_f32_close(label: &str, a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        let mut max_diff = 0.0f32;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(x.is_finite() && y.is_finite(), "{label}[{i}]: {x} vs {y}");
            let d = (x - y).abs();
            max_diff = max_diff.max(d);
            assert!(d <= tol, "{label}[{i}]: {x} vs {y} (diff {d} > {tol})");
        }
        println!("  {label}: max_abs_diff = {max_diff:.3e} (tol {tol:.1e})");
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn norms_and_softmax_match_across_32_emulated_and_native_64() {
        let Some(be32) = make_backend(false) else {
            return;
        };
        let Some(be64) = make_backend(true) else {
            return;
        };
        let p32 = KernelParams::multi(32, 8);
        let p64 = KernelParams::multi(64, 4);
        let pw32 = KernelParams::multi(32, 32);
        let pw64 = KernelParams::multi(64, 16);

        // 1. rmsnorm (256-thread and 1024-thread WIDE) + rmsnorm_q8 + rmsnorm_wide_q8
        {
            let rows = 3usize;
            let dim = 2048usize;
            let eps = 1e-5f32;
            let x_data = rand_f32(rows * dim, 0x1001);
            let w_data = rand_f32(dim, 0x1002);
            let mut push = [0u8; 12];
            push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
            push[8..12].copy_from_slice(&eps.to_ne_bytes());

            let run_rms = |be: &VulkanBackend,
                           name: &'static str,
                           spv: &[u32],
                           params: KernelParams,
                           r: usize| {
                let x = up_f32(be, &x_data[..r * dim], BufferUsage::Activations);
                let w = up_f32(be, &w_data, BufferUsage::Activations);
                let y = be.alloc(r * dim * 4, BufferUsage::Readback).unwrap();
                let mut p = push;
                p[0..4].copy_from_slice(&(r as u32).to_ne_bytes());
                dispatch_params(
                    be,
                    name,
                    spv,
                    params,
                    &[x.as_ref(), w.as_ref(), y.as_ref()],
                    &p,
                    r as u32,
                );
                down_f32(be, y.as_ref(), r * dim)
            };

            let r_nat32 = run_rms(&be32, "rmsnorm", crate::kernels::rmsnorm_spv(), p32, rows);
            let r_emu32 = run_rms(&be64, "rmsnorm", crate::kernels::rmsnorm_spv(), p32, rows);
            let r_nat64 = run_rms(&be64, "rmsnorm", crate::kernels::rmsnorm_spv(), p64, rows);
            assert_f32_exact("rmsnorm native32 vs emu32", &r_nat32, &r_emu32);
            assert_f32_close("rmsnorm native32 vs native64", &r_nat32, &r_nat64, 1e-5);

            let w_nat32 = run_rms(
                &be32,
                "rmsnorm_wide",
                crate::kernels::rmsnorm_wide_spv(),
                pw32,
                1,
            );
            let w_emu32 = run_rms(
                &be64,
                "rmsnorm_wide",
                crate::kernels::rmsnorm_wide_spv(),
                pw32,
                1,
            );
            let w_nat64 = run_rms(
                &be64,
                "rmsnorm_wide",
                crate::kernels::rmsnorm_wide_spv(),
                pw64,
                1,
            );
            assert_f32_exact("rmsnorm_wide native32 vs emu32", &w_nat32, &w_emu32);
            assert_f32_close(
                "rmsnorm_wide native32 vs native64",
                &w_nat32,
                &w_nat64,
                1e-5,
            );

            // rmsnorm_q8 and rmsnorm_wide_q8
            let run_rms_q8 = |be: &VulkanBackend,
                              name: &'static str,
                              spv: &[u32],
                              params: KernelParams,
                              r: usize,
                              groups: u32| {
                let nblk = dim / 32;
                let x = up_f32(be, &x_data[..r * dim], BufferUsage::Activations);
                let w = up_f32(be, &w_data, BufferUsage::Activations);
                let y = be.alloc(r * dim * 4, BufferUsage::Readback).unwrap();
                let qa = be.alloc(r * dim, BufferUsage::Readback).unwrap();
                let dact = be.alloc(r * nblk * 2, BufferUsage::Readback).unwrap();
                let sact = be.alloc(r * nblk * 2, BufferUsage::Readback).unwrap();
                let mut p = push;
                p[0..4].copy_from_slice(&(r as u32).to_ne_bytes());
                dispatch_params(
                    be,
                    name,
                    spv,
                    params,
                    &[
                        x.as_ref(),
                        w.as_ref(),
                        y.as_ref(),
                        qa.as_ref(),
                        dact.as_ref(),
                        sact.as_ref(),
                    ],
                    &p,
                    groups,
                );
                (
                    down_f32(be, y.as_ref(), r * dim),
                    down_bytes(be, qa.as_ref(), r * dim),
                    down_bytes(be, dact.as_ref(), r * nblk * 2),
                    down_bytes(be, sact.as_ref(), r * nblk * 2),
                )
            };

            let q_n32 = run_rms_q8(
                &be32,
                "rmsnorm_q8",
                crate::kernels::rmsnorm_q8_spv(),
                p32,
                rows,
                rows as u32,
            );
            let q_e32 = run_rms_q8(
                &be64,
                "rmsnorm_q8",
                crate::kernels::rmsnorm_q8_spv(),
                p32,
                rows,
                rows as u32,
            );
            let q_n64 = run_rms_q8(
                &be64,
                "rmsnorm_q8",
                crate::kernels::rmsnorm_q8_spv(),
                p64,
                rows,
                rows as u32,
            );
            assert_f32_exact("rmsnorm_q8 y native32 vs emu32", &q_n32.0, &q_e32.0);
            assert_eq!(q_n32.1, q_e32.1, "rmsnorm_q8 qa native32 vs emu32");
            assert_eq!(q_n32.2, q_e32.2, "rmsnorm_q8 dact native32 vs emu32");
            assert_eq!(q_n32.3, q_e32.3, "rmsnorm_q8 sact native32 vs emu32");
            assert_f32_close(
                "rmsnorm_q8 y native32 vs native64",
                &q_n32.0,
                &q_n64.0,
                1e-5,
            );
            // Verify every block's scale is close and codes differ by at most 1 LSB from f32 sum reassociation.
            for (i, (&a, &b)) in q_n32.1.iter().zip(q_n64.1.iter()).enumerate() {
                assert!(
                    (a as i8 as i32 - b as i8 as i32).abs() <= 1,
                    "rmsnorm_q8 qa[{i}]: {} vs {}",
                    a as i8,
                    b as i8
                );
            }

            let split = dim.div_ceil(1024) as u32;
            let qw_n32 = run_rms_q8(
                &be32,
                "rmsnorm_wide_q8",
                crate::kernels::rmsnorm_wide_q8_spv(),
                pw32,
                1,
                split,
            );
            let qw_e32 = run_rms_q8(
                &be64,
                "rmsnorm_wide_q8",
                crate::kernels::rmsnorm_wide_q8_spv(),
                pw32,
                1,
                split,
            );
            let qw_n64 = run_rms_q8(
                &be64,
                "rmsnorm_wide_q8",
                crate::kernels::rmsnorm_wide_q8_spv(),
                pw64,
                1,
                split,
            );
            assert_f32_exact("rmsnorm_wide_q8 y native32 vs emu32", &qw_n32.0, &qw_e32.0);
            assert_eq!(qw_n32.1, qw_e32.1, "rmsnorm_wide_q8 qa native32 vs emu32");
            assert_eq!(qw_n32.2, qw_e32.2, "rmsnorm_wide_q8 dact native32 vs emu32");
            assert_eq!(qw_n32.3, qw_e32.3, "rmsnorm_wide_q8 sact native32 vs emu32");
            assert_f32_close(
                "rmsnorm_wide_q8 y native32 vs native64",
                &qw_n32.0,
                &qw_n64.0,
                1e-5,
            );
            for (i, (&a, &b)) in qw_n32.1.iter().zip(qw_n64.1.iter()).enumerate() {
                assert!(
                    (a as i8 as i32 - b as i8 as i32).abs() <= 1,
                    "rmsnorm_wide_q8 qa[{i}]: {} vs {}",
                    a as i8,
                    b as i8
                );
            }

            // rmsnorm_kv_q8_bda (exercises kv_q8_store.glsl at native 64 lanes!)
            let run_kv_q8 = |be: &VulkanBackend, params: KernelParams| {
                let heads = 2usize;
                let hdim = 128usize;
                let cap_rows = 4usize;
                let total_elems = cap_rows * heads * hdim;
                let kv_bytes = total_elems + (total_elems / 32) * 2;
                let x = up_f32(be, &x_data[..heads * hdim], BufferUsage::Activations);
                let w = up_f32(be, &w_data[..hdim], BufferUsage::Activations);
                let kv = be.alloc(kv_bytes, BufferUsage::KvCache).unwrap();
                let addr = kv.device_addr().unwrap();
                let mut pk = [0u8; 32];
                pk[0..4].copy_from_slice(&(heads as u32).to_ne_bytes());
                pk[4..8].copy_from_slice(&(hdim as u32).to_ne_bytes());
                pk[8..12].copy_from_slice(&eps.to_ne_bytes());
                pk[12..16].copy_from_slice(&(heads as u32).to_ne_bytes());
                pk[16..20].copy_from_slice(&1u32.to_ne_bytes()); // out_base = 1
                pk[20..24].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
                pk[24..28].copy_from_slice(&(addr as u32).to_ne_bytes());
                pk[28..32].copy_from_slice(&((addr >> 32) as u32).to_ne_bytes());
                dispatch_params(
                    be,
                    "rmsnorm_kv_q8_bda",
                    crate::kernels::rmsnorm_kv_q8_bda_spv(),
                    params,
                    &[x.as_ref(), w.as_ref(), kv.as_ref()],
                    &pk,
                    heads as u32,
                );
                down_bytes(be, kv.as_ref(), kv_bytes)
            };
            let kv_n32 = run_kv_q8(&be32, p32);
            let kv_e32 = run_kv_q8(&be64, p32);
            let kv_n64 = run_kv_q8(&be64, p64);
            assert_eq!(kv_n32, kv_e32, "rmsnorm_kv_q8_bda native32 vs emu32");
            let total_elems = 4 * 2 * 128;
            for i in 0..total_elems {
                assert!(
                    (kv_n32[i] as i8 as i32 - kv_n64[i] as i8 as i32).abs() <= 1,
                    "rmsnorm_kv_q8_bda code[{i}]: {} vs {}",
                    kv_n32[i] as i8,
                    kv_n64[i] as i8
                );
            }
            // Verify scales region is written for all blocks (non-zero at written row 1).
            let scale_off = total_elems + (2 * 128 / 32) * 2;
            let row1_scales = &kv_n64[scale_off..scale_off + (2 * 128 / 32) * 2];
            for (bi, ch) in row1_scales.as_chunks::<2>().0.iter().enumerate() {
                let s = half::f16::from_le_bytes(*ch).to_f32();
                assert!(
                    s > 0.0 && s.is_finite(),
                    "rmsnorm_kv_q8_bda scale[{bi}] = {s}"
                );
            }
        }

        // 2. add_rmsnorm (256-thread, WIDE, Q8, WIDE+Q8)
        {
            let dim = 2048usize;
            let eps = 1e-5f32;
            let a_data = rand_f32(dim, 0x2001);
            let b_data = rand_f32(dim, 0x2002);
            let w_data = rand_f32(dim, 0x2003);
            let mut push = [0u8; 12];
            push[0..4].copy_from_slice(&1u32.to_ne_bytes());
            push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
            push[8..12].copy_from_slice(&eps.to_ne_bytes());

            let run_ar =
                |be: &VulkanBackend, name: &'static str, spv: &[u32], params: KernelParams| {
                    let a = up_f32(be, &a_data, BufferUsage::Activations);
                    let b = up_f32(be, &b_data, BufferUsage::Activations);
                    let w = up_f32(be, &w_data, BufferUsage::Activations);
                    let res = be.alloc(dim * 4, BufferUsage::Readback).unwrap();
                    let y = be.alloc(dim * 4, BufferUsage::Readback).unwrap();
                    dispatch_params(
                        be,
                        name,
                        spv,
                        params,
                        &[a.as_ref(), b.as_ref(), w.as_ref(), res.as_ref(), y.as_ref()],
                        &push,
                        1,
                    );
                    (
                        down_f32(be, res.as_ref(), dim),
                        down_f32(be, y.as_ref(), dim),
                    )
                };

            let (r32, y32) = run_ar(&be32, "add_rmsnorm", crate::kernels::add_rmsnorm_spv(), p32);
            let (re32, ye32) = run_ar(&be64, "add_rmsnorm", crate::kernels::add_rmsnorm_spv(), p32);
            let (r64, y64) = run_ar(&be64, "add_rmsnorm", crate::kernels::add_rmsnorm_spv(), p64);
            assert_f32_exact("add_rmsnorm res native32 vs emu32", &r32, &re32);
            assert_f32_exact("add_rmsnorm y native32 vs emu32", &y32, &ye32);
            assert_f32_exact("add_rmsnorm res native32 vs native64", &r32, &r64);
            assert_f32_close("add_rmsnorm y native32 vs native64", &y32, &y64, 1e-5);

            let (wr32, wy32) = run_ar(
                &be32,
                "add_rmsnorm_wide",
                crate::kernels::add_rmsnorm_wide_spv(),
                pw32,
            );
            let (wr64, wy64) = run_ar(
                &be64,
                "add_rmsnorm_wide",
                crate::kernels::add_rmsnorm_wide_spv(),
                pw64,
            );
            assert_f32_exact("add_rmsnorm_wide res native32 vs native64", &wr32, &wr64);
            assert_f32_close(
                "add_rmsnorm_wide y native32 vs native64",
                &wy32,
                &wy64,
                1e-5,
            );
        }

        // 3. act_quant & act_quant_wide (max is associative -> bit-identical!)
        {
            let dim = 2048usize;
            let x_data = rand_f32(dim, 0x3001);
            let mut push = [0u8; 8];
            push[0..4].copy_from_slice(&1u32.to_ne_bytes());
            push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());

            let run_aq =
                |be: &VulkanBackend, name: &'static str, spv: &[u32], params: KernelParams| {
                    let x = up_f32(be, &x_data, BufferUsage::Activations);
                    let y = be.alloc(dim * 4, BufferUsage::Readback).unwrap();
                    dispatch_params(be, name, spv, params, &[x.as_ref(), y.as_ref()], &push, 1);
                    down_f32(be, y.as_ref(), dim)
                };

            let a32 = run_aq(&be32, "act_quant", crate::kernels::act_quant_spv(), p32);
            let ae32 = run_aq(&be64, "act_quant", crate::kernels::act_quant_spv(), p32);
            let a64 = run_aq(&be64, "act_quant", crate::kernels::act_quant_spv(), p64);
            assert_f32_exact("act_quant native32 vs emu32", &a32, &ae32);
            assert_f32_exact("act_quant native32 vs native64", &a32, &a64);

            let aw32 = run_aq(
                &be32,
                "act_quant_wide",
                crate::kernels::act_quant_wide_spv(),
                pw32,
            );
            let aw64 = run_aq(
                &be64,
                "act_quant_wide",
                crate::kernels::act_quant_wide_spv(),
                pw64,
            );
            assert_f32_exact("act_quant_wide native32 vs native64", &aw32, &aw64);
        }

        // 4. layernorm
        {
            let rows = 3usize;
            let dim = 515usize; // non-multiple of 4 to exercise scalar tail
            let eps = 1e-5f32;
            let x_data = rand_f32(rows * dim, 0x4001);
            let w_data = rand_f32(dim, 0x4002);
            let b_data = rand_f32(dim, 0x4003);
            let mut push = [0u8; 12];
            push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
            push[8..12].copy_from_slice(&eps.to_ne_bytes());

            let run_ln = |be: &VulkanBackend, params: KernelParams| {
                let x = up_f32(be, &x_data, BufferUsage::Activations);
                let w = up_f32(be, &w_data, BufferUsage::Activations);
                let b = up_f32(be, &b_data, BufferUsage::Activations);
                let y = be.alloc(rows * dim * 4, BufferUsage::Readback).unwrap();
                dispatch_params(
                    be,
                    "layernorm",
                    crate::kernels::layernorm_spv(),
                    params,
                    &[x.as_ref(), w.as_ref(), b.as_ref(), y.as_ref()],
                    &push,
                    rows as u32,
                );
                down_f32(be, y.as_ref(), rows * dim)
            };

            let l32 = run_ln(&be32, p32);
            let le32 = run_ln(&be64, p32);
            let l64 = run_ln(&be64, p64);
            assert_f32_exact("layernorm native32 vs emu32", &l32, &le32);
            assert_f32_close("layernorm native32 vs native64", &l32, &l64, 1e-5);
        }

        // 5. softmax & softmax_dyn
        {
            let rows = 3usize;
            let dim = 1029usize;
            let scale = 0.75f32;
            let x_data = rand_f32(rows * dim, 0x5001);
            let mut push = [0u8; 12];
            push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
            push[8..12].copy_from_slice(&scale.to_ne_bytes());

            let run_sm = |be: &VulkanBackend, params: KernelParams| {
                let x = up_f32(be, &x_data, BufferUsage::Activations);
                let y = be.alloc(rows * dim * 4, BufferUsage::Readback).unwrap();
                dispatch_params(
                    be,
                    "softmax",
                    crate::kernels::softmax_spv(),
                    params,
                    &[x.as_ref(), y.as_ref()],
                    &push,
                    rows as u32,
                );
                down_f32(be, y.as_ref(), rows * dim)
            };

            let s32 = run_sm(&be32, p32);
            let se32 = run_sm(&be64, p32);
            let s64 = run_sm(&be64, p64);
            assert_f32_exact("softmax native32 vs emu32", &s32, &se32);
            assert_f32_close("softmax native32 vs native64", &s32, &s64, 1e-6);

            let run_sm_dyn = |be: &VulkanBackend, params: KernelParams| {
                let x = up_f32(be, &x_data, BufferUsage::Activations);
                let sb = up_f32(be, &[scale], BufferUsage::Activations);
                let y = be.alloc(rows * dim * 4, BufferUsage::Readback).unwrap();
                dispatch_params(
                    be,
                    "softmax_dyn",
                    crate::kernels::softmax_dyn_spv(),
                    params,
                    &[x.as_ref(), sb.as_ref(), y.as_ref()],
                    &push[..8],
                    rows as u32,
                );
                down_f32(be, y.as_ref(), rows * dim)
            };
            let sd32 = run_sm_dyn(&be32, p32);
            let sd64 = run_sm_dyn(&be64, p64);
            assert_f32_exact("softmax_dyn vs softmax @32", &s32, &sd32);
            assert_f32_close("softmax_dyn native32 vs native64", &sd32, &sd64, 1e-6);
        }
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn quantizers_are_bit_identical_across_32_emulated_and_native_64() {
        let Some(be32) = make_backend(false) else {
            return;
        };
        let Some(be64) = make_backend(true) else {
            return;
        };

        // 1. quant_q8, quant_q8_hi, quant_q8_lo at (32, 8), (64, 4), (32, 4), (64, 2)
        // Use odd total block count (m=3, k=288 -> 27 blocks) so the last workgroup is ragged.
        {
            let m = 3usize;
            let k = 288usize; // 9 blocks/row -> 27 blocks total (odd, non-multiple of 8/4/2)
            let nblk = k / 32;
            let mut a_data = rand_f32(m * k, 0x6001);
            // Plant a strong outlier in block 5 so quant_q8_hi exercises its split path.
            a_data[5 * 32 + 13] = 95.0;
            let mut push = [0u8; 12];
            push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
            push[8..12].copy_from_slice(&32u32.to_ne_bytes());

            let run_q8 = |be: &VulkanBackend, params: KernelParams| {
                let blocks_per_wg = (params.sg * params.warps) as usize / 32;
                let groups = (m * nblk).div_ceil(blocks_per_wg) as u32;
                let a = up_f32(be, &a_data, BufferUsage::Activations);
                let qa = be.alloc(m * k, BufferUsage::Readback).unwrap();
                let dact = be.alloc(m * nblk * 2, BufferUsage::Readback).unwrap();
                let sact = be.alloc(m * nblk * 2, BufferUsage::Readback).unwrap();
                dispatch_params(
                    be,
                    "quant_q8",
                    crate::kernels::quant_q8_spv(),
                    params,
                    &[a.as_ref(), qa.as_ref(), dact.as_ref(), sact.as_ref()],
                    &push,
                    groups,
                );
                (
                    down_bytes(be, qa.as_ref(), m * k),
                    down_bytes(be, dact.as_ref(), m * nblk * 2),
                    down_bytes(be, sact.as_ref(), m * nblk * 2),
                )
            };

            let ref32 = run_q8(&be32, KernelParams::multi(32, 8));
            assert_eq!(
                ref32,
                run_q8(&be64, KernelParams::multi(32, 8)),
                "quant_q8 emu32"
            );
            assert_eq!(
                ref32,
                run_q8(&be64, KernelParams::multi(64, 4)),
                "quant_q8 nat64 (8 blks/wg)"
            );
            assert_eq!(
                ref32,
                run_q8(&be32, KernelParams::multi(32, 4)),
                "quant_q8 nat32 (4 blks/wg)"
            );
            assert_eq!(
                ref32,
                run_q8(&be64, KernelParams::multi(64, 2)),
                "quant_q8 nat64 (4 blks/wg)"
            );

            // quant_q8_hi
            let run_hi = |be: &VulkanBackend, params: KernelParams| {
                let blocks_per_wg = (params.sg * params.warps) as usize / 32;
                let groups = (m * nblk).div_ceil(blocks_per_wg) as u32;
                let a = up_f32(be, &a_data, BufferUsage::Activations);
                let qa = be.alloc(m * k, BufferUsage::Readback).unwrap();
                let dact = be.alloc(m * nblk * 2, BufferUsage::Readback).unwrap();
                let sact = be.alloc(m * nblk * 2, BufferUsage::Readback).unwrap();
                let hres = be.alloc(m * nblk * 8, BufferUsage::Readback).unwrap();
                dispatch_params(
                    be,
                    "quant_q8_hi",
                    crate::kernels::quant_q8_hi_spv(),
                    params,
                    &[
                        a.as_ref(),
                        qa.as_ref(),
                        dact.as_ref(),
                        sact.as_ref(),
                        hres.as_ref(),
                    ],
                    &push,
                    groups,
                );
                (
                    down_bytes(be, qa.as_ref(), m * k),
                    down_bytes(be, dact.as_ref(), m * nblk * 2),
                    down_bytes(be, sact.as_ref(), m * nblk * 2),
                    down_bytes(be, hres.as_ref(), m * nblk * 8),
                )
            };
            let hi32 = run_hi(&be32, KernelParams::multi(32, 8));
            assert_eq!(
                hi32,
                run_hi(&be64, KernelParams::multi(32, 8)),
                "quant_q8_hi emu32"
            );
            assert_eq!(
                hi32,
                run_hi(&be64, KernelParams::multi(64, 4)),
                "quant_q8_hi nat64"
            );

            // quant_q8_lo
            let run_lo = |be: &VulkanBackend, params: KernelParams| {
                let blocks_per_wg = (params.sg * params.warps) as usize / 32;
                let groups = (m * nblk).div_ceil(blocks_per_wg) as u32;
                let a = up_f32(be, &a_data, BufferUsage::Activations);
                let qa = be.alloc(m * k, BufferUsage::Readback).unwrap();
                let dact = be.alloc(m * nblk * 2, BufferUsage::Readback).unwrap();
                let sact = be.alloc(m * nblk * 2, BufferUsage::Readback).unwrap();
                let qlo = be.alloc(m * k, BufferUsage::Readback).unwrap();
                let slo = be.alloc(m * nblk * 4, BufferUsage::Readback).unwrap();
                dispatch_params(
                    be,
                    "quant_q8_lo",
                    crate::kernels::quant_q8_lo_spv(),
                    params,
                    &[
                        a.as_ref(),
                        qa.as_ref(),
                        dact.as_ref(),
                        sact.as_ref(),
                        qlo.as_ref(),
                        slo.as_ref(),
                    ],
                    &push,
                    groups,
                );
                (
                    down_bytes(be, qa.as_ref(), m * k),
                    down_bytes(be, dact.as_ref(), m * nblk * 2),
                    down_bytes(be, sact.as_ref(), m * nblk * 2),
                    down_bytes(be, qlo.as_ref(), m * k),
                    down_f32(be, slo.as_ref(), m * nblk),
                )
            };
            let lo32 = run_lo(&be32, KernelParams::multi(32, 8));
            let lo_e32 = run_lo(&be64, KernelParams::multi(32, 8));
            let lo64 = run_lo(&be64, KernelParams::multi(64, 4));
            assert_eq!(lo32.0, lo_e32.0, "quant_q8_lo qa emu32");
            assert_eq!(lo32.1, lo_e32.1, "quant_q8_lo dact emu32");
            assert_eq!(lo32.2, lo_e32.2, "quant_q8_lo sact emu32");
            assert_eq!(lo32.3, lo_e32.3, "quant_q8_lo qlo emu32");
            assert_f32_exact("quant_q8_lo slo emu32", &lo32.4, &lo_e32.4);
            assert_eq!(lo32.0, lo64.0, "quant_q8_lo qa nat64");
            assert_eq!(lo32.1, lo64.1, "quant_q8_lo dact nat64");
            assert_eq!(lo32.2, lo64.2, "quant_q8_lo sact nat64");
            assert_eq!(lo32.3, lo64.3, "quant_q8_lo qlo nat64");
            assert_f32_exact("quant_q8_lo slo nat64", &lo32.4, &lo64.4);
            println!(
                "  quant_q8 / hi / lo: bit-identical across 32, emu32, nat64, and alt blocks_per_wg"
            );
        }

        // 2. store_q8 at single(32, 1) vs single(64, 1) with an odd number of 32-element blocks
        {
            let n = 32 * 9usize; // 9 blocks -> 5 workgroups at sg=64 (last half-wave returns early)
            let cap = n * 2;
            let kv_bytes = cap + (cap / 32) * 2;
            let src_data = rand_f32(n, 0x7001);

            let run_sq8 = |be: &VulkanBackend, sg: u32| {
                let params = KernelParams::single(sg, 1);
                let blocks_per_wg = (sg / 32) as usize;
                let groups = (n / 32).div_ceil(blocks_per_wg) as u32;
                let src = up_f32(be, &src_data, BufferUsage::Activations);
                let dst = be.alloc(kv_bytes, BufferUsage::KvCache).unwrap();
                let addr = dst.device_addr().unwrap();
                let mut push = [0u8; 24];
                push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
                push[4..8].copy_from_slice(&32u32.to_ne_bytes()); // off = 32
                push[8..12].copy_from_slice(&(cap as u32).to_ne_bytes());
                push[12..16].copy_from_slice(&0u32.to_ne_bytes());
                push[16..20].copy_from_slice(&(addr as u32).to_ne_bytes());
                push[20..24].copy_from_slice(&((addr >> 32) as u32).to_ne_bytes());
                dispatch_params(
                    be,
                    "store_q8",
                    crate::kernels::store_q8_spv(),
                    params,
                    &[src.as_ref(), dst.as_ref()],
                    &push,
                    groups,
                );
                down_bytes(be, dst.as_ref(), kv_bytes)
            };

            let sq32 = run_sq8(&be32, 32);
            let sq_e32 = run_sq8(&be64, 32);
            let sq64 = run_sq8(&be64, 64);
            assert_eq!(sq32, sq_e32, "store_q8 native32 vs emu32");
            assert_eq!(sq32, sq64, "store_q8 native32 vs native64");
            println!("  store_q8: bit-identical across 32, emu32, and nat64 (odd block count)");
        }

        // 3. quant_f8_row (only when device supports fp8 e4m3)
        if be32.caps().f8_coopmat() {
            let m = 2usize;
            let k = 512usize;
            let a_data = rand_f32(m * k, 0x8001);
            let mut push = [0u8; 8];
            push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
            let run_f8 = |be: &VulkanBackend, params: KernelParams| {
                let a = up_f32(be, &a_data, BufferUsage::Activations);
                let qa = be.alloc(m * k, BufferUsage::Readback).unwrap();
                let srow = be.alloc(m * 4, BufferUsage::Readback).unwrap();
                dispatch_params(
                    be,
                    "quant_f8_row",
                    crate::kernels::quant_f8_row_spv(),
                    params,
                    &[a.as_ref(), qa.as_ref(), srow.as_ref()],
                    &push,
                    m as u32,
                );
                (
                    down_bytes(be, qa.as_ref(), m * k),
                    down_f32(be, srow.as_ref(), m),
                )
            };
            let f32_ref = run_f8(&be32, KernelParams::multi(32, 8));
            let f64_got = run_f8(&be64, KernelParams::multi(64, 4));
            assert_eq!(f32_ref.0, f64_got.0, "quant_f8_row qa native32 vs native64");
            assert_f32_exact(
                "quant_f8_row srow native32 vs native64",
                &f32_ref.1,
                &f64_got.1,
            );
            println!("  quant_f8_row: bit-identical across 32 and nat64");
        } else {
            println!("  quant_f8_row: skipped (device lacks fp8 e4m3)");
        }
    }
}
