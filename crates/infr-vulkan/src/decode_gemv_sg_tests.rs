//! Live Vulkan GPU parity tests for the `params.glsl` decode GEMV family:
//! `native_mmv_mrow`, `native_gemv_mrow`, `native_gemv_id`, `native_gemv_id_multi`,
//! `native_gemv_id_multi_sg`, `native_gemv_rm_v2`, and `native_mmv_mw`.
//!
//! Verifies on a live GPU that:
//! - Default `P_SG = 32` natively and on the `wave64.glsl` emulated path (`W64 = true`) agree
//!   bit-for-bit.
//! - Native `P_SG = 64` (`W64 = false`, full 64-lane subgroup utilization) matches `P_SG = 32`
//!   within f32 reassociation tolerance (and bit-identically for `native_mmv_mrow -DOUTS4`, whose
//!   16-lane clustered reduction is identical across 32 and 64).
//! - The decode-equals-verify contract (`rows = 1` vs `rows = 3` row 0) of `native_mmv_mrow` holds
//!   bit-for-bit at both `P_SG = 32` and native `P_SG = 64`.

#[cfg(test)]
mod tests {
    use crate::VulkanBackend;
    use crate::spec::{KernelParams, Shape};
    use infr_core::DType;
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
            .map(|_| ((lcg(&mut s) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.5)
            .collect()
    }

    fn rand_weights(dt: DType, elems: usize, seed_init: u64) -> Vec<u8> {
        let (belems, bbytes) = infr_gguf::block_layout(dt);
        assert_eq!(elems % belems, 0);
        let nblk = elems / belems;
        let mut s = seed_init;
        let mut bytes = vec![0u8; nblk * bbytes];
        for b in &mut bytes {
            *b = (lcg(&mut s) & 0xFF) as u8;
        }
        let f16 = |x: f32| half::f16::from_f32(x).to_le_bytes();
        for (bi, blk) in bytes.chunks_exact_mut(bbytes).enumerate() {
            let d = 0.05 + (bi % 7) as f32 * 0.01;
            match dt {
                DType::Q4K | DType::Q5K => {
                    blk[0..2].copy_from_slice(&f16(d));
                    blk[2..4].copy_from_slice(&f16(0.02 + (bi % 5) as f32 * 0.005));
                }
                DType::Q6K => blk[bbytes - 2..bbytes].copy_from_slice(&f16(d)),
                DType::Mxfp4 => blk[0] = 124 + (bi % 5) as u8,
                _ => panic!("unexpected dtype {dt:?}"),
            }
        }
        bytes
    }

    fn up(be: &VulkanBackend, data: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
        let buf = be.alloc(data.len().max(16), usage).unwrap();
        be.upload(buf.as_ref(), data).unwrap();
        buf
    }

    fn up_f32(be: &VulkanBackend, data: &[f32], usage: BufferUsage) -> Box<dyn Buffer> {
        up(be, bytemuck::cast_slice(data), usage)
    }

    fn down_f32(be: &VulkanBackend, buf: &dyn Buffer, len: usize) -> Vec<f32> {
        let mut raw = vec![0u8; len * 4];
        be.download(buf, &mut raw).unwrap();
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
        // SAFETY: `one_shot` waited for completion and `k` is not used again.
        unsafe { crate::ops::destroy_compute_kernel(&be.shared.device, &k) };
    }

    fn quantize_q8(
        be: &VulkanBackend,
        x: &dyn Buffer,
        rows: usize,
        in_f: usize,
    ) -> (Box<dyn Buffer>, Box<dyn Buffer>, Box<dyn Buffer>) {
        let nblk = in_f / 32;
        let qa = be.alloc(rows * in_f, BufferUsage::Activations).unwrap();
        let dact = be.alloc(rows * nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(rows * nblk * 2, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.quant_q8(x, qa.as_ref(), dact.as_ref(), sact.as_ref(), rows, in_f);
        rec.finish().unwrap();
        (qa, dact, sact)
    }

    fn max_rel_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut worst = 0.0f32;
        for (&x, &y) in a.iter().zip(b) {
            assert!(x.is_finite() && y.is_finite(), "non-finite {x} vs {y}");
            let denom = x.abs().max(y.abs()).max(1e-3);
            worst = worst.max((x - y).abs() / denom);
        }
        worst
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Every converted decode GEMV kernel runs at default `P_SG = 32` (native and wave64-emulated,
    /// bit-identical) AND at native `P_SG = 64` (`W64 = false`, full 64-lane utilization) on a
    /// live GPU supporting 64-wide subgroups (RX 7900 XTX).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn all_converted_decode_gemvs_pass_at_default_32_and_native_64() {
        let Some(be) = make_backend(false) else {
            return;
        };
        let Some(be_w64) = make_backend(true) else {
            return;
        };
        assert!(
            be.caps().subgroup_max >= 64,
            "device max subgroup {} < 64",
            be.caps().subgroup_max
        );
        let p32 = KernelParams::multi(32, 2);
        let p64 = KernelParams::multi(64, 1);

        // 1. native_mmv_mrow (2-output in_f=2048 AND 4-output OUTS4 in_f=1536, rows=1 vs rows=3
        //    bit-identity at BOTH P_SG=32 and native P_SG=64, plain and _res).
        for dt in [DType::Q4K, DType::Q6K] {
            for &(in_f, out_f, o4) in &[(2048usize, 131usize, false), (1536, 131, true)] {
                let outs = if o4 { 4u32 } else { 2u32 };
                let rows = 3usize;
                let w_bytes = rand_weights(dt, in_f * out_f, 0x1001 + in_f as u64);
                let x = rand_f32(rows * in_f, 0x2002);
                let r = rand_f32(rows * out_f, 0x3003);
                let run_mmv_mrow =
                    |dev: &VulkanBackend, params: KernelParams, m: usize, res: bool| -> Vec<f32> {
                        let wb = up(dev, &w_bytes, BufferUsage::Weights);
                        let addr = wb.device_addr().unwrap();
                        let xb = up_f32(dev, &x[..m * in_f], BufferUsage::Activations);
                        let (qa, dact, sact) = quantize_q8(dev, xb.as_ref(), m, in_f);
                        let rb = up_f32(dev, &r[..m * out_f], BufferUsage::Activations);
                        let y = up_f32(dev, &vec![0.0; m * out_f], BufferUsage::Activations);
                        let (name, spv) =
                            crate::kernels::native_mmv_mrow_variant_spv(dt, o4, true, res).unwrap();
                        let mut push = [0u8; 24];
                        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
                        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
                        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
                        push[16..20].copy_from_slice(&(addr as u32).to_ne_bytes());
                        push[20..24].copy_from_slice(&((addr >> 32) as u32).to_ne_bytes());
                        let mut bufs: Vec<&dyn Buffer> =
                            vec![qa.as_ref(), qa.as_ref(), dact.as_ref(), sact.as_ref()];
                        if res {
                            bufs.push(rb.as_ref());
                        }
                        bufs.push(y.as_ref());
                        dispatch_params(
                            dev,
                            name,
                            spv,
                            params,
                            &bufs,
                            &push,
                            (out_f as u32).div_ceil(outs),
                        );
                        down_f32(dev, y.as_ref(), m * out_f)
                    };
                for res in [false, true] {
                    let y32_m1 = run_mmv_mrow(&be, p32, 1, res);
                    let y32_m3 = run_mmv_mrow(&be, p32, rows, res);
                    let y32_w64 = run_mmv_mrow(&be_w64, p32, rows, res);
                    let y64_m1 = run_mmv_mrow(&be, p64, 1, res);
                    let y64_m3 = run_mmv_mrow(&be, p64, rows, res);
                    assert_eq!(
                        bits(&y32_m1),
                        bits(&y32_m3[..out_f]),
                        "native_mmv_mrow {dt:?} o4={o4} res={res} sg=32: row1 != mrow row0"
                    );
                    assert_eq!(
                        bits(&y32_m3),
                        bits(&y32_w64),
                        "native_mmv_mrow {dt:?} o4={o4} res={res}: wave64-emulated 32 != native 32"
                    );
                    assert_eq!(
                        bits(&y64_m1),
                        bits(&y64_m3[..out_f]),
                        "native_mmv_mrow {dt:?} o4={o4} res={res} sg=64: row1 != mrow row0"
                    );
                    let err = max_rel_err(&y32_m3, &y64_m3);
                    if o4 {
                        assert_eq!(
                            bits(&y32_m3),
                            bits(&y64_m3),
                            "native_mmv_mrow {dt:?} OUTS4 res={res}: sg=64 should be bit-identical"
                        );
                    } else {
                        assert!(
                            err < 1e-4,
                            "native_mmv_mrow {dt:?} res={res}: sg=64 vs sg=32 err={err}"
                        );
                    }
                    println!(
                        "native_mmv_mrow {dt:?} o4={o4} res={res}: sg32==w64 exact, \
                         row1==mrow0 exact at 32 & 64, sg64 max_rel_err={err:.2e}"
                    );
                }
            }
        }

        // 2. native_gemv_mrow (Q4_K & Q6_K, rows=3, plain & _res).
        for dt in [DType::Q4K, DType::Q6K] {
            let (in_f, out_f, rows) = (2048usize, 131usize, 3usize);
            let w_bytes = rand_weights(dt, in_f * out_f, 0x4004);
            let x = rand_f32(rows * in_f, 0x5005);
            let r = rand_f32(rows * out_f, 0x6006);
            for res in [false, true] {
                let run_gemv_mrow = |dev: &VulkanBackend, params: KernelParams| -> Vec<f32> {
                    let wb = up(dev, &w_bytes, BufferUsage::Weights);
                    let addr = wb.device_addr().unwrap();
                    let xb = up_f32(dev, &x, BufferUsage::Activations);
                    let rb = up_f32(dev, &r, BufferUsage::Activations);
                    let y = up_f32(dev, &vec![0.0; rows * out_f], BufferUsage::Activations);
                    let (name, spv) = crate::kernels::native_mrow_spv(dt, res).unwrap();
                    let mut push = [0u8; 24];
                    push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
                    push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
                    push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
                    push[16..20].copy_from_slice(&(addr as u32).to_ne_bytes());
                    push[20..24].copy_from_slice(&((addr >> 32) as u32).to_ne_bytes());
                    let mut bufs: Vec<&dyn Buffer> = vec![xb.as_ref(), xb.as_ref()];
                    if res {
                        bufs.push(rb.as_ref());
                    }
                    bufs.push(y.as_ref());
                    dispatch_params(dev, name, spv, params, &bufs, &push, out_f as u32);
                    down_f32(dev, y.as_ref(), rows * out_f)
                };
                let y32 = run_gemv_mrow(&be, p32);
                let y32_w64 = run_gemv_mrow(&be_w64, p32);
                let y64 = run_gemv_mrow(&be, p64);
                assert_eq!(
                    bits(&y32),
                    bits(&y32_w64),
                    "native_gemv_mrow {dt:?} res={res}"
                );
                let err = max_rel_err(&y32, &y64);
                assert!(err < 1e-4, "native_gemv_mrow {dt:?} res={res}: err={err}");
                println!(
                    "native_gemv_mrow {dt:?} res={res}: sg32==w64 exact, sg64 max_rel_err={err:.2e}"
                );
            }
        }

        // 3. native_gemv_id (Q4_K & Q6_K, 4 experts, rows=2).
        for dt in [DType::Q4K, DType::Q6K] {
            let (in_f, out_f, rows, n_exp) = (2048usize, 67usize, 2usize, 4usize);
            let exp_elems = in_f * out_f;
            let (belems, bbytes) = infr_gguf::block_layout(dt);
            let stride_bytes = (exp_elems / belems * bbytes) as u32;
            let w_bytes = rand_weights(dt, n_exp * exp_elems, 0x7007);
            let x = rand_f32(rows * in_f, 0x8008);
            let ids = [2u32, 0u32];
            let run_id = |dev: &VulkanBackend, params: KernelParams| -> Vec<f32> {
                let wb = up(dev, &w_bytes, BufferUsage::Weights);
                let addr = wb.device_addr().unwrap();
                let xb = up_f32(dev, &x, BufferUsage::Activations);
                let idb = up(dev, bytemuck::cast_slice(&ids), BufferUsage::Activations);
                let y = up_f32(dev, &vec![0.0; rows * out_f], BufferUsage::Activations);
                let (name, spv) = crate::kernels::native_id_build_spv(dt).unwrap();
                let mut push = [0u8; 28];
                push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
                push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
                push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
                push[12..16].copy_from_slice(&0u32.to_ne_bytes());
                push[16..20].copy_from_slice(&stride_bytes.to_ne_bytes());
                push[20..24].copy_from_slice(&(addr as u32).to_ne_bytes());
                push[24..28].copy_from_slice(&((addr >> 32) as u32).to_ne_bytes());
                dispatch_params(
                    dev,
                    name,
                    spv,
                    params,
                    &[xb.as_ref(), xb.as_ref(), idb.as_ref(), y.as_ref()],
                    &push,
                    (rows * out_f) as u32,
                );
                down_f32(dev, y.as_ref(), rows * out_f)
            };
            let y32 = run_id(&be, p32);
            let y32_w64 = run_id(&be_w64, p32);
            let y64 = run_id(&be, p64);
            assert_eq!(bits(&y32), bits(&y32_w64), "native_gemv_id {dt:?}");
            let err = max_rel_err(&y32, &y64);
            assert!(err < 1e-4, "native_gemv_id {dt:?}: err={err}");
            println!("native_gemv_id {dt:?}: sg32==w64 exact, sg64 max_rel_err={err:.2e}");
        }

        // 4. native_gemv_id_multi (Q4_K & Q6_K, 4 experts, n_used=2, rows=2).
        for dt in [DType::Q4K, DType::Q6K] {
            let (in_f, out_f, rows, n_used, n_exp) = (2048usize, 67usize, 2usize, 2usize, 4usize);
            let exp_elems = in_f * out_f;
            let (belems, bbytes) = infr_gguf::block_layout(dt);
            let stride_bytes = (exp_elems / belems * bbytes) as u32;
            let w_bytes = rand_weights(dt, n_exp * exp_elems, 0x9009);
            let x = rand_f32(rows * in_f, 0xA00A);
            let ids = [3u32, 1u32, 0u32, 2u32];
            let run_idm = |dev: &VulkanBackend, params: KernelParams| -> Vec<f32> {
                let wb = up(dev, &w_bytes, BufferUsage::Weights);
                let addr = wb.device_addr().unwrap();
                let xb = up_f32(dev, &x, BufferUsage::Activations);
                let idb = up(dev, bytemuck::cast_slice(&ids), BufferUsage::Activations);
                let y = up_f32(
                    dev,
                    &vec![0.0; rows * n_used * out_f],
                    BufferUsage::Activations,
                );
                let (name, spv) = crate::kernels::native_idm_build_spv(dt).unwrap();
                let mut push = [0u8; 32];
                push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
                push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
                push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
                push[12..16].copy_from_slice(&stride_bytes.to_ne_bytes());
                push[16..20].copy_from_slice(&0u32.to_ne_bytes());
                push[20..24].copy_from_slice(&(rows as u32).to_ne_bytes());
                push[24..28].copy_from_slice(&(addr as u32).to_ne_bytes());
                push[28..32].copy_from_slice(&((addr >> 32) as u32).to_ne_bytes());
                dispatch_params(
                    dev,
                    name,
                    spv,
                    params,
                    &[xb.as_ref(), xb.as_ref(), idb.as_ref(), y.as_ref()],
                    &push,
                    (rows * n_used * out_f) as u32,
                );
                down_f32(dev, y.as_ref(), rows * n_used * out_f)
            };
            let y32 = run_idm(&be, p32);
            let y32_w64 = run_idm(&be_w64, p32);
            let y64 = run_idm(&be, p64);
            assert_eq!(bits(&y32), bits(&y32_w64), "native_gemv_id_multi {dt:?}");
            let err = max_rel_err(&y32, &y64);
            assert!(err < 1e-4, "native_gemv_id_multi {dt:?}: err={err}");
            println!("native_gemv_id_multi {dt:?}: sg32==w64 exact, sg64 max_rel_err={err:.2e}");
        }

        // 5. native_gemv_id_multi_sg (Q6_K nr=2, Q5_K nr=4, MXFP4 nr=2).
        for &(dt, nr) in &[(DType::Q6K, 2u32), (DType::Q5K, 4), (DType::Mxfp4, 2)] {
            let (in_f, out_f, rows, n_used, n_exp) = (2048usize, 67usize, 2usize, 2usize, 4usize);
            let exp_elems = in_f * out_f;
            let (belems, bbytes) = infr_gguf::block_layout(dt);
            let stride_bytes = (exp_elems / belems * bbytes) as u32;
            let w_bytes = rand_weights(dt, n_exp * exp_elems, 0xB00B + nr as u64);
            let x = rand_f32(rows * in_f, 0xC00C);
            let ids = [1u32, 3u32, 2u32, 0u32];
            let run_idm_sg = |dev: &VulkanBackend, sg: u32| -> Vec<f32> {
                let wb = up(dev, &w_bytes, BufferUsage::Weights);
                let addr = wb.device_addr().unwrap();
                let xb = up_f32(dev, &x, BufferUsage::Activations);
                let idb = up(dev, bytemuck::cast_slice(&ids), BufferUsage::Activations);
                let y = up_f32(
                    dev,
                    &vec![0.0; rows * n_used * out_f],
                    BufferUsage::Activations,
                );
                let (name, spv) = crate::kernels::native_idm_sg_build_spv(dt, nr, false).unwrap();
                let mut push = [0u8; 32];
                push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
                push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
                push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
                push[12..16].copy_from_slice(&stride_bytes.to_ne_bytes());
                push[16..20].copy_from_slice(&0u32.to_ne_bytes());
                push[20..24].copy_from_slice(&(rows as u32).to_ne_bytes());
                push[24..28].copy_from_slice(&(addr as u32).to_ne_bytes());
                push[28..32].copy_from_slice(&((addr >> 32) as u32).to_ne_bytes());
                dispatch_params(
                    dev,
                    name,
                    spv,
                    KernelParams::single(sg, nr),
                    &[xb.as_ref(), xb.as_ref(), idb.as_ref(), y.as_ref()],
                    &push,
                    (rows * n_used * out_f.div_ceil(nr as usize)) as u32,
                );
                down_f32(dev, y.as_ref(), rows * n_used * out_f)
            };
            let y32 = run_idm_sg(&be, 32);
            let y32_w64 = run_idm_sg(&be_w64, 32);
            let y64 = run_idm_sg(&be, 64);
            assert_eq!(
                bits(&y32),
                bits(&y32_w64),
                "native_gemv_id_multi_sg {dt:?} nr={nr}"
            );
            let err = max_rel_err(&y32, &y64);
            assert!(
                err < 1e-4,
                "native_gemv_id_multi_sg {dt:?} nr={nr}: err={err}"
            );
            println!(
                "native_gemv_id_multi_sg {dt:?} nr={nr}: sg32==w64 exact, sg64 max_rel_err={err:.2e}"
            );
        }

        // 6. native_gemv_rm_v2 (reg Q4_K, sg Q4_K, sg Q6_K, plain & _res).
        for &(variant, dt) in &[("reg", DType::Q4K), ("sg", DType::Q4K), ("sg", DType::Q6K)] {
            let (in_f, out_f) = (2048usize, 131usize);
            let w_bytes = rand_weights(dt, in_f * out_f, 0xD00D);
            let x = rand_f32(in_f, 0xE00E);
            let r = rand_f32(out_f, 0xF00F);
            for res in [false, true] {
                let run_rm_v2 = |dev: &VulkanBackend, params: KernelParams| -> Vec<f32> {
                    let wb = up(dev, &w_bytes, BufferUsage::Weights);
                    let addr = wb.device_addr().unwrap();
                    let xb = up_f32(dev, &x, BufferUsage::Activations);
                    let rb = up_f32(dev, &r, BufferUsage::Activations);
                    let y = up_f32(dev, &vec![0.0; out_f], BufferUsage::Activations);
                    let (name, spv) =
                        crate::kernels::native_rm_v2_streamed_build_spv(variant, dt, res).unwrap();
                    let mut push = [0u8; 24];
                    push[0..4].copy_from_slice(&1u32.to_ne_bytes());
                    push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
                    push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
                    push[16..20].copy_from_slice(&(addr as u32).to_ne_bytes());
                    push[20..24].copy_from_slice(&((addr >> 32) as u32).to_ne_bytes());
                    let mut bufs: Vec<&dyn Buffer> = vec![xb.as_ref(), xb.as_ref()];
                    if res {
                        bufs.push(rb.as_ref());
                    }
                    bufs.push(y.as_ref());
                    dispatch_params(
                        dev,
                        name,
                        spv,
                        params,
                        &bufs,
                        &push,
                        (out_f as u32).div_ceil(2),
                    );
                    down_f32(dev, y.as_ref(), out_f)
                };
                let y32 = run_rm_v2(&be, p32);
                let y32_w64 = run_rm_v2(&be_w64, p32);
                let y64 = run_rm_v2(&be, p64);
                assert_eq!(
                    bits(&y32),
                    bits(&y32_w64),
                    "native_gemv_rm_v2 {variant} {dt:?} res={res}"
                );
                let err = max_rel_err(&y32, &y64);
                assert!(
                    err < 1e-4,
                    "native_gemv_rm_v2 {variant} {dt:?} res={res}: err={err}"
                );
                println!(
                    "native_gemv_rm_v2 {variant} {dt:?} res={res}: sg32==w64 exact, \
                     sg64 max_rel_err={err:.2e}"
                );
            }
        }

        // 7. native_mmv_mw (Q4_K & Q6_K, warps=4, plain & _res).
        for dt in [DType::Q4K, DType::Q6K] {
            let (in_f, out_f, warps) = (2048usize, 131usize, 4u32);
            let w_bytes = rand_weights(dt, in_f * out_f, 0x1111);
            let x = rand_f32(in_f, 0x2222);
            let r = rand_f32(out_f, 0x3333);
            for res in [false, true] {
                let run_mw = |dev: &VulkanBackend, sg: u32| -> Vec<f32> {
                    let wb = up(dev, &w_bytes, BufferUsage::Weights);
                    let addr = wb.device_addr().unwrap();
                    let xb = up_f32(dev, &x, BufferUsage::Activations);
                    let (qa, dact, sact) = quantize_q8(dev, xb.as_ref(), 1, in_f);
                    let rb = up_f32(dev, &r, BufferUsage::Activations);
                    let y = up_f32(dev, &vec![0.0; out_f], BufferUsage::Activations);
                    let (name, spv) =
                        crate::kernels::native_mmv_mw_spv(dt, res, warps, false).unwrap();
                    let mut push = [0u8; 24];
                    push[0..4].copy_from_slice(&1u32.to_ne_bytes());
                    push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
                    push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
                    push[16..20].copy_from_slice(&(addr as u32).to_ne_bytes());
                    push[20..24].copy_from_slice(&((addr >> 32) as u32).to_ne_bytes());
                    let mut bufs: Vec<&dyn Buffer> =
                        vec![qa.as_ref(), qa.as_ref(), dact.as_ref(), sact.as_ref()];
                    if res {
                        bufs.push(rb.as_ref());
                    }
                    bufs.push(y.as_ref());
                    dispatch_params(
                        dev,
                        name,
                        spv,
                        KernelParams::multi(sg, warps),
                        &bufs,
                        &push,
                        (out_f as u32).div_ceil(warps),
                    );
                    down_f32(dev, y.as_ref(), out_f)
                };
                let y32 = run_mw(&be, 32);
                let y32_w64 = run_mw(&be_w64, 32);
                let y64 = run_mw(&be, 64);
                assert_eq!(bits(&y32), bits(&y32_w64), "native_mmv_mw {dt:?} res={res}");
                let err = max_rel_err(&y32, &y64);
                assert!(err < 1e-4, "native_mmv_mw {dt:?} res={res}: err={err}");
                println!(
                    "native_mmv_mw {dt:?} res={res}: sg32==w64 exact, sg64 max_rel_err={err:.2e}"
                );
            }
        }
    }
}
