//! Live Vulkan GPU parity tests for the `params.glsl` attention split family:
//! `attn_decode`, `attn_partial`, `attn_partial_mrows`, and `attn_combine -DQ8`.
//!
//! Verifies on a live GPU that:
//! - Default `P_SG = 32` natively and on the `wave64.glsl` emulated path (`W64 = true`) agree
//!   bit-for-bit across all four shaders.
//! - Native `P_SG = 64` (`W64 = false`, spreading the head dimension across all 64 lanes) matches
//!   both `P_SG = 32` and a host f32 reference within f32 reassociation tolerance (and
//!   bit-identically for `attn_combine -DQ8`).

#[cfg(test)]
mod tests {
    use crate::VulkanBackend;
    use crate::spec::{KernelParams, Shape};
    use half::f16;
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

    fn rand_f16(n: usize, seed_init: u64, lo: f32, hi: f32) -> (Vec<f16>, Vec<f32>) {
        let mut s = seed_init;
        let mut h = Vec::with_capacity(n);
        let mut f = Vec::with_capacity(n);
        for _ in 0..n {
            let u = (lcg(&mut s) & 0xFFFF) as f32 / 65535.0;
            let v = f16::from_f32(lo + u * (hi - lo));
            h.push(v);
            f.push(v.to_f32());
        }
        (h, f)
    }

    fn up(be: &VulkanBackend, data: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
        let buf = be.alloc(data.len().max(16), usage).unwrap();
        be.upload(buf.as_ref(), data).unwrap();
        buf
    }

    fn up_f16(be: &VulkanBackend, data: &[f16], usage: BufferUsage) -> Box<dyn Buffer> {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        up(be, &bytes, usage)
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

    type DecodeCase = (usize, usize, usize, usize, usize, usize, bool, bool);
    type PartialCase = (
        &'static str,
        fn() -> &'static [u32],
        bool,
        bool,
        usize,
        usize,
        usize,
        usize,
        usize,
    );

    fn dispatch_shape(
        be: &VulkanBackend,
        name: &'static str,
        spv: &[u32],
        shape: Shape,
        bufs: &[&dyn Buffer],
        push: &[u8],
        grid: [u32; 3],
    ) {
        let k = crate::ops::try_make_compute_kernel(
            &be.shared.device,
            be.shared.pipeline_cache,
            name,
            spv,
            bufs.len(),
            push.len() as u32,
            shape,
            be.shared.push_descriptor.is_some(),
            be.kernel_limits(),
            false,
            be.shared.wave64,
        )
        .unwrap_or_else(|e| panic!("build {name} {shape:?}: {e}"));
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
            shared.device.cmd_dispatch(cmd, grid[0], grid[1], grid[2]);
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
            "{label}: max abs {worst_abs:.3e} exceeded tol {tol:.1e} (ratio {worst_ratio:.2})"
        );
    }

    /// Host f32 reference for causal/SWA/ring GQA attention.
    #[expect(
        clippy::too_many_arguments,
        reason = "reference attention takes Q/K/V slices and shape parameters"
    )]
    fn cpu_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        rows: usize,
        pos: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        window: usize,
        ring_rows: usize,
    ) -> Vec<f32> {
        let g = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; rows * nh * hd];
        for r in 0..rows {
            let qpos1 = pos + r + 1;
            let lo = if window > 0 && qpos1 > window {
                qpos1 - window
            } else {
                0
            };
            for h in 0..nh {
                let kvh = h / g;
                let qb = (r * nh + h) * hd;
                let mut scores = Vec::with_capacity(qpos1 - lo);
                let mut max_s = f32::NEG_INFINITY;
                for j in lo..qpos1 {
                    let row_j = if ring_rows > 0 { j % ring_rows } else { j };
                    let kb = (row_j * nkv + kvh) * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q[qb + d] * k[kb + d];
                    }
                    let s = dot * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut sum_p = 0.0f32;
                let mut acc = vec![0.0f32; hd];
                for (idx, &s) in scores.iter().enumerate() {
                    let p = (s - max_s).exp();
                    sum_p += p;
                    let j = lo + idx;
                    let row_j = if ring_rows > 0 { j % ring_rows } else { j };
                    let vb = (row_j * nkv + kvh) * hd;
                    for d in 0..hd {
                        acc[d] += p * v[vb + d];
                    }
                }
                let inv = 1.0 / sum_p;
                for d in 0..hd {
                    out[qb + d] = acc[d] * inv;
                }
            }
        }
        out
    }

    /// Run pass 1 (`attn_decode`, `attn_partial`, or `attn_partial_mrows`) specialized to
    /// `params`, followed by `attn_combine`, and return the combined output `[rows * nh * hd]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared test harness for split-K pass-1 + combine dispatch"
    )]
    fn run_split_pass(
        be: &VulkanBackend,
        name: &'static str,
        spv: &[u32],
        params: KernelParams,
        q_buf: &dyn Buffer,
        k_buf: &dyn Buffer,
        v_buf: &dyn Buffer,
        bda: bool,
        dynac: bool,
        rows: usize,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        window: usize,
        cap: usize,
        gqa: usize,
        batched: bool,
    ) -> Vec<f32> {
        let pm = be
            .alloc((rows * nh * n_chunks * 4).max(16), BufferUsage::Activations)
            .unwrap();
        let pl = be
            .alloc((rows * nh * n_chunks * 4).max(16), BufferUsage::Activations)
            .unwrap();
        let pacc = be
            .alloc(
                (rows * nh * n_chunks * hd * 4).max(16),
                BufferUsage::Activations,
            )
            .unwrap();
        let out = be
            .alloc((rows * nh * hd * 4).max(16), BufferUsage::Readback)
            .unwrap();

        let plen = if bda { 60usize } else { 44usize };
        let mut p1 = [0u8; 60];
        p1[0..4].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&0.0f32.to_ne_bytes());
        p1[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        p1[36..40].copy_from_slice(&(pos as u32).to_ne_bytes());
        let rows_field = if batched { rows as u32 } else { 0u32 };
        p1[40..44].copy_from_slice(&rows_field.to_ne_bytes());
        if bda {
            let k_addr = k_buf.device_addr().expect("k BDA");
            let v_addr = v_buf.device_addr().expect("v BDA");
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }

        if dynac {
            let params_words = [pos as u32, kv_len as u32];
            let params_buf = up(
                be,
                bytemuck::cast_slice(&params_words),
                BufferUsage::Activations,
            );
            let lo = if window > 0 && kv_len > window {
                kv_len - window
            } else {
                0
            };
            let span = kv_len - lo;
            let chunkv = chunk.max((span / 32).clamp(1, 512));
            let live = span.div_ceil(chunkv);
            let args_words = [(nh / gqa * live) as u32, 1u32, 1u32, live as u32];
            let args_buf = up(
                be,
                bytemuck::cast_slice(&args_words),
                BufferUsage::Activations,
            );
            dispatch_shape(
                be,
                name,
                spv,
                Shape::Params(params),
                &[
                    q_buf,
                    k_buf,
                    v_buf,
                    params_buf.as_ref(),
                    pm.as_ref(),
                    pl.as_ref(),
                    pacc.as_ref(),
                ],
                &p1[..plen],
                [(nh / gqa * live) as u32, 1, 1],
            );
            let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
            let mut p2 = [0u8; 16];
            p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
            p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
            p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
            p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
            dispatch_shape(
                be,
                "attn_combine_live",
                crate::kernels::attn_combine_live_spv(),
                Shape::Driver,
                &[
                    pm.as_ref(),
                    pl.as_ref(),
                    pacc.as_ref(),
                    args_buf.as_ref(),
                    out.as_ref(),
                ],
                &p2,
                [nh as u32 * ntile, 1, 1],
            );
        } else {
            let gy = if batched { rows.div_ceil(4) } else { rows };
            dispatch_shape(
                be,
                name,
                spv,
                Shape::Params(params),
                &[q_buf, k_buf, v_buf, pm.as_ref(), pl.as_ref(), pacc.as_ref()],
                &p1[..plen],
                [(nh / gqa * n_chunks) as u32, gy as u32, 1],
            );
            let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
            let mut p2 = [0u8; 16];
            p2[0..4].copy_from_slice(&((rows * nh) as u32).to_ne_bytes());
            p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
            p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
            p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
            dispatch_shape(
                be,
                "attn_combine",
                crate::kernels::attn_combine_spv(),
                Shape::Driver,
                &[pm.as_ref(), pl.as_ref(), pacc.as_ref(), out.as_ref()],
                &p2,
                [(rows * nh) as u32 * ntile, 1, 1],
            );
        }
        down_f32(be, out.as_ref(), rows * nh * hd)
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_decode_matches_reference_at_32_and_native_64() {
        let Some(be32) = make_backend(false) else {
            return;
        };
        let Some(be64) = make_backend(true) else {
            return;
        };
        let p32 = KernelParams::multi(32, 2);
        let p64 = KernelParams::multi(64, 1);

        let cases: &[DecodeCase] = &[
            // (nh, nkv, hd, kv_len, window, gqa, short, dynac)
            (8, 2, 64, 137, 0, 1, false, false),
            (8, 2, 64, 137, 0, 2, false, true),
            (8, 2, 64, 137, 0, 4, false, false),
            (8, 1, 64, 137, 0, 8, false, true),
            (8, 2, 64, 193, 96, 1, false, false),
            (8, 2, 128, 151, 0, 1, false, false),
            (8, 2, 128, 151, 0, 2, false, true),
            (8, 2, 128, 151, 0, 2, true, false),
            (8, 2, 128, 151, 0, 4, false, true),
            (8, 2, 128, 211, 128, 1, false, true),
            (4, 2, 256, 143, 0, 1, false, false),
            (4, 2, 256, 143, 0, 1, true, true),
            (4, 2, 256, 197, 112, 1, false, true),
            (4, 2, 512, 139, 0, 1, false, false),
            (4, 2, 512, 181, 96, 1, false, true),
        ];

        for &(nh, nkv, hd, kv_len, window, gqa, short, dynac) in cases {
            let swa = window > 0;
            let (name, spv) = crate::kernels::attn_decode_kernel(hd, swa, dynac, gqa, short, false)
                .unwrap_or_else(|| {
                    panic!("no attn_decode build for hd={hd} swa={swa} dynac={dynac} gqa={gqa} short={short}")
                });
            let ring_rows = if swa { window + 16 } else { kv_len };
            let cap = ring_rows * nkv * hd;
            let chunk = 64usize;
            let span = if swa { kv_len.min(window) } else { kv_len };
            let n_chunks = span.div_ceil(chunk);
            let seed = (nh * 31 + hd * 7 + kv_len + gqa * 13) as u64;
            let (qh, qf) = rand_f16(nh * hd, seed + 1, -0.5, 0.5);
            let (kh, kf) = rand_f16(cap, seed + 2, -0.5, 0.5);
            let (vh, vf) = rand_f16(cap, seed + 3, -0.5, 0.5);

            let q32 = up_f16(&be32, &qh, BufferUsage::Activations);
            let k32 = up_f16(&be32, &kh, BufferUsage::KvCache);
            let v32 = up_f16(&be32, &vh, BufferUsage::KvCache);
            let q64 = up_f16(&be64, &qh, BufferUsage::Activations);
            let k64 = up_f16(&be64, &kh, BufferUsage::KvCache);
            let v64 = up_f16(&be64, &vh, BufferUsage::KvCache);

            let out_nat32 = run_split_pass(
                &be32,
                name,
                spv,
                p32,
                q32.as_ref(),
                k32.as_ref(),
                v32.as_ref(),
                true,
                dynac,
                1,
                kv_len - 1,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                window,
                cap,
                gqa,
                false,
            );
            let out_emu32 = run_split_pass(
                &be64,
                name,
                spv,
                p32,
                q64.as_ref(),
                k64.as_ref(),
                v64.as_ref(),
                true,
                dynac,
                1,
                kv_len - 1,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                window,
                cap,
                gqa,
                false,
            );
            let out_nat64 = run_split_pass(
                &be64,
                name,
                spv,
                p64,
                q64.as_ref(),
                k64.as_ref(),
                v64.as_ref(),
                true,
                dynac,
                1,
                kv_len - 1,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                window,
                cap,
                gqa,
                false,
            );
            let cpu = cpu_attention(
                &qf,
                &kf,
                &vf,
                1,
                kv_len - 1,
                nh,
                nkv,
                hd,
                window,
                if swa { ring_rows } else { 0 },
            );
            assert_bit_identical(
                &format!("{name} (hd={hd} gqa={gqa} swa={swa}) 32 nat vs emu"),
                &out_nat32,
                &out_emu32,
            );
            assert_close(
                &format!("{name} (hd={hd} gqa={gqa} swa={swa}) 64 vs 32"),
                &out_nat64,
                &out_nat32,
                1e-4,
            );
            assert_close(
                &format!("{name} (hd={hd} gqa={gqa} swa={swa}) 64 vs cpu"),
                &out_nat64,
                &cpu,
                1e-4,
            );
        }
        println!(
            "attn_decode_matches_reference_at_32_and_native_64: {} cases verified",
            cases.len()
        );
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_partial_matches_reference_at_32_and_native_64() {
        let Some(be32) = make_backend(false) else {
            return;
        };
        let Some(be64) = make_backend(true) else {
            return;
        };
        let p32 = KernelParams::multi(32, 2);
        let p64 = KernelParams::multi(64, 1);

        let cases: &[PartialCase] = &[
            // (name, spv_fn, bda, dynac, rows, nh, nkv, hd, kv_len)
            (
                "attn_partial",
                crate::kernels::attn_partial_spv,
                false,
                false,
                1,
                8,
                2,
                64,
                141,
            ),
            (
                "attn_partial",
                crate::kernels::attn_partial_spv,
                false,
                false,
                3,
                8,
                2,
                128,
                141,
            ),
            (
                "attn_partial_bda",
                crate::kernels::attn_partial_bda_spv,
                true,
                false,
                2,
                8,
                2,
                128,
                149,
            ),
            (
                "attn_partial_bda",
                crate::kernels::attn_partial_bda_spv,
                true,
                false,
                1,
                4,
                2,
                256,
                137,
            ),
            (
                "attn_partial_bda",
                crate::kernels::attn_partial_bda_spv,
                true,
                false,
                1,
                4,
                2,
                512,
                133,
            ),
            (
                "attn_partial_nohd_bda",
                crate::kernels::attn_partial_nohd_bda_spv,
                true,
                false,
                1,
                4,
                2,
                256,
                137,
            ),
            (
                "attn_partial_dynac_bda",
                crate::kernels::attn_partial_dynac_bda_spv,
                true,
                true,
                1,
                8,
                2,
                128,
                155,
            ),
            (
                "attn_partial_dynac_bda",
                crate::kernels::attn_partial_dynac_bda_spv,
                true,
                true,
                1,
                4,
                2,
                256,
                155,
            ),
        ];

        for &(name, spv_fn, bda, dynac, rows, nh, nkv, hd, kv_len) in cases {
            let spv = spv_fn();
            let pos = kv_len - rows;
            let chunk = 64usize;
            let n_chunks = kv_len.div_ceil(chunk);
            let cap = kv_len * nkv * hd;
            let seed = (rows * 17 + hd * 11 + kv_len) as u64;
            let (qh, qf) = rand_f16(rows * nh * hd, seed + 1, -0.5, 0.5);
            let (kh, kf) = rand_f16(cap, seed + 2, -0.5, 0.5);
            let (vh, vf) = rand_f16(cap, seed + 3, -0.5, 0.5);

            let kv_usage = if bda {
                BufferUsage::KvCache
            } else {
                BufferUsage::Activations
            };
            let q32 = up_f16(&be32, &qh, BufferUsage::Activations);
            let k32 = up_f16(&be32, &kh, kv_usage);
            let v32 = up_f16(&be32, &vh, kv_usage);
            let q64 = up_f16(&be64, &qh, BufferUsage::Activations);
            let k64 = up_f16(&be64, &kh, kv_usage);
            let v64 = up_f16(&be64, &vh, kv_usage);

            let out_nat32 = run_split_pass(
                &be32,
                name,
                spv,
                p32,
                q32.as_ref(),
                k32.as_ref(),
                v32.as_ref(),
                bda,
                dynac,
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0,
                cap,
                1,
                false,
            );
            let out_emu32 = run_split_pass(
                &be64,
                name,
                spv,
                p32,
                q64.as_ref(),
                k64.as_ref(),
                v64.as_ref(),
                bda,
                dynac,
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0,
                cap,
                1,
                false,
            );
            let out_nat64 = run_split_pass(
                &be64,
                name,
                spv,
                p64,
                q64.as_ref(),
                k64.as_ref(),
                v64.as_ref(),
                bda,
                dynac,
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0,
                cap,
                1,
                false,
            );
            let cpu = cpu_attention(&qf, &kf, &vf, rows, pos, nh, nkv, hd, 0, 0);
            assert_bit_identical(
                &format!("{name} (rows={rows} hd={hd}) 32 nat vs emu"),
                &out_nat32,
                &out_emu32,
            );
            assert_close(
                &format!("{name} (rows={rows} hd={hd}) 64 vs 32"),
                &out_nat64,
                &out_nat32,
                1e-4,
            );
            assert_close(
                &format!("{name} (rows={rows} hd={hd}) 64 vs cpu"),
                &out_nat64,
                &cpu,
                1e-4,
            );
        }
        println!(
            "attn_partial_matches_reference_at_32_and_native_64: {} cases verified",
            cases.len()
        );
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_partial_mrows_matches_reference_at_32_and_native_64() {
        let Some(be32) = make_backend(false) else {
            return;
        };
        let Some(be64) = make_backend(true) else {
            return;
        };
        let p32 = KernelParams::multi(32, 2);
        let p64 = KernelParams::multi(64, 1);

        let cases: &[(usize, usize, usize, usize, usize, usize, bool)] = &[
            // (rows, nh, nkv, hd, kv_len, gqa, bda)
            (6, 8, 2, 128, 133, 1, false),
            (6, 8, 2, 128, 133, 2, true),
            (6, 8, 2, 128, 133, 4, true),
            (5, 4, 2, 256, 131, 1, true),
            (5, 4, 2, 256, 131, 2, false),
        ];

        for &(rows, nh, nkv, hd, kv_len, gqa, bda) in cases {
            let (name, spv) =
                crate::kernels::attn_mrows_kernel(gqa, bda, 32, hd).expect("mrows kernel exists");
            let pos = kv_len - rows;
            let chunk = 64usize;
            let n_chunks = kv_len.div_ceil(chunk);
            let cap = kv_len * nkv * hd;
            let seed = (rows * 29 + hd * 5 + gqa * 19) as u64;
            let (qh, qf) = rand_f16(rows * nh * hd, seed + 1, -0.5, 0.5);
            let (kh, kf) = rand_f16(cap, seed + 2, -0.5, 0.5);
            let (vh, vf) = rand_f16(cap, seed + 3, -0.5, 0.5);

            let kv_usage = if bda {
                BufferUsage::KvCache
            } else {
                BufferUsage::Activations
            };
            let q32 = up_f16(&be32, &qh, BufferUsage::Activations);
            let k32 = up_f16(&be32, &kh, kv_usage);
            let v32 = up_f16(&be32, &vh, kv_usage);
            let q64 = up_f16(&be64, &qh, BufferUsage::Activations);
            let k64 = up_f16(&be64, &kh, kv_usage);
            let v64 = up_f16(&be64, &vh, kv_usage);

            let out_nat32 = run_split_pass(
                &be32,
                name,
                spv,
                p32,
                q32.as_ref(),
                k32.as_ref(),
                v32.as_ref(),
                bda,
                false,
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0,
                cap,
                gqa,
                true,
            );
            let out_emu32 = run_split_pass(
                &be64,
                name,
                spv,
                p32,
                q64.as_ref(),
                k64.as_ref(),
                v64.as_ref(),
                bda,
                false,
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0,
                cap,
                gqa,
                true,
            );
            let out_nat64 = run_split_pass(
                &be64,
                name,
                spv,
                p64,
                q64.as_ref(),
                k64.as_ref(),
                v64.as_ref(),
                bda,
                false,
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0,
                cap,
                gqa,
                true,
            );
            let cpu = cpu_attention(&qf, &kf, &vf, rows, pos, nh, nkv, hd, 0, 0);
            assert_bit_identical(
                &format!("{name} (rows={rows} hd={hd} gqa={gqa}) 32 nat vs emu"),
                &out_nat32,
                &out_emu32,
            );
            assert_close(
                &format!("{name} (rows={rows} hd={hd} gqa={gqa}) 64 vs 32"),
                &out_nat64,
                &out_nat32,
                1e-4,
            );
            assert_close(
                &format!("{name} (rows={rows} hd={hd} gqa={gqa}) 64 vs cpu"),
                &out_nat64,
                &cpu,
                1e-4,
            );
        }
        println!(
            "attn_partial_mrows_matches_reference_at_32_and_native_64: {} cases verified",
            cases.len()
        );
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_combine_q8_is_bit_identical_at_32_and_native_64() {
        let Some(be32) = make_backend(false) else {
            return;
        };
        let Some(be64) = make_backend(true) else {
            return;
        };
        let p32 = KernelParams::single(32, 1);
        let p64 = KernelParams::single(64, 1);

        // Cover both hdt == 32 (hd=128, ntile=4) and hdt == 64 (hd=256, ntile=4).
        for &(nh, hd, n_chunks, ntile, with_sinks) in &[
            (8usize, 128usize, 5usize, 4u32, false),
            (8, 128, 5, 2, true),
            (4, 256, 7, 4, false),
            (4, 256, 7, 4, true),
        ] {
            let mut s = (nh * 41 + hd * 3 + n_chunks) as u64;
            let mut rf = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
                (0..n)
                    .map(|_| {
                        let u = (lcg(&mut s) & 0xFFFF) as f32 / 65535.0;
                        lo + u * (hi - lo)
                    })
                    .collect()
            };
            let pm_data = rf(nh * n_chunks, -2.0, 2.0);
            let pl_data = rf(nh * n_chunks, 0.5, 5.0);
            let pacc_data = rf(nh * n_chunks * hd, -1.5, 1.5);
            let sinks_data = rf(nh, -1.0, 1.0);

            let run = |be: &VulkanBackend, params: KernelParams| {
                let pm = up(be, bytemuck::cast_slice(&pm_data), BufferUsage::Activations);
                let pl = up(be, bytemuck::cast_slice(&pl_data), BufferUsage::Activations);
                let pacc = up(
                    be,
                    bytemuck::cast_slice(&pacc_data),
                    BufferUsage::Activations,
                );
                let sinks = up(
                    be,
                    bytemuck::cast_slice(&sinks_data),
                    BufferUsage::Activations,
                );
                let n_elems = nh * hd;
                let n_blks = n_elems / 32;
                let o = be.alloc(n_elems * 4, BufferUsage::Readback).unwrap();
                let qa = be.alloc(n_elems, BufferUsage::Readback).unwrap();
                let dact = be.alloc(n_blks * 2, BufferUsage::Readback).unwrap();
                let sact = be.alloc(n_blks * 2, BufferUsage::Readback).unwrap();

                let mut push = [0u8; 20];
                push[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
                push[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
                push[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
                push[12..16].copy_from_slice(&ntile.to_ne_bytes());
                push[16..20].copy_from_slice(&(nh as u32).to_ne_bytes());

                if with_sinks {
                    dispatch_shape(
                        be,
                        "attn_combine_q8_sinks",
                        crate::kernels::attn_combine_q8_sinks_spv(),
                        Shape::Params(params),
                        &[
                            pm.as_ref(),
                            pl.as_ref(),
                            pacc.as_ref(),
                            sinks.as_ref(),
                            o.as_ref(),
                            qa.as_ref(),
                            dact.as_ref(),
                            sact.as_ref(),
                        ],
                        &push[..20],
                        [nh as u32 * ntile, 1, 1],
                    );
                } else {
                    dispatch_shape(
                        be,
                        "attn_combine_q8",
                        crate::kernels::attn_combine_q8_spv(),
                        Shape::Params(params),
                        &[
                            pm.as_ref(),
                            pl.as_ref(),
                            pacc.as_ref(),
                            o.as_ref(),
                            qa.as_ref(),
                            dact.as_ref(),
                            sact.as_ref(),
                        ],
                        &push[..16],
                        [nh as u32 * ntile, 1, 1],
                    );
                }
                (
                    down_f32(be, o.as_ref(), n_elems),
                    down_bytes(be, qa.as_ref(), n_elems),
                    down_bytes(be, dact.as_ref(), n_blks * 2),
                    down_bytes(be, sact.as_ref(), n_blks * 2),
                )
            };

            let (o32, qa32, d32, s32) = run(&be32, p32);
            let (oe32, qae32, de32, se32) = run(&be64, p32);
            let (o64, qa64, d64, s64) = run(&be64, p64);

            let tag = format!("attn_combine_q8 hd={hd} ntile={ntile} sinks={with_sinks}");
            assert_bit_identical(&format!("{tag} o 32 nat vs emu"), &o32, &oe32);
            assert_eq!(qa32, qae32, "{tag} qa 32 nat vs emu");
            assert_eq!(d32, de32, "{tag} dact 32 nat vs emu");
            assert_eq!(s32, se32, "{tag} sact 32 nat vs emu");

            assert_bit_identical(&format!("{tag} o 64 vs 32"), &o64, &o32);
            assert_eq!(qa64, qa32, "{tag} qa 64 vs 32");
            assert_eq!(d64, d32, "{tag} dact 64 vs 32");
            assert_eq!(s64, s32, "{tag} sact 64 vs 32");
        }
        println!("attn_combine_q8_is_bit_identical_at_32_and_native_64: 4 cases verified");
    }
}
