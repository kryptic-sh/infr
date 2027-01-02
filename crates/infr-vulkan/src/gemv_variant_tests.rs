//! Each `gemv.variant` build of the one-row decode GEMV (`native_gemv_rm_v2.comp`) against the
//! tree kernel (`Recorder::linear_native_at`) on the same device, weights and activation: the
//! plain build through `Recorder::linear_native_rm_v2_at`, and the fused-residual build through
//! `Recorder::linear_add_native_at` on a backend whose `gemv.variant` names it.
//!
//! The variants reassociate the K sum, so the bound is a small multiple of f32 rounding over the
//! output's magnitude, not bit identity. `in_f` gives every lane of the widest variant's
//! workgroup a sub-block of its own, so a reduction that drops some lanes' partials lands at the
//! size of the output itself. Every output starts as NaN and must come back finite.
//!
//! The `reg` build's two workgroup layouts (`gemv.reg_single_max_in_f`) are checked here too.
// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its skip notices as test output.
#[cfg(test)]
mod tests {
    use crate::VulkanBackend;
    use crate::kernels::{
        GEMV_RM_V2_SUBBLOCK_WEIGHTS, GEMV_RM_V2_VARIANTS, native_rm_v2_streamed_build_spv,
    };
    use crate::spec::KernelParams;
    use infr_core::DType;
    use infr_core::backend::{Backend, BufferUsage};
    use infr_testkit::nan_max;

    /// The widest variant's workgroup (`VARIANT_WG128`'s `THREADS`).
    const MAX_THREADS: usize = 128;
    /// One 32-element sub-block per lane of the widest workgroup: the kernels stride lanes over
    /// sub-blocks, so every lane carries a nonzero partial.
    const IN_F: usize = 32 * MAX_THREADS;
    /// Several workgroups' worth of output rows (each workgroup writes two).
    const OUT_F: usize = 64;
    /// Largest `|got - tree| / max|tree|`.
    const TOL: f32 = 1e-4;

    /// Weight blocks of random bits with every f16 super-scale (and Q4_K's min scale) set to
    /// 2^-8, so the weights are finite and of one magnitude.
    fn synth_weights(dt: DType, in_f: usize, seed: u32) -> Vec<u8> {
        let (blk_elems, blk_bytes) = infr_gguf::block_layout(dt);
        let n = in_f * OUT_F / blk_elems * blk_bytes;
        let mut w: Vec<u8> = (0..n as u32)
            .map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 24) as u8)
            .collect();
        for blk in w.chunks_exact_mut(blk_bytes) {
            match dt {
                DType::Q4K => {
                    blk[0..2].copy_from_slice(&[0x00, 0x1C]);
                    blk[2..4].copy_from_slice(&[0x00, 0x1C]);
                }
                DType::Q6K => blk[208..210].copy_from_slice(&[0x00, 0x1C]),
                _ => panic!("no synthetic weights for {dt:?}"),
            }
        }
        w
    }

    /// Max `|got - want| / max|want|` (NaN if either holds one).
    fn scaled_err(want: &[f32], got: &[f32]) -> f32 {
        let scale = want.iter().fold(0f32, |m, a| nan_max(m, a.abs()));
        want.iter()
            .zip(got)
            .fold(0f32, |m, (a, b)| nan_max(m, (a - b).abs() / scale))
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn gemv_variants_match_tree() {
        let mut cases = 0;
        for &variant in GEMV_RM_V2_VARIANTS {
            let mut cfg = infr_testkit::env_device_config();
            // The fused-residual dispatcher tries SG and RM around the variant; pin both off so
            // the variant build is the only route.
            for (key, value) in [
                ("gemv.variant", variant),
                ("gemv_sg.enabled", "false"),
                ("gemv_rm.enabled", "false"),
            ] {
                cfg.kernels.vulkan.tune.pin(key, value);
            }
            let Some(be) =
                infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
            else {
                return;
            };
            let mut variant_cases = 0;
            for dt in [DType::Q4K, DType::Q6K] {
                let Some((plain, _)) = native_rm_v2_streamed_build_spv(variant, dt, false) else {
                    continue;
                };
                let (res, _) = native_rm_v2_streamed_build_spv(variant, dt, true)
                    .unwrap_or_else(|| panic!("{variant} {dt:?}: no fused-residual build"));
                let name = format!("gemv.variant={variant} {dt:?}");

                let wb = synth_weights(dt, IN_F, 7);
                let w = be.alloc(wb.len(), BufferUsage::Weights).unwrap();
                be.upload(w.as_ref(), &wb).unwrap();
                let addr = w.device_addr().expect("weight device address");
                let xs: Vec<f32> = (0..IN_F).map(|i| (i as f32 * 0.37).sin()).collect();
                let rs: Vec<f32> = (0..OUT_F).map(|o| (o as f32 * 0.11).cos()).collect();
                let upload = |v: &[f32]| {
                    let b = be.alloc(v.len() * 4, BufferUsage::Activations).unwrap();
                    be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
                    b
                };
                let (x, r) = (upload(&xs), upload(&rs));
                let nan = vec![f32::NAN; OUT_F];
                let [y_tree, y_plain, y_res] = [(); 3].map(|_| upload(&nan));

                let before = be.built_kernel_names();
                let rec = be.recorder().unwrap();
                rec.linear_native_at(dt, addr, 0, x.as_ref(), y_tree.as_ref(), 1, IN_F, OUT_F);
                rec.linear_native_rm_v2_at(
                    variant,
                    dt,
                    addr,
                    0,
                    x.as_ref(),
                    y_plain.as_ref(),
                    IN_F,
                    OUT_F,
                );
                rec.linear_add_native_at(
                    dt,
                    addr,
                    x.as_ref(),
                    r.as_ref(),
                    y_res.as_ref(),
                    1,
                    IN_F,
                    OUT_F,
                );
                rec.finish().unwrap();
                let built: Vec<_> = be
                    .built_kernel_names()
                    .into_iter()
                    .filter(|n| !before.contains(n))
                    .collect();
                for want in [plain, res] {
                    assert!(
                        built.contains(&want),
                        "{name}: `{want}` was not built ({built:?})"
                    );
                }

                let read = |b: &dyn infr_core::backend::Buffer| {
                    let mut out = vec![0u8; OUT_F * 4];
                    be.download(b, &mut out).unwrap();
                    bytemuck::cast_slice::<u8, f32>(&out).to_vec()
                };
                let (tree, got_plain, got_res) = (
                    read(y_tree.as_ref()),
                    read(y_plain.as_ref()),
                    read(y_res.as_ref()),
                );
                for (leg, v) in [("tree", &tree), (plain, &got_plain), (res, &got_res)] {
                    assert!(
                        v.iter().all(|a| a.is_finite()),
                        "{name}: `{leg}` left outputs unwritten or non-finite: {v:?}"
                    );
                }
                let want_res: Vec<f32> = tree.iter().zip(&rs).map(|(a, b)| a + b).collect();
                // Both builds are scored before either is asserted, so a failure names every
                // build it reaches.
                let off: Vec<String> = [(plain, &tree, &got_plain), (res, &want_res, &got_res)]
                    .into_iter()
                    .filter_map(|(leg, want, got)| {
                        let err = scaled_err(want, got);
                        println!("{name} {leg}: err {err:.1e}");
                        (err.is_nan() || err > TOL)
                            .then(|| format!("`{leg}` is {err:.1e} of max|tree| off"))
                    })
                    .collect();
                assert!(off.is_empty(), "{name}, past {TOL:.0e}: {}", off.join("; "));
                variant_cases += 1;
            }
            assert!(
                variant_cases > 0,
                "gemv.variant={variant}: no dtype has a build"
            );
            cases += variant_cases;
        }
        assert!(cases > 0);
    }

    /// The subgroup widths a device may report in its range.
    const WIDTHS: [u32; 5] = [4, 8, 16, 32, 64];

    /// A backend with the `reg` build as the only one-row route, its one-subgroup layout up to
    /// `single_max_in_f` (`None`: left at the default) and `device.sg_pref` pinned to `lanes`
    /// (`None`: the device's own).
    fn reg_backend(single_max_in_f: Option<&str>, lanes: Option<u32>) -> Option<VulkanBackend> {
        reg_backend_on(infr_testkit::env_device_config(), single_max_in_f, lanes)
    }

    /// [`reg_backend`] over `cfg`, for a device mode the configuration asks for.
    fn reg_backend_on(
        mut cfg: infr_core::config::Config,
        single_max_in_f: Option<&str>,
        lanes: Option<u32>,
    ) -> Option<VulkanBackend> {
        for (key, value) in [
            ("gemv.variant", "reg"),
            ("gemv_sg.enabled", "false"),
            ("gemv_rm.enabled", "false"),
        ] {
            cfg.kernels.vulkan.tune.pin(key, value);
        }
        if let Some(value) = single_max_in_f {
            cfg.kernels
                .vulkan
                .tune
                .pin("gemv.reg_single_max_in_f", value);
        }
        if let Some(lanes) = lanes {
            cfg.kernels
                .vulkan
                .tune
                .pin("device.sg_pref", &lanes.to_string());
        }
        let be =
            infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))?;
        if let Some(lanes) = lanes {
            assert_eq!(be.caps().sg_pref, lanes, "device.sg_pref was not taken");
        }
        Some(be)
    }

    /// Of [`WIDTHS`], those the device reports it can pin; the others are printed as skipped.
    fn pinnable_widths() -> Vec<u32> {
        let Some(be) = reg_backend(None, None) else {
            return Vec::new();
        };
        let (min, max) = (be.caps().subgroup_min, be.caps().subgroup_max);
        let (can, cannot): (Vec<u32>, Vec<u32>) =
            WIDTHS.iter().partition(|&&w| min <= w && w <= max);
        println!("subgroup widths {can:?}; skipped, outside [{min}, {max}]: {cannot:?}");
        assert!(!can.is_empty(), "no width in [{min}, {max}]");
        can
    }

    /// `x·Wᵀ` through the `reg` build and, with `r` added, through its residual build.
    fn run_reg(be: &VulkanBackend, wb: &[u8], x: &[f32], r: &[f32]) -> [Vec<f32>; 2] {
        let in_f = x.len();
        let w = be.alloc(wb.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), wb).unwrap();
        let addr = w.device_addr().expect("weight device address");
        let upload = |v: &[f32]| {
            let b = be.alloc(v.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
            b
        };
        let (x, r) = (upload(x), upload(r));
        let nan = vec![f32::NAN; OUT_F];
        let [y_plain, y_res] = [(); 2].map(|_| upload(&nan));
        let rec = be.recorder().unwrap();
        rec.linear_native_rm_v2_at(
            "reg",
            DType::Q4K,
            addr,
            0,
            x.as_ref(),
            y_plain.as_ref(),
            in_f,
            OUT_F,
        );
        rec.linear_add_native_at(
            DType::Q4K,
            addr,
            x.as_ref(),
            r.as_ref(),
            y_res.as_ref(),
            1,
            in_f,
            OUT_F,
        );
        rec.finish().unwrap();
        [y_plain, y_res].map(|b| {
            let mut out = vec![0u8; OUT_F * 4];
            be.download(b.as_ref(), &mut out).unwrap();
            bytemuck::cast_slice::<u8, f32>(&out).to_vec()
        })
    }

    /// Activations and residual whose products and sums round.
    fn rounding_inputs(in_f: usize) -> (Vec<f32>, Vec<f32>) {
        (
            (0..in_f).map(|i| (i as f32 * 0.37).sin()).collect(),
            (0..OUT_F).map(|o| (o as f32 * 0.11).cos()).collect(),
        )
    }

    /// The parameters of every `reg` pipeline built so far, plain then residual.
    fn reg_params(be: &VulkanBackend) -> [Vec<KernelParams>; 2] {
        [false, true].map(|res| {
            let (name, _) = native_rm_v2_streamed_build_spv("reg", DType::Q4K, res).unwrap();
            be.built_kernel_params(name)
        })
    }

    /// The pipelines a row of `in_f` weights takes on `be`, which has built none yet, are one
    /// subgroup a workgroup if `single` and 64 invocations if not, plain and residual.
    fn assert_layout(be: &VulkanBackend, in_f: usize, single: bool, what: &str) {
        let sg = be.caps().sg_pref;
        let limits = be.kernel_limits();
        let (x, r) = rounding_inputs(in_f);
        run_reg(be, &synth_weights(DType::Q4K, in_f, 7), &x, &r);
        let mut warps = (64 / sg).max(1);
        if limits.workgroup_subgroups > 0 {
            warps = warps.min(limits.workgroup_subgroups);
        }
        let want = KernelParams::multi(sg, if single { 1 } else { warps });
        let got = reg_params(be);
        println!("{what}, in_f {in_f}: {got:?}");
        assert_eq!(got, [vec![want], vec![want]], "{what}, in_f {in_f}");
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn a_row_up_to_the_tuned_width_takes_one_subgroup() {
        for (single_max_in_f, in_f, single) in [
            ("0", 256, false),
            ("1024", 1024, true),
            ("1024", 1280, false),
            ("max", 5376, true),
        ] {
            let Some(be) = reg_backend(Some(single_max_in_f), None) else {
                return;
            };
            let what = format!("gemv.reg_single_max_in_f={single_max_in_f}");
            assert_layout(&be, in_f, single, &what);
        }
        // Left at the default, the boundary is a sub-block for every lane of the width the
        // kernel is dispatched with.
        for lanes in pinnable_widths() {
            let covered = (lanes * GEMV_RM_V2_SUBBLOCK_WEIGHTS) as usize;
            for (in_f, single) in [(covered, true), (covered + 256, false)] {
                let Some(be) = reg_backend(None, Some(lanes)) else {
                    return;
                };
                assert_layout(&be, in_f, single, &format!("default at {lanes} lanes"));
            }
        }
        // A forced wave64 device dispatches 64 lanes with nothing pinned by a tuning setting.
        if pinnable_widths().contains(&64) {
            let covered = (64 * GEMV_RM_V2_SUBBLOCK_WEIGHTS) as usize;
            for in_f in [covered, covered + 256] {
                let mut cfg = infr_testkit::env_device_config();
                cfg.kernels.vulkan.force_wave64 = true;
                let Some(be) = reg_backend_on(cfg, None, None) else {
                    return;
                };
                assert_eq!(be.caps().sg_pref, 64);
                // At 64 lanes the wider layout is one subgroup too.
                assert_layout(&be, in_f, true, "default under force_wave64");
            }
        }
    }

    /// At every width the device can pin, up to the covered row. At 64 lanes both layouts are
    /// the same one subgroup, so the comparison cannot tell them apart there.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn one_subgroup_gives_the_same_bits_where_it_covers_the_row() {
        let sub_block = GEMV_RM_V2_SUBBLOCK_WEIGHTS as usize;
        for lanes in pinnable_widths() {
            let (Some(shared), Some(single)) = (
                reg_backend(Some("0"), Some(lanes)),
                reg_backend(Some("max"), Some(lanes)),
            ) else {
                return;
            };
            let covered = lanes as usize * sub_block;
            for in_f in [sub_block, covered - sub_block, covered] {
                let wb = synth_weights(DType::Q4K, in_f, 7);
                let (xs, rs) = rounding_inputs(in_f);
                let zeros = vec![0.0; in_f];
                let rz = vec![-0.0; OUT_F];
                for (what, x, r) in [("rounding", &xs, &rs), ("zero row", &zeros, &rz)] {
                    let bits =
                        |v: [Vec<f32>; 2]| v.map(|y| y.iter().map(|a| a.to_bits()).collect());
                    let want: [Vec<u32>; 2] = bits(run_reg(&shared, &wb, x, r));
                    let got: [Vec<u32>; 2] = bits(run_reg(&single, &wb, x, r));
                    assert_eq!(got, want, "{lanes} lanes, in_f {in_f}, {what}");
                }
            }
            println!("{lanes} lanes: same bits up to in_f {covered}");
        }
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn one_subgroup_matches_a_host_reference_at_any_width() {
        let Some(be) = reg_backend(Some("max"), None) else {
            return;
        };
        let mut off = Vec::new();
        for in_f in [1024, 1280, 2048, 3072, 5376] {
            let wb = synth_weights(DType::Q4K, in_f, 7);
            let w = infr_gguf::dequant::dequant_block(DType::Q4K, &wb).unwrap();
            let (xs, rs) = rounding_inputs(in_f);
            let want: Vec<f32> = w
                .chunks_exact(in_f)
                .map(|row| {
                    row.iter()
                        .zip(&xs)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>() as f32
                })
                .collect();
            assert_eq!(want.len(), OUT_F);
            let want_res: Vec<f32> = want.iter().zip(&rs).map(|(a, b)| a + b).collect();
            let [plain, res] = run_reg(&be, &wb, &xs, &rs);
            for (leg, want, got) in [("plain", &want, &plain), ("res", &want_res, &res)] {
                let err = scaled_err(want, got);
                println!("one subgroup, in_f {in_f} {leg}: err {err:.1e}");
                if err.is_nan() || err > TOL {
                    off.push(format!("in_f {in_f} {leg}: {err:.1e}"));
                }
            }
        }
        assert!(off.is_empty(), "past {TOL:.0e}: {}", off.join("; "));
    }
}
