//! Each `gemv.variant` build of the one-row decode GEMV (`native_gemv_rm_v2.comp`) against the
//! tree kernel (`Recorder::linear_native_at`) on the same device, weights and activation: the
//! plain build through `Recorder::linear_native_rm_v2_at`, and the fused-residual build through
//! `Recorder::linear_add_native_at` on a backend whose `gemv.variant` names it.
//!
//! The variants reassociate the K sum, so the bound is a small multiple of f32 rounding over the
//! output's magnitude, not bit identity. `in_f` gives every lane of the widest variant's
//! workgroup a sub-block of its own, so a reduction that drops some lanes' partials lands at the
//! size of the output itself. Every output starts as NaN and must come back finite.
// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its skip notices as test output.
#[cfg(test)]
mod tests {
    use crate::VulkanBackend;
    use crate::kernels::{GEMV_RM_V2_VARIANTS, native_rm_v2_streamed_build_spv};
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
    fn synth_weights(dt: DType, seed: u32) -> Vec<u8> {
        let (blk_elems, blk_bytes) = infr_gguf::block_layout(dt);
        let n = IN_F * OUT_F / blk_elems * blk_bytes;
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

                let wb = synth_weights(dt, 7);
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
}
