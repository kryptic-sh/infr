//! The specialization constants of `shaders/params.glsl`: what the built modules declare against
//! what the host supplies, the pin each [`Shape`] makes, and, on a device, that a specialized
//! pipeline really runs that width.
// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its skip notices as test output.
#[cfg(test)]
pub mod tests {
    use crate::VulkanBackend;
    use crate::ops::{SubgroupPin, WAVE64_SPEC_ID};
    use crate::spec::{
        EMULATED_WIDTH, KernelParams, ROWS_SPEC_ID, SG_SPEC_ID, Shape, WARPS_SPEC_ID, WG_X_SPEC_ID,
        check_constants_supplied,
    };
    use infr_core::backend::{Backend, BufferUsage};
    use std::collections::BTreeSet;

    const WIDTHS: [u32; 5] = [4, 8, 16, 32, 64];

    /// The shader sources that include `params.glsl` unconditionally (conditional `params.glsl`
    /// builds are listed in `every_params_module_declares_the_constants_the_host_supplies`).
    const PARAMS_SOURCES: [&str; 52] = [
        "act_quant.comp",
        "add_rmsnorm.comp",
        "attn_decode.comp",
        "attn_kv.comp",
        "attn_partial.comp",
        "attn_partial_dsplit.comp",
        "attn_partial_mrows.comp",
        "attn_res.comp",
        "deltanet_decode.comp",
        "deltanet_gates.comp",
        "deltanet_norm.comp",
        "deltanet_scan.comp",
        "deltanet_seq.comp",
        "dg_eb_sample.comp",
        "exl3_mmv.comp",
        "gaussian_topk.comp",
        "index_pool_select.comp",
        "indexer_kv_write.comp",
        "kda_decode.comp",
        "kda_seq.comp",
        "layernorm.comp",
        "lightning_indexer.comp",
        "mamba2.comp",
        "match_magnitude.comp",
        "mla_kv_norm_rope_write.comp",
        "msa_attention.comp",
        "msa_indexer.comp",
        "native_gemv_bf16.comp",
        "native_gemv_bf16_anyk.comp",
        "native_gemv_id.comp",
        "native_gemv_id_multi.comp",
        "native_gemv_id_multi_sg.comp",
        "native_gemv_kq_fma.comp",
        "native_gemv_kq_fma_mrow.comp",
        "native_gemv_kq_warp.comp",
        "native_gemv_kq_warp_mrow.comp",
        "native_gemv_mrow.comp",
        "native_gemv_rm_v2.comp",
        "native_gemv_sg.comp",
        "native_mmv_id_multi.comp",
        "native_mmv_mrow.comp",
        "native_mmv_mw.comp",
        "native_mmv_q2_warp.comp",
        "native_mmv_q2_warp_mrow.comp",
        "ple_gate.comp",
        "quant_f8_row.comp",
        "quant_q8.comp",
        "quant_q8_row.comp",
        "rmsnorm.comp",
        "softmax.comp",
        "spec_probe.comp",
        "store_q8.comp",
    ];

    fn built(stem: &str) -> Vec<u32> {
        let path = format!("{}/{stem}.spv", env!("OUT_DIR"));
        crate::kernels::spv_words(&std::fs::read(&path).expect("read spv"))
    }

    fn params(sg: u32, rows: u32) -> Shape {
        Shape::Params(KernelParams::single(sg, rows))
    }

    fn multi_params(sg: u32, warps: u32) -> Shape {
        Shape::Params(KernelParams::multi(sg, warps))
    }

    /// Every built module that declares a shape constant declares a subset of the host's set
    /// (beside `W64`), and exactly the `params.glsl` builds declare one. A module of the set runs
    /// the workgroup each specialization names (single-subgroup `P_SG` or multi-subgroup
    /// `P_WG_X = P_SG * P_WARPS`).
    #[test]
    fn every_params_module_declares_the_constants_the_host_supplies() {
        let host: BTreeSet<u32> = params(32, 2)
            .known_constants(false)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(
            host,
            [
                WAVE64_SPEC_ID,
                SG_SPEC_ID,
                WG_X_SPEC_ID,
                ROWS_SPEC_ID,
                WARPS_SPEC_ID,
            ]
            .into()
        );
        let mut with_params = Vec::new();
        let mut expected_params = Vec::new();
        for &(stem, args) in crate::precision_table::BUILT_ARGS {
            let src = args
                .last()
                .and_then(|s| s.rsplit(['/', '\\']).next())
                .expect("glslc source arg");
            let is_expected = if src == "native_gemv_rm_v2.comp" {
                args.iter()
                    .any(|&a| a == "-DVARIANT_SG" || a == "-DVARIANT_REG")
            } else if matches!(
                src,
                "attn_combine.comp"
                    | "conv1d_silu.comp"
                    | "conv1d_silu_par.comp"
                    | "deltanet.comp"
                    | "deltanet_chunked.comp"
                    | "deltanet_strided.comp"
                    | "gelu.comp"
                    | "head_gate.comp"
                    | "mul_sigmoid.comp"
                    | "relu_squared.comp"
                    | "silu_mul.comp"
                    | "silu_mul_fused.comp"
                    | "xielu.comp"
            ) {
                args.contains(&"-DQ8")
            } else if src == "hadamard.comp" {
                args.contains(&"-DQ8") || args.contains(&"-DHAD_SHUFFLE")
            } else if src == "mla.comp" {
                args.contains(&"-DMLA_SG")
            } else if src == "qk_norm_rope.comp" {
                args.contains(&"-DQ8_CACHE")
            } else if src == "rope.comp" {
                args.contains(&"-DPOST_L2NORM") || args.contains(&"-DQ8_CACHE")
            } else if src == "store_f16.comp" {
                args.contains(&"-DROW_SCALE") || args.contains(&"-DMAX_ONLY")
            } else {
                PARAMS_SOURCES.contains(&src)
            };
            if is_expected {
                expected_params.push(stem);
            }
            let spv = built(stem);
            let ids = crate::spirv::spec_ids(&spv);
            if !ids.iter().any(|&id| id != WAVE64_SPEC_ID) {
                continue;
            }
            with_params.push(stem);
            assert!(
                ids.is_subset(&host),
                "{stem} declares {ids:?}, but the host supplies {host:?}"
            );
            let multi = ids.contains(&WG_X_SPEC_ID);
            assert!(
                ids.contains(&SG_SPEC_ID) || multi,
                "{stem} declares {ids:?}, without P_SG or P_WG_X"
            );
            for w in WIDTHS {
                if multi {
                    let warps = 64 / w;
                    let constants = multi_params(w, warps).known_constants(false);
                    check_constants_supplied(&spv, &constants).unwrap();
                    assert_eq!(
                        crate::spirv::local_size_with(&spv, &constants),
                        Some([w * warps, 1, 1]),
                        "{stem} at width {w} warps {warps}"
                    );
                } else {
                    let constants = params(w, 4).known_constants(false);
                    check_constants_supplied(&spv, &constants).unwrap();
                    assert_eq!(
                        crate::spirv::local_size_with(&spv, &constants),
                        Some([w, 1, 1]),
                        "{stem} at width {w}"
                    );
                }
            }
        }
        with_params.sort_unstable();
        expected_params.sort_unstable();
        assert_eq!(with_params, expected_params);
    }

    #[test]
    fn a_multi_subgroup_params_kernel_pins_and_computes_full_subgroups() {
        let spv = built("native_mmv_mrow_q4k");
        let ids = crate::spirv::spec_ids(&spv);
        assert!(ids.contains(&WG_X_SPEC_ID), "ids={ids:?}");
        assert!(ids.contains(&WARPS_SPEC_ID), "ids={ids:?}");
        for w in WIDTHS {
            let warps = 64 / w;
            let shape = multi_params(w, warps);
            assert_eq!(
                shape.pin(false, &spv),
                Some(SubgroupPin {
                    size: w,
                    full: true
                }),
                "native width {w} warps {warps}"
            );
            assert_eq!(shape.known_constants(false)[0], (WAVE64_SPEC_ID, 0));
        }
        // Wave64 path: native 64 runs with W64=0, full=true; emulated 32 runs 64 threads with
        // W64=1, full=true (64 % 64 == 0).
        let native64 = multi_params(64, 1);
        assert_eq!(
            native64.pin(true, &spv),
            Some(SubgroupPin {
                size: 64,
                full: true
            })
        );
        assert_eq!(native64.known_constants(true)[0], (WAVE64_SPEC_ID, 0));
        let emu32 = multi_params(EMULATED_WIDTH, 2);
        assert_eq!(
            emu32.pin(true, &spv),
            Some(SubgroupPin {
                size: 64,
                full: true
            })
        );
        assert_eq!(emu32.known_constants(true)[0], (WAVE64_SPEC_ID, 1));
    }

    #[test]
    fn a_module_with_a_constant_left_out_is_refused() {
        let spv = built("spec_probe");
        for left_out in [SG_SPEC_ID, ROWS_SPEC_ID] {
            let constants: Vec<(u32, u32)> = params(32, 2)
                .known_constants(false)
                .into_iter()
                .filter(|&(id, _)| id != left_out)
                .collect();
            let err = check_constants_supplied(&spv, &constants).unwrap_err();
            assert!(err.contains(&left_out.to_string()), "{err}");
        }
    }

    /// A kernel that does not read a parameter does not declare it: the host then supplies only
    /// what is declared. Played by `spec_probe` with `P_ROWS`'s decoration taken out.
    #[test]
    fn a_module_without_rows_is_supplied_without_rows() {
        let spv = built("spec_probe");
        let mut without = spv[..5].to_vec();
        let mut at = 5;
        while at < spv.len() {
            let words = (spv[at] >> 16) as usize;
            // `OpDecorate <target> SpecId 1014`.
            let is_rows = matches!(
                spv[at..at + words],
                [w, _, 1, ROWS_SPEC_ID] if w == (4 << 16 | 71)
            );
            if !is_rows {
                without.extend_from_slice(&spv[at..at + words]);
            }
            at += words;
        }
        assert_eq!(without.len() + 4, spv.len(), "the decoration was found");
        let constants = params(16, 2).constants(false, &without);
        assert_eq!(
            constants.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            [SG_SPEC_ID]
        );
        check_constants_supplied(&without, &constants).unwrap();
        assert_eq!(params(16, 2).constants(false, &spv).len(), 2);
    }

    #[test]
    fn a_params_kernel_pins_the_width_it_is_specialized_to() {
        let spv = built("spec_probe");
        for w in WIDTHS {
            assert_eq!(
                params(w, 2).pin(false, &spv),
                Some(SubgroupPin {
                    size: w,
                    full: true
                }),
                "width {w}"
            );
            assert_eq!(params(w, 2).known_constants(false)[0], (WAVE64_SPEC_ID, 0));
        }
        // The wave64 path: 64 runs natively, `EMULATED_WIDTH` inside a 64-lane wave.
        assert_eq!(
            params(64, 2).pin(true, &spv),
            Some(SubgroupPin {
                size: 64,
                full: true
            })
        );
        assert_eq!(params(64, 2).known_constants(true)[0], (WAVE64_SPEC_ID, 0));
        assert_eq!(
            params(EMULATED_WIDTH, 2).pin(true, &spv),
            Some(SubgroupPin {
                size: 64,
                full: false
            })
        );
        assert_eq!(
            params(EMULATED_WIDTH, 2).known_constants(true)[0],
            (WAVE64_SPEC_ID, 1)
        );
    }

    /// Run `spec_probe` specialized to `sg` and `rows` once and return its five words per
    /// invocation.
    fn probe(be: &VulkanBackend, sg: u32, rows: u32) -> Vec<[u32; 5]> {
        let shape = params(sg, rows);
        let spv =
            crate::kernels::spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/spec_probe.spv")));
        let k = crate::ops::try_make_compute_kernel(
            &be.shared.device,
            be.shared.pipeline_cache,
            "spec_probe",
            &spv,
            1,
            0,
            shape,
            be.shared.push_descriptor.is_some(),
            be.kernel_limits(),
            false,
            be.shared.wave64,
        )
        .expect("build spec_probe");
        let words = sg as usize * 5;
        let dst = be.alloc(words * 4, BufferUsage::Readback).unwrap();
        let vk_bufs = [crate::as_vk_buf(dst.as_ref()).unwrap().buffer];
        let binding = be.eager_bind(&k, &vk_bufs).unwrap();
        let shared = &be.shared;
        // SAFETY: `cmd` is the buffer `one_shot` is recording; `k` is destroyed only after it
        // returns, and `binding` was built for `k`.
        be.one_shot(|cmd| unsafe {
            shared
                .device
                .cmd_bind_pipeline(cmd, ash::vk::PipelineBindPoint::COMPUTE, k.pipeline);
            binding.bind(cmd, k.pipeline_layout);
            shared.device.cmd_dispatch(cmd, 1, 1, 1);
        })
        .unwrap();
        let mut got = vec![0u8; words * 4];
        be.download(dst.as_ref(), &mut got).unwrap();
        // SAFETY: built above on this device; `one_shot` waited for its one submission, and `k` is
        // not used again.
        unsafe { crate::ops::destroy_compute_kernel(&be.shared.device, &k) };
        bytemuck::cast_slice::<u8, [u32; 5]>(&got).to_vec()
    }

    /// A backend with `gemv_sg.width` pinned to `width`, on the wave64 path when `force_wave64`,
    /// or `None` where the device refuses that width or path, which is printed. Any other failure
    /// to open panics.
    pub fn backend_at_width(width: u32, force_wave64: bool) -> Option<VulkanBackend> {
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.vulkan.force_wave64 = force_wave64;
        cfg.kernels
            .vulkan
            .tune
            .pin("gemv_sg.width", &width.to_string());
        match VulkanBackend::new_with(std::sync::Arc::new(cfg)) {
            Ok(be) => Some(be),
            Err(e) => {
                let e = e.to_string();
                assert!(
                    e.contains("lanes") || e.contains("cannot pin a subgroup size of 64"),
                    "width {width} force_wave64={force_wave64}: {e}"
                );
                infr_testkit::note_skip(&format_args!(
                    "width {width} force_wave64={force_wave64}: {e}"
                ));
                None
            }
        }
    }

    /// At every width the device can pin, natively and on the wave64 path, a specialized
    /// pipeline is one subgroup of that many lanes (the whole 64-lane wave's `EMULATED_WIDTH`
    /// invocations under the emulation), with the rows it was given.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn a_specialization_runs_the_width_and_rows_it_names() {
        if infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(
            infr_testkit::env_device_config(),
        )))
        .is_none()
        {
            return;
        }
        let mut ran = Vec::new();
        for force_wave64 in [false, true] {
            for width in WIDTHS {
                let Some(be) = backend_at_width(width, force_wave64) else {
                    continue;
                };
                let wave64 = be.shared.wave64;
                let emulated = wave64 && width == EMULATED_WIDTH;
                let lanes = if emulated { 64 } else { width };
                let got = probe(&be, width, 3);
                for (i, w) in got.iter().enumerate() {
                    let [size, subgroups, wg_x, lane, rows] = *w;
                    assert_eq!(
                        (size, subgroups, wg_x, rows),
                        (lanes, 1, width, 3),
                        "width {width} wave64={wave64}: invocation {i} saw \
                         (lanes, subgroups, local_size_x, rows)"
                    );
                    if !emulated {
                        assert_eq!(lane, i as u32, "width {width}: invocation {i}'s lane");
                    }
                }
                println!("width {width} wave64={wave64}: {lanes}-lane subgroups, 1 per workgroup");
                ran.push((wave64, width));
            }
        }
        assert!(!ran.is_empty(), "no width ran");
    }

    /// Live check that `kernels.vulkan.subgroup_width = Some(64)` (and `force_wave64 = true`)
    /// resolves `sg_pref = 64` and `attn_mrows_subgroup = 64` and runs `spec_probe` natively at
    /// `P_SG = 64` (`W64 = false`) on a wave64-capable GPU (e.g. RX 7900 XTX).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn native_wave64_mode_runs_converted_kernels_at_64_lanes() {
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.vulkan.subgroup_width = Some(64);
        let Some(be) =
            infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
        else {
            return;
        };
        assert!(be.shared.wave64, "subgroup_width=64 engages wave64 mode");
        assert_eq!(be.caps().sg_pref, 64, "sg_pref defaults to native 64");
        assert_eq!(
            be.tuning().gemv_sg_width,
            64,
            "gemv_sg.width defaults to native 64"
        );
        assert_eq!(
            be.tuning().attn_mrows_subgroup,
            64,
            "attn_mrows.subgroup defaults to native 64"
        );
        let got = probe(&be, 64, 2);
        assert_eq!(got.len(), 64);
        for (i, w) in got.iter().enumerate() {
            let [size, subgroups, wg_x, lane, rows] = *w;
            assert_eq!(
                (size, subgroups, wg_x, lane, rows),
                (64, 1, 64, i as u32, 2),
                "invocation {i} must see native 64-lane subgroup"
            );
        }
    }
}
