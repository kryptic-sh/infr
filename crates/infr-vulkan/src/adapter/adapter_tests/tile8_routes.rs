//! The 8x8x16 cooperative-matrix tile and the quantized `Linear`: every place that picks a route
//! asks `gemm.cm8`, not only whether the device was given the tile, which another parameter with
//! `_cm8` builds may have asked for.

use super::act_arena::cpu_q8_env;
use super::gemm_dispatch::{q4k_linear_case, worst_of_rms};
use super::*;

const M: usize = 130;
const IN_F: usize = 256;
const OUT_F: usize = 256;

/// A Q4_K prefill `Linear`, with a residual `Add` after it when `add`; the input, weight,
/// residual and output ids.
fn q4k_graph(add: bool) -> (Graph, TensorId, TensorId, TensorId, TensorId) {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![M, IN_F], DType::F32));
    let w = g.weight(TensorDesc::new(vec![OUT_F, IN_F], DType::Q4K));
    let res = g.input(TensorDesc::new(vec![M, OUT_F], DType::F32));
    let out = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));
    let mid = if add {
        g.internal(TensorDesc::new(vec![M, OUT_F], DType::F32))
    } else {
        out
    };
    g.push(Op::Linear {
        x,
        weight: w,
        dst: mid,
        m: M as u32,
        in_f: IN_F as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    if add {
        g.push(Op::Add {
            a: res,
            b: mid,
            dst: out,
            n: (M * OUT_F) as u32,
        });
    }
    (g, x, w, res, out)
}

/// The predicate all four routes share, the activation memo prediction and the arena's scratch
/// plan: with the tile there and `gemm.cm8` off they answer as on a device without the tile.
#[test]
fn the_8x8_tile_without_gemm_cm8_leaves_every_quantized_route_alone() {
    let vk = infr_core::config::VulkanCfg::default();
    let (g, ..) = q4k_graph(false);
    let routes = |tile: Option<(u32, u32, u32)>, gemm_cm8: bool| {
        let caps = infr_core::Capabilities {
            coopmat_f16: tile,
            ..nc_caps(true)
        };
        let tuning = crate::tuning::Tuning {
            gemm_cm8,
            gemm_mmq: true,
            gemm_mmq_fallback: true,
            gemm_quant_coopmat: true,
            ..Default::default()
        };
        let consumer = linear_q8_consumer_for(
            &caps,
            &vk,
            &tuning,
            Recorder::MAX_GROUP_COUNT_X,
            false,
            false,
            &g,
            DType::Q4K,
            true,
            M,
            IN_F,
            OUT_F,
            0,
            false,
        );
        let plan = arena_scratch::collect_extra_scratch_with(
            cpu_q8_env(&caps, &vk, &tuning),
            &g,
            &exl3_linear::Exl3Folds::plan(
                &g,
                tuning.exl3_mmv_fuse_had,
                vk.fuse_add,
                &HashMap::new(),
            ),
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &std::collections::HashSet::new(),
            false,
            |_| false,
            |_| false,
        );
        let mut scratch: Vec<_> = plan.planned.into_keys().collect();
        scratch.sort_unstable();
        (
            cm8_gemm_ok(&caps, &tuning, &None, DType::Q4K, true, true, IN_F, OUT_F),
            consumer,
            scratch,
        )
    };
    let tile = Some(infr_core::COOPMAT_TILE_8);
    let (ok, consumer, scratch) = routes(None, false);
    assert!(!ok && consumer.is_some() && !scratch.is_empty());
    let (tile_ok, tile_consumer, tile_scratch) = routes(tile, false);
    assert!(!tile_ok);
    assert_eq!(tile_consumer, consumer);
    assert_eq!(tile_scratch, scratch);
    // Under `gemm.cm8` each of the three moves, so none of the above holds by accident.
    let (cm8_ok, cm8_consumer, cm8_scratch) = routes(tile, true);
    assert!(cm8_ok);
    assert_eq!(cm8_consumer, None);
    assert_ne!(cm8_scratch, scratch);
    // The parameter alone, without the tile, moves nothing either.
    assert!(!routes(None, true).0);
}

/// The two dispatching routes, a `Linear` and its fused residual `Add`, on a device that was given
/// the 8x8x16 tile: with `gemm.cm8` off neither builds a `_cm8` GEMM, with it on both do.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_quantized_linear_takes_the_cm8_gemm_only_under_gemm_cm8() {
    const NAME: &str = "a_quantized_linear_takes_the_cm8_gemm_only_under_gemm_cm8";
    let (x, w, plain) = q4k_linear_case(M, IN_F, OUT_F);
    let res: Vec<f32> = (0..M * OUT_F).map(|i| (i % 7) as f32 * 0.25).collect();
    for add in [false, true] {
        for on in [true, false] {
            let mut cfg = crate::test_config();
            cfg.kernels.vulkan.tune.pin("gemm.cm8", "true");
            let made = VulkanBackend::new_with(std::sync::Arc::new(cfg));
            let Some(mut be_) = infr_testkit::gpu_or_skip_noted(made) else {
                return;
            };
            if !be_.caps().f16_coopmat_8x8() {
                infr_testkit::not_exercised(NAME, "no usable 8x8x16 f16 cooperative matrix");
                return;
            }
            // What another parameter leaves behind: the device with the tile, `gemm.cm8` off.
            std::sync::Arc::get_mut(&mut be_.shared)
                .expect("a new backend is the only owner")
                .tuning
                .gemm_cm8 = on;
            let (g, xi, wi, ri, out) = q4k_graph(add);
            let mut bound = vec![(xi, infr_testkit::f32_bytes(&x)), (wi, w.clone())];
            let mut want = plain.clone();
            if add {
                bound.push((ri, infr_testkit::f32_bytes(&res)));
                want.iter_mut().zip(&res).for_each(|(v, r)| *v += r);
            }
            let got = infr_testkit::run_graph(&be_, &g, &bound, out, M * OUT_F);
            let built = be_.built_kernel_names();
            let what = format!("add={add} gemm.cm8={on}: {built:?}");
            assert_eq!(built.iter().any(|k| k.contains("_cm8")), on, "{what}");
            let off = worst_of_rms(&got, &want);
            assert!(off < 2e-2, "{what}: {off:.2e} of the output RMS off");
        }
    }
}
