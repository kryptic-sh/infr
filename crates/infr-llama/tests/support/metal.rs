//! Metal against the CPU reference: a measurement. The tolerance table has no Metal rows, so
//! nothing here is held to a bound.

use super::forced;
use super::forced::step::left_to_the_run_step;
use infr_llama::EngineConfig;
use infr_llama::seam::{ForcedLogits, ForcedOn};
use infr_llama::tolerance::gate::kv_types;

/// The largest KL and largest mean KL of `test` from `reference` over the prefill and the decode
/// rows; the first rows are left out.
fn worst_kl(reference: &ForcedLogits, test: &ForcedLogits) -> (f64, f64) {
    let s = forced::score(reference, test, 0.0, 0.0);
    let (p, d) = (&s.prefill.kl, &s.decode.kl);
    (p.worst.value.max(d.worst.value), p.mean().max(d.mean()))
}

/// Whether a Metal run's attention read a `q8_0` KV cache; every kernel that does has `q8kv` in its
/// name.
fn reads_a_q8_cache(run: &ForcedLogits) -> bool {
    run.kernels.iter().any(|k| k.contains("q8kv"))
}

/// Metal with an f16 and with a `q8_0` KV cache against the CPU reference with the same cache, on
/// the models named in `INFR_TOL_MODELS` (keys of [`forced::MODELS`] and the synthetic models),
/// printed as `measure_gpu_tolerance` prints Vulkan's, with the kernels each run dispatched.
/// `INFR_TOL_DEPTH` scores the tail of a prompt of that many tokens instead, once the host has the
/// memory for it. A model whose cache rows do not fit `q8_0`'s blocks keeps an f16 cache on both
/// sides, so its `q8_0` line is skipped.
#[test]
#[ignore = "measurement: needs cached models and a Metal GPU"]
fn measure_metal_tolerance() {
    if left_to_the_run_step() {
        return;
    }
    let named = std::env::var_os("INFR_TOL_MODELS");
    let Some(keys) = infr_testkit::named_for_measurement("INFR_TOL_MODELS", named) else {
        return;
    };
    let depth = forced::parse_tol_depth(forced::env_tol_depth_raw().as_deref())
        .unwrap_or_else(|e| panic!("{e}"));
    for key in keys.split(',') {
        let opened = match depth {
            Some(d) => forced::open_deep_case(key, d),
            None => forced::open_case(key),
        };
        let Some(case) = forced::required_case(opened, key) else {
            continue;
        };
        // Metal's memory is the host's.
        if depth.is_some() && !forced::deep_host_fits(key, &case, true) {
            continue;
        }
        let ref_case = forced::reference_case(&case);
        let reference = forced::reference_with_cache(&ref_case, forced::ref_cache());
        for (i, r) in reference.runs.iter().enumerate() {
            let head = case.head(&case.prompts[i]);
            // `r` has an f16 cache: `reference_case` takes the shipped defaults, not the
            // environment's KV formats.
            for (name, kv, reference_kv) in [
                ("metal", "f16", None),
                ("metal-kv-q8", "q8_0", Some(("q8_0", "q8_0"))),
            ] {
                let edit = |c: &mut EngineConfig| kv_types(c, kv, kv);
                let m = forced::forced_with(&case.model, ForcedOn::Metal, edit, head, r);
                assert!(
                    !m.kernels.is_empty(),
                    "{key} {name}: the run names no kernel"
                );
                let tag = format!("model={key} prompt={i} len={}", case.prompts[i].len());
                if reference_kv.is_some() && !reads_a_q8_cache(&m) {
                    infr_testkit::note_skip(&format_args!(
                        "{tag} pair={name}: the run kept an f16 KV cache"
                    ));
                    continue;
                }
                let (same_kv, ..) = forced::measure_kv_reference(&reference, r, reference_kv);
                let score = forced::score(same_kv.as_ref().unwrap_or(r), &m, 0.0, 0.0);
                println!(
                    "{}",
                    forced::line(&format!("{tag} pair={name}-ref"), &score)
                );
                println!("KERNELS {tag} pair={name} {:?}", m.kernels);
            }
        }
    }
}

/// One scaled weight tensor must move Metal's distance from the CPU reference far above what the
/// unmodified model shows, or the measurement could not tell a wrong kernel from a right one.
#[test]
#[ignore = "requires a Metal GPU"]
fn a_scaled_weight_moves_metal_away_from_the_reference() {
    if left_to_the_run_step() {
        return;
    }
    const TENSOR: &str = "blk.1.ffn_down.weight";
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let scaled =
        forced::open_case_scaled("synthetic-f32", Some((TENSOR, 1.02))).expect("synthetic model");
    let reference = forced::reference(&clean);
    let r = &reference.runs[0];
    // The reference's KV format, named so that no other default can part the two.
    let f16 = |c: &mut EngineConfig| kv_types(c, "f16", "f16");
    let on_metal = |case: &forced::Case| forced::forced(&case.model, ForcedOn::Metal, f16, r);
    let right = on_metal(&clean);
    assert!(!right.kernels.is_empty(), "the run names no kernel");
    let (right, wrong) = (worst_kl(r, &right), worst_kl(r, &on_metal(&scaled)));
    assert!(
        wrong.0 > 100.0 * right.0 && wrong.1 > 100.0 * right.1,
        "KL max and mean: {right:?} clean, {wrong:?} with {TENSOR} scaled"
    );
}
