//! What `infr serve` does with an embedding-only model on Vulkan: a 2-slot engine, both slots
//! embedding at once, each vector held to the CPU reference.

use infr_llama::SeamModel;
use infr_llama::parallel::ParallelSeam;
use infr_testkit::gguf::{SyntheticModel, TempGguf};

/// Start a 2-slot engine over `spec` and embed on both slots, first one after the other and then
/// from two threads, checking every vector against the CPU backend. The tolerances are the ones
/// the single-session Vulkan-against-CPU tests use: wider for quantized weights, whose Vulkan
/// products take int8 activations.
pub fn two_slots_embed_like_the_cpu(tag: &str, spec: &SyntheticModel, quant: bool) {
    let tmp = TempGguf::write(tag, spec);
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels.cpu.reference = !quant;
    let cfg = std::sync::Arc::new(cfg);
    let load = || SeamModel::load_with(tmp.path(), None, cfg.clone()).expect("load");
    let reference = load();
    let prompts: [&[u32]; 2] = [&[3, 7, 11, 19, 23, 5], &[2, 9, 4, 31]];
    let want = prompts.map(|p| reference.embed_ids(p).expect("cpu embed"));

    let engine = ParallelSeam::new(load(), 2, None).expect("2-slot engine");
    assert_eq!(engine.n_slots(), 2, "{tag}");
    let embed = |i: usize| {
        let req = engine.request_ctx(Default::default());
        let got = engine.embed_ids(prompts[i], &req).expect("engine embed");
        assert_eq!(got.len(), want[i].len(), "{tag}: length");
        let err = got
            .iter()
            .zip(&want[i])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, infr_testkit::nan_max);
        let dot: f64 = got
            .iter()
            .zip(&want[i])
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let (max_err, min_dot) = if quant {
            (2.5e-2, 0.998)
        } else {
            (5e-4, 0.999_99)
        };
        assert!(
            err < max_err && dot > min_dot,
            "{tag} prompt {i}: diverges from cpu (max_abs_diff={err:e}, cosine={dot})"
        );
    };
    embed(0);
    embed(1);
    std::thread::scope(|s| {
        for i in 0..2 {
            let embed = &embed;
            s.spawn(move || {
                for _ in 0..8 {
                    embed(i);
                }
            });
        }
    });
}
