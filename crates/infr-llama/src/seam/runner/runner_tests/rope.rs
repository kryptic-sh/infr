//! RoPE: frequency factors, YaRN and the angle limit.
use super::harness::{
    Q35_NE, Q35_VOCAB, bits, fresh_logits, llama_gguf, open_synthetic, q35_values,
};
use super::{Config, EngineConfig, Gguf};
use crate::seam::TokenEmbd;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

/// Llama 3.1's `rope_scaling.factor` — the divisor its converter gives the low-frequency pairs.
const LLAMA31_ROPE_FACTOR: f32 = 8.0;

/// One factor per rope pair of `llama_gguf`'s head: the high-frequency half unscaled, the
/// low-frequency half at [`LLAMA31_ROPE_FACTOR`] — llama3's profile in miniature.
fn llama3_style_rope_freqs() -> Vec<f32> {
    let pairs = Q35_NE / 4;
    (0..pairs)
        .map(|p| {
            if p < pairs / 2 {
                1.0
            } else {
                LLAMA31_ROPE_FACTOR
            }
        })
        .collect()
}

/// llama and llama4 divide their rope angles by `rope_freqs.weight` (llama.cpp's
/// `get_rope_factors` → `ggml_rope_ext`): a file carrying non-trivial factors must not score
/// like one without them, and all-ones factors must be the identity, bit for bit.
#[test]
fn llama_family_applies_rope_freqs() {
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    let be = infr_cpu::CpuBackend::new();
    let ec = EngineConfig::default();
    for arch in ["llama", "llama4"] {
        let run = |tag: &str, ff: Option<Vec<f32>>| {
            let (g, cfg) = open_synthetic(&format!("{arch}-{tag}"), &llama_gguf(arch, ff));
            assert!(cfg.rope_freq_factors, "{arch} must apply rope_freqs");
            assert!(!cfg.is_nope_layer(0), "{arch}'s only layer must rope");
            fresh_logits(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &ec,
                &prompt,
            )
        };
        let none = run("none", None);
        let ones = run("ones", Some(vec![1.0; Q35_NE / 4]));
        let scaled = run("scaled", Some(llama3_style_rope_freqs()));
        assert_eq!(none.len(), Q35_VOCAB);
        assert_eq!(ones, none, "{arch}: all-ones rope_freqs moved the logits");
        let moved = scaled
            .iter()
            .zip(&none)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        assert!(
            moved > 1e-3,
            "{arch}: rope_freqs.weight was ignored (logits moved by {moved})"
        );
    }
}

/// The one-layer synthetic qwen3 (`llama_gguf`'s shapes plus the per-head q/k norms), with
/// its q-norm weights multiplied by `q_norm_gain` and, when `yarn` is `Some((orig_ctx,
/// attn_factor))`, declaring YaRN: factor 4 over `orig_ctx`.
pub(super) fn qwen3_gguf(yarn: Option<(u32, f32)>, q_norm_gain: f32) -> SyntheticModel {
    let mut model = llama_gguf("qwen3", None);
    for (name, gain) in [("attn_q_norm", q_norm_gain), ("attn_k_norm", 1.0)] {
        let v = q35_values(Q35_NE / 2, name.len() as u64, 1.0);
        model.tensors.push(TensorSpec::new(
            format!("blk.0.{name}.weight"),
            vec![Q35_NE / 2],
            Fill::Exact(v.into_iter().map(|x| x * gain).collect()),
        ));
    }
    if let Some((orig_ctx, attn_factor)) = yarn {
        model.meta.extend([
            (
                "qwen3.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            ("qwen3.rope.scaling.factor".to_string(), Meta::F32(4.0)),
            (
                "qwen3.rope.scaling.original_context_length".to_string(),
                Meta::U32(orig_ctx),
            ),
            (
                "qwen3.rope.scaling.attn_factor".to_string(),
                Meta::F32(attn_factor),
            ),
        ]);
    }
    model
}

/// A qwen3 file declaring YaRN runs both halves of llama.cpp's `rope_yarn`:
///
/// - **The ramp**: with an original context short enough that most pairs sit past it, the
///   logits move from those of the same file whose ramp is inactive (below).
/// - **The magnitude**: with an original context so long that every pair sits below the ramp
///   (every divisor exactly 1), only `mscale = 1 + 0.1·ln 4` is left, on both q and k; rope
///   being linear that is `mscale²` on the score, which scaling the q-norm weights by
///   `mscale²` on the unscaled model reproduces, so the two agree to f32 rounding, and
///   neither agrees with the unscaled model.
#[test]
fn qwen3_yarn_applies_the_ramp_and_the_magnitude() {
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    let be = infr_cpu::CpuBackend::new();
    let ec = EngineConfig::default();
    let run = |tag: &str, model: &SyntheticModel| {
        let (g, cfg) = open_synthetic(&format!("qwen3-yarn-{tag}"), model);
        let logits = fresh_logits(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &ec,
            &prompt,
        );
        (cfg, logits)
    };
    let moved = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, infr_testkit::nan_max)
    };
    let (plain_cfg, plain) = run("plain", &qwen3_gguf(None, 1.0));
    assert!(plain_cfg.yarn_rope_divisors().is_none() && plain_cfg.yarn_score_gain() == 1.0);

    let (ramp_cfg, ramp) = run("ramp", &qwen3_gguf(Some((32, 1.0)), 1.0));
    let divisors = ramp_cfg
        .yarn_rope_divisors()
        .expect("a YaRN file has divisors");
    assert_eq!(divisors.len(), Q35_NE / 4);
    assert!(divisors.contains(&4.0), "{divisors:?}");

    let mscale_sq = (1.0 + 0.1 * 4f64.ln()).powi(2);
    let (mag_cfg, mag) = run("mscale", &qwen3_gguf(Some((1_000_000_000, 1.0)), 1.0));
    assert!(
        mag_cfg
            .yarn_rope_divisors()
            .expect("divisors")
            .iter()
            .all(|&d| d == 1.0),
        "the ramp should be inactive on every pair"
    );
    assert!((mag_cfg.yarn_score_gain() as f64 - mscale_sq).abs() <= 1e-6);
    let (_, folded) = run("folded", &qwen3_gguf(None, mscale_sq as f32));
    let span = plain.iter().fold(0f32, |m, x| m.max(x.abs()));
    assert!(
        moved(&mag, &folded) <= 1e-4 * span,
        "the magnitude is not mscale² on the score: {} apart over logits up to {span}",
        moved(&mag, &folded)
    );
    assert!(
        moved(&mag, &plain) > 1e-3,
        "the YaRN magnitude left the logits where they were"
    );
    // Both runs carry the same magnitude, so what separates them is the ramp alone.
    assert!(
        moved(&ramp, &mag) > 1e-3,
        "the YaRN ramp left the logits where they were"
    );
}

/// [`open_synthetic`] with the run-time rope scaling `rope` asks for.
fn open_synthetic_rope(
    tag: &str,
    model: &SyntheticModel,
    rope: &infr_core::config::RopeCfg,
) -> (Gguf, Config) {
    let tmp = TempGguf::write(tag, model);
    let g = Gguf::open(tmp.path()).expect("open synthetic GGUF");
    let cfg = Config::from_gguf_with_rope(&g, rope).expect("synthetic config");
    (g, cfg)
}

/// The last prompt token's logits on the CPU for a synthetic file under `rope`.
fn cpu_logits_under(
    tag: &str,
    model: &SyntheticModel,
    rope: &infr_core::config::RopeCfg,
    edit: impl FnOnce(&mut Config),
) -> Vec<f32> {
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    let be = infr_cpu::CpuBackend::new();
    let (g, mut cfg) = open_synthetic_rope(tag, model, rope);
    edit(&mut cfg);
    fresh_logits(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &EngineConfig::default(),
        &prompt,
    )
}

fn run_time_yarn(factor: f32, orig_ctx: Option<usize>) -> infr_core::config::RopeCfg {
    infr_core::config::RopeCfg {
        scaling: infr_core::config::RopeScaling::Yarn,
        scale: Some(factor),
        yarn_orig_ctx: orig_ctx,
    }
}

/// Run-time YaRN over a qwen3 file with no scaling runs exactly what the same file declaring
/// that YaRN runs: the same divisors and score gain through the one shared path, so the
/// logits agree bit for bit on the CPU, for an explicit original context and for the default
/// (the trained one). Both differ from the file's own rope.
#[test]
fn run_time_yarn_is_bit_identical_to_the_file_declaring_it() {
    let none = infr_core::config::RopeCfg::default();
    let plain = cpu_logits_under("rt-yarn-plain", &qwen3_gguf(None, 1.0), &none, |_| {});
    // The default case needs the fixture's trained context to be the original context the
    // declaring file names below (`llama_gguf`'s `context_length`).
    let (_, trained) = open_synthetic("rt-yarn-ctx", &qwen3_gguf(None, 1.0));
    assert_eq!(trained.n_ctx_train, 256);
    for (orig_ctx, requested) in [(32u32, Some(32usize)), (256, None)] {
        let declared = cpu_logits_under(
            &format!("rt-yarn-declared-{orig_ctx}"),
            &qwen3_gguf(Some((orig_ctx, 1.0)), 1.0),
            &none,
            |_| {},
        );
        let opted_in = cpu_logits_under(
            &format!("rt-yarn-opt-in-{orig_ctx}"),
            &qwen3_gguf(None, 1.0),
            &run_time_yarn(4.0, requested),
            |_| {},
        );
        assert_eq!(
            bits(&opted_in),
            bits(&declared),
            "original context {orig_ctx}"
        );
        let moved = opted_in
            .iter()
            .zip(&plain)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        assert!(
            moved > 1e-3,
            "YaRN left the logits where they were ({moved})"
        );
    }
}

/// smollm3's NoPE layers rope nothing, so run-time YaRN reaches only its rope layers: on a
/// model whose only layer ropes the logits move, and on one whose only layer is NoPE they
/// stay exactly where they were (the divisors are never bound and the score gain is 1 there).
#[test]
fn run_time_yarn_on_smollm3_moves_rope_layers_and_leaves_nope_layers_alone() {
    let none = infr_core::config::RopeCfg::default();
    let yarn = run_time_yarn(4.0, Some(32));
    let model = llama_gguf("smollm3", None);
    let nope = |c: &mut Config| c.no_rope_step = 1;

    let plain = cpu_logits_under("rt-smollm3-rope-plain", &model, &none, |_| {});
    let scaled = cpu_logits_under("rt-smollm3-rope-yarn", &model, &yarn, |_| {});
    let moved = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, infr_testkit::nan_max)
    };
    assert!(moved(&scaled, &plain) > 1e-3, "a rope layer ignored YaRN");

    let plain = cpu_logits_under("rt-smollm3-nope-plain", &model, &none, nope);
    let scaled = cpu_logits_under("rt-smollm3-nope-yarn", &model, &yarn, nope);
    assert_eq!(
        bits(&scaled),
        bits(&plain),
        "YaRN reached a layer that does not rope"
    );
}

/// The context refusal's edges: a window whose last position's angle reaches
/// `ROPE_ANGLE_MAX` exactly is accepted, one token more is not, with no divisor, with the
/// llama3 kind (all at least 1, so the limit is set by the undivided pair), with one below 1
/// (which lowers it), and with gemma4's never-rotate 1e30. A divisor that is not positive
/// leaves nothing.
#[test]
fn rope_contexts_past_the_angle_limit_are_refused() {
    let max = infr_core::math::ROPE_ANGLE_MAX as usize;
    for (divisors, limit) in [
        (vec![], max + 1),
        (llama3_style_rope_freqs(), max + 1),
        (vec![1.0, 0.5, 4.0], max / 2 + 1),
        (vec![1.0, 1e30], max + 1),
    ] {
        let at = super::refuse_rope_past_angle_limit(limit, divisors.iter().copied());
        assert!(at.is_ok(), "{divisors:?}: {limit} tokens refused: {at:?}");
        let err = super::refuse_rope_past_angle_limit(limit + 1, divisors.iter().copied())
            .expect_err("one token past the limit must be refused");
        assert_eq!(
            err.to_string(),
            format!(
                "context of {} tokens refused: this model's RoPE addresses at most {limit}. \
                 Past that its largest rotation angle (the last position over the smallest \
                 rope divisor) passes {max}, where a binary32 position is no longer exact \
                 and the rotation is not computed faithfully on any backend. Set a smaller \
                 context (--ctx or INFR_CTX) of at most {limit} tokens.",
                limit + 1
            )
        );
    }
    for bad in [0.0f32, -1.0, f32::NAN] {
        assert!(super::refuse_rope_past_angle_limit(1, [1.0, bad]).is_err());
    }
}

/// The refusal sits on the session sizing path every backend takes: a synthetic llama whose
/// `rope_freqs.weight` holds a divisor of 1/2, asked for one token past its halved limit, is
/// refused before its KV cache is allocated.
#[test]
fn a_context_past_the_rope_angle_limit_is_refused_at_session_sizing() {
    let mut ff = vec![1.0f32; Q35_NE / 4];
    ff[1] = 0.5;
    let (g, cfg) = open_synthetic("llama-rope-limit", &llama_gguf("llama", Some(ff)));
    let limit = infr_core::math::ROPE_ANGLE_MAX as usize / 2 + 1;
    let be = infr_cpu::CpuBackend::new();
    let embd = std::sync::OnceLock::new();
    let err = super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &EngineConfig::default(),
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[1, 2, 3],
        1,
        |_| {},
        &mut None,
        limit + 1,
        super::ForwardJob::default(),
    )
    .expect_err("a context past the rope angle limit must be refused");
    assert!(
        err.to_string()
            .starts_with(&format!("context of {} tokens refused", limit + 1)),
        "{err}"
    );
}

/// The Vulkan forms of the llama rope with `rope_freqs.weight` — the f16 q/k write, the fused
/// K-cache write, and the record-once decode's `rope_f16_dyn_ff` — must score like the CPU
/// reference, at prompt lengths that put the last token through prefill and decode alike.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn llama_rope_freqs_vulkan_matches_cpu() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    println!(
        "vulkan device: {}",
        infr_core::backend::Backend::capabilities(&vk).name
    );
    let cpu = infr_cpu::CpuBackend::new();
    let ec = EngineConfig::default();
    for arch in ["llama", "llama4"] {
        let (g, cfg) = open_synthetic(
            &format!("{arch}-vk-ff"),
            &llama_gguf(arch, Some(llama3_style_rope_freqs())),
        );
        for n in [1usize, 2, 9, 30] {
            let prompt: Vec<u32> = (0..n as u32)
                .map(|i| (i * 5 + 3) % Q35_VOCAB as u32)
                .collect();
            let want = fresh_logits(
                &cpu,
                &crate::seam::cpu_upload_bind(&cpu),
                &g,
                &cfg,
                &ec,
                &prompt,
            );
            let _scope = crate::seam::enter_backend_scope(&vk);
            let bind = crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, 64)
                .expect("vulkan weight binder");
            let got = fresh_logits(&vk, &*bind, &g, &cfg, &ec, &prompt);
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, infr_testkit::nan_max);
            println!("{arch} n={n}: vulkan-vs-cpu max err {err:e}");
            assert!(err < 2e-2, "{arch} n={n}: Vulkan misses the CPU by {err}");
        }
    }
}
