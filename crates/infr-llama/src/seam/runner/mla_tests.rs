//! The MLA score scale's arch-string rule.

use super::{MLA_INDEXER_PREFILL_SCORE_BYTES, MlaDims, mla_score_scale, prefill_chunk_rows};
use crate::Config;

/// llama.cpp's `kq_scale` for a YaRN file (`deepseek2.cpp`, with `get_yarn_attn_factor` and
/// `llama-context.cpp`'s adjustment) is `mscale² / √head` with
/// `mscale = get_mscale(f, a) · attn_factor`, where `get_mscale(f, a) = 0.1·a·ln(f) + 1`. `a` is
/// the file's multiplier on the `deepseek2` arch string, which cancels it in the YaRN factor, and
/// 1 on every other one, `mistral4` included.
#[test]
fn mistral4_scores_with_the_generic_yarn_factor() {
    let (factor, log_mul, attn_factor) = (40.0f32, 0.707f32, 2.0f32);
    let (qk_nope, qk_rope) = (48u32, 16u32);
    let dims = MlaDims {
        key_len: qk_nope + qk_rope,
        qk_nope,
        qk_rope,
        q_head_dim: qk_nope + qk_rope,
        qrow: 2 * (qk_nope + qk_rope),
        kv_lora: 32,
        v_hd: 48,
    };
    let base = |deepseek2_arch: bool| Config {
        deepseek2: true,
        deepseek2_arch,
        rope_scaling_yarn: true,
        rope_scaling_factor: factor,
        rope_yarn_log_mul: log_mul,
        rope_attn_factor: attn_factor,
        rope_yarn_ext_factor: 1.0,
        rope_yarn_attn_factor: 1.0,
        ..Default::default()
    };
    let score = |c: &Config| f64::from(mla_score_scale(c, &dims));
    let scale = |deepseek2_arch: bool| score(&base(deepseek2_arch));
    let want = |a: f64| {
        let mscale = (0.1 * a * f64::from(factor).ln() + 1.0) * f64::from(attn_factor);
        mscale * mscale / f64::from(qk_nope + qk_rope).sqrt()
    };
    for (deepseek2_arch, a) in [(false, 1.0), (true, f64::from(log_mul))] {
        let (got, want) = (scale(deepseek2_arch), want(a));
        assert!(
            ((got - want) / want).abs() < 1e-5,
            "deepseek2_arch={deepseek2_arch}: score scale {got}, want {want}"
        );
    }

    // With no ramp (`yarn_ext_factor` 0) the attention factor is `yarn_attn_factor` itself, not
    // the computed ratio over `1 + 0.1·ln(f)`, and the graph still scales it by both YaRN terms;
    // without YaRN `f` is 1.
    let yarn_attn = 1.5f32;
    for yarn in [true, false] {
        let c = Config {
            rope_scaling_yarn: yarn,
            rope_yarn_ext_factor: 0.0,
            rope_yarn_attn_factor: yarn_attn,
            ..base(false)
        };
        let ln_f = if yarn { f64::from(factor).ln() } else { 0.0 };
        let mscale = f64::from(yarn_attn * attn_factor)
            * (1.0 + 0.1 * ln_f)
            * (1.0 + 0.1 * f64::from(log_mul) * ln_f);
        let want = mscale * mscale / f64::from(qk_nope + qk_rope).sqrt();
        let got = score(&c);
        assert!(
            ((got - want) / want).abs() < 1e-5,
            "yarn={yarn}: score scale {got}, want {want}"
        );
    }
}

/// DeepSeek V3.2 (and other MLA lightning-indexer models) shrink their prefill chunk height as the
/// context grows so each `rows × kv_len` f32 score/mask buffer stays within
/// [`MLA_INDEXER_PREFILL_SCORE_BYTES`]; models without an indexer keep `max_rows`.
#[test]
fn mla_indexer_prefill_chunk_rows_bound_the_score_buffer() {
    let v32 = Config {
        deepseek2: true,
        deepseek32: true,
        ..Default::default()
    };
    assert!(v32.has_indexer());
    // Short context keeps the requested chunk height.
    assert_eq!(prefill_chunk_rows(&v32, 0, 512), 512);
    // At 160k context, 512 rows would allocate ~320 MiB; shrinking bounds it to <= 64 MiB.
    let rows_160k = prefill_chunk_rows(&v32, 160_000, 512);
    assert!((1..512).contains(&rows_160k));
    assert!(rows_160k * (160_000 + rows_160k) * 4 <= MLA_INDEXER_PREFILL_SCORE_BYTES);
    assert!((rows_160k + 1) * (160_000 + rows_160k + 1) * 4 > MLA_INDEXER_PREFILL_SCORE_BYTES);
    // Extreme context still advances by at least 1 row.
    assert_eq!(prefill_chunk_rows(&v32, 64 << 20, 512), 1);

    let v2 = Config {
        deepseek2: true,
        ..Default::default()
    };
    assert!(!v2.has_indexer());
    assert_eq!(prefill_chunk_rows(&v2, 160_000, 512), 512);
}
