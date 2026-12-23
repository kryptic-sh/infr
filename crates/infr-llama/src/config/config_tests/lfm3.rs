//! `config`'s tests of `lfm3.rs`.

use super::*;

/// LFM3's per-layer array: a zero is a short-convolution layer, and every other entry must
/// divide the query head count.
#[test]
fn lfm3_kv_heads_must_divide_the_head_count() {
    let with = |tag: &str, kv: Vec<u32>| {
        let mut model = arch_fixture(
            "lfm3",
            &[
                ("block_count", 4),
                ("embedding_length", 32),
                ("attention.head_count", 4),
                ("feed_forward_length", 16),
                ("attention.sliding_window", 4),
                ("shortconv.l_cache", 4),
            ],
        );
        model.meta.extend([
            ("lfm3.attention.head_count_kv".into(), Meta::U32Arr(kv)),
            (
                "lfm3.attention.layer_norm_rms_epsilon".into(),
                Meta::F32(1e-5),
            ),
            ("lfm3.rope.freq_base_swa".into(), Meta::F32(1e4)),
            (
                "lfm3.attention.sliding_window_pattern".into(),
                Meta::BoolArr(vec![false, true, false, true]),
            ),
        ]);
        config_from_fixture(tag, &model)
    };
    let cfg = with("lfm3-kv-2", vec![0, 2, 0, 2]).expect("2 divides 4");
    assert_eq!(cfg.n_kv, 2);
    for (kv, want) in [
        (
            vec![0, 3, 0, 3],
            "lfm3.attention.head_count_kv[1] = 3 does not divide lfm3.attention.head_count = 4",
        ),
        (
            vec![0, 8, 0, 8],
            "lfm3.attention.head_count_kv[1] = 8 does not divide lfm3.attention.head_count = 4",
        ),
    ] {
        let Err(err) = with("lfm3-kv-bad", kv) else {
            panic!("{want}");
        };
        assert_eq!(err.to_string(), want);
    }
}
