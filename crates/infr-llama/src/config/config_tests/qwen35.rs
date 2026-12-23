//! `config`'s tests of `qwen35.rs`.

use super::super::qwen35::{imrope_unrotated_pair, rope_sections_from};
use super::*;

/// The real qwen35 sections put every pair in the first three interleaved M-RoPE streams; a
/// fourth-stream section, or sections out of proportion, leave a pair unrotated.
#[test]
fn imrope_sections_that_leave_a_pair_unrotated_are_found() {
    assert_eq!(imrope_unrotated_pair([11, 11, 10, 0], 32), None);
    assert_eq!(imrope_unrotated_pair([12, 10, 10, 0], 32), Some(31));
    assert_eq!(imrope_unrotated_pair([11, 11, 9, 1], 32), Some(29));
    assert_eq!(imrope_unrotated_pair([0, 0, 0, 0], 32), Some(0));
}

/// The qwen35 refusal through a parse: the real sections load, the two other shapes do not.
#[test]
fn qwen35_rope_sections_with_an_unrotated_pair_are_refused() {
    let with = |tag: &str, sections: Vec<u32>| {
        let mut keys = QWEN35_BASE_KEYS.to_vec();
        keys.retain(|(k, _)| *k != "embedding_length" && *k != "attention.head_count");
        keys.extend([
            ("embedding_length", 128),
            ("attention.head_count", 2),
            ("ssm.conv_kernel", 4),
            ("rope.dimension_count", 64),
        ]);
        let mut model = arch_fixture("qwen35", &keys);
        set_meta(&mut model, "qwen35.rope.dimension_sections", Some(sections));
        config_from_fixture(tag, &model)
    };
    with("rope-q35-real", vec![11, 11, 10, 0]).expect("[11, 11, 10, 0] rotates every pair");
    for (tag, sections, pair) in [
        ("rope-q35-prop", vec![12, 10, 10, 0], 31),
        ("rope-q35-fourth", vec![11, 11, 9, 1], 29),
    ] {
        let why = refusal(with(tag, sections));
        assert!(
            why.contains(&format!("rotary pair {pair} of 32")),
            "{why:?}"
        );
    }
}

/// Replace (or, with `None`, remove) one metadata key of a fixture.
fn set_meta(model: &mut SyntheticModel, key: &str, value: Option<Vec<u32>>) {
    model.meta.retain(|(k, _)| k != key);
    model
        .meta
        .extend(value.map(|v| (key.to_string(), Meta::U32Arr(v))));
}

/// `rope.dimension_sections` is required on qwen35 and holds integers, as llama.cpp's
/// `get_key_or_arr(…, 4, true)` reads it: a missing key, a non-integer entry and a length
/// other than four are refused; one INT32 stands for all four, and a UINT32 scalar is
/// refused, as llama.cpp's scalar read throws on it.
#[test]
fn qwen35_rope_sections_are_read_as_llama_cpp_reads_them() {
    let mut keys = QWEN35_BASE_KEYS.to_vec();
    keys.push(("ssm.conv_kernel", 4));
    let key = "qwen35.rope.dimension_sections";
    let mut model = arch_fixture("qwen35", &keys);
    config_from_fixture("rope-q35-fixture", &model).expect("the fixture's sections load");

    set_meta(&mut model, key, None);
    let why = refusal(config_from_fixture("rope-q35-missing", &model));
    assert!(
        why.contains("qwen35.rope.dimension_sections is missing"),
        "{why:?}"
    );

    model.meta.push((
        key.to_string(),
        Meta::StrArr(vec!["1".into(), "1".into(), "0".into(), "0".into()]),
    ));
    let why = refusal(config_from_fixture("rope-q35-str", &model));
    assert!(
        why.contains("qwen35.rope.dimension_sections[0] = ") && why.contains("not an integer"),
        "{why:?}"
    );

    set_meta(&mut model, key, Some(vec![1, 1, 0]));
    let why = refusal(config_from_fixture("rope-q35-len", &model));
    assert!(why.contains("has 3 entries, not 4"), "{why:?}");

    model.meta.retain(|(k, _)| k != key);
    model.meta.push((key.to_string(), Meta::U32(1)));
    let why = refusal(config_from_fixture("rope-q35-u32", &model));
    assert!(why.contains("neither an integer nor an array"), "{why:?}");

    model.meta.retain(|(k, _)| k != key);
    model.meta.push((key.to_string(), Meta::I32(1)));
    let cfg = config_from_fixture("rope-q35-scalar", &model).expect("one INT32 for all four");
    assert_eq!(cfg.rope_sections, [1, 1, 1, 1]);
}

/// A section outside `0..=i32::MAX` (llama.cpp holds them as `int`) is refused, so the
/// M-RoPE check's arithmetic never sees one; `i32::MAX` itself is read and checked without
/// overflowing.
#[test]
fn rope_sections_outside_the_int32_range_are_refused() {
    let key = "qwen35.rope.dimension_sections";
    let arr = |v: [u64; 4]| MetaValue::Arr(v.map(MetaValue::U64).to_vec());
    let big = i32::MAX as u64;
    for bad in [
        [u64::MAX, 0, 0, 0],
        [big + 1, 0, 0, 0],
        [0, 0, 0, u32::MAX as u64],
    ] {
        let err = rope_sections_from(key, Some(&arr(bad))).expect_err("out of range");
        assert!(
            err.to_string().contains("not an integer in 0..=i32::MAX"),
            "{err}"
        );
    }
    let err = rope_sections_from(key, Some(&MetaValue::I64(big as i64 + 1))).unwrap_err();
    assert!(
        err.to_string().contains("not an integer in 0..=i32::MAX"),
        "{err}"
    );
    let max = rope_sections_from(key, Some(&arr([big; 4]))).expect("i32::MAX is in range");
    assert_eq!(max, [i32::MAX as u32; 4]);
    assert_eq!(imrope_unrotated_pair(max, 32), None);
    assert_eq!(
        imrope_unrotated_pair([i32::MAX as u32, 0, 0, 0], 32),
        Some(1)
    );
}

/// B133: the conv state keeps `ssm_d_conv - 1` past steps, so a zero kernel underflowed in
/// the seam instead of failing here.
#[test]
fn qwen35_zero_conv_kernel_is_refused() {
    let mut keys = QWEN35_BASE_KEYS.to_vec();
    keys.push(("ssm.conv_kernel", 4));
    let cfg = config_from_fixture("q35-conv4", &arch_fixture("qwen35", &keys))
        .expect("qwen35 fixture must parse");
    assert_eq!(cfg.ssm_d_conv, 4);

    keys.last_mut().unwrap().1 = 0;
    let Err(err) = config_from_fixture("q35-conv0", &arch_fixture("qwen35", &keys)) else {
        panic!("ssm.conv_kernel = 0 must fail");
    };
    assert_eq!(err.to_string(), "qwen35.ssm.conv_kernel must be positive");
}

/// qwen35's reference reads `attention.recurrent_layers` before `full_attention_interval`;
/// infr places layers by the interval alone, so the key is accepted only when it says the
/// same thing, and a different layout (or a wrong-length array) is refused by name.
#[test]
fn qwen35_recurrent_layers_must_match_the_interval() {
    let with = |tag: &str, layers: Meta| {
        let mut keys = QWEN35_BASE_KEYS.to_vec();
        keys.retain(|(k, _)| *k != "block_count");
        keys.push(("block_count", 4));
        keys.push(("ssm.conv_kernel", 4));
        keys.push(("full_attention_interval", 2));
        let mut m = arch_fixture("qwen35", &keys);
        m.meta
            .push(("qwen35.attention.recurrent_layers".into(), layers));
        config_from_fixture(tag, &m)
    };
    let cfg = with(
        "q35-recr-periodic",
        Meta::BoolArr(vec![true, false, true, false]),
    )
    .expect("the interval's own layout must parse");
    assert!(cfg.is_qwen35_attn_layer(1) && !cfg.is_qwen35_attn_layer(0));

    let Err(err) = with(
        "q35-recr-other",
        Meta::BoolArr(vec![true, true, false, false]),
    ) else {
        panic!("a non-periodic layout must be refused");
    };
    assert!(
        err.to_string().starts_with(
            "qwen35.attention.recurrent_layers marks block 1 recurrent but infr places"
        ),
        "{err}"
    );
    let Err(err) = with("q35-recr-short", Meta::BoolArr(vec![true, false])) else {
        panic!("a wrong-length array must be refused");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.attention.recurrent_layers has 2 entries; block_count is 4"
    );
    // One scalar for every block: all-recurrent is not the interval's layout.
    assert!(with("q35-recr-scalar", Meta::Bool(true)).is_err());
}

/// Some Qwen3.5 files write `head_count_kv` per block, 0 on the recurrent ones; the scalar
/// form stays accepted. A recurrent block's entry is never read, whatever it holds. That
/// array is something only infr accepts: the reference shapes every attention layer's K and V
/// by block 0's entry (`llm_graph_context`'s `n_head_kv`, read at layer 0), which is a
/// recurrent block's 0 in such a file.
#[test]
fn qwen35_kv_heads_read_the_attention_blocks() {
    let n_kv = |tag: &str, kv: Meta| {
        let cfg = config_from_fixture(tag, &qwen35_kv_fixture(kv)).unwrap();
        assert_eq!(cfg.n_head, 4);
        cfg.n_kv
    };
    assert_eq!(n_kv("q35-kv-arr", Meta::U32Arr(vec![0, 2, 0, 2])), 2);
    assert_eq!(n_kv("q35-kv-scalar", Meta::U32(2)), 2);
    assert_eq!(
        n_kv("q35-kv-recr", Meta::U32Arr(vec![7, 2, 4, 2])),
        2,
        "recurrent blocks' entries are not read"
    );
}

/// Every way a per-block `head_count_kv` can fail to give the one count infr builds every
/// attention layer with, refused by name.
#[test]
fn qwen35_kv_heads_refusals() {
    let err = |tag: &str, kv: Meta| {
        let Err(err) = config_from_fixture(tag, &qwen35_kv_fixture(kv)) else {
            panic!("{tag} must be refused");
        };
        err.to_string()
    };
    assert_eq!(
        err("q35-kv-short", Meta::U32Arr(vec![0, 2, 0])),
        "qwen35.attention.head_count_kv has 3 entries; block_count is 4"
    );
    assert_eq!(
        err("q35-kv-disagree", Meta::U32Arr(vec![0, 2, 0, 4])),
        "qwen35.attention.head_count_kv: attention layers with 2 and 4 KV heads are not \
         supported"
    );
    assert_eq!(
        err("q35-kv-zero", Meta::U32Arr(vec![0, 0, 0, 2])),
        "qwen35.attention.head_count_kv[1] must be positive"
    );
    assert_eq!(
        err("q35-kv-float", Meta::F32Arr(vec![0.0, 2.0, 0.0, 2.0])),
        "qwen35.attention.head_count_kv[1] must be an integer"
    );
    assert_eq!(
        err("q35-kv-str", Meta::Str("2".into())),
        "qwen35.attention.head_count_kv must be an integer or per-layer array"
    );

    // One block and the default interval of 4: no block runs attention.
    let mut keys = QWEN35_BASE_KEYS.to_vec();
    keys.push(("ssm.conv_kernel", 4));
    let mut model = arch_fixture("qwen35", &keys);
    model.meta.push((
        "qwen35.attention.head_count_kv".into(),
        Meta::U32Arr(vec![0]),
    ));
    let Err(e) = config_from_fixture("q35-kv-noattn", &model) else {
        panic!("an array with no attention block must be refused");
    };
    assert_eq!(
        e.to_string(),
        "qwen35.attention.head_count_kv: no attention layer"
    );
}

/// A `recurrent_layers` layout infr cannot place is the error a file gets, not the
/// `head_count_kv` zero that layout implies on a block the periodic rule calls attention.
#[test]
fn qwen35_recurrent_layout_is_refused_before_kv_heads() {
    let mut model = qwen35_kv_fixture(Meta::U32Arr(vec![2, 0, 2, 0]));
    model.meta.push((
        "qwen35.attention.recurrent_layers".into(),
        Meta::BoolArr(vec![false, true, false, true]),
    ));
    let Err(err) = config_from_fixture("q35-kv-layout", &model) else {
        panic!("a non-periodic layout must be refused");
    };
    assert!(
        err.to_string()
            .starts_with("qwen35.attention.recurrent_layers marks block 0 full attention"),
        "{err}"
    );
}

/// `qwen35.cpp` places layers by `(i + 1) % full_attention_interval`, so a zero interval
/// places nothing.
#[test]
fn qwen35_zero_full_attention_interval_is_refused() {
    let mut keys = QWEN35_BASE_KEYS.to_vec();
    keys.extend([("ssm.conv_kernel", 4), ("full_attention_interval", 0)]);
    let Err(err) = config_from_fixture("q35-interval0", &arch_fixture("qwen35", &keys)) else {
        panic!("full_attention_interval = 0 must be refused");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.full_attention_interval must be positive"
    );
}

/// qwen35's per-block array goes through the generic reader with its own block filter: an
/// attention block's entry is held to the query head count too.
#[test]
fn qwen35_kv_heads_must_divide_the_head_count() {
    let Err(err) = config_from_fixture(
        "q35-kv-3",
        &qwen35_kv_fixture(Meta::U32Arr(vec![0, 3, 0, 3])),
    ) else {
        panic!("3 KV heads over 4 query heads must be refused");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.attention.head_count_kv[1] = 3 does not divide qwen35.attention.head_count = 4"
    );
    let Err(err) = config_from_fixture("q35-kv-scalar-8", &qwen35_kv_fixture(Meta::U32(8))) else {
        panic!("8 KV heads over 4 query heads must be refused");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.attention.head_count_kv = 8 does not divide qwen35.attention.head_count = 4"
    );
}

/// A qwen35 file's trailing NextN block is never read for the trunk's KV head count: its
/// entry may hold anything, while a trunk attention block's entry is still checked.
#[test]
fn qwen35_nextn_kv_entries_are_not_read() {
    let with = |tag: &str, kv: Vec<u32>| {
        let mut model = qwen35_kv_fixture(Meta::U32Arr(kv));
        for (key, value) in &mut model.meta {
            if key == "qwen35.block_count" {
                *value = Meta::U32(5);
            }
        }
        model
            .meta
            .push(("qwen35.nextn_predict_layers".into(), Meta::U32(1)));
        config_from_fixture(tag, &model)
    };
    for nextn in [0, 2, 3, 8] {
        let cfg = with("q35-nextn-kv", vec![0, 2, 0, 2, nextn])
            .unwrap_or_else(|e| panic!("NextN entry {nextn}: {e}"));
        assert_eq!((cfg.n_layer, cfg.n_layer_nextn, cfg.n_kv), (4, 1, 2));
    }
    let Err(err) = with("q35-nextn-trunk", vec![0, 2, 0, 3, 2]) else {
        panic!("a trunk attention block's entry is still read");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.attention.head_count_kv[3] = 3 does not divide qwen35.attention.head_count = 4"
    );
    let Err(err) = with("q35-nextn-short", vec![0, 2, 0, 2]) else {
        panic!("the array still has one entry per block, NextN included");
    };
    assert_eq!(
        err.to_string(),
        "qwen35.attention.head_count_kv has 4 entries; block_count is 5"
    );
}

/// The `feed_forward_length` array is sized by `block_count` (`n_layer_all`), NextN block
/// included, not by the trunk's `n_layer`: five entries load for four trunk layers and one
/// NextN block, four and six are refused.
#[test]
fn a_feed_forward_array_counts_the_nextn_block() {
    let with = |tag: &str, len: usize| {
        let mut model = qwen35_kv_fixture(Meta::U32Arr(vec![0, 2, 0, 2, 0]));
        for (key, value) in &mut model.meta {
            if key == "qwen35.block_count" {
                *value = Meta::U32(5);
            }
        }
        model
            .meta
            .retain(|(k, _)| k != "qwen35.feed_forward_length");
        model.meta.push((
            "qwen35.feed_forward_length".into(),
            Meta::U32Arr(vec![16; len]),
        ));
        model
            .meta
            .push(("qwen35.nextn_predict_layers".into(), Meta::U32(1)));
        config_from_fixture(tag, &model)
    };
    let cfg = with("q35-nextn-ff-5", 5).expect("one width per block loads");
    assert_eq!((cfg.n_layer, cfg.n_layer_nextn), (4, 1));
    for len in [4, 6] {
        let Err(err) = with("q35-nextn-ff-bad", len) else {
            panic!("{len} entries for block_count 5 must be refused");
        };
        assert_eq!(
            err.to_string(),
            format!("qwen35.feed_forward_length has {len} entries; block_count is 5")
        );
    }
}
