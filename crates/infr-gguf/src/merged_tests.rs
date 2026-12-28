//! Merged DeltaNet tensors against the same weights kept apart.

use crate::Gguf;
use infr_core::{WeightSource, tensor::DType};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

/// A row width that is whole blocks of every format below.
const WIDTH: usize = 256;
const D_INNER: usize = 4;
const N_GROUP: usize = 1;
const D_STATE: usize = 2;
const HEADS: usize = 2;
const CHANNELS: usize = D_INNER + 2 * N_GROUP * D_STATE;
const HC_COUNT: usize = 4;
const HC_LOW_RANK: usize = 6;

/// The DeltaNet (and for `qwen4exp`, hyper-connection) weights of one layer kept apart, every one
/// of them `fill`.
fn split_model(arch: &str, fill: &Fill) -> SyntheticModel {
    let mut meta = vec![("general.architecture".to_string(), Meta::Str(arch.into()))];
    for (key, value) in [
        ("ssm.inner_size", D_INNER),
        ("ssm.group_count", N_GROUP),
        ("ssm.state_size", D_STATE),
        ("ssm.time_step_rank", HEADS),
    ] {
        meta.push((format!("{arch}.{key}"), Meta::U32(value as u32)));
    }
    let mut tensors: Vec<TensorSpec> = [
        ("attn_qkv", CHANNELS),
        ("attn_gate", D_INNER),
        ("ssm_beta", HEADS),
        ("ssm_alpha", HEADS),
    ]
    .map(|(name, rows)| {
        TensorSpec::new(
            format!("blk.3.{name}.weight"),
            vec![WIDTH, rows],
            fill.clone(),
        )
    })
    .into();
    if arch == "qwen4exp" {
        for (key, value) in [
            ("hyper_connection.count", HC_COUNT),
            ("hyper_connection.low_rank", HC_LOW_RANK),
        ] {
            meta.push((format!("{arch}.{key}"), Meta::U32(value as u32)));
        }
        for (name, rows) in [
            ("hc_attn_down", HC_LOW_RANK),
            ("hc_attn_inject", HC_COUNT),
            ("hc_ffn_down", HC_LOW_RANK),
            ("hc_ffn_inject", HC_COUNT),
        ] {
            tensors.push(TensorSpec::new(
                format!("blk.3.{name}.weight"),
                vec![WIDTH, rows],
                fill.clone(),
            ));
        }
    }
    SyntheticModel { meta, tensors }
}

/// [`split_model`] with each pair merged as llama.cpp's converter merges it.
fn merged_model(arch: &str, fill: &Fill) -> SyntheticModel {
    let mut model = split_model(arch, fill);
    model.merge_rows(
        "blk.3.attn_qkv_gate.weight",
        ["blk.3.attn_qkv.weight", "blk.3.attn_gate.weight"],
    );
    model.merge_rows(
        "blk.3.ssm_beta_alpha.weight",
        ["blk.3.ssm_beta.weight", "blk.3.ssm_alpha.weight"],
    );
    if arch == "qwen4exp" {
        model.merge_rows(
            "blk.3.hc_attn_down_inject.weight",
            ["blk.3.hc_attn_down.weight", "blk.3.hc_attn_inject.weight"],
        );
        model.merge_rows(
            "blk.3.hc_ffn_down_inject.weight",
            ["blk.3.hc_ffn_down.weight", "blk.3.hc_ffn_inject.weight"],
        );
    }
    model
}

fn open(model: &SyntheticModel) -> crate::Result<(TempGguf, Gguf)> {
    let file = TempGguf::write("merged", model);
    let g = Gguf::open(file.path())?;
    Ok((file, g))
}

fn refusal(model: &SyntheticModel) -> String {
    match open(model) {
        Ok(_) => panic!("the file loaded"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_merged_tensor_reads_as_the_parts_kept_apart() {
    let fills = [
        Fill::Rand(1.0),
        Fill::Quant(DType::Q8_0),
        Fill::Quant(DType::Q4K),
    ];
    for arch in ["qwen35", "qwen35moe", "qwen4exp"] {
        for fill in &fills {
            let (_split_file, split) = open(&split_model(arch, fill)).expect("split file");
            let (file, merged) = open(&merged_model(arch, fill)).expect("merged file");
            let on_disk = std::fs::read(file.path()).expect("read the merged file");
            let names =
                |g: &Gguf| -> Vec<String> { g.tensors().iter().map(|t| t.name.clone()).collect() };
            assert_eq!(names(&merged), names(&split), "{arch} {fill:?}");
            for (m, s) in merged.tensors().iter().zip(split.tensors()) {
                let what = format!("{arch} {fill:?} {}", s.name);
                assert_eq!(
                    (&m.shape, m.dtype, m.nbytes),
                    (&s.shape, s.dtype, s.nbytes),
                    "{what}"
                );
                let bytes = merged.tensor_bytes(&m.name).expect("merged bytes");
                assert_eq!(bytes, split.tensor_bytes(&s.name).unwrap(), "{what}");
                // A range of the file itself, so a reader that opens it gets the same bytes.
                let (off, len) = merged.tensor_file_range(&m.name).expect("file range");
                assert_eq!(&on_disk[off as usize..off as usize + len], bytes, "{what}");
            }
        }
    }
}

/// The views of a merged tensor are placed in the set's address space, past the first shard.
#[test]
fn a_merged_tensor_in_a_later_shard_reads_from_that_shard() {
    let fill = Fill::Rand(1.0);
    let split_keys = |model: &mut SyntheticModel, no: u32| {
        for (key, value) in [
            ("split.no", no),
            ("split.count", 2),
            ("split.tensors.count", 3),
        ] {
            model.meta.push((key.to_string(), Meta::U32(value)));
        }
    };
    let mut second = merged_model("qwen35", &fill);
    let mut first = SyntheticModel {
        meta: std::mem::take(&mut second.meta),
        tensors: vec![TensorSpec::new("first", vec![WIDTH], fill.clone())],
    };
    split_keys(&mut first, 0);
    split_keys(&mut second, 1);
    let (_dir, paths) =
        crate::tests::write_shard_set(&[first.to_gguf_bytes(), second.to_gguf_bytes()]);
    let merged = Gguf::open(&paths[0]).expect("shard set");
    let (_file, split) = open(&split_model("qwen35", &fill)).expect("split file");
    let first_len = std::fs::metadata(&paths[0]).expect("first shard").len();
    let on_disk = std::fs::read(&paths[1]).expect("second shard");
    for t in split.tensors() {
        let want = split.tensor_bytes(&t.name).expect("split bytes");
        assert_eq!(merged.tensor_bytes(&t.name).unwrap(), want, "{}", t.name);
        let (off, len) = merged.tensor_file_range(&t.name).expect("file range");
        let off = (off - first_len) as usize;
        assert_eq!(&on_disk[off..off + len], want, "{}", t.name);
    }
}

#[test]
fn another_architecture_keeps_a_merged_name_as_it_is() {
    let (_file, g) = open(&merged_model("llama", &Fill::Rand(1.0))).expect("open");
    let names: Vec<&str> = g.tensors().iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        ["blk.3.attn_qkv_gate.weight", "blk.3.ssm_beta_alpha.weight"]
    );

    // qwen35 only splits the DeltaNet merges, not qwen4exp's hyper-connection merges.
    let mut q35_hc = merged_model("qwen35", &Fill::Rand(1.0));
    q35_hc.tensors.push(TensorSpec::new(
        "blk.3.hc_attn_down_inject.weight",
        vec![WIDTH, HC_LOW_RANK + HC_COUNT],
        Fill::Rand(1.0),
    ));
    let (_file, g) = open(&q35_hc).expect("open");
    let names: Vec<&str> = g.tensors().iter().map(|t| t.name.as_str()).collect();
    assert!(names.contains(&"blk.3.hc_attn_down_inject.weight"));
}

#[test]
fn a_merged_tensor_with_other_rows_than_its_parts_is_refused() {
    for (at, name, shape, want) in [
        (
            0,
            "blk.3.attn_qkv_gate.weight",
            vec![WIDTH, CHANNELS + D_INNER + 1],
            "has shape [256, 13], expected 2 dimensions with 8 + 4 rows: those of \
             'blk.3.attn_qkv.weight', then those of 'blk.3.attn_gate.weight'",
        ),
        (
            1,
            "blk.3.ssm_beta_alpha.weight",
            vec![WIDTH, HEADS],
            "has shape [256, 2], expected 2 dimensions with 2 + 2 rows: those of \
             'blk.3.ssm_beta.weight', then those of 'blk.3.ssm_alpha.weight'",
        ),
        (
            1,
            "blk.3.ssm_beta_alpha.weight",
            vec![WIDTH * 2 * HEADS],
            "has shape [1024], expected 2 dimensions with 2 + 2 rows",
        ),
    ] {
        let mut model = merged_model("qwen35", &Fill::Rand(1.0));
        model.tensors[at] = TensorSpec::new(name, shape, Fill::Rand(1.0));
        let got = refusal(&model);
        assert!(got.contains(name) && got.contains(want), "{got}");
    }
}

#[test]
fn a_merged_tensor_without_the_size_that_splits_it_is_refused() {
    for (key, name, arch) in [
        (
            "qwen35.ssm.inner_size",
            "blk.3.attn_qkv_gate.weight",
            "qwen35",
        ),
        (
            "qwen35.ssm.time_step_rank",
            "blk.3.ssm_beta_alpha.weight",
            "qwen35",
        ),
        (
            "qwen4exp.hyper_connection.low_rank",
            "blk.3.hc_attn_down_inject.weight",
            "qwen4exp",
        ),
        (
            "qwen4exp.hyper_connection.count",
            "blk.3.hc_attn_down_inject.weight",
            "qwen4exp",
        ),
    ] {
        let mut model = merged_model(arch, &Fill::Rand(1.0));
        model.meta.retain(|(k, _)| k != key);
        let got = refusal(&model);
        assert!(
            got.contains(name) && got.contains(&format!("{key}, which says where they split")),
            "{got}"
        );
    }
}

/// `model` with the size `key` set to `value`.
fn with_size(mut model: SyntheticModel, key: &str, value: u64) -> SyntheticModel {
    let (_, held) = model
        .meta
        .iter_mut()
        .find(|(k, _)| k == key)
        .expect("a size the fixture states");
    *held = Meta::U64(value);
    model
}

// A size above `u32::MAX` is refused earlier, as unheld, where `usize` is narrower.
#[cfg(target_pointer_width = "64")]
#[test]
fn merged_row_counts_that_overflow_their_sum_are_refused() {
    // Twice this wraps to the four rows the merged tensor has.
    let model = with_size(
        merged_model("qwen35", &Fill::Rand(1.0)),
        "qwen35.ssm.time_step_rank",
        (1 << 63) + HEADS as u64,
    );
    let got = refusal(&model);
    assert!(got.contains("expected 2 dimensions with"), "{got}");
}

#[cfg(target_pointer_width = "64")]
#[test]
fn merged_sizes_whose_conv_channels_overflow_are_refused() {
    let model = with_size(
        merged_model("qwen35", &Fill::Rand(1.0)),
        "qwen35.ssm.inner_size",
        u64::MAX,
    );
    let got = refusal(&model);
    assert!(got.contains("conv channels that overflow"), "{got}");
}

#[test]
fn a_file_with_both_spellings_of_a_weight_is_refused() {
    for part in ["blk.3.attn_gate.weight", "blk.3.ssm_beta.weight"] {
        let mut model = merged_model("qwen35", &Fill::Rand(1.0));
        model
            .tensors
            .push(TensorSpec::new(part, vec![WIDTH, HEADS], Fill::Rand(1.0)));
        let got = refusal(&model);
        assert!(
            got.contains("the file holds both") && got.contains(part),
            "{got}"
        );
    }
}

#[test]
fn a_merged_i2s_tensor_is_refused() {
    let mut model = merged_model("qwen35", &Fill::Rand(1.0));
    model.tensors[0] = TensorSpec::new(
        "blk.3.attn_qkv_gate.weight",
        vec![WIDTH, CHANNELS + D_INNER],
        Fill::Quant(DType::I2S),
    );
    let got = refusal(&model);
    assert!(
        got.contains("'blk.3.attn_qkv_gate.weight' holds merged weights in i2_s"),
        "{got}"
    );
}
