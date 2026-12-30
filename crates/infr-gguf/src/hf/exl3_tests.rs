//! EXL3 directories: what a valid one opens as, and every refusal. The directories are built
//! here, tensor by tensor, so each test breaks exactly one thing.

use super::tests::{config, dir_with, open_err};
use super::*;
use crate::safetensors::tests::file;
use infr_core::{WeightSource, tensor::DType};
use serde_json::json;

/// One stored tensor to write: its name, safetensors dtype, shape and bytes.
struct E {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn elem(dtype: &str) -> usize {
    match dtype {
        "F16" | "BF16" | "I16" => 2,
        _ => 4,
    }
}

fn entry(name: &str, dtype: &'static str, shape: &[usize], fill: u8) -> E {
    let n = shape.iter().product::<usize>() * elem(dtype);
    E {
        name: name.into(),
        dtype,
        shape: shape.to_vec(),
        data: vec![fill; n],
    }
}

/// The stored tensors of the linear `stem`, `in_features` by `out_features` at `words` trellis
/// words per tile (`16 * K`), each filled with its own byte (trellis 0x10 + `words`, suh 2,
/// svh 3).
fn linear(stem: &str, in_features: usize, out_features: usize, words: usize) -> Vec<E> {
    vec![
        entry(
            &format!("{stem}.trellis"),
            "I16",
            &[in_features / 16, out_features / 16, words],
            0x10 + words as u8,
        ),
        entry(&format!("{stem}.suh"), "F16", &[in_features], 2),
        entry(&format!("{stem}.svh"), "F16", &[out_features], 3),
    ]
}

const Q: &str = "model.layers.0.self_attn.q_proj";

/// The base tensors of every test directory: an embedding and a 3-bit q projection.
fn base() -> Vec<E> {
    let mut v = vec![entry("model.embed_tokens.weight", "BF16", &[8, 4], 1)];
    v.extend(linear(Q, 128, 256, 48));
    v
}

fn quantization_config() -> Value {
    json!({"quant_method": "exl3", "version": "0.0.1", "bits": 3.0, "head_bits": 6,
           "calibration": {"rows": 100, "cols": 2048}, "out_scales": "auto"})
}

fn exl3_config(tied: bool) -> Value {
    let mut c = config(tied);
    c["quantization_config"] = quantization_config();
    c
}

fn torch_name(dtype: &str) -> &'static str {
    match dtype {
        "F16" => "torch.float16",
        "BF16" => "torch.bfloat16",
        "I16" => "torch.int16",
        _ => "torch.int32",
    }
}

/// The `quantization_config.json` the converter would write for `tensors`: a module per stem.
fn storage(tensors: &[E]) -> Value {
    let mut modules = serde_json::Map::new();
    for t in tensors {
        let (stem, _) = t.name.rsplit_once('.').unwrap();
        let m = modules
            .entry(stem.to_string())
            .or_insert_with(|| json!({"stored_tensors": {}}));
        m["stored_tensors"][&t.name] = json!({"shape": t.shape, "n_bytes": t.data.len(),
                                              "dtype": torch_name(t.dtype)});
        if t.name.ends_with(".trellis") {
            m["quant_format"] = json!("exl3");
            m["bits_per_weight"] = json!(t.shape[2] / 16);
        }
    }
    let mut q = quantization_config();
    q["tensor_storage"] = Value::Object(modules);
    q
}

fn st_file(tensors: &[E]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for t in tensors {
        header.insert(
            t.name.clone(),
            json!({"dtype": t.dtype, "shape": t.shape,
                   "data_offsets": [data.len(), data.len() + t.data.len()]}),
        );
        data.extend_from_slice(&t.data);
    }
    file(&Value::Object(header).to_string(), &data)
}

/// A directory of `cfg` and one `model.safetensors` of `tensors`.
fn dir(cfg: Value, tensors: &[E]) -> tempfile::TempDir {
    let d = dir_with(cfg);
    std::fs::write(d.path().join(SINGLE), st_file(tensors)).unwrap();
    d
}

/// A directory of `tensors` under the matching, valid EXL3 config.
fn exl3_dir(tensors: &[E]) -> tempfile::TempDir {
    dir(exl3_config(false), tensors)
}

fn refusal(tensors: &[E]) -> String {
    open_err(&exl3_dir(tensors))
}

fn without(mut v: Vec<E>, name: &str) -> Vec<E> {
    let n = v.len();
    v.retain(|t| t.name != name);
    assert_eq!(v.len() + 1, n, "{name} was one of the tensors");
    v
}

fn marker(name: &str, value: u32) -> E {
    E {
        name: name.into(),
        dtype: "I32",
        shape: vec![],
        data: value.to_le_bytes().to_vec(),
    }
}

#[test]
fn an_exl3_linear_opens_as_a_weight_over_its_trellis_with_scale_vectors_beside_it() {
    let d = exl3_dir(&base());
    let g = Gguf::open(d.path()).unwrap();
    let info = |n: &str| g.tensors().iter().find(|t| t.name == n).expect(n).clone();
    let w = info("blk.0.attn_q.weight");
    assert_eq!((w.dtype, &w.shape[..]), (DType::Exl3, &[128, 256][..]));
    // The weight is the trellis bytes, in the mapped file.
    assert_eq!(w.nbytes, 8 * 16 * 48 * 2);
    assert!(
        g.tensor_bytes("blk.0.attn_q.weight")
            .unwrap()
            .iter()
            .all(|&b| b == 0x10 + 48)
    );
    let suh = info("blk.0.attn_q.exl3_suh");
    let svh = info("blk.0.attn_q.exl3_svh");
    assert_eq!((suh.dtype, &suh.shape[..]), (DType::F16, &[128][..]));
    assert_eq!((svh.dtype, &svh.shape[..]), (DType::F16, &[256][..]));
    assert!(g.tensor_bytes(&suh.name).unwrap().iter().all(|&b| b == 2));
    assert!(g.tensor_bytes(&svh.name).unwrap().iter().all(|&b| b == 3));
    assert_eq!(
        g.exl3_weights().get("blk.0.attn_q.weight"),
        Some(&Exl3Weight {
            in_features: 128,
            out_features: 256,
            bits: 3,
            suh: "blk.0.attn_q.exl3_suh".into(),
            svh: "blk.0.attn_q.exl3_svh".into(),
        })
    );
    assert_eq!(g.exl3_weights().len(), 1);
    assert!(g.tensor_bytes("blk.0.attn_q.exl3_zzz").is_err());
}

#[test]
fn a_stored_lm_head_is_the_output_even_when_the_config_ties_embeddings() {
    let mut t = base();
    t.extend(linear("lm_head", 128, 128, 96));
    let d = dir(exl3_config(true), &t);
    let g = Gguf::open(d.path()).unwrap();
    let out = g
        .tensors()
        .iter()
        .find(|t| t.name == "output.weight")
        .unwrap();
    assert_eq!((out.dtype, &out.shape[..]), (DType::Exl3, &[128, 128][..]));
    assert_eq!(g.exl3_weights()["output.weight"].bits, 6);
}

#[test]
fn a_plain_tied_directory_still_drops_its_stored_head() {
    // The EXL3 rule changes nothing for a directory that does not declare EXL3.
    let mut t = vec![entry("model.embed_tokens.weight", "BF16", &[8, 4], 1)];
    t.push(entry("lm_head.weight", "BF16", &[8, 4], 2));
    let d = dir(config(true), &t);
    let g = Gguf::open(d.path()).unwrap();
    assert!(g.tensor_bytes("output.weight").is_err());
    assert!(g.exl3_weights().is_empty());
}

#[test]
fn a_linear_spread_over_shards_is_gathered() {
    let d = dir_with(exl3_config(false));
    let t = base();
    let (a, b) = t.split_at(2); // embedding and trellis | suh and svh
    let names = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];
    let mut map = serde_json::Map::new();
    for (part, name) in [a, b].into_iter().zip(names) {
        std::fs::write(d.path().join(name), st_file(part)).unwrap();
        for e in part {
            map.insert(e.name.clone(), json!(name));
        }
    }
    let index = json!({"metadata": {}, "weight_map": map});
    std::fs::write(d.path().join(INDEX), index.to_string()).unwrap();
    let g = Gguf::open(d.path()).unwrap();
    assert!(
        g.tensor_bytes("blk.0.attn_q.weight")
            .unwrap()
            .iter()
            .all(|&b| b == 0x10 + 48)
    );
    assert!(
        g.tensor_bytes("blk.0.attn_q.exl3_svh")
            .unwrap()
            .iter()
            .all(|&b| b == 3)
    );
}

#[test]
fn an_exl3_tensor_without_an_exl3_config_is_refused() {
    let d = dir(config(false), &base());
    assert!(
        open_err(&d).contains("no quantization_config"),
        "{}",
        open_err(&d)
    );
    // Another method's block is not EXL3's to read either.
    let mut c = config(false);
    c["quantization_config"] = json!({"quant_method": "gptq"});
    let d = dir(c, &base());
    assert!(
        open_err(&d).contains("no quantization_config"),
        "{}",
        open_err(&d)
    );
}

#[test]
fn a_config_that_declares_exl3_over_no_exl3_linear_is_refused() {
    let t = vec![entry("model.embed_tokens.weight", "BF16", &[8, 4], 1)];
    let e = refusal(&t);
    assert!(
        e.contains("no tensor in the directory is an EXL3 linear"),
        "{e}"
    );
}

#[test]
fn a_quantization_config_this_reader_does_not_know_is_refused() {
    let broken = |edit: &dyn Fn(&mut Value)| {
        let mut c = exl3_config(false);
        edit(&mut c["quantization_config"]);
        open_err(&dir(c, &base()))
    };
    let e = broken(&|q| q["version"] = json!("0.0.2"));
    assert!(e.contains("only EXL3 version \"0.0.1\""), "{e}");
    let e = broken(&|q| q["codebook"] = json!("mul1"));
    assert!(e.contains("\"codebook\""), "{e}");
    let e = broken(&|q| q["bits"] = json!("3"));
    assert!(e.contains("bits is not a number"), "{e}");
    let e = broken(&|q| q["head_bits"] = json!("six"));
    assert!(e.contains("head_bits"), "{e}");
    let e = broken(&|q| q["calibration"] = json!({"rows": 1, "text": 2}));
    assert!(e.contains("calibration"), "{e}");
    let e = broken(&|q| q["out_scales"] = json!(3));
    assert!(e.contains("out_scales"), "{e}");
    let e = broken(&|q| {
        q.as_object_mut().unwrap().remove("version");
    });
    assert!(e.contains("version"), "{e}");
}

#[test]
fn the_converters_targets_are_informational_so_a_head_of_16_bits_is_accepted() {
    let mut c = exl3_config(false);
    c["quantization_config"]["head_bits"] = json!(16);
    c["quantization_config"]["bits"] = json!(2.25);
    assert!(Gguf::open(dir(c, &base()).path()).is_ok());
}

#[test]
fn a_trellis_shape_that_overflows_beside_a_zero_dimension_is_refused() {
    // No bytes at all (a zero dimension), but `usize::MAX / 8` tiles in the other.
    let mut t = base();
    t[1] = entry(&format!("{Q}.trellis"), "I16", &[usize::MAX / 8, 0, 16], 0);
    let e = refusal(&t);
    assert!(e.contains("overflows usize bytes"), "{e}");
}

#[test]
fn an_incomplete_linear_is_refused_naming_what_is_missing() {
    let e = refusal(&without(base(), &format!("{Q}.suh")));
    assert!(e.contains("no suh"), "{e}");
    let e = refusal(&without(base(), &format!("{Q}.svh")));
    assert!(e.contains("no svh"), "{e}");
    let e = refusal(&without(base(), &format!("{Q}.trellis")));
    assert!(e.contains("no trellis"), "{e}");
}

#[test]
fn a_half_integer_or_out_of_range_width_is_refused_naming_it() {
    // 24 words per tile is 1.5 bits per weight.
    let mut t = vec![entry("model.embed_tokens.weight", "BF16", &[8, 4], 1)];
    t.extend(linear(Q, 128, 128, 24));
    let e = refusal(&t);
    assert!(
        e.contains("1.5 bits per weight") && e.contains("half-integer"),
        "{e}"
    );
    // 9 bits, and no bits at all.
    for (words, bits) in [(144, 9), (0, 0)] {
        let mut t = vec![entry("model.embed_tokens.weight", "BF16", &[8, 4], 1)];
        t.extend(linear(Q, 128, 128, words));
        let e = refusal(&t);
        assert!(
            e.contains(&format!("{bits} bits per weight is outside")),
            "{e}"
        );
    }
}

#[test]
fn widths_and_vectors_that_do_not_fit_the_trellis_are_refused() {
    let embd = || vec![entry("model.embed_tokens.weight", "BF16", &[8, 4], 1)];
    // 144 wide: whole tiles, but not whole Hadamard blocks.
    let mut t = embd();
    t.extend(linear(Q, 144, 128, 48));
    assert!(refusal(&t).contains("multiple of 128"), "{}", refusal(&t));
    // A trellis of the wrong rank.
    let mut t = embd();
    t.extend(linear(Q, 128, 128, 48));
    t[1] = entry(&format!("{Q}.trellis"), "I16", &[8, 8 * 48], 0);
    assert!(
        refusal(&t).contains("not [in / 16, out / 16, 16 * K]"),
        "{}",
        refusal(&t)
    );
    // suh one short, svh in the wrong dtype.
    let mut t = embd();
    t.extend(linear(Q, 128, 128, 48));
    t[2] = entry(&format!("{Q}.suh"), "F16", &[127], 2);
    assert!(refusal(&t).contains("input width 128"), "{}", refusal(&t));
    let mut t = embd();
    t.extend(linear(Q, 128, 128, 48));
    t[3] = entry(&format!("{Q}.svh"), "BF16", &[128], 3);
    assert!(refusal(&t).contains("output width 128"), "{}", refusal(&t));
}

#[test]
fn a_trellis_with_a_non_i16_dtype_is_refused() {
    for dtype in ["F32", "F16", "BF16"] {
        let mut t = vec![entry("model.embed_tokens.weight", "BF16", &[8, 4], 1)];
        t.extend(linear(Q, 128, 128, 48));
        t[1] = entry(&format!("{Q}.trellis"), dtype, &[8, 8, 48], 0);
        let e = refusal(&t);
        assert!(e.contains("not I16"), "{dtype}: {e}");
    }
}

#[test]
fn a_codebook_marker_is_validated_and_then_refused_naming_the_codebook() {
    let with = |m: E| {
        let mut t = base();
        t.push(m);
        refusal(&t)
    };
    let e = with(marker(&format!("{Q}.mcg"), 0xCBAC_1FED));
    assert!(
        e.contains("mcg codebook") && e.contains("not implemented"),
        "{e}"
    );
    let e = with(marker(&format!("{Q}.mul1"), 0x83DC_D12D));
    assert!(
        e.contains("mul1 codebook") && e.contains("not implemented"),
        "{e}"
    );
    // A marker holding anything else, or not a scalar int32, is a bad file, not a codebook.
    let e = with(marker(&format!("{Q}.mul1"), 7));
    assert!(e.contains("holds 0x7"), "{e}");
    let mut m = marker(&format!("{Q}.mcg"), 0xCBAC_1FED);
    m.shape = vec![1];
    assert!(with(m).contains("not an int32 scalar"));
    let mut m = entry(&format!("{Q}.mcg"), "F16", &[], 0);
    m.data = vec![0; 2];
    assert!(with(m).contains("not an int32 scalar"));
}

#[test]
fn a_bias_a_scale_and_packed_signs_are_refused_with_their_reason() {
    let with = |m: E| {
        let mut t = base();
        t.push(m);
        refusal(&t)
    };
    let e = with(entry(&format!("{Q}.bias"), "F16", &[256], 0));
    assert!(e.contains("has a bias"), "{e}");
    let e = with(entry(&format!("{Q}.scale"), "F16", &[1], 0));
    assert!(e.contains("per-tensor scale"), "{e}");
    let e = with(entry(&format!("{Q}.su"), "I16", &[8], 0));
    assert!(e.contains("legacy packed sign vector"), "{e}");
    let e = with(entry(&format!("{Q}.sv"), "I16", &[16], 0));
    assert!(e.contains("legacy packed sign vector"), "{e}");
}

#[test]
fn a_bias_on_a_linear_that_is_not_exl3_is_an_ordinary_tensor() {
    // qwen2-style biases sit beside a plain weight: only an EXL3 linear's own bias is refused.
    let mut t = base();
    t.push(entry(
        "model.layers.0.self_attn.k_proj.bias",
        "F16",
        &[4],
        0,
    ));
    let g = Gguf::open(exl3_dir(&t).path()).unwrap();
    assert!(g.tensor_bytes("blk.0.attn_k.bias").is_ok());
}

#[test]
fn plain_i16_and_i32_tensors_stay_refused() {
    let with = |m: E| {
        let mut t = base();
        t.push(m);
        refusal(&t)
    };
    let e = with(entry("model.layers.0.mlp.gate_proj.weight", "I16", &[8], 0));
    assert!(e.contains("dtype I16"), "{e}");
    let e = with(entry("model.layers.0.mlp.gate_proj.weight", "I32", &[8], 0));
    assert!(e.contains("dtype I32"), "{e}");
}

#[test]
fn a_head_stored_twice_is_refused() {
    let mut t = base();
    t.extend(linear("lm_head", 128, 128, 48));
    t.push(entry("lm_head.weight", "BF16", &[8, 4], 2));
    let e = refusal(&t);
    assert!(e.contains("duplicate tensor name 'output.weight'"), "{e}");
}

/// `tensors` with the `quantization_config.json` for them, after `edit` has changed it.
fn with_storage(tensors: &[E], edit: impl FnOnce(&mut Value)) -> tempfile::TempDir {
    let d = exl3_dir(tensors);
    let mut s = storage(tensors);
    edit(&mut s);
    std::fs::write(d.path().join("quantization_config.json"), s.to_string()).unwrap();
    d
}

#[test]
fn a_tensor_storage_that_matches_the_header_is_accepted() {
    let t = base();
    let d = with_storage(&t, |_| {});
    assert_eq!(Gguf::open(d.path()).unwrap().exl3_weights().len(), 1);
}

#[test]
fn a_tensor_storage_that_disagrees_with_the_header_is_refused() {
    let t = base();
    let e = open_err(&with_storage(&t, |s| {
        s["tensor_storage"][Q]["stored_tensors"][format!("{Q}.svh")]["shape"] = json!([255]);
    }));
    assert!(e.contains("disagrees with the header"), "{e}");
    let e = open_err(&with_storage(&t, |s| {
        s["tensor_storage"][Q]["stored_tensors"][format!("{Q}.suh")]["dtype"] =
            json!("torch.bfloat16");
    }));
    assert!(e.contains("disagrees with the header"), "{e}");
    let e = open_err(&with_storage(&t, |s| {
        s["tensor_storage"][Q]["stored_tensors"][format!("{Q}.suh")]["n_bytes"] = json!(1);
    }));
    assert!(e.contains("disagrees with the header"), "{e}");
    let e = open_err(&with_storage(&t, |s| {
        s["tensor_storage"][Q]["bits_per_weight"] = json!(4);
    }));
    assert!(
        e.contains("is 4 bits per weight, but its trellis is 3 bits"),
        "{e}"
    );
    let e = open_err(&with_storage(&t, |s| {
        s["tensor_storage"].as_object_mut().unwrap().remove(Q);
    }));
    assert!(e.contains("does not list the stored tensor"), "{e}");
    let e = open_err(&with_storage(&t, |s| {
        s["tensor_storage"][Q]
            .as_object_mut()
            .unwrap()
            .remove("quant_format");
    }));
    assert!(e.contains("does not mark"), "{e}");
    let e = open_err(&with_storage(&t, |s| {
        s["tensor_storage"]["model.ghost"] = json!({"stored_tensors": {"model.ghost.weight":
            {"shape": [1], "n_bytes": 2, "dtype": "torch.float16"}}});
    }));
    assert!(e.contains("which the weight files do not hold"), "{e}");
    let e = open_err(&with_storage(&t, |s| {
        s["tensor_storage"][Q]["mul1_multiplier"] = json!(0x83DC_D12D_u32);
    }));
    assert!(e.contains("a codebook other than 3inst"), "{e}");
}

#[test]
fn a_tensor_storage_naming_an_exl3_module_the_files_lack_is_refused() {
    let t = base();
    let e = open_err(&with_storage(&t, |s| {
        s["tensor_storage"]["model.embed_tokens"]["quant_format"] = json!("exl3");
        s["tensor_storage"]["model.embed_tokens"]["bits_per_weight"] = json!(3);
    }));
    assert!(e.contains("has no such linear"), "{e}");
}

#[test]
fn a_null_quantization_config_opens_an_unquantized_directory() {
    let mut cfg = config(false);
    cfg["quantization_config"] = Value::Null;
    let tensors = vec![entry("model.embed_tokens.weight", "BF16", &[8, 4], 1)];
    let d = dir(cfg, &tensors);
    let g = Gguf::open(d.path()).unwrap();
    assert!(g.exl3_weights().is_empty());

    // A non-null, non-object `quantization_config` is still refused as malformed.
    let mut bad_cfg = config(false);
    bad_cfg["quantization_config"] = json!(42);
    let e = open_err(&dir(bad_cfg, &tensors));
    assert!(e.contains("quantization_config is not an object"), "{e}");
}

#[cfg(unix)]
#[test]
fn a_dangling_quantization_config_json_symlink_is_refused_for_exl3() {
    use std::os::unix::fs::symlink;

    let d = exl3_dir(&base());
    symlink(
        d.path().join("missing-target"),
        d.path().join(layout::QUANTIZATION_CONFIG),
    )
    .unwrap();
    let e = open_err(&d);
    assert!(e.contains(layout::QUANTIZATION_CONFIG), "{e}");
}

/// The real EXL3 model `turboderp/Qwen3-0.6B-exl3` at `3.0bpw`: set `INFR_EXL3_DUMP_MODEL` to its
/// directory (the variable the comparison with ExLlamaV3's tensor dumps reads too). Skipped, with
/// this message, when it is unset or the directory is absent.
#[test]
fn the_real_qwen3_exl3_model_reads_as_197_linears() {
    // As the other model-backed tests: where `INFR_TEST_REQUIRE_MODELS` requires models, a missing
    // one fails the test instead of skipping it.
    let required = infr_testkit::RequireModels::from_env().fails_missing_required();
    let dir = std::env::var_os("INFR_EXL3_DUMP_MODEL").map(std::path::PathBuf::from);
    let Some(dir) = dir.filter(|d| d.is_dir()) else {
        assert!(
            !required,
            "INFR_EXL3_DUMP_MODEL does not name the Qwen3-0.6B EXL3 3.0bpw directory, and \
             INFR_TEST_REQUIRE_MODELS requires it"
        );
        infr_testkit::note_skip(
            &"INFR_EXL3_DUMP_MODEL is unset or not a directory (the Qwen3-0.6B EXL3 3.0bpw directory)",
        );
        return;
    };
    let g = Gguf::open(&dir).unwrap();
    let w = g.exl3_weights();
    // 28 layers of seven linears, and the head.
    assert_eq!(w.len(), 28 * 7 + 1);
    let mut bits = std::collections::BTreeSet::new();
    for (name, e) in w {
        bits.insert(e.bits);
        let info = g.tensors().iter().find(|t| &t.name == name).unwrap();
        assert_eq!(info.dtype, DType::Exl3, "{name}");
        assert_eq!(info.shape, [e.in_features, e.out_features], "{name}");
        assert_eq!(
            info.nbytes,
            e.in_features * e.out_features * usize::from(e.bits) / 8,
            "{name}"
        );
        for (side, len) in [(&e.suh, e.in_features), (&e.svh, e.out_features)] {
            let s = g.tensors().iter().find(|t| &t.name == side).unwrap();
            assert_eq!((s.dtype, &s.shape[..]), (DType::F16, &[len][..]), "{side}");
        }
    }
    assert_eq!(bits.into_iter().collect::<Vec<_>>(), [3, 6]);
    let head = &w["output.weight"];
    assert_eq!(
        (head.in_features, head.out_features, head.bits),
        (1024, 151936, 6)
    );
    let q = &w["blk.0.attn_q.weight"];
    assert_eq!((q.in_features, q.out_features, q.bits), (1024, 2048, 3));
    let down = &w["blk.0.ffn_down.weight"];
    assert_eq!(
        (down.in_features, down.out_features, down.bits),
        (3072, 1024, 3)
    );
    // No codebook marker anywhere: every linear is 3inst.
    assert!(
        g.tensors()
            .iter()
            .all(|t| !t.name.ends_with(".mcg") && !t.name.ends_with(".mul1"))
    );
    // The embedding is the plain F16 table, and its head is the stored one, not tied.
    let embd = g
        .tensors()
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .unwrap();
    assert_eq!(
        (embd.dtype, &embd.shape[..]),
        (DType::F16, &[1024, 151936][..])
    );
}
