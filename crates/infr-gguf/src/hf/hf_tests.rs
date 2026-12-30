//! Synthetic Hugging Face directories: a two-layer-shaped qwen3 with a handful of tensors, written
//! as one file or as shards, and a three-layer lfm3 with one layer of each kind.

use super::*;
use crate::safetensors::tests::file;
use infr_core::{WeightSource, loader::MetaValue, tensor::DType};
use serde_json::json;
use std::collections::BTreeMap;

/// One tensor to write: HF name, dtype name, shape, and a fill byte so every tensor's bytes differ.
struct T(&'static str, &'static str, &'static [usize], u8);

const TENSORS: &[T] = &[
    T("model.embed_tokens.weight", "BF16", &[8, 4], 1),
    T("lm_head.weight", "BF16", &[8, 4], 2),
    T("model.norm.weight", "F32", &[4], 3),
    T("model.layers.0.input_layernorm.weight", "BF16", &[4], 4),
    T("model.layers.0.self_attn.q_proj.weight", "F16", &[6, 4], 5),
    T("model.layers.0.mlp.down_proj.weight", "BF16", &[4, 6], 6),
];

fn elem(dtype: &str) -> usize {
    if dtype == "F32" { 4 } else { 2 }
}

/// A safetensors file holding `tensors`, each filled with its own byte.
fn st_bytes(tensors: &[&T]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), json!({"format": "pt"}));
    let mut data = Vec::new();
    for t in tensors {
        let n = t.2.iter().product::<usize>() * elem(t.1);
        header.insert(
            t.0.into(),
            json!({"dtype": t.1, "shape": t.2, "data_offsets": [data.len(), data.len() + n]}),
        );
        data.extend(std::iter::repeat_n(t.3, n));
    }
    file(&Value::Object(header).to_string(), &data)
}

pub(super) fn config(tied: bool) -> Value {
    json!({
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_act": "silu",
        "hidden_size": 4,
        "intermediate_size": 6,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
        "rope_scaling": null,
        "tie_word_embeddings": tied,
        "bos_token_id": 5,
        "eos_token_id": 6,
        "vocab_size": 8,
    })
}

fn tokenizer() -> Value {
    json!({
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": tokenizer::QWEN2_SPLIT},
             "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
             "use_regex": false}
        ]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": false,
                           "trim_offsets": false, "use_regex": false},
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                    "use_regex": false},
        "model": {"type": "BPE", "byte_fallback": false,
                  "vocab": {"a": 0, "b": 1, "ab": 2, "Ġ": 3, "Ġa": 4},
                  "merges": [["a", "b"], ["Ġ", "a"], ["a b", "c"]]},
        "added_tokens": [
            {"id": 5, "content": "<|endoftext|>", "special": true, "normalized": false},
            {"id": 6, "content": "<|im_end|>", "special": true, "normalized": false},
            {"id": 7, "content": "<think>", "special": false, "normalized": false}
        ]
    })
}

/// A fresh directory holding the config and tokenizer files.
pub(super) fn dir_with(cfg: Value) -> tempfile::TempDir {
    dir_with_tokenizer(cfg, tokenizer())
}

/// [`dir_with`], with `tok` as its `tokenizer.json`.
fn dir_with_tokenizer(cfg: Value, tok: Value) -> tempfile::TempDir {
    let d = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
    let w = |n: &str, v: &Value| std::fs::write(d.path().join(n), v.to_string()).unwrap();
    w("config.json", &cfg);
    w("tokenizer.json", &tok);
    w(
        "tokenizer_config.json",
        &json!({"add_bos_token": false, "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>", "bos_token": null,
                "clean_up_tokenization_spaces": false,
                "chat_template": "{{ messages }}"}),
    );
    d
}

fn single(tied: bool) -> tempfile::TempDir {
    let d = dir_with(config(tied));
    let all: Vec<&T> = TENSORS.iter().collect();
    std::fs::write(d.path().join(SINGLE), st_bytes(&all)).unwrap();
    d
}

/// `TENSORS` split over two shards, with the index naming them.
fn sharded() -> tempfile::TempDir {
    let d = dir_with(config(false));
    let (a, b) = TENSORS.split_at(3);
    let names = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];
    let mut map = serde_json::Map::new();
    for (part, name) in [a, b].into_iter().zip(names) {
        let part: Vec<&T> = part.iter().collect();
        std::fs::write(d.path().join(name), st_bytes(&part)).unwrap();
        for t in part {
            map.insert(t.0.into(), json!(name));
        }
    }
    write_index(&d, Value::Object(map));
    d
}

fn write_index(d: &tempfile::TempDir, map: Value) {
    let index = json!({"metadata": {}, "weight_map": map});
    std::fs::write(d.path().join(INDEX), index.to_string()).unwrap();
}

pub(super) fn open_err(d: &tempfile::TempDir) -> String {
    match Gguf::open(d.path()) {
        Ok(_) => panic!("must be refused"),
        Err(e) => e.to_string(),
    }
}

/// Every mapped tensor reads back as the bytes written for its HF source, under its GGUF name
/// and with its dimensions reversed.
fn assert_tensors(g: &Gguf, with_output: bool) {
    let expect = [
        ("token_embd.weight", DType::Bf16, vec![4, 8], 1u8),
        ("output.weight", DType::Bf16, vec![4, 8], 2),
        ("output_norm.weight", DType::F32, vec![4], 3),
        ("blk.0.attn_norm.weight", DType::Bf16, vec![4], 4),
        ("blk.0.attn_q.weight", DType::F16, vec![4, 6], 5),
        ("blk.0.ffn_down.weight", DType::Bf16, vec![6, 4], 6),
    ];
    let mut n = 0;
    for (name, dtype, shape, fill) in expect {
        if name == "output.weight" && !with_output {
            assert!(g.tensor_bytes(name).is_err(), "a tied head is dropped");
            continue;
        }
        let info = g.tensors().iter().find(|t| t.name == name).expect(name);
        assert_eq!((info.dtype, &info.shape), (dtype, &shape), "{name}");
        let bytes = g.tensor_bytes(name).unwrap();
        assert_eq!(bytes.len(), info.nbytes);
        assert!(
            bytes.iter().all(|&b| b == fill),
            "{name} reads its own bytes"
        );
        let arc = g.tensor_bytes_arc(name).unwrap();
        assert_eq!(&*arc, bytes);
        n += 1;
    }
    assert_eq!(g.tensors().len(), n, "no tensor beyond the mapped set");
}

#[test]
fn a_single_file_directory_loads_under_gguf_names() {
    let d = single(false);
    let g = Gguf::open(d.path()).unwrap();
    assert_tensors(&g, true);
    assert_eq!(g.shard_handles().len(), 1);
}

#[cfg(windows)]
#[test]
fn every_weight_file_of_a_directory_refuses_a_writer() {
    let d = sharded();
    let g = Gguf::open(d.path()).unwrap();
    let handles = g.shard_handles();
    assert_eq!(handles.len(), 2);
    for h in handles {
        crate::tests::assert_writer_refused(h.path);
    }
}

#[test]
fn a_tied_head_is_left_out_as_transformers_ignores_it() {
    let d = single(true);
    assert_tensors(&Gguf::open(d.path()).unwrap(), false);
}

#[test]
fn a_sharded_directory_loads_every_shard() {
    let d = sharded();
    let g = Gguf::open(d.path()).unwrap();
    assert_tensors(&g, true);
    let handles = g.shard_handles();
    assert_eq!(handles.len(), 2);
    // The second shard's tensors are addressed past the first file, so the disk tier reading
    // `tensor_file_range` lands in the right file.
    let first_len = handles[0].stamp.len;
    let (off, _) = g.tensor_file_range("blk.0.ffn_down.weight").unwrap();
    assert!(off > first_len);
}

#[test]
fn config_maps_onto_the_qwen3_keys() {
    let d = single(false);
    let g = Gguf::open(d.path()).unwrap();
    let md = g.metadata();
    assert_eq!(md.str("general.architecture"), Some("qwen3"));
    for (k, v) in [
        ("qwen3.block_count", 1),
        ("qwen3.embedding_length", 4),
        ("qwen3.feed_forward_length", 6),
        ("qwen3.attention.head_count", 2),
        ("qwen3.attention.head_count_kv", 1),
        ("qwen3.attention.key_length", 2),
        ("qwen3.attention.value_length", 2),
        ("qwen3.context_length", 64),
    ] {
        assert_eq!(md.u64(k), Some(v), "{k}");
    }
    assert_eq!(
        md.get("qwen3.attention.layer_norm_rms_epsilon"),
        Some(&MetaValue::F64(f64::from(1e-6f32)))
    );
    assert_eq!(md.get("qwen3.rope.freq_base"), Some(&MetaValue::F64(1e6)));
    assert!(md.get("qwen3.rope.scaling.type").is_none());
}

#[test]
fn yarn_scaling_maps_and_an_unknown_scaling_type_is_refused() {
    let mut cfg = config(false);
    cfg["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0,
                                 "original_max_position_embeddings": 32});
    let md = config::metadata(config::Arch::Qwen3, &cfg).unwrap();
    assert_eq!(md.str("qwen3.rope.scaling.type"), Some("yarn"));
    assert_eq!(
        md.get("qwen3.rope.scaling.factor"),
        Some(&MetaValue::F64(4.0))
    );
    assert_eq!(
        md.u64("qwen3.rope.scaling.original_context_length"),
        Some(32)
    );
    cfg["rope_scaling"] = json!({"type": "longrope", "factor": 4.0});
    let e = config::metadata(config::Arch::Qwen3, &cfg)
        .unwrap_err()
        .to_string();
    assert!(e.contains("\"longrope\""), "{e}");
}

#[test]
fn the_tokenizer_maps_onto_the_gguf_vocabulary() {
    let d = single(false);
    let g = Gguf::open(d.path()).unwrap();
    let md = g.metadata();
    let strs = |k: &str| -> Vec<String> {
        md.get(k)
            .and_then(MetaValue::as_arr)
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(md.str("tokenizer.ggml.model"), Some("gpt2"));
    assert_eq!(md.str("tokenizer.ggml.pre"), Some("qwen2"));
    assert_eq!(
        strs("tokenizer.ggml.tokens"),
        [
            "a",
            "b",
            "ab",
            "Ġ",
            "Ġa",
            "<|endoftext|>",
            "<|im_end|>",
            "<think>"
        ]
    );
    let types: Vec<i64> = md
        .get("tokenizer.ggml.token_type")
        .and_then(MetaValue::as_arr)
        .unwrap()
        .iter()
        .map(|v| match v {
            MetaValue::I64(t) => *t,
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(types, [1, 1, 1, 1, 1, 3, 3, 4]);
    assert_eq!(strs("tokenizer.ggml.merges"), ["a b", "Ġ a", "aĠb c"]);
    // eos from tokenizer_config's text, pad likewise, bos from config.json's id.
    assert_eq!(md.u64("tokenizer.ggml.eos_token_id"), Some(6));
    assert_eq!(md.u64("tokenizer.ggml.padding_token_id"), Some(5));
    assert_eq!(md.u64("tokenizer.ggml.bos_token_id"), Some(5));
    assert_eq!(
        md.get("tokenizer.ggml.add_bos_token"),
        Some(&MetaValue::Bool(false))
    );
    assert_eq!(g.chat_template(), Some("{{ messages }}"));
}

/// A directory whose embedding is `embd` (HF shape) and whose `config.json` says `vocab_size`.
fn with_embedding(embd: &'static [usize], vocab_size: Value) -> tempfile::TempDir {
    let mut cfg = config(true);
    cfg["vocab_size"] = vocab_size;
    let d = dir_with(cfg);
    let t = T("model.embed_tokens.weight", "BF16", embd, 1);
    std::fs::write(d.path().join(SINGLE), st_bytes(&[&t])).unwrap();
    d
}

#[test]
fn ids_past_the_tokens_are_padding_entries() {
    let d = with_embedding(&[10, 4], json!(10));
    let g = Gguf::open(d.path()).unwrap();
    let toks = g.metadata().get("tokenizer.ggml.tokens").unwrap();
    let toks = toks.as_arr().unwrap();
    assert_eq!(toks.len(), 10);
    assert_eq!(toks[9].as_str(), Some("[PAD9]"));
}

#[test]
fn a_vocab_size_the_embedding_does_not_have_is_refused() {
    // A hostile `vocab_size` must not size anything: it is checked against the embedding.
    let e = open_err(&with_embedding(&[8, 4], json!(1_000_000_000_000u64)));
    assert!(e.contains("vocab_size = 1000000000000"), "{e}");
    let e = open_err(&with_embedding(&[8, 4], json!(9)));
    assert!(e.contains("has 8 rows"), "{e}");
}

#[test]
fn an_embedding_taller_than_the_vocabulary_cap_is_refused() {
    // One column, so the file stays small while the row count passes the cap.
    let d = with_embedding(&[tokenizer::MAX_VOCAB + 1, 1], Value::Null);
    let e = open_err(&d);
    assert!(e.contains("-entry cap"), "{e}");
}

#[test]
fn a_directory_without_a_token_embedding_is_refused() {
    let d = dir_with(config(false));
    let t = T("model.norm.weight", "F32", &[4], 3);
    std::fs::write(d.path().join(SINGLE), st_bytes(&[&t])).unwrap();
    assert!(open_err(&d).contains("no token embedding"));
}

#[test]
fn a_directory_declaring_yarn_carries_it_into_the_metadata() {
    // Whatever `Config` then does with the keys (apply, warn or refuse), it has to see them.
    let mut cfg = config(false);
    cfg["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0,
                                 "original_max_position_embeddings": 32768});
    let d = dir_with(cfg);
    let all: Vec<&T> = TENSORS.iter().collect();
    std::fs::write(d.path().join(SINGLE), st_bytes(&all)).unwrap();
    let g = Gguf::open(d.path()).unwrap();
    let md = g.metadata();
    assert_eq!(md.str("qwen3.rope.scaling.type"), Some("yarn"));
    assert_eq!(
        md.get("qwen3.rope.scaling.factor"),
        Some(&MetaValue::F64(4.0))
    );
    assert_eq!(
        md.u64("qwen3.rope.scaling.original_context_length"),
        Some(32768)
    );
}

#[test]
fn linear_or_yarn_scaling_without_a_factor_says_so() {
    for ty in ["linear", "yarn"] {
        let mut cfg = config(false);
        cfg["rope_scaling"] = json!({"rope_type": ty});
        let e = config::metadata(config::Arch::Qwen3, &cfg)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&format!("{ty} rope scaling has no factor")),
            "{e}"
        );
    }
}

#[test]
fn chat_template_json_is_read_when_there_is_no_jinja_file() {
    let d = single(false);
    let w = |name: &str, text: &str| std::fs::write(d.path().join(name), text).unwrap();
    w(
        "chat_template.json",
        &json!({"chat_template": "from json"}).to_string(),
    );
    assert_eq!(
        Gguf::open(d.path()).unwrap().chat_template(),
        Some("from json")
    );
    // A `.jinja` file wins over both; an `additional_chat_templates/` with no templates in it
    // changes nothing, and one holding a `.jinja` template is refused.
    w("chat_template.jinja", "from jinja");
    let extra = d.path().join("additional_chat_templates");
    std::fs::create_dir(&extra).unwrap();
    std::fs::write(extra.join("README.md"), "not a template").unwrap();
    assert_eq!(
        Gguf::open(d.path()).unwrap().chat_template(),
        Some("from jinja")
    );
    std::fs::write(extra.join("tools.jinja"), "{{ tools }}").unwrap();
    assert!(open_err(&d).contains("named additional chat templates"));
}

#[test]
fn cls_and_sep_stand_in_for_a_missing_bos_and_eos() {
    let d = single(false);
    std::fs::write(
        d.path().join("tokenizer_config.json"),
        json!({"bos_token": null, "cls_token": "<|im_end|>",
               "eos_token": "", "sep_token": "<|endoftext|>"})
        .to_string(),
    )
    .unwrap();
    let g = Gguf::open(d.path()).unwrap();
    // Without the fallback, bos would come from config.json (5) and eos too (6).
    assert_eq!(g.metadata().u64("tokenizer.ggml.bos_token_id"), Some(6));
    assert_eq!(g.metadata().u64("tokenizer.ggml.eos_token_id"), Some(5));
}

#[test]
fn an_unsupported_architecture_is_refused_by_name() {
    let mut cfg = config(false);
    cfg["architectures"] = json!(["LlamaForCausalLM"]);
    let d = dir_with(cfg);
    let e = open_err(&d);
    assert!(e.contains("LlamaForCausalLM"), "{e}");
}

#[test]
fn pickle_weights_are_refused_by_name() {
    let d = dir_with(config(false));
    std::fs::write(d.path().join("pytorch_model.bin"), b"not read").unwrap();
    let e = open_err(&d);
    assert!(
        e.contains("pickle") && e.contains("pytorch_model.bin"),
        "{e}"
    );
}

/// A `Qwen2ForCausalLM` checkout maps to `qwen2`, its q/k/v biases under the GGUF bias names,
/// and the qwen3-only q/k norms are refused as unknown tensors rather than carried along.
#[test]
fn a_qwen2_directory_maps_its_biases_and_refuses_qk_norms() {
    let mut cfg = config(false);
    cfg["architectures"] = json!(["Qwen2ForCausalLM"]);
    let d = dir_with(cfg.clone());
    let tensors = [
        T("model.embed_tokens.weight", "BF16", &[8, 4], 1),
        T("model.layers.0.self_attn.q_proj.bias", "BF16", &[4], 2),
        T("model.layers.0.self_attn.k_proj.bias", "BF16", &[2], 3),
        T("model.layers.0.self_attn.v_proj.bias", "BF16", &[2], 4),
    ];
    let all: Vec<&T> = tensors.iter().collect();
    std::fs::write(d.path().join(SINGLE), st_bytes(&all)).unwrap();
    let g = Gguf::open(d.path()).unwrap();
    assert_eq!(g.metadata().str("general.architecture"), Some("qwen2"));
    assert_eq!(g.metadata().u64("qwen2.block_count"), Some(1));
    for (name, fill) in [
        ("blk.0.attn_q.bias", 2u8),
        ("blk.0.attn_k.bias", 3),
        ("blk.0.attn_v.bias", 4),
    ] {
        assert!(
            g.tensor_bytes(name).unwrap().iter().all(|&b| b == fill),
            "{name}"
        );
    }

    let d = dir_with(cfg);
    let t = T("model.layers.0.self_attn.q_norm.weight", "BF16", &[2], 0);
    std::fs::write(d.path().join(SINGLE), st_bytes(&[&t])).unwrap();
    let e = open_err(&d);
    assert!(e.contains("model.layers.0.self_attn.q_norm.weight"), "{e}");
}

#[test]
fn an_unknown_tensor_is_refused_by_name() {
    let d = dir_with(config(false));
    let t = T("model.layers.0.mystery.weight", "F32", &[1], 0);
    std::fs::write(d.path().join(SINGLE), st_bytes(&[&t])).unwrap();
    let e = open_err(&d);
    assert!(e.contains("model.layers.0.mystery.weight"), "{e}");
}

#[test]
fn a_shard_name_outside_the_directory_is_refused() {
    let d = sharded();
    write_index(&d, json!({"model.norm.weight": "../model.safetensors"}));
    let e = open_err(&d);
    assert!(e.contains("not a .safetensors file name"), "{e}");
}

#[test]
fn a_shard_that_disagrees_with_the_index_is_refused() {
    let d = sharded();
    let mut map = serde_json::Map::new();
    for t in TENSORS {
        map.insert(t.0.into(), json!("model-00001-of-00002.safetensors"));
    }
    write_index(&d, Value::Object(map));
    let e = open_err(&d);
    assert!(e.contains("does not hold"), "{e}");
    // And the other way: the second shard holds tensors the index never assigns it.
    let mut map = serde_json::Map::new();
    for t in &TENSORS[..3] {
        map.insert(t.0.into(), json!("model-00001-of-00002.safetensors"));
    }
    map.insert(
        TENSORS[3].0.into(),
        json!("model-00002-of-00002.safetensors"),
    );
    write_index(&d, Value::Object(map));
    let e = open_err(&d);
    assert!(e.contains("does not assign"), "{e}");
}

#[test]
fn a_tokenizer_with_another_pre_tokenizer_is_refused() {
    let d = single(false);
    let mut tok = tokenizer();
    tok["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!("\\s+");
    std::fs::write(d.path().join("tokenizer.json"), tok.to_string()).unwrap();
    let e = open_err(&d);
    assert!(e.contains("`qwen2` pre-type"), "{e}");
}

#[test]
fn a_tokenizer_whose_ignore_merges_does_not_match_its_pre_type_is_refused() {
    let d = single(false);
    let mut tok = tokenizer();
    tok["model"]["ignore_merges"] = json!(true);
    std::fs::write(d.path().join("tokenizer.json"), tok.to_string()).unwrap();
    let e = open_err(&d);
    assert!(e.contains("ignore_merges = false"), "{e}");
}

/// An `Lfm3ForCausalLM` config with one conv, one full-attention and one sliding layer, a
/// 4-wide head and a partial rope rotating half of it.
fn lfm3_config() -> Value {
    json!({
        "architectures": ["Lfm3ForCausalLM"],
        "hidden_size": 4,
        "intermediate_size": 6,
        "num_hidden_layers": 3,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "max_position_embeddings": 64,
        "norm_eps": 1e-5,
        "layer_types": ["conv", "full_attention", "sliding_attention"],
        "rope_parameters": {
            "full_attention": {"rope_type": "default", "rope_theta": 1000000.0,
                               "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000}
        },
        "sliding_window": 8,
        "conv_L_cache": 3,
        "tie_word_embeddings": true,
        "vocab_size": 8,
    })
}

/// [`tokenizer`] as an LFM3 checkout writes it: the llama3 split, merges ignored.
fn lfm3_tokenizer() -> Value {
    let mut tok = tokenizer();
    tok["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(tokenizer::LLAMA3_SPLIT);
    tok["model"]["ignore_merges"] = json!(true);
    tok
}

const LFM3_TENSORS: &[T] = &[
    T("model.embed_tokens.weight", "BF16", &[8, 4], 1),
    T("model.embedding_norm.weight", "BF16", &[4], 2),
    T("model.layers.0.conv.conv.weight", "BF16", &[4, 1, 3], 3),
    T("model.layers.0.conv.in_proj.weight", "BF16", &[12, 4], 4),
    T(
        "model.layers.1.self_attn.gate_proj.weight",
        "BF16",
        &[1, 4],
        5,
    ),
    T("model.layers.1.post_operator_norm.weight", "BF16", &[4], 6),
    T("model.layers.2.feed_forward.w2.weight", "BF16", &[4, 6], 7),
];

/// A directory holding `cfg`, the LFM3 tokenizer and `tensors`.
fn lfm3_dir(cfg: Value, tensors: &[T]) -> tempfile::TempDir {
    let d = dir_with_tokenizer(cfg, lfm3_tokenizer());
    let all: Vec<&T> = tensors.iter().collect();
    std::fs::write(d.path().join(SINGLE), st_bytes(&all)).unwrap();
    d
}

/// An LFM3 directory loads as `LFM3Model` converts it: the GGUF names, the conv weight without
/// its size-1 dimension, the per-layer keys, and a built `rope_freqs`.
#[test]
fn an_lfm3_directory_loads_as_the_converter_writes_it() {
    let d = lfm3_dir(lfm3_config(), LFM3_TENSORS);
    let g = Gguf::open(d.path()).unwrap();
    for (name, shape, fill) in [
        ("token_embd.weight", vec![4, 8], 1u8),
        ("output_norm.weight", vec![4], 2),
        ("blk.0.shortconv.conv.weight", vec![3, 4], 3),
        ("blk.0.shortconv.in_proj.weight", vec![4, 12], 4),
        ("blk.1.attn_gate.weight", vec![4, 1], 5),
        ("blk.1.post_attention_norm.weight", vec![4], 6),
        ("blk.2.ffn_down.weight", vec![6, 4], 7),
    ] {
        let info = g.tensors().iter().find(|t| t.name == name).expect(name);
        assert_eq!(info.shape, shape, "{name}");
        assert!(
            g.tensor_bytes(name).unwrap().iter().all(|&b| b == fill),
            "{name}"
        );
    }

    // `rope_freqs`: two pairs per head, the first rotated, the second held still.
    let rf = g
        .tensors()
        .iter()
        .find(|t| t.name == "rope_freqs.weight")
        .unwrap();
    assert_eq!((rf.dtype, &rf.shape), (DType::F32, &vec![2]));
    let want: Vec<u8> = [1.0f32, 1e30]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(g.tensor_bytes("rope_freqs.weight").unwrap(), &want[..]);
    let arc = g.tensor_bytes_arc("rope_freqs.weight").unwrap();
    assert_eq!(&arc[..], &want[..]);
    // It is in no file, so a second reader never gets a range for it, and releasing its pages
    // is a no-op that keeps the bytes.
    assert!(arc.file_range().is_none());
    let e = g.tensor_file_range("rope_freqs.weight").unwrap_err();
    assert!(e.to_string().contains("built at load"), "{e}");
    arc.release_resident().unwrap();
    assert_eq!(&arc[..], &want[..]);
    assert_eq!(g.tensors().len(), LFM3_TENSORS.len() + 1);

    let md = g.metadata();
    assert_eq!(md.str("general.architecture"), Some("lfm3"));
    assert_eq!(md.str("tokenizer.ggml.pre"), Some("lfm2"));
    assert_eq!(
        md.get("lfm3.attention.head_count_kv"),
        Some(&MetaValue::Arr(vec![
            MetaValue::I64(0),
            MetaValue::I64(1),
            MetaValue::I64(1)
        ]))
    );
    assert_eq!(
        md.get("lfm3.attention.sliding_window_pattern"),
        Some(&MetaValue::Arr(vec![
            MetaValue::Bool(false),
            MetaValue::Bool(false),
            MetaValue::Bool(true)
        ]))
    );
    for (k, v) in [
        ("lfm3.block_count", 3),
        ("lfm3.rope.dimension_count", 4),
        ("lfm3.attention.key_length", 4),
        ("lfm3.attention.sliding_window", 8),
        ("lfm3.shortconv.l_cache", 3),
    ] {
        assert_eq!(md.u64(k), Some(v), "{k}");
    }
    assert_eq!(md.get("lfm3.rope.freq_base"), Some(&MetaValue::F64(1e6)));
    assert_eq!(
        md.get("lfm3.rope.freq_base_swa"),
        Some(&MetaValue::F64(1e4))
    );
}

#[test]
fn an_lfm3_conv_weight_whose_middle_dimension_is_not_one_is_refused() {
    let t = [T("model.layers.0.conv.conv.weight", "BF16", &[4, 2, 3], 3)];
    let mut tensors: Vec<T> = vec![T("model.embed_tokens.weight", "BF16", &[8, 4], 1)];
    tensors.extend(t);
    let e = open_err(&lfm3_dir(lfm3_config(), &tensors));
    assert!(e.contains("not [channels, 1, width]"), "{e}");
}

#[test]
fn an_lfm3_config_the_converter_cannot_express_is_refused() {
    let refused = |edit: &dyn Fn(&mut Value), want: &str| {
        let mut cfg = lfm3_config();
        edit(&mut cfg);
        let e = open_err(&lfm3_dir(cfg, LFM3_TENSORS));
        assert!(e.contains(want), "{want}: {e}");
    };
    refused(
        &|c| c["layer_types"] = json!(["conv", "full_attention"]),
        "2 entries for 3 layers",
    );
    refused(
        &|c| c["layer_types"][0] = json!("linear_attention"),
        "layer type \"linear_attention\"",
    );
    refused(
        &|c| c["rope_parameters"]["full_attention"]["rope_type"] = json!("yarn"),
        "full_attention rope type \"yarn\"",
    );
    refused(
        &|c| c["rope_parameters"]["sliding_attention"]["partial_rotary_factor"] = json!(0.5),
        "sliding_attention partial_rotary_factor",
    );
    refused(
        &|c| c["rope_parameters"]["full_attention"]["partial_rotary_factor"] = json!(0.25),
        "rotates no pair",
    );
    refused(
        &|c| c["rope_parameters"] = json!({"rope_theta": 10000}),
        "needs rope_parameters.full_attention",
    );
}

#[test]
fn an_lfm3_bias_is_refused_by_name() {
    let tensors = [
        T("model.embed_tokens.weight", "BF16", &[8, 4], 1),
        T("model.layers.1.self_attn.q_proj.bias", "BF16", &[4], 2),
    ];
    let e = open_err(&lfm3_dir(lfm3_config(), &tensors));
    assert!(e.contains("model.layers.1.self_attn.q_proj.bias"), "{e}");
}

#[test]
fn a_built_tensor_never_shadows_a_name_or_misstates_its_size() {
    let d = single(false);
    let built = |name: &str, bytes: usize| {
        let info = TensorInfo {
            name: name.to_string(),
            shape: vec![2],
            dtype: DType::F32,
            offset: 0,
            nbytes: bytes,
        };
        vec![(info, std::sync::Arc::from(vec![0u8; bytes]))]
    };
    let g = Gguf::open(d.path()).unwrap();
    let e = g.with_built(built("output_norm.weight", 8)).err().unwrap();
    assert!(e.to_string().contains("would shadow"), "{e}");
    let g = Gguf::open(d.path()).unwrap();
    let e = g.with_built(built("extra.weight", 12)).err().unwrap();
    assert!(e.to_string().contains("holds 12 bytes, not the 8"), "{e}");
    let g = Gguf::open(d.path()).unwrap();
    let g = g.with_built(built("extra.weight", 8)).unwrap();
    assert_eq!(g.tensor_bytes("extra.weight").unwrap(), &[0u8; 8]);
}

#[test]
fn a_sharded_index_streams_tensor_sets_and_ignores_extra_keys() {
    let body = br#"{"metadata": {"total_size": 7, "nested": [1, {"y": null}]},
        "weight_map": {
            "a": "m-1.safetensors",
            "b": "m-2.safetensors",
            "c": "m-1.safetensors"
        },
        "extra": 5}"#;
    let files = layout::read_index_files(&body[..], MAX_INDEX_BYTES).unwrap();
    let want: BTreeMap<String, BTreeSet<String>> = BTreeMap::from([
        (
            "m-1.safetensors".to_string(),
            BTreeSet::from(["a".to_string(), "c".to_string()]),
        ),
        (
            "m-2.safetensors".to_string(),
            BTreeSet::from(["b".to_string()]),
        ),
    ]);
    assert_eq!(files, want);
}

#[test]
fn duplicate_tensor_keys_in_weight_map_are_refused() {
    let same_shard = br#"{"weight_map": {"a": "m-1.safetensors", "a": "m-1.safetensors"}}"#;
    let e = layout::read_index_files(&same_shard[..], MAX_INDEX_BYTES)
        .unwrap_err()
        .to_string();
    assert!(e.contains(r#"duplicate tensor "a""#), "{e}");

    let diff_shard = br#"{"weight_map": {"a": "m-1.safetensors", "a": "m-2.safetensors"}}"#;
    let e = layout::read_index_files(&diff_shard[..], MAX_INDEX_BYTES)
        .unwrap_err()
        .to_string();
    assert!(e.contains(r#"duplicate tensor "a""#), "{e}");

    // And through `Gguf::open` on a real sharded directory: the duplicate key is refused before
    // any shard is opened.
    let d = sharded();
    std::fs::write(
        d.path().join(INDEX),
        r#"{"weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "model.embed_tokens.weight": "model-00002-of-00002.safetensors"
        }}"#,
    )
    .unwrap();
    let e = open_err(&d);
    assert!(
        e.contains(r#"duplicate tensor "model.embed_tokens.weight""#),
        "{e}"
    );
}

#[test]
fn malformed_and_hostile_shard_indexes_are_refused() {
    let parse = |s: &str| {
        layout::read_index_files(s.as_bytes(), MAX_INDEX_BYTES)
            .unwrap_err()
            .to_string()
    };

    assert!(parse(r#"{"metadata": {}}"#).contains("no weight_map object"));
    assert!(parse(r#"{"weight_map": {}}"#).contains("weight_map is empty"));
    assert!(
        parse(
            r#"{"weight_map": {"a": "m-1.safetensors"}, "weight_map": {"b": "m-2.safetensors"}}"#
        )
        .contains("duplicate weight_map key")
    );

    for non_obj in ["[]", r#""str""#, "42", "null", "true"] {
        let e = parse(non_obj);
        assert!(e.contains(INDEX), "{non_obj}: {e}");
    }
    for bad_map in [r#"{"weight_map": []}"#, r#"{"weight_map": null}"#] {
        let e = parse(bad_map);
        assert!(e.contains("weight_map object"), "{bad_map}: {e}");
    }

    for value in ["3", "true", "null", "1.5", "[1]", r#"{"x": 1}"#] {
        let e = parse(&format!(r#"{{"weight_map": {{"w": {value}}}}}"#));
        assert!(
            e.contains(r#"weight_map["w"] is not a file name"#),
            "{value}: {e}"
        );
    }

    let unsafe_name = parse(r#"{"weight_map": {"w": "../evil.safetensors"}}"#);
    assert!(
        unsafe_name.contains("is not a .safetensors file name"),
        "{unsafe_name}"
    );
    assert_eq!(unsafe_name.matches(INDEX).count(), 1, "{unsafe_name}");

    // A deeply nested non-string value is refused at the first `[` without hitting serde_json's
    // recursion limit or building a tree.
    let deep = "[".repeat(1_000_000);
    let e = parse(&format!(r#"{{"weight_map": {{"w": {deep}"#));
    assert!(e.contains(r#"weight_map["w"] is not a file name"#), "{e}");

    // Trailing whitespace is allowed; trailing non-whitespace garbage is refused.
    let ok = r#"{"weight_map": {"a": "m-1.safetensors"}}"#;
    assert!(layout::read_index_files(format!("{ok}\n  \t").as_bytes(), MAX_INDEX_BYTES).is_ok());
    let e = parse(&format!("{ok} garbage"));
    assert!(e.contains("trailing characters"), "{e}");
}

#[test]
fn a_shard_index_past_its_byte_cap_is_refused() {
    let body = br#"{"weight_map": {"a": "m-1.safetensors"}}"#;
    let cap = body.len() as u64;
    assert!(layout::read_index_files(&body[..], cap).is_ok());

    let e = layout::read_index_files(&body[..], cap - 1)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains(&format!("{}-byte cap for a shard index", cap - 1)),
        "{e}"
    );

    // Trailing whitespace pushing total bytes past `cap` is still refused.
    let padded = format!("{} ", std::str::from_utf8(body).unwrap());
    let e = layout::read_index_files(padded.as_bytes(), cap)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains(&format!("{cap}-byte cap for a shard index")),
        "{e}"
    );

    // An unbounded stream stops at `cap + 1` rather than buffering forever.
    let mut endless = std::io::repeat(b' ');
    let e = layout::read_index_files(&mut endless, 1 << 20)
        .unwrap_err()
        .to_string();
    assert!(e.contains("cap for a shard index"), "{e}");

    // An on-disk index larger than `MAX_INDEX_BYTES` is refused before streaming.
    let d = dir_with(config(false));
    let file = std::fs::File::create(d.path().join(INDEX)).unwrap();
    file.set_len(MAX_INDEX_BYTES + 1).unwrap();
    drop(file);
    let e = open_err(&d);
    assert!(
        e.contains(&format!("{MAX_INDEX_BYTES}-byte cap for a shard index")),
        "{e}"
    );
}

#[test]
fn an_unreadable_or_dangling_shard_index_does_not_fall_back_to_single_file() {
    // A directory at `model.safetensors.index.json` fails instead of falling back to
    // `model.safetensors`.
    let d = single(false);
    let index = d.path().join(INDEX);
    std::fs::create_dir(&index).unwrap();
    let e = open_err(&d);
    assert!(e.contains(INDEX), "{e}");
    std::fs::remove_dir(&index).unwrap();

    // A dangling symlink reports `NotFound` from `File::open` while `symlink_metadata` sees the
    // link itself: it must error rather than falling back to `model.safetensors`.
    let target = d.path().join("gone-blob");
    std::fs::write(&target, b"{}").unwrap();
    let kind = infr_plat::link::link_blob(&target, &index).unwrap();
    if kind == infr_plat::link::LinkKind::Symlink {
        std::fs::remove_file(&target).unwrap();
        let e = open_err(&d);
        assert!(e.contains(INDEX), "{e}");
    }
}

#[test]
fn an_oversized_chat_template_jinja_and_bounded_stream_are_refused() {
    let d = single(false);
    let jinja = d.path().join(layout::CHAT_TEMPLATE_JINJA);
    let file = std::fs::File::create(&jinja).unwrap();
    file.set_len(layout::MAX_CHAT_TEMPLATE_BYTES + 1).unwrap();
    drop(file);
    let e = open_err(&d);
    assert!(
        e.contains(layout::CHAT_TEMPLATE_JINJA)
            && e.contains(&format!(
                "{}-byte cap for a chat template",
                layout::MAX_CHAT_TEMPLATE_BYTES
            )),
        "{e}"
    );

    // Exercise the `take(cap + 1)` stream cap directly without metadata short-circuiting.
    let label = Path::new("stream.jinja");
    assert_eq!(
        read_bounded(&b"hello"[..], 5, label, "a chat template").unwrap(),
        b"hello"
    );
    let e = read_bounded(&b"hello!"[..], 5, label, "a chat template")
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("exceeds the 5-byte cap for a chat template"),
        "{e}"
    );

    let mut endless = std::io::repeat(b'x');
    let e = read_bounded(&mut endless, 64, label, "a chat template")
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("exceeds the 64-byte cap for a chat template"),
        "{e}"
    );

    // A regular file on disk over a small cap is refused by `read_optional_bytes`.
    let regular = d.path().join("small.txt");
    std::fs::write(&regular, vec![b'a'; 17]).unwrap();
    let e = read_optional_bytes(d.path(), "small.txt", 16, "a side file")
        .unwrap_err()
        .to_string();
    assert!(e.contains("small.txt") && e.contains("16-byte cap"), "{e}");

    // Invalid UTF-8 in `chat_template.jinja` returns a loader error naming the file.
    let d = single(false);
    std::fs::write(d.path().join(layout::CHAT_TEMPLATE_JINJA), [0xff, 0xfe]).unwrap();
    let e = open_err(&d);
    assert!(
        e.contains(layout::CHAT_TEMPLATE_JINJA) && e.contains("not valid UTF-8"),
        "{e}"
    );
}

#[test]
fn an_unreadable_directory_at_optional_side_files_is_refused() {
    // A directory at an optional side-file path fails on every OS instead of being treated as
    // absent.
    let d = single(false);
    let tc = d.path().join(layout::TOKENIZER_CONFIG);
    std::fs::remove_file(&tc).unwrap();
    std::fs::create_dir(&tc).unwrap();
    let e = open_err(&d);
    assert!(e.contains(layout::TOKENIZER_CONFIG), "{e}");

    let d = single(false);
    std::fs::create_dir(d.path().join(layout::CHAT_TEMPLATE_JINJA)).unwrap();
    let e = open_err(&d);
    assert!(e.contains(layout::CHAT_TEMPLATE_JINJA), "{e}");
}

#[cfg(unix)]
#[test]
fn dangling_symlinks_on_optional_side_files_are_refused() {
    use std::os::unix::fs::symlink;

    let d = single(false);
    let missing = d.path().join("does-not-exist");

    // Dangling `tokenizer_config.json` symlink must error rather than being silently skipped.
    let tc = d.path().join(layout::TOKENIZER_CONFIG);
    std::fs::remove_file(&tc).unwrap();
    symlink(&missing, &tc).unwrap();
    let e = open_err(&d);
    assert!(e.contains(layout::TOKENIZER_CONFIG), "{e}");

    // Dangling `chat_template.jinja` symlink must error rather than falling back to JSON.
    let d = single(false);
    symlink(&missing, d.path().join(layout::CHAT_TEMPLATE_JINJA)).unwrap();
    let e = open_err(&d);
    assert!(e.contains(layout::CHAT_TEMPLATE_JINJA), "{e}");

    // Dangling `quantization_config.json` symlink must error in `read_json`.
    let d = single(false);
    symlink(&missing, d.path().join(layout::QUANTIZATION_CONFIG)).unwrap();
    let e = read_json(d.path(), layout::QUANTIZATION_CONFIG)
        .unwrap_err()
        .to_string();
    assert!(e.contains(layout::QUANTIZATION_CONFIG), "{e}");
}

#[test]
fn lfm3_legacy_type_non_string_rope_type_and_non_object_rope_parameters_are_refused() {
    let refused = |edit: &dyn Fn(&mut Value), want: &str| {
        let mut cfg = lfm3_config();
        edit(&mut cfg);
        let e = open_err(&lfm3_dir(cfg, LFM3_TENSORS));
        assert!(e.contains(want), "{want}: {e}");
    };
    // Legacy `"type": "yarn"` without `"rope_type"` must not fall back to `"default"`.
    refused(
        &|c| {
            let full = c["rope_parameters"]["full_attention"]
                .as_object_mut()
                .unwrap();
            full.remove("rope_type");
            full.insert("type".into(), json!("yarn"));
        },
        "full_attention rope type \"yarn\"",
    );
    // `"rope_type": null` with legacy `"type": "yarn"` must still inspect `"type"`.
    refused(
        &|c| {
            let full = c["rope_parameters"]["full_attention"]
                .as_object_mut()
                .unwrap();
            full.insert("rope_type".into(), Value::Null);
            full.insert("type".into(), json!("yarn"));
        },
        "full_attention rope type \"yarn\"",
    );
    // Non-string `"rope_type": 42` must return a loader error instead of defaulting.
    refused(
        &|c| c["rope_parameters"]["full_attention"]["rope_type"] = json!(42),
        "rope_type = 42 is not a string",
    );
    // Non-object `rope_parameters` must return a loader error naming `rope_parameters`.
    refused(
        &|c| c["rope_parameters"] = json!(["not", "an", "object"]),
        "rope_parameters = [\"not\",\"an\",\"object\"] is not an object",
    );

    // Legacy `"type": "default"` on an otherwise valid LFM3 config is still accepted.
    let mut cfg = lfm3_config();
    let full = cfg["rope_parameters"]["full_attention"]
        .as_object_mut()
        .unwrap();
    full.remove("rope_type");
    full.insert("type".into(), json!("default"));
    assert!(Gguf::open(lfm3_dir(cfg, LFM3_TENSORS).path()).is_ok());
}

#[test]
fn an_f32_config_key_that_overflows_f32_is_refused() {
    for val in [json!(1e40), json!(1e300), json!(-1e40)] {
        let mut cfg = config(false);
        cfg["rms_norm_eps"] = val.clone();
        let d = dir_with(cfg);
        let all: Vec<&T> = TENSORS.iter().collect();
        std::fs::write(d.path().join(SINGLE), st_bytes(&all)).unwrap();
        let e = open_err(&d);
        assert!(
            e.contains("rms_norm_eps") && e.contains("overflows f32"),
            "{val}: {e}"
        );
    }
}

#[test]
fn qwen_config_rejects_unsupported_or_malformed_activation_and_sliding_window() {
    let err_for = |edit: &dyn Fn(&mut Value)| {
        let mut cfg = config(false);
        edit(&mut cfg);
        config::metadata(config::Arch::Qwen3, &cfg)
            .unwrap_err()
            .to_string()
    };
    assert!(err_for(&|c| c["hidden_act"] = json!("gelu")).contains("only silu is supported"));
    assert!(err_for(&|c| c["hidden_act"] = json!(42)).contains("hidden_act = 42 is not a string"));
    assert!(
        err_for(&|c| c["use_sliding_window"] = json!(true))
            .contains("use_sliding_window = true is not supported")
    );
    assert!(
        err_for(&|c| c["use_sliding_window"] = json!("true"))
            .contains("use_sliding_window = \"true\" is not a bool")
    );
    // Explicit null stays accepted.
    let mut cfg = config(false);
    cfg["hidden_act"] = Value::Null;
    cfg["use_sliding_window"] = Value::Null;
    assert!(config::metadata(config::Arch::Qwen3, &cfg).is_ok());
}

#[test]
fn config_covers_tied_defaults_rope_variants_and_layer_name_checks() {
    // Omitted tie_word_embeddings follows transformers' per-arch default.
    let mut q3 = config(false);
    q3.as_object_mut().unwrap().remove("tie_word_embeddings");
    assert!(!config::Arch::Qwen3.tied_output(&q3).unwrap());
    let mut l3 = lfm3_config();
    l3.as_object_mut().unwrap().remove("tie_word_embeddings");
    assert!(config::Arch::Lfm3.tied_output(&l3).unwrap());
    q3["tie_word_embeddings"] = json!("yes");
    assert!(
        config::Arch::Qwen3
            .tied_output(&q3)
            .unwrap_err()
            .to_string()
            .contains("is not a bool")
    );

    // Linear and YaRN optional rope keys, plus YaRN/rope_scaling error paths.
    let mut lin = config(false);
    lin["rope_scaling"] = json!({"type": "linear", "factor": 2.0});
    let md = config::metadata(config::Arch::Qwen3, &lin).unwrap();
    assert_eq!(md.str("qwen3.rope.scaling.type"), Some("linear"));
    assert_eq!(
        md.get("qwen3.rope.scaling.factor"),
        Some(&MetaValue::F64(2.0))
    );

    let mut yarn = config(false);
    yarn["rope_scaling"] = json!({
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 32,
        "truncate": true,
        "extrapolation_factor": 1.0,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "attention_factor": 0.5
    });
    let md = config::metadata(config::Arch::Qwen3, &yarn).unwrap();
    assert_eq!(
        md.get("qwen3.rope.scaling.yarn_truncate"),
        Some(&MetaValue::Bool(true))
    );
    assert_eq!(
        md.get("qwen3.rope.scaling.yarn_ext_factor"),
        Some(&MetaValue::F64(1.0))
    );
    assert_eq!(
        md.get("qwen3.rope.scaling.yarn_beta_fast"),
        Some(&MetaValue::F64(32.0))
    );
    assert_eq!(
        md.get("qwen3.rope.scaling.yarn_beta_slow"),
        Some(&MetaValue::F64(1.0))
    );
    assert_eq!(
        md.get("qwen3.rope.scaling.yarn_attn_factor"),
        Some(&MetaValue::F64(0.5))
    );

    yarn["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0});
    assert!(
        config::metadata(config::Arch::Qwen3, &yarn)
            .unwrap_err()
            .to_string()
            .contains("needs original_max_position_embeddings")
    );
    yarn["rope_scaling"] = json!(["not", "an", "object"]);
    assert!(
        config::metadata(config::Arch::Qwen3, &yarn)
            .unwrap_err()
            .to_string()
            .contains("is not an object")
    );
    yarn["rope_scaling"] = json!({"full_attention": {"rope_type": "default"}});
    assert!(
        config::metadata(config::Arch::Qwen3, &yarn)
            .unwrap_err()
            .to_string()
            .contains("per-attention-type rope_parameters")
    );

    // Invalid layer spellings are refused rather than aliased.
    for bad_name in [
        "model.layers.01.self_attn.q_proj.weight",
        "model.layers.-1.self_attn.q_proj.weight",
        "model.layers.x.self_attn.q_proj.weight",
    ] {
        assert!(
            config::Arch::Qwen3.tensor_name(bad_name).is_err(),
            "{bad_name}"
        );
    }
}

#[test]
fn tokenizer_validates_format_fallbacks_and_special_tokens() {
    // Model / normalizer / decoder / post_processor refusals.
    let err_with_tok = |edit: &dyn Fn(&mut Value)| {
        let mut tok = tokenizer();
        edit(&mut tok);
        let d = dir_with_tokenizer(config(false), tok);
        let all: Vec<&T> = TENSORS.iter().collect();
        std::fs::write(d.path().join(SINGLE), st_bytes(&all)).unwrap();
        open_err(&d)
    };
    assert!(err_with_tok(&|t| t["model"]["type"] = json!("WordLevel")).contains("byte-level BPE"));
    assert!(
        err_with_tok(&|t| t["model"]["byte_fallback"] = json!(true)).contains("byte-level BPE")
    );
    assert!(
        err_with_tok(&|t| t["normalizer"] = json!({"type": "Lowercase"}))
            .contains("unexpected normalizer")
    );
    assert!(
        err_with_tok(&|t| t["decoder"] = json!({"type": "Sequence"}))
            .contains("expects a ByteLevel decoder")
    );
    assert!(
        err_with_tok(&|t| t["post_processor"] = json!({"type": "TemplateProcessing"}))
            .contains("post_processor")
    );
    assert!(
        err_with_tok(&|t| t["model"]["merges"] = json!([42]))
            .contains("neither a string nor a pair")
    );

    // Null post_processor falls back to tokenizer_config.json flags; null normalizer omits
    // normalizer.nfc; string merges and object-form special tokens work; out-of-vocab special
    // token ids are skipped; `<pad>` without `special: true` is marked control (3).
    let mut tok = tokenizer();
    tok["normalizer"] = Value::Null;
    tok["post_processor"] = Value::Null;
    tok["model"]["merges"] = json!(["a b", "Ġ a"]);
    tok["added_tokens"] = json!([
        {"id": 5, "content": "<|endoftext|>", "special": true, "normalized": false},
        {"id": 6, "content": "<|im_end|>", "special": true, "normalized": false},
        {"id": 7, "content": "<pad>", "special": false, "normalized": false}
    ]);
    let mut cfg = config(false);
    cfg["unk_token_id"] = json!(999);
    let d = dir_with_tokenizer(cfg, tok);
    std::fs::write(
        d.path().join("tokenizer_config.json"),
        json!({
            "add_bos_token": true,
            "add_eos_token": true,
            "bos_token": {"content": "<|endoftext|>"},
            "eos_token": "<|im_end|>",
            "pad_token": "<pad>",
            "clean_up_tokenization_spaces": true
        })
        .to_string(),
    )
    .unwrap();
    let all: Vec<&T> = TENSORS.iter().collect();
    std::fs::write(d.path().join(SINGLE), st_bytes(&all)).unwrap();
    let g = Gguf::open(d.path()).unwrap();
    let md = g.metadata();
    assert_eq!(
        md.get("tokenizer.ggml.add_bos_token"),
        Some(&MetaValue::Bool(true))
    );
    assert_eq!(
        md.get("tokenizer.ggml.add_eos_token"),
        Some(&MetaValue::Bool(true))
    );
    assert_eq!(
        md.get("tokenizer.ggml.clean_spaces"),
        Some(&MetaValue::Bool(true))
    );
    assert!(md.get("tokenizer.ggml.normalizer.nfc").is_none());
    assert_eq!(md.u64("tokenizer.ggml.bos_token_id"), Some(5));
    assert_eq!(md.u64("tokenizer.ggml.eos_token_id"), Some(6));
    assert_eq!(md.u64("tokenizer.ggml.padding_token_id"), Some(7));
    assert!(md.get("tokenizer.ggml.unknown_token_id").is_none());
    let types = md
        .get("tokenizer.ggml.token_type")
        .and_then(MetaValue::as_arr)
        .unwrap();
    assert_eq!(types[7], MetaValue::I64(3));

    // List or non-string chat_template is refused.
    std::fs::write(
        d.path().join("chat_template.json"),
        json!({"chat_template": [{"name": "tools", "template": "x"}]}).to_string(),
    )
    .unwrap();
    assert!(open_err(&d).contains("list of named chat templates"));
    std::fs::write(
        d.path().join("chat_template.json"),
        json!({"chat_template": 123}).to_string(),
    )
    .unwrap();
    assert!(open_err(&d).contains("neither a string nor a list"));
}
