//! `tokenizer.json` + `tokenizer_config.json` → the `tokenizer.*` GGUF metadata, the way
//! llama.cpp's converter writes it for a GPT-2 byte-level BPE vocabulary: `TextModel.get_vocab_base`
//! and `_set_vocab_gpt2` (`conversion/base.py`) for the vocabulary and token types, and
//! `gguf-py`'s `SpecialVocab` (`gguf/vocab.py`) for merges, special token ids, the add-BOS/EOS
//! flags and the chat template.
//!
//! The converter loads the tokenizer through transformers and names the pre-tokenizer by hashing
//! the ids it gives for a test string. Neither is available here, so each architecture's row
//! states the pre-tokenizer it expects, and the directory's `tokenizer.json` is held to that exact
//! shape (regex included); anything else is refused rather than guessed.

use super::{
    config::Arch,
    layout::{
        CHAT_TEMPLATE_JINJA, CHAT_TEMPLATE_JSON, MAX_CHAT_TEMPLATE_BYTES, NAMED_TEMPLATES_DIR,
        TOKENIZER, TOKENIZER_CONFIG,
    },
    read_json, read_optional_bytes,
};
use crate::{Error, Result};
use infr_core::loader::{MetaValue, Metadata};
use serde_json::Value;
use std::path::Path;

/// llama.cpp's `llama_token_type` values (`gguf.TokenType`).
const NORMAL: i64 = 1;
const CONTROL: i64 = 3;
const USER_DEFINED: i64 = 4;
const UNUSED: i64 = 5;

/// Upper bound on the vocabulary (the token embedding's rows). The largest vocabularies in use
/// are a few hundred thousand tokens; this leaves an order of magnitude of headroom while bounding
/// the placeholder entries a hostile embedding shape could ask for.
pub(super) const MAX_VOCAB: usize = 1 << 21;

/// The split regex of llama.cpp's `qwen2` pre-tokenizer (`LLAMA_VOCAB_PRE_TYPE_QWEN2` in
/// `src/llama-vocab.cpp`), which is also what Qwen2, Qwen2.5 and Qwen3 `tokenizer.json` files
/// carry.
pub(super) const QWEN2_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The split regex of the `tokenizer.json` files llama.cpp's `LLAMA3` pre-type implements (the
/// original it quotes in `src/llama-vocab.cpp`), which LFM3's carries under the `lfm2` name.
pub(super) const LLAMA3_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The special-token kinds `SpecialVocab` looks up, in its order, with the GGUF key of each id.
const SPECIAL: [(&str, &str); 7] = [
    ("bos", "tokenizer.ggml.bos_token_id"),
    ("eos", "tokenizer.ggml.eos_token_id"),
    ("unk", "tokenizer.ggml.unknown_token_id"),
    // `seperator` [sic]: the key llama.cpp writes and reads.
    ("sep", "tokenizer.ggml.seperator_token_id"),
    ("pad", "tokenizer.ggml.padding_token_id"),
    ("cls", "tokenizer.ggml.cls_token_id"),
    ("mask", "tokenizer.ggml.mask_token_id"),
];

/// A `tokenizer.json` that is not what the format says.
fn bad(what: impl std::fmt::Display) -> Error {
    Error::malformed(format!("tokenizer.json: {what}"))
}

/// A well-formed `tokenizer.json` of a kind infr does not read.
fn unread(what: impl std::fmt::Display) -> Error {
    Error::unsupported(format!("tokenizer.json: {what}"))
}

/// The `tokenizer.ggml.pre` name `arch`'s `tokenizer.json` must match, after checking that it
/// does: the model, normalizer, pre-tokenizer and decoder each exactly what that name means.
fn pre_tokenizer(arch: Arch, tok: &Value) -> Result<&'static str> {
    let a = arch.gguf_name();
    // The pre-type, the split regex it implements, and its `ignore_merges` (llama.cpp turns it
    // on for its `LLAMA3` pre-types, `lfm2` among them, and leaves it off for `qwen2`).
    let (pre_name, split, ignore_merges) = match arch {
        Arch::Qwen2 | Arch::Qwen3 => ("qwen2", QWEN2_SPLIT, false),
        Arch::Lfm3 => ("lfm2", LLAMA3_SPLIT, true),
    };
    let model = &tok["model"];
    if model["type"] != "BPE" || model["byte_fallback"] == true {
        return Err(unread(format!(
            "{a} expects a byte-level BPE model without byte fallback"
        )));
    }
    if model["ignore_merges"].as_bool().unwrap_or(false) != ignore_merges {
        return Err(unread(format!(
            "{a} expects ignore_merges = {ignore_merges}, as llama.cpp's `{pre_name}` pre-type \
             tokenizes"
        )));
    }
    let normalizer = &tok["normalizer"];
    if !(normalizer.is_null() || normalizer["type"] == "NFC") {
        return Err(unread(format!("{a}: unexpected normalizer {normalizer}")));
    }
    let pre = &tok["pre_tokenizer"];
    let steps = pre["pretokenizers"].as_array().map(Vec::as_slice);
    let ok = pre["type"] == "Sequence"
        && matches!(steps, Some([split_step, byte_level])
            if split_step["type"] == "Split"
                && split_step["pattern"]["Regex"] == split
                && split_step["behavior"] == "Isolated"
                && split_step["invert"] == false
                && byte_level["type"] == "ByteLevel"
                && byte_level["use_regex"] == false
                && byte_level["add_prefix_space"] == false);
    if !ok {
        return Err(unread(format!(
            "{a}: the pre-tokenizer is not the split + byte-level sequence llama.cpp's \
             `{pre_name}` pre-type implements: {pre}"
        )));
    }
    if tok["decoder"]["type"] != "ByteLevel" {
        return Err(unread(format!("{a} expects a ByteLevel decoder")));
    }
    Ok(pre_name)
}

/// Add the `tokenizer.*` keys for the tokenizer files in `dir` to `md`, for a model whose token
/// embedding has `embd_rows` rows.
pub(super) fn metadata(
    dir: &Path,
    arch: Arch,
    cfg: &Value,
    embd_rows: usize,
    md: &mut Metadata,
) -> Result<()> {
    let tok = read_json(dir, TOKENIZER)?
        .ok_or_else(|| Error::malformed("no tokenizer.json".into()).at(dir))?;
    let mut tcfg = read_json(dir, TOKENIZER_CONFIG)?.unwrap_or(Value::Null);
    // `SpecialVocab`: a config with no BOS (or EOS) text takes its CLS (or SEP) text instead.
    if let Value::Object(o) = &mut tcfg {
        for (want, from) in [("bos_token", "cls_token"), ("eos_token", "sep_token")] {
            let fallback = o.get(from).filter(|v| truthy(v)).cloned();
            if let (false, Some(v)) = (o.get(want).is_some_and(truthy), fallback) {
                o.insert(want.to_string(), v);
            }
        }
    }
    let pre = pre_tokenizer(arch, &tok)?;
    let mut put = |k: &str, v: MetaValue| {
        md.kv.insert(k.to_string(), v);
    };
    put("tokenizer.ggml.model", MetaValue::Str("gpt2".into()));
    put("tokenizer.ggml.pre", MetaValue::Str(pre.into()));

    let added = tok["added_tokens"]
        .as_array()
        .map_or(&[][..], Vec::as_slice);
    let (tokens, types) = vocab(&tok, added, cfg, embd_rows)?;
    put(
        "tokenizer.ggml.tokens",
        MetaValue::Arr(tokens.into_iter().map(MetaValue::Str).collect()),
    );
    put(
        "tokenizer.ggml.token_type",
        MetaValue::Arr(types.into_iter().map(MetaValue::I64).collect()),
    );
    put(
        "tokenizer.ggml.merges",
        MetaValue::Arr(merges(&tok)?.into_iter().map(MetaValue::Str).collect()),
    );

    // `SpecialVocab._try_load_from_tokenizer_json`: a ByteLevel post-processor adds nothing, so
    // both flags default to false; any other post-processor is refused rather than parsed by the
    // converter's heuristics.
    let mut add_bos = None;
    let mut add_eos = None;
    match &tok["post_processor"] {
        Value::Null => {}
        p if p["type"] == "ByteLevel" => {
            add_bos = Some(false);
            add_eos = Some(false);
        }
        p => {
            return Err(unread(format!(
                "post_processor {} is not supported",
                p["type"]
            )))
        }
    }
    // `tokenizer_config.json`'s `add_*_token` fills a flag the post-processor left unset.
    for (flag, key) in [
        (&mut add_bos, "add_bos_token"),
        (&mut add_eos, "add_eos_token"),
    ] {
        if flag.is_none() {
            *flag = tcfg[key].as_bool();
        }
    }
    if let Some(b) = add_bos {
        put("tokenizer.ggml.add_bos_token", MetaValue::Bool(b));
    }
    if let Some(b) = add_eos {
        put("tokenizer.ggml.add_eos_token", MetaValue::Bool(b));
    }

    // Special ids: `tokenizer_config.json`'s `{kind}_token` text looked up among the added tokens,
    // then `config.json`'s `{kind}_token_id`; the first found wins.
    let n_vocab = md_vocab_len(md);
    for (kind, key) in SPECIAL {
        let text = match &tcfg[format!("{kind}_token")] {
            Value::String(s) => Some(s.as_str()),
            Value::Object(o) => o.get("content").and_then(Value::as_str),
            _ => None,
        };
        let from_text = text.and_then(|t| {
            added
                .iter()
                .find(|a| a["content"] == t)
                .and_then(|a| a["id"].as_u64())
        });
        let id = from_text.or_else(|| cfg[format!("{kind}_token_id")].as_u64());
        // `_set_special_token` skips an id outside the vocabulary.
        if let Some(id) = id.filter(|&id| id < n_vocab) {
            md.kv.insert(key.to_string(), MetaValue::U64(id));
        }
    }

    if let Some(template) = chat_template(dir, &tcfg)? {
        md.kv
            .insert("tokenizer.chat_template".into(), MetaValue::Str(template));
    }
    if let Some(b) = tcfg["clean_up_tokenization_spaces"].as_bool() {
        md.kv
            .insert("tokenizer.ggml.clean_spaces".into(), MetaValue::Bool(b));
    }
    if tok["normalizer"]["type"] == "NFC" {
        md.kv.insert(
            "tokenizer.ggml.normalizer.nfc".into(),
            MetaValue::Bool(true),
        );
    }
    Ok(())
}

fn md_vocab_len(md: &Metadata) -> u64 {
    md.get("tokenizer.ggml.tokens")
        .and_then(MetaValue::as_arr)
        .map_or(0, |a| a.len() as u64)
}

/// Python truthiness of a JSON value, as `SpecialVocab`'s `if not special_bos` tests it.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The chat template, from the first of these the directory has, as `SpecialVocab` reads it:
/// `chat_template.jinja`, `chat_template.json`'s `chat_template`, `tokenizer_config.json`'s
/// `chat_template`. Named templates (a list, or `.jinja` files in `additional_chat_templates/`
/// beside a `chat_template.jinja`) are refused: the GGUF keys for them are not written yet.
fn chat_template(dir: &Path, tcfg: &Value) -> Result<Option<String>> {
    if let Some(bytes) = read_optional_bytes(
        dir,
        CHAT_TEMPLATE_JINJA,
        MAX_CHAT_TEMPLATE_BYTES,
        "a chat template",
    )? {
        let extra = dir.join(NAMED_TEMPLATES_DIR);
        let named = std::fs::read_dir(&extra)
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| {
                e.path()
                    .extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("jinja"))
            });
        if named {
            return Err(Error::unsupported(
                "named additional chat templates are not supported yet".into(),
            )
            .at(&extra));
        }
        let template = String::from_utf8(bytes).map_err(|e| {
            Error::malformed(format!("not valid UTF-8: {e}")).at(&dir.join(CHAT_TEMPLATE_JINJA))
        })?;
        return Ok(Some(template));
    }
    let (source, value) = match read_json(dir, CHAT_TEMPLATE_JSON)? {
        Some(file) => (CHAT_TEMPLATE_JSON, file["chat_template"].clone()),
        None => (TOKENIZER_CONFIG, tcfg["chat_template"].clone()),
    };
    match value {
        Value::Null => Ok(None),
        Value::String(s) => Ok(Some(s)),
        Value::Array(_) => Err(Error::unsupported(format!(
            "{source}: a list of named chat templates is not supported yet"
        ))),
        other => Err(Error::malformed(format!(
            "{source}: chat_template = {other} is neither a string nor a list"
        ))),
    }
}

/// `get_vocab_base`: one entry per row of the token embedding (`embd_rows`, which
/// `config.json`'s `vocab_size` must equal): the token's text and type, `[PAD{id}]` / unused for
/// an id no token has.
fn vocab(
    tok: &Value,
    added: &[Value],
    cfg: &Value,
    embd_rows: usize,
) -> Result<(Vec<String>, Vec<i64>)> {
    let base = tok["model"]["vocab"]
        .as_object()
        .ok_or_else(|| bad("model.vocab is not an object"))?;
    let mut entries: Vec<(u64, String, i64)> = Vec::with_capacity(base.len() + added.len());
    for (text, id) in base {
        let id = id
            .as_u64()
            .ok_or_else(|| bad(format!("vocab id of {text:?} is not an integer")))?;
        entries.push((id, text.clone(), NORMAL));
    }
    for a in added {
        let id = a["id"]
            .as_u64()
            .ok_or_else(|| bad(format!("added token {a} has no integer id")))?;
        let text = a["content"]
            .as_str()
            .ok_or_else(|| bad(format!("added token {id} has no content")))?;
        // The converter replaces a non-normalized added token with `decode(encode(token))`. That
        // is the token itself when every character is one the byte-level decoder maps to itself
        // (printable ASCII other than space), which holds for every special token of the
        // supported vocabularies; anything else would need the real round trip, so it is refused.
        let identity = a["normalized"] == true || text.bytes().all(|b| b.is_ascii_graphic());
        if !identity {
            return Err(unread(format!(
                "added token {id} ({text:?}) needs a tokenizer round trip to name it, which is \
                 not supported"
            )));
        }
        let kind = if a["special"] == true || looks_special(text) {
            CONTROL
        } else {
            USER_DEFINED
        };
        entries.push((id, text.to_string(), kind));
    }
    // The entry count is the embedding's row count: llama.cpp's loader requires `token_embd` to
    // have exactly one row per token, and a `vocab_size` that says otherwise describes a different
    // model. The cap keeps a hostile file (a one-column embedding millions of rows tall) from
    // making us build that many placeholder strings.
    if let Some(declared) = cfg.get("vocab_size").filter(|v| !v.is_null()) {
        if declared.as_u64() != Some(embd_rows as u64) {
            return Err(Error::malformed(format!(
                "config.json: vocab_size = {declared}, but the token embedding has {embd_rows} \
                 rows"
            )));
        }
    }
    let n = embd_rows;
    if n > MAX_VOCAB {
        return Err(bad(format!(
            "a {n}-entry vocabulary exceeds the {MAX_VOCAB}-entry cap"
        )));
    }
    let mut slots: Vec<Option<(String, i64)>> = vec![None; n];
    for (id, text, kind) in entries {
        let slot = usize::try_from(id)
            .ok()
            .and_then(|i| slots.get_mut(i))
            .ok_or_else(|| {
                bad(format!(
                    "token {text:?} has id {id}, outside the {n}-entry vocabulary (vocab_size)"
                ))
            })?;
        // An added token may restate a base-vocabulary entry; the added entry's type wins, as
        // `added_vocab` does in the converter. Two different texts for one id are an error.
        match slot {
            Some((prev, _)) if *prev != text => {
                return Err(bad(format!("id {id} is both {prev:?} and {text:?}")))
            }
            _ => *slot = Some((text, kind)),
        }
    }
    Ok(slots
        .into_iter()
        .enumerate()
        .map(|(i, s)| s.unwrap_or_else(|| (format!("[PAD{i}]"), UNUSED)))
        .unzip())
}

/// `does_token_look_special`: added tokens the converter marks as control even when the file
/// does not say they are special.
fn looks_special(t: &str) -> bool {
    matches!(t, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (t.starts_with("<|") && t.ends_with("|>"))
        || (t.starts_with("<｜") && t.ends_with("｜>"))
        || (t.starts_with("<unused") && t.ends_with('>'))
}

/// The merges as GGUF stores them, `"left right"`. `tokenizer.json` holds either that form or
/// `[left, right]` pairs (transformers 4.45 and later); a space inside a pair's part is written
/// as U+0120, as the converter does.
fn merges(tok: &Value) -> Result<Vec<String>> {
    let list = tok["model"]["merges"]
        .as_array()
        .ok_or_else(|| bad("model.merges is not a list"))?;
    list.iter()
        .map(|m| match m {
            Value::String(s) => Ok(s.clone()),
            Value::Array(pair) => match pair.as_slice() {
                [Value::String(l), Value::String(r)] => {
                    let enc = |s: &str| s.replace(' ', "\u{0120}");
                    Ok(format!("{} {}", enc(l), enc(r)))
                }
                _ => Err(bad(format!("merge {m} is not a pair of strings"))),
            },
            _ => Err(bad(format!("merge {m} is neither a string nor a pair"))),
        })
        .collect()
}
