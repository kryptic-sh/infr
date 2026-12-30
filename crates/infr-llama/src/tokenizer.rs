//! GGUF-embedded tokenizer construction via [`tknz`], and the one loader that picks between it
//! and a `tokenizer.json` sidecar ([`load_tokenizer`]).

use std::ffi::OsStr;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use infr_core::WeightSource;
use infr_core::loader::{MetaValue, Metadata};
use infr_gguf::Gguf;
use tknz::{GgufTokenizerMeta, PreTokenizer, SidecarMismatch, TokenId, Tokenizer};

/// Read `tokenizer.ggml.tokens` as a string list, rejecting a non-array value or any non-string
/// entry instead of dropping or blanking mistyped pieces.
fn parse_tokens(md: &Metadata) -> Result<Vec<String>> {
    let toks = crate::md_arr(md, "tokenizer.ggml.tokens")?
        .context("gguf missing tokenizer.ggml.tokens")?;
    if u32::try_from(toks.len()).is_err() {
        bail!(
            "tokenizer.ggml.tokens has {} entries, exceeds u32::MAX ({})",
            toks.len(),
            u32::MAX
        );
    }
    let mut out = Vec::with_capacity(toks.len());
    for (i, t) in toks.iter().enumerate() {
        let Some(s) = t.as_str() else {
            bail!(
                "tokenizer.ggml.tokens[{i}] is {}, not a string",
                crate::meta_value_kind(t)
            );
        };
        out.push(s.to_string());
    }
    Ok(out)
}

/// Read `tokenizer.ggml.merges` as raw `"left right"` lines, rejecting mistyped entries.
fn parse_merges(md: &Metadata) -> Result<Option<Vec<String>>> {
    let Some(arr) = crate::md_arr(md, "tokenizer.ggml.merges")? else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(arr.len());
    for (i, m) in arr.iter().enumerate() {
        let Some(s) = m.as_str() else {
            bail!(
                "tokenizer.ggml.merges[{i}] is {}, not a string",
                crate::meta_value_kind(m)
            );
        };
        out.push(s.to_string());
    }
    Ok(Some(out))
}

/// Read `tokenizer.ggml.scores` as `f32` values, rejecting mistyped entries.
fn parse_scores(md: &Metadata) -> Result<Option<Vec<f32>>> {
    let Some(arr) = crate::md_arr(md, "tokenizer.ggml.scores")? else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        let Some(x) = v.as_f64() else {
            bail!(
                "tokenizer.ggml.scores[{i}] is {}, not a number",
                crate::meta_value_kind(v)
            );
        };
        out.push(x as f32);
    }
    Ok(Some(out))
}

/// Read `tokenizer.ggml.token_type` as `i32` values, rejecting non-array, non-integer, or
/// negative entries.
fn parse_token_types(md: &Metadata) -> Result<Option<Vec<i32>>> {
    let Some(arr) = crate::md_u64_arr(md, "tokenizer.ggml.token_type")? else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        let Some(raw) = v.as_u64() else {
            bail!(
                "tokenizer.ggml.token_type[{i}] is {}, not a non-negative integer",
                crate::meta_value_kind(v)
            );
        };
        let ty = i32::try_from(raw)
            .map_err(|_| anyhow!("tokenizer.ggml.token_type[{i}] = {raw} exceeds i32::MAX"))?;
        out.push(ty);
    }
    Ok(Some(out))
}

/// Read `tokenizer.ggml.precompiled_charsmap` as raw bytes when present.
fn parse_precompiled_charsmap(md: &Metadata) -> Result<Option<Vec<u8>>> {
    let Some(arr) = crate::md_u64_arr(md, "tokenizer.ggml.precompiled_charsmap")? else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        let Some(raw) = v.as_u64() else {
            bail!(
                "tokenizer.ggml.precompiled_charsmap[{i}] is {}, not a non-negative integer",
                crate::meta_value_kind(v)
            );
        };
        let byte = u8::try_from(raw).map_err(|_| {
            anyhow!("tokenizer.ggml.precompiled_charsmap[{i}] = {raw} exceeds u8::MAX")
        })?;
        out.push(byte);
    }
    Ok(Some(out))
}

/// Build a [`tknz::Tokenizer`] from the GGUF's embedded vocab (`tokenizer.ggml.*`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn build_tokenizer(g: &Gguf) -> Result<Tokenizer> {
    tokenizer_from_metadata(g.metadata())
}

/// The model's tokenizer: the `tokenizer.json` at `sidecar` when the caller found one beside the
/// GGUF and it agrees with the GGUF's vocabulary, else the one embedded in the GGUF. Every
/// consumer of one model — generation, the chat renderer, the tool-call grammar — loads through
/// here, so they cannot disagree on the vocabulary. A sidecar that would be used is refused when
/// its decoder cannot be streamed (see [`crate::check_decoder`]).
pub fn load_tokenizer(g: &Gguf, sidecar: Option<&Path>) -> Result<Tokenizer> {
    let Some(path) = sidecar else {
        return build_tokenizer(g);
    };
    let tok = if path.is_dir() {
        Tokenizer::from_hf_dir(path)
    } else if path.file_name() == Some(OsStr::new("tokenizer.json"))
        && let Some(dir) = path.parent()
        && dir.join("tokenizer_config.json").is_file()
    {
        Tokenizer::from_hf_dir(dir)
    } else {
        Tokenizer::from_hf_file(path)
    }
    .map_err(|e| anyhow!("load tokenizer: {e}"))?;
    choose_tokenizer(g.metadata(), tok, path)
}

/// Pick between a sidecar and the GGUF's embedded tokenizer. A `tokenizer.json` is adopted from
/// the GGUF's directory with nothing tying it to this model, so a stray one in a folder of several
/// models would encode every prompt with the wrong ids and the output would be garbage with no
/// error. A sidecar that spells a sampled id differently from the GGUF is therefore not used when
/// the embedded tokenizer can be built: that one is, and the warning says which and why.
///
/// Two cases keep the sidecar, each with a warning. One that cannot be compared (the GGUF lists no
/// tokens, or one side has none) cannot be shown wrong. One that disagrees where the GGUF's own
/// tokenizer cannot be built (for example an unsupported `tokenizer.ggml.model` or a malformed
/// vocabulary) has nothing to fall back to, and for an unsupported model the GGUF's spellings
/// legitimately differ from its `tokenizer.json`: the sidecar is the only way to run it.
///
/// A sidecar this keeps is refused when its decoder cannot be streamed; the error says to remove
/// the file where the embedded tokenizer can take its place.
fn choose_tokenizer(md: &Metadata, sidecar: Tokenizer, path: &Path) -> Result<Tokenizer> {
    let (checked, bad) = sidecar_mismatches(md, &sidecar);
    if checked == 0 {
        tracing::warn!(
            "{}: cannot be checked against the GGUF's vocabulary (no token ids in common); \
             using it unverified",
            path.display()
        );
        return streamable(sidecar, md, path);
    }
    let Some(SidecarMismatch {
        id,
        gguf,
        sidecar: side,
    }) = bad.first()
    else {
        return streamable(sidecar, md, path);
    };
    let evidence = format!(
        "disagrees with the GGUF's vocabulary on {} of {checked} sampled token ids \
         (id {id}: GGUF {gguf:?}, tokenizer.json {side:?})",
        bad.len(),
    );
    match tokenizer_from_metadata(md) {
        Ok(embedded) => {
            tracing::warn!(
                "{}: {evidence}; it may belong to another model, so the GGUF's embedded \
                 tokenizer is used instead. Remove the file to silence this.",
                path.display(),
            );
            Ok(embedded)
        }
        Err(e) => {
            tracing::warn!(
                "{}: {evidence}, but the GGUF's own tokenizer cannot be built ({e}); using the \
                 tokenizer.json.",
                path.display(),
            );
            streamable(sidecar, md, path)
        }
    }
}

/// `sidecar`, refused when its decoder cannot be streamed (see [`crate::check_decoder`]).
fn streamable(sidecar: Tokenizer, md: &Metadata, path: &Path) -> Result<Tokenizer> {
    let Err(error) = crate::check_decoder(&sidecar) else {
        return Ok(sidecar);
    };
    let remedy = if tokenizer_from_metadata(md).is_ok() {
        "; remove the file to use the GGUF's own tokenizer"
    } else {
        ""
    };
    Err(anyhow!("{}: {error}{remedy}", path.display()))
}

/// Compare a sample of the GGUF's token ids, spread over the ids both vocabularies have, with the
/// sidecar's spelling of the same ids. Returns how many were compared and the mismatches found.
fn sidecar_mismatches(md: &Metadata, sidecar: &Tokenizer) -> (usize, Vec<SidecarMismatch>) {
    let toks: Vec<String> = md
        .get("tokenizer.ggml.tokens")
        .and_then(MetaValue::as_arr)
        .unwrap_or(&[])
        .iter()
        .map(|v| v.as_str().unwrap_or("").to_string())
        .collect();
    tknz::check_sidecar_vocab(&toks, sidecar)
}

/// [`build_tokenizer`] over the metadata alone, so a test can describe a vocabulary without
/// writing a GGUF file.
pub fn tokenizer_from_metadata(md: &Metadata) -> Result<Tokenizer> {
    let model = crate::md_str(md, "tokenizer.ggml.model")?.unwrap_or("");
    let tokens = parse_tokens(md)?;
    let merges = parse_merges(md)?;
    let scores = parse_scores(md)?;
    let token_types = parse_token_types(md)?;
    let mut pre = crate::md_str(md, "tokenizer.ggml.pre")?.map(str::to_string);
    let architecture = crate::md_str(md, "general.architecture")?.map(str::to_string);
    let model_name = crate::md_str(md, "general.name")?.map(str::to_string);
    let add_space_prefix = crate::md_bool(md, "tokenizer.ggml.add_space_prefix")?;
    let mut metaspace_prepend_scheme =
        crate::md_str(md, "tokenizer.ggml.metaspace.prepend_scheme")?.map(str::to_string);

    if let Some(scheme) = metaspace_prepend_scheme.as_deref() {
        match scheme {
            "first" | "never" => {}
            "always" => {
                if model == "gemma4" {
                    tracing::warn!(
                        "tokenizer.ggml.metaspace.prepend_scheme = \"always\" splits gemma4 \
                         words at every ▁ in llama.cpp, which is not ported here; token ids may \
                         differ"
                    );
                }
            }
            other => {
                tracing::warn!(
                    "tokenizer.ggml.metaspace.prepend_scheme = {other:?} is not never, first or \
                     always; using the path of an absent key"
                );
                metaspace_prepend_scheme = None;
            }
        }
    }

    if model == "gpt2"
        && let Some(pre_name) = pre.as_deref()
        && pre_name != "default"
        && PreTokenizer::from_gguf_pre(pre_name).is_err()
    {
        tracing::warn!(
            "tokenizer.ggml.pre = {pre_name:?} has no pre-tokenizer mapping here; using the \
             GPT-2 regex, so token ids may differ from llama.cpp's. Place the model's \
             tokenizer.json beside the GGUF to tokenize exactly."
        );
        pre = Some("gpt-2".to_string());
    }

    let meta = GgufTokenizerMeta {
        model: model.to_string(),
        pre,
        tokens,
        scores,
        token_types,
        merges,
        bos_token_id: crate::md_u32(md, "tokenizer.ggml.bos_token_id")?,
        eos_token_id: crate::md_u32(md, "tokenizer.ggml.eos_token_id")?,
        unk_token_id: crate::md_u32(md, "tokenizer.ggml.unknown_token_id")?,
        pad_token_id: crate::md_u32(md, "tokenizer.ggml.padding_token_id")?,
        eot_token_id: crate::md_u32(md, "tokenizer.ggml.eot_token_id")?,
        eom_token_id: crate::md_u32(md, "tokenizer.ggml.eom_token_id")?,
        sep_token_id: crate::md_u32(md, "tokenizer.ggml.seperator_token_id")?,
        cls_token_id: crate::md_u32(md, "tokenizer.ggml.cls_token_id")?,
        add_bos_token: crate::md_bool(md, "tokenizer.ggml.add_bos_token")?,
        add_eos_token: crate::md_bool(md, "tokenizer.ggml.add_eos_token")?,
        add_sep_token: crate::md_bool(md, "tokenizer.ggml.add_sep_token")?,
        add_space_prefix,
        remove_extra_whitespaces: crate::md_bool(md, "tokenizer.ggml.remove_extra_whitespaces")?,
        ignore_merges: crate::md_bool(md, "tokenizer.ggml.ignore_merges")?,
        normalizer_nfc: crate::md_bool(md, "tokenizer.ggml.normalizer.nfc")?,
        normalizer_lowercase: crate::md_bool(md, "tokenizer.ggml.normalizer.lowercase")?,
        normalizer_strip_accents: crate::md_bool(md, "tokenizer.ggml.normalizer.strip_accents")?,
        precompiled_charsmap: parse_precompiled_charsmap(md)?,
        metaspace_prepend_scheme,
        architecture,
        model_name,
    };

    Tokenizer::from_gguf(&meta).map_err(|e| anyhow!("{e}"))
}

/// Tokenize `text` for embeddings, applying the GGUF's `tokenizer.ggml.add_bos_token` (or the
/// SentencePiece `"llama"` default) and `tokenizer.ggml.add_eos_token` (e.g. Qwen3-Embedding's
/// `<|endoftext|>`) without duplicating boundary tokens already present.
pub fn encode_with_gguf_specials(
    g: &Gguf,
    tok: &Tokenizer,
    eos: Option<u32>,
    text: &str,
) -> Result<Vec<u32>> {
    let md = g.metadata();
    let add_bos = match crate::md_bool(md, "tokenizer.ggml.add_bos_token")? {
        Some(b) => b,
        None => crate::md_str(md, "tokenizer.ggml.model")? == Some("llama"),
    };
    let bos_id = crate::meta_u32(g, "tokenizer.ggml.bos_token_id")?;
    let add_eos = crate::md_bool(md, "tokenizer.ggml.add_eos_token")?.unwrap_or(false);
    let mut ids: Vec<u32> = tok
        .encode(text, false)
        .map_err(|e| anyhow!("encode: {e}"))?
        .into_iter()
        .map(TokenId::as_u32)
        .collect();
    if add_bos
        && let Some(bos) = bos_id
        && ids.first() != Some(&bos)
    {
        ids.insert(0, bos);
    }
    if add_eos
        && let Some(eos_id) = eos
        && ids.last() != Some(&eos_id)
    {
        ids.push(eos_id);
    }
    Ok(ids)
}

#[cfg(test)]
#[path = "tokenizer/tokenizer_tests.rs"]
mod tokenizer_tests;
#[cfg(test)]
#[path = "tokenizer/vocab_fixtures_tests.rs"]
mod vocab_fixtures_tests;
