//! GGUF-embedded tokenizer construction (byte-level BPE + SentencePiece), and the one loader that
//! picks between it and a `tokenizer.json` sidecar ([`load_tokenizer`]).
use anyhow::{Context, Result, anyhow, bail};
use infr_core::WeightSource;
use infr_core::loader::{MetaValue, Metadata};
use infr_gguf::Gguf;
use tokenizers::decoders::byte_fallback::ByteFallback;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::decoders::fuse::Fuse;
use tokenizers::decoders::sequence::Sequence as DecoderSequence;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::{Prepend, Replace};
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::pre_tokenizers::sequence::Sequence as PreSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, DecoderWrapper, SplitDelimiterBehavior, Tokenizer};

mod pre_patterns;
use pre_patterns::*;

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

/// The `tokenizer.ggml.merges` line grammar: each entry is `"left right"`, ONE space, and the
/// right half may itself contain spaces (SPM pieces are `▁`-prefixed, but a byte-level BPE piece
/// can be a literal space) — hence `splitn(2, ' ')`, not `split`. Non-string entries fail as
/// mistyped metadata; string entries that have no space at all are dropped rather than erroring: a
/// merge line we cannot split is one the BPE simply never applies.
///
/// Single-sources the grammar for both tokenizer families. `build_tokenizer` (gpt2 BPE) and
/// `build_spm_tokenizer` (gemma4's explicit merges) each spelled this expression out; a fix to one
/// copy — the `splitn` bound in particular — silently did not reach the other, and the two families
/// would then disagree about what a merge line means while both claiming to read the same key.
fn parse_merges(arr: &[MetaValue]) -> Result<Vec<(String, String)>> {
    let mut out = Vec::with_capacity(arr.len());
    for (i, m) in arr.iter().enumerate() {
        let Some(s) = m.as_str() else {
            bail!(
                "tokenizer.ggml.merges[{i}] is {}, not a string",
                crate::meta_value_kind(m)
            );
        };
        let mut it = s.splitn(2, ' ');
        if let (Some(l), Some(r)) = (it.next(), it.next()) {
            out.push((l.to_string(), r.to_string()));
        }
    }
    Ok(out)
}

/// Register `tokenizer.ggml.token_type` 2 (UNKNOWN), 3 (CONTROL) and 4 (USER_DEFINED) tokens on
/// `tok` — the set llama.cpp splits out before tokenizing (`cache_special_tokens`). Unknown and
/// control tokens are SPECIAL (`AddedToken::from(s, true)`), user-defined ones are normal added
/// tokens. All encode atomically; only the special ones are dropped by
/// `decode(.., skip_special=true)`, which is why `<think>`/`</think>` (type 4) must NOT be special —
/// the reasoning block has to stay visible in the output for the reasoning split to find it. Each
/// also takes the whitespace stripping [`SpecialStrip`] gives it.
///
/// Absent `token_type` ⇒ nothing to register. The empty-vec guards are kept because `add_tokens` /
/// `add_special_tokens` on an empty slice still bump the tokenizer's added-vocab bookkeeping, and
/// the ORDER (added before specials) is load-bearing: a string appearing in both lists must end up
/// special, and the later call wins.
///
/// The one copy of this policy for [`build_tokenizer`] and [`build_spm_tokenizer`], so that a new
/// `token_type` of the GGUF spec is added once, the SPM family (which loads llama/gemma) included.
fn register_token_types(md: &Metadata, toks: &[String], tok: &mut Tokenizer) -> Result<()> {
    let Some(types) = crate::md_u64_arr(md, "tokenizer.ggml.token_type")? else {
        return Ok(());
    };
    let gemma4 = crate::md_str(md, "tokenizer.ggml.model")? == Some("gemma4");
    let strip = SpecialStrip::of(md)?;
    let mut specials = Vec::new();
    let mut added = Vec::new();
    for (i, ty) in types.iter().enumerate() {
        let Some(s) = toks.get(i) else {
            continue;
        };
        let (lstrip, rstrip) = strip.around(s);
        let token = |special| {
            AddedToken::from(s.clone(), special)
                .lstrip(lstrip)
                .rstrip(rstrip)
        };
        match ty.as_u64() {
            Some(2 | 3) => specials.push(token(true)),
            // Gemma 4 GGUFs (`gemma-4-E2B-it`, `gemma-4-12b-it`) type `<eos>` as NORMAL (1) instead
            // of CONTROL (3); llama.cpp overrides it to CONTROL (`llama_vocab::impl::load`) so it
            // encodes atomically and is skipped when decoding without specials.
            Some(1) if gemma4 && s == "<eos>" => specials.push(token(true)),
            // Matched on the raw text, before any normalizer, as llama.cpp's
            // `tokenizer_st_partition` does: the SPM space-prefix normalizer must see the text
            // AFTER a user-defined token as its own stretch, not prefix the stretch around it.
            Some(4) => added.push(token(false).normalized(false)),
            _ => {}
        }
    }
    if !added.is_empty() {
        tok.add_tokens(&added);
    }
    if !specials.is_empty() {
        tok.add_special_tokens(&specials);
    }
    Ok(())
}

/// Which whitespace next to a special token is dropped when the token is split out of the input:
/// llama.cpp's per-model LSTRIP / RSTRIP attributes (`llama_vocab::impl::load`, "Handle per token
/// attributes"). Decided once per model from the same metadata, matched the same way — a
/// substring of `tokenizer.ggml.pre` or `general.architecture`, or of `general.name` lowercased —
/// and applied per token by [`SpecialStrip::around`]. Phi-3's chat template puts a newline after
/// every turn marker, which its tokenizer drops. Whitespace is `char::is_whitespace` here and
/// ASCII `isspace` there, so the two differ only on non-ASCII whitespace next to such a token.
enum SpecialStrip {
    /// Whitespace before this token (jina-v2 / nomic-bert-moe / jina-bert-v3 `<mask>`,
    /// modern-bert `[MASK]`).
    LeftOf(&'static str),
    /// Whitespace after every special token except these (Phi-3).
    RightExcept(&'static [&'static str]),
    None,
}

impl SpecialStrip {
    fn of(md: &Metadata) -> Result<Self> {
        let name = crate::md_str(md, "general.name")?
            .unwrap_or("")
            .to_lowercase();
        let pre = crate::md_str(md, "tokenizer.ggml.pre")?.unwrap_or("");
        let arch = crate::md_str(md, "general.architecture")?.unwrap_or("");
        let any = |s: &str, subs: &[&str]| subs.iter().any(|sub| s.contains(sub));
        Ok(
            if any(pre, &["jina-v2-de", "jina-v2-es", "jina-v2-code"])
                || any(arch, &["nomic-bert-moe", "jina-bert-v3"])
            {
                Self::LeftOf("<mask>")
            } else if any(&name, &["phi-3", "phi3"]) {
                Self::RightExcept(&["<unk>", "<s>", "<|endoftext|>"])
            } else if any(&name, &["modern-bert"]) {
                Self::LeftOf("[MASK]")
            } else {
                Self::None
            },
        )
    }

    /// `(lstrip, rstrip)` for the special token `text`.
    fn around(&self, text: &str) -> (bool, bool) {
        match self {
            Self::LeftOf(t) => (text == *t, false),
            Self::RightExcept(keep) => (false, !keep.contains(&text)),
            Self::None => (false, false),
        }
    }
}

/// Build an HF `Tokenizer` from the GGUF's embedded vocab (`tokenizer.ggml.*`). Supports the
/// GPT-2 byte-level BPE family (Qwen/Llama-3/SmolLM etc., `tokenizer.ggml.model == "gpt2"`):
/// vocab from `.tokens`, merges from `.merges`, ByteLevel pre-tokenizer + decoder, and
/// the control / unknown / user-defined tokens registered by [`register_token_types`] (control and
/// unknown are special, user-defined are normal added tokens; all encode atomically).
/// SentencePiece-family models (`llama`, `gemma4`) are built by [`build_spm_tokenizer`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn build_tokenizer(g: &Gguf) -> Result<Tokenizer> {
    tokenizer_from_metadata(g.metadata())
}

/// About how many GGUF token ids [`sidecar_mismatches`] compares with a `tokenizer.json`.
const SIDECAR_CHECK_SAMPLES: usize = 64;

/// The model's tokenizer: the `tokenizer.json` at `sidecar` when the caller found one beside the
/// GGUF and it agrees with the GGUF's vocabulary, else the one embedded in the GGUF. Every
/// consumer of one model — generation, the chat renderer, the tool-call grammar — loads through
/// here, so they cannot disagree on the vocabulary. A sidecar that would be used is refused when
/// its decoder cannot be streamed (see [`crate::check_decoder`]).
pub fn load_tokenizer(g: &Gguf, sidecar: Option<&std::path::Path>) -> Result<Tokenizer> {
    let Some(path) = sidecar else {
        return build_tokenizer(g);
    };
    let tok = Tokenizer::from_file(path).map_err(|e| anyhow!("load tokenizer: {e}"))?;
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
/// tokenizer cannot be built (see [`tokenizer_from_metadata`]: a tokenizer model other than gpt2,
/// llama or gemma4, or a malformed vocabulary) has nothing to fall back to, and for an unsupported
/// model the GGUF's spellings legitimately differ from its `tokenizer.json`: the sidecar is the
/// only way to run it.
///
/// A sidecar this keeps is refused when its decoder cannot be streamed; the error says to remove
/// the file where the embedded tokenizer can take its place.
fn choose_tokenizer(
    md: &Metadata,
    sidecar: Tokenizer,
    path: &std::path::Path,
) -> Result<Tokenizer> {
    let (checked, bad) = sidecar_mismatches(md, &sidecar);
    if checked == 0 {
        tracing::warn!(
            "{}: cannot be checked against the GGUF's vocabulary (no token ids in common); \
             using it unverified",
            path.display()
        );
        return streamable(sidecar, md, path);
    }
    let Some((id, gguf, side)) = bad.first() else {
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
fn streamable(sidecar: Tokenizer, md: &Metadata, path: &std::path::Path) -> Result<Tokenizer> {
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
/// sidecar's spelling of the same ids. Returns how many were compared and the ones that differ
/// as `(id, GGUF text, sidecar text)`.
///
/// What it does NOT detect: a different vocabulary that spells every sampled id the same — one
/// that extends or truncates the model's own (the sizes are deliberately not compared, since a
/// GGUF may pad its vocabulary), or one that differs only at ids between the samples. It also says
/// nothing about the sidecar's pre-tokenizer or merges, which change ids without changing the
/// vocabulary.
fn sidecar_mismatches(md: &Metadata, sidecar: &Tokenizer) -> (usize, Vec<(u32, String, String)>) {
    let toks = md
        .get("tokenizer.ggml.tokens")
        .and_then(MetaValue::as_arr)
        .unwrap_or(&[]);
    let n = toks.len().min(sidecar.get_vocab_size(true));
    if n == 0 {
        return (0, Vec::new());
    }
    let step = n.div_ceil(SIDECAR_CHECK_SAMPLES);
    let mut bad = Vec::new();
    let mut ids: Vec<usize> = (0..n).step_by(step).collect();
    if ids.last() != Some(&(n - 1)) {
        ids.push(n - 1);
    }
    for &i in &ids {
        let gguf = toks[i].as_str().unwrap_or("");
        let side = sidecar.id_to_token(i as u32).unwrap_or_default();
        if gguf != side {
            bad.push((i as u32, gguf.to_string(), side));
        }
    }
    (ids.len(), bad)
}

/// How a `tokenizer.ggml.pre` name splits text before the byte-level BPE.
#[derive(Clone, Copy)]
enum PreSplit {
    /// The GPT-2 regex, which `ByteLevel` applies itself.
    Gpt2,
    /// One regex ahead of the byte mapping (see [`single_split_byte_level`]).
    One(&'static str),
    /// Several successive regexes (see [`build_multi_split_seq`]).
    Seq(&'static [&'static str]),
}

/// Each `tokenizer.ggml.pre` name this crate maps, with its split and whether `ignore_merges` is on
/// (a pre-token that is itself a vocabulary entry is emitted whole, as in HF's BPE and
/// llama.cpp's). Read from `llama_vocab::impl::load` and `llm_tokenizer_bpe` in llama.cpp's
/// `src/llama-vocab.cpp`: the regex comes from the name's pre-type, `ignore_merges` from the name
/// alone (`qwen35` and `qwen4` share a regex, as do `llama3` and `glm4`, but not the flag).
///
/// `llama.cpp` also sets `clean_spaces = false` for most of these. Nothing is needed here to match
/// that: it is read only by the detokenizer (`llama_vocab::impl::detokenize`), and
/// `tokenizers::Tokenizer::decode` has no such pass, so infr is always in the `false` state.
const BPE_PRE_TYPES: &[(&str, PreSplit, bool)] = &[
    // DeepSeek; the V3 list also serves `joyai-llm` (DeepSeek V4's vocabulary), `hunyuan-dense`
    // and `hy_v4` in llama.cpp's `llm_tokenizer_bpe`, none of which sets `ignore_merges`.
    ("deepseek-llm", PreSplit::Seq(&DEEPSEEK_LLM_PRE_RES), false),
    (
        "deepseek-coder",
        PreSplit::Seq(&DEEPSEEK_CODER_PRE_RES),
        false,
    ),
    ("deepseek-v3", PreSplit::Seq(&DEEPSEEK_V3_PRE_RES), false),
    ("joyai-llm", PreSplit::Seq(&DEEPSEEK_V3_PRE_RES), false),
    ("hunyuan-dense", PreSplit::Seq(&DEEPSEEK_V3_PRE_RES), false),
    ("hy_v4", PreSplit::Seq(&DEEPSEEK_V3_PRE_RES), false),
    // QWEN2's regex also serves `STABLELM2`, `HUNYUAN` and `SOLAR_OPEN`.
    ("qwen2", PreSplit::One(QWEN2_PRE_RE), false),
    ("deepseek-r1-qwen", PreSplit::One(QWEN2_PRE_RE), false),
    ("kormo", PreSplit::One(QWEN2_PRE_RE), false),
    ("f2llmv2", PreSplit::One(QWEN2_PRE_RE), false),
    ("domyn-edge", PreSplit::One(QWEN2_PRE_RE), false),
    ("megrez", PreSplit::One(QWEN2_PRE_RE), false),
    ("stablelm2", PreSplit::One(QWEN2_PRE_RE), false),
    ("hunyuan", PreSplit::One(QWEN2_PRE_RE), false),
    ("solar-open", PreSplit::One(QWEN2_PRE_RE), false),
    ("qwen35", PreSplit::One(QWEN35_PRE_RE), false),
    ("qwen4", PreSplit::One(QWEN35_PRE_RE), true),
    // GPT-4o's regex (`LLAMA4_PRE_RE`) also serves `MINIMAX_M2`.
    ("llama4", PreSplit::One(LLAMA4_PRE_RE), false),
    ("gpt-4o", PreSplit::One(LLAMA4_PRE_RE), false),
    ("kanana2", PreSplit::One(LLAMA4_PRE_RE), false),
    ("talkie", PreSplit::One(LLAMA4_PRE_RE), false),
    ("minimax-m2", PreSplit::One(LLAMA4_PRE_RE), false),
    ("inkling2", PreSplit::One(LLAMA4_PRE_RE), true),
    ("llama3", PreSplit::One(LLAMA3_PRE_RE), true),
    ("llama-v3", PreSplit::One(LLAMA3_PRE_RE), true),
    ("llama-bpe", PreSplit::One(LLAMA3_PRE_RE), true),
    ("falcon3", PreSplit::One(LLAMA3_PRE_RE), true),
    ("falcon-h1", PreSplit::One(LLAMA3_PRE_RE), true),
    ("midm-2.0", PreSplit::One(LLAMA3_PRE_RE), true),
    ("jina-v5-nano", PreSplit::One(LLAMA3_PRE_RE), true),
    ("lfm2", PreSplit::One(LLAMA3_PRE_RE), true),
    // `DBRX`, `SMAUG` and `CHATGLM4` split with the Llama-3 regex; only `glm4` and `glm5` ignore
    // merges, `chatglm-bpe` keeps them.
    ("dbrx", PreSplit::One(LLAMA3_PRE_RE), false),
    ("smaug-bpe", PreSplit::One(LLAMA3_PRE_RE), false),
    ("chatglm-bpe", PreSplit::One(LLAMA3_PRE_RE), false),
    ("glm4", PreSplit::One(LLAMA3_PRE_RE), true),
    ("glm5", PreSplit::One(LLAMA3_PRE_RE), true),
    ("tekken", PreSplit::One(TEKKEN_PRE_RE), true),
    ("pixtral", PreSplit::One(TEKKEN_PRE_RE), true),
    ("tekken-num3", PreSplit::One(TEKKEN_NUM3_PRE_RE), true),
    ("kimi-k2", PreSplit::One(KIMI_K2_PRE_RE), false),
    ("command-r", PreSplit::Seq(&COMMAND_R_PRE_RES), false),
    ("mellum2", PreSplit::Seq(&COMMAND_R_PRE_RES), false),
    ("tiny_aya", PreSplit::Seq(&TINY_AYA_PRE_RES), false),
    ("cohere2moe", PreSplit::Seq(&TINY_AYA_PRE_RES), false),
    ("bailingmoe", PreSplit::One(BAILINGMOE_PRE_RE), false),
    ("bailingmoe2", PreSplit::One(BAILINGMOE_PRE_RE), false),
    ("llada-moe", PreSplit::One(BAILINGMOE_PRE_RE), false),
    ("minicpm5", PreSplit::Seq(&MINICPM5_PRE_RES), true),
    ("afmoe", PreSplit::Seq(&AFMOE_PRE_RES), false),
    ("zonos3", PreSplit::One(ZONOS3_PRE_RE), false),
    // The pre-types llama.cpp splits with the GPT-2 regex itself (its `GPT2`, `MPT`, `OLMO`,
    // `JAIS`, `TRILLION` and `GRANITE_DOCLING` pre-types), which is what ByteLevel applies.
    ("gpt-2", PreSplit::Gpt2, false),
    ("phi-2", PreSplit::Gpt2, false),
    ("jina-es", PreSplit::Gpt2, false),
    ("jina-de", PreSplit::Gpt2, false),
    ("gigachat", PreSplit::Gpt2, false),
    ("jina-v2-es", PreSplit::Gpt2, false),
    ("jina-v2-de", PreSplit::Gpt2, false),
    ("a.x-4.0", PreSplit::Gpt2, false),
    ("mellum", PreSplit::Gpt2, false),
    ("modern-bert", PreSplit::Gpt2, false),
    ("jina-v1-en", PreSplit::Gpt2, false),
    ("jina-v2-code", PreSplit::Gpt2, false),
    ("roberta-bpe", PreSplit::Gpt2, false),
    ("exaone4", PreSplit::Gpt2, false),
    ("mpt", PreSplit::Gpt2, false),
    ("olmo", PreSplit::Gpt2, false),
    ("jais", PreSplit::Gpt2, false),
    ("trillion", PreSplit::Gpt2, false),
    ("granite-docling", PreSplit::Gpt2, false),
];

/// [`build_tokenizer`] over the metadata alone, so a test can describe a vocabulary without
/// writing a GGUF file.
pub fn tokenizer_from_metadata(md: &Metadata) -> Result<Tokenizer> {
    let model = crate::md_str(md, "tokenizer.ggml.model")?.unwrap_or("");
    match model {
        "gpt2" => {}
        // SentencePiece (llama/gemma3/gemma4): a byte-fallback BPE with a Metaspace (▁) word-boundary
        // scheme. gemma4 ships explicit merges; llama/gemma3 reconstruct them from the token scores.
        "llama" | "gemma4" => return build_spm_tokenizer(md, model),
        other => bail!(
            "can't derive a tokenizer from tokenizer.ggml.model={other:?} \
             (only gpt2 BPE, llama SPM or gemma4 SPM); pass a tokenizer.json sidecar instead"
        ),
    }
    let token_strs = parse_tokens(md)?;
    let vocab: std::collections::HashMap<String, u32> = token_strs
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i as u32))
        .collect();
    let pre = crate::md_str(md, "tokenizer.ggml.pre")?.unwrap_or("default");
    // llama.cpp skips `load_bpe_ranks` when a `kimi-k2` GGUF omits `tokenizer.ggml.merges`
    // (`llama_vocab::impl::load`); every other BPE vocabulary requires the merges array.
    let merges = match crate::md_arr(md, "tokenizer.ggml.merges")? {
        Some(arr) => parse_merges(arr)?,
        None if pre == "kimi-k2" => Vec::new(),
        None => bail!("gguf missing tokenizer.ggml.merges"),
    };
    // llama.cpp refuses a pre-type it does not know, and splits its `default` with a regex list of
    // its own. Either way the GPT-2 regex is a guess that can give different ids from the
    // reference, so say so instead of tokenizing differently in silence.
    let &(_, split, ignore_merges) = match BPE_PRE_TYPES.iter().find(|(name, ..)| *name == pre) {
        Some(row) => row,
        None => {
            tracing::warn!(
                "tokenizer.ggml.pre = {pre:?} has no pre-tokenizer mapping here; using the \
                 GPT-2 regex, so token ids may differ from llama.cpp's. Place the model's \
                 tokenizer.json beside the GGUF to tokenize exactly."
            );
            &("", PreSplit::Gpt2, false)
        }
    };
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(ignore_merges)
        .build()
        .map_err(|e| anyhow!("build bpe: {e}"))?;
    let mut tok = Tokenizer::new(bpe);
    let add_prefix = crate::md_bool(md, "tokenizer.ggml.add_space_prefix")?.unwrap_or(false);
    match split {
        PreSplit::Gpt2 => {
            tok.with_pre_tokenizer(Some(ByteLevel::new(add_prefix, true, true)));
        }
        PreSplit::One(re) => single_split_byte_level(&mut tok, re)?,
        PreSplit::Seq(res) => {
            tok.with_pre_tokenizer(Some(build_multi_split_seq(res)?));
        }
    }
    tok.with_decoder(Some(ByteLevelDecoder::default()));
    // Control (type 3, e.g. <|im_end|>) as SPECIAL, user-defined (type 4, e.g. <think>) as normal
    // added tokens — see [`register_token_types`].
    register_token_types(md, &token_strs, &mut tok)?;
    Ok(tok)
}

/// Install `Sequence[ Split(re, Isolated), ByteLevel(use_regex=false) ]` — one pre-split regex
/// ahead of the byte mapping, which is how HF's `tokenizer.json` spells it.
fn single_split_byte_level(tok: &mut Tokenizer, re: &str) -> Result<()> {
    let split = Split::new(
        SplitPattern::Regex(re.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| anyhow!("split pretokenizer: {e}"))?;
    let seq = PreSequence::new(vec![
        PreTokenizerWrapper::Split(split),
        PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)),
    ]);
    tok.with_pre_tokenizer(Some(seq));
    Ok(())
}

/// The global ordering of reconstructed SPM merge candidates, keyed by `(score, id_l, id_r)`:
/// score DESCENDING (a higher GGUF score is an EARLIER merge), ties broken by `(id_l, id_r)`
/// ASCENDING. That exact ordering is load-bearing — it is what reproduces HF `SpmConverter`'s
/// merge ranking, and flipping either half silently re-tokenizes every prompt on a llama/gemma3
/// GGUF (no merges array, so the ranks come from here). Factored out of
/// [`build_spm_tokenizer`] only so a test can pin it without a model file.
///
/// Scores compare with [`f64::total_cmp`], NOT `partial_cmp().unwrap_or(Equal)`. A NaN score — a
/// corrupt or hand-edited `tokenizer.ggml.scores` — makes the `unwrap_or(Equal)` comparator
/// non-transitive (NaN is "equal" to everything, but the things it ties with are not equal to each
/// other), and Rust's sort DETECTS that and panics with "user-provided comparison function does not
/// correctly implement a total order". So a bad score would abort model load inside the sort with
/// an error about our comparator instead of about the file. `total_cmp` is a genuine total order
/// over every f64 including NaN, so the sort completes and the corrupt entry merely ranks
/// consistently (NaN sorts to one end) rather than taking the process down.
fn spm_merge_order(a: (f64, u32, u32), b: (f64, u32, u32)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2)))
}

/// Build a `PreSequence` for a list of successive `Split` pre-tokenizers (DeepSeek's multi-regex
/// approach — see docs/models/deepseek.md §0.2). Each regex splits the output of the previous one in
/// order, followed by `ByteLevel`; mirrors llama.cpp's `unicode_regex_split` pipeline.
///
/// That N successive `Isolated` splits reproduce llama.cpp's sequential `unicode_regex_split` was
/// checked against `llama-tokenize` token ids on the V2-Lite-Chat Q4_K_M GGUF (`tokenizer.ggml.pre
/// == "deepseek-llm"`, so the six-regex list), agreeing exactly on every text of a battery covering
/// digits, CJK, Hangul, Greek, Hebrew, Arabic, Devanagari, punctuation runs, mixed scripts, emoji,
/// CRLF and non-ASCII whitespace. The comparison has teeth: re-breaking `DEEPSEEK_LLM_PRE_RES[2]`
/// made it disagree with llama.cpp. The `deepseek-v3` list is checked the same way on DeepSeek V4's
/// vocabulary (`joyai-llm`, the same list) by `deepseek_v4_tokenizes_as_llama_cpp`.
/// `deepseek-coder`'s is structurally identical but was NOT checked against ids: no GGUF of that
/// pre-type was available. `deepseek_pre_split_boundaries_match_the_reference_lists` pins all three
/// at the boundary level.
fn build_multi_split_seq(patterns: &[&str]) -> Result<PreSequence> {
    let mut parts: Vec<PreTokenizerWrapper> = patterns
        .iter()
        .map(|re| {
            Split::new(
                SplitPattern::Regex(re.to_string()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map(PreTokenizerWrapper::Split)
            .map_err(|e| anyhow!("split pretokenizer: {e}"))
        })
        .collect::<Result<_, _>>()?;
    parts.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(
        false, false, false,
    )));
    Ok(PreSequence::new(parts))
}

/// Merge list for the greedy BPE. gemma4 ships explicit `merges` ("left right", ▁ for spaces);
/// llama/gemma3 don't, so reconstruct them from the token scores the same way HF's SpmConverter
/// builds `LlamaTokenizerFast` (the GGUF scores are negative merge RANKS, not unigram log-probs — a
/// Unigram model would maximize their sum and wrongly split common words). For every piece, each
/// split into two existing pieces is a candidate merge, globally ordered by the merged piece's
/// score (descending = earliest), ties broken by piece ids; greedy BPE over these reproduces SPM.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn spm_merges(
    md: &Metadata,
    token_strs: &[String],
    vocab: &std::collections::HashMap<String, u32>,
) -> Result<Vec<(String, String)>> {
    Ok(
        if let Some(arr) = crate::md_arr(md, "tokenizer.ggml.merges")? {
            parse_merges(arr)?
        } else {
            let scores_arr = crate::md_arr(md, "tokenizer.ggml.scores")?
                .context("gguf needs tokenizer.ggml.merges or .scores for the SPM tokenizer")?;
            let mut scores = Vec::with_capacity(scores_arr.len());
            for (i, v) in scores_arr.iter().enumerate() {
                let Some(x) = v.as_f64() else {
                    bail!(
                        "tokenizer.ggml.scores[{i}] is {}, not a number",
                        crate::meta_value_kind(v)
                    );
                };
                scores.push(x);
            }
            // (score, id_l, id_r, l, r) per candidate — global sort by score desc, then (id_l, id_r).
            let mut cand: Vec<(f64, u32, u32, &str, &str)> = Vec::new();
            for (i, piece) in token_strs.iter().enumerate() {
                if piece.len() < 2 {
                    continue;
                }
                let score = scores.get(i).copied().unwrap_or(0.0);
                for (b, _) in piece.char_indices().skip(1) {
                    let (l, r) = piece.split_at(b);
                    if let (Some(&il), Some(&ir)) = (vocab.get(l), vocab.get(r)) {
                        cand.push((score, il, ir, l, r));
                    }
                }
            }
            cand.sort_by(|a, b| spm_merge_order((a.0, a.1, a.2), (b.0, b.1, b.2)));
            cand.into_iter()
                .map(|(_, _, _, l, r)| (l.to_string(), r.to_string()))
                .collect()
        },
    )
}

/// Build a SentencePiece tokenizer from a GGUF's embedded vocab (`tokenizer.ggml.model` `llama` or
/// `gemma4`): a byte-fallback BPE model, not a Unigram lattice. gemma4 ships explicit merges;
/// llama/gemma3 get merges reconstructed from the token scores. `<0xXX>` pieces serve as the byte
/// fallback, found by their vocab strings; the control / unknown / user-defined token types
/// register through [`register_token_types`]. The Metaspace replacement (▁) maps spaces;
/// `add_space_prefix` controls the leading dummy space.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn build_spm_tokenizer(md: &Metadata, model: &str) -> Result<Tokenizer> {
    let token_strs = parse_tokens(md)?;
    let vocab: std::collections::HashMap<String, u32> = token_strs
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i as u32))
        .collect();
    let merges = spm_merges(md, &token_strs, &vocab)?;
    let unk = crate::md_u32(md, "tokenizer.ggml.unknown_token_id")?
        .and_then(|i| token_strs.get(i as usize).cloned())
        .unwrap_or_else(|| "<unk>".to_string());
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .unk_token(unk)
        .byte_fallback(true)
        .fuse_unk(true)
        .build()
        .map_err(|e| anyhow!("build spm bpe: {e}"))?;
    let mut tok = Tokenizer::new(bpe);
    // SPM: spaces → ▁. `split` stays OFF: llama.cpp merges over the whole escaped text
    // (`llm_tokenizer_spm_session::tokenize`; gemma4 splits only at newline runs), and splitting at
    // every ▁ would make whitespace-run pieces (`▁▁`, `▁▁▁▁`) unreachable.
    //
    // `add_space_prefix` follows `llama_vocab::impl::load`: an absent key means true for an SPM
    // vocab (`model == "llama"`, so Llama-2, Mistral v0.x, Phi-3) and false for gemma4, which
    // llama.cpp loads as BPE; gemma3/gemma4 GGUFs set it false explicitly.
    let add_prefix =
        crate::md_bool(md, "tokenizer.ggml.add_space_prefix")?.unwrap_or(model == "llama");
    // `tokenizer.ggml.metaspace.prepend_scheme`, as `llama_vocab::impl::load` reads it. llama.cpp
    // refuses an unknown value; this warns and takes the path of an absent key.
    let first = match crate::md_str(md, "tokenizer.ggml.metaspace.prepend_scheme")? {
        Some("first") => true,
        Some("never") | None => false,
        Some("always") => {
            if model == "gemma4" {
                tracing::warn!(
                    "tokenizer.ggml.metaspace.prepend_scheme = \"always\" splits gemma4 words at \
                     every ▁ in llama.cpp, which is not ported here; token ids may differ"
                );
            }
            false
        }
        Some(other) => {
            tracing::warn!(
                "tokenizer.ggml.metaspace.prepend_scheme = {other:?} is not never, first or \
                 always; using the path of an absent key"
            );
            false
        }
    };
    if first {
        // `first` puts a ▁ before the raw text that starts the input, and nothing after a special
        // or user-defined token: Metaspace's `PrependScheme::First`, which skips text already
        // starting with ▁, as llama.cpp does. The SPM arm (`llama`) still honours
        // `add_space_prefix`; the BPE arm (`gemma4`) prefixes whatever
        // `add_space_prefix` says.
        let scheme = if add_prefix || model != "llama" {
            PrependScheme::First
        } else {
            PrependScheme::Never
        };
        tok.with_pre_tokenizer(Some(Metaspace::new('▁', scheme, false)));
    } else {
        tok.with_pre_tokenizer(Some(Metaspace::new('▁', PrependScheme::Never, false)));
        if add_prefix {
            // llama.cpp (`llama_vocab::impl::tokenize`, SPM arm) puts a space before every raw-text
            // fragment that starts the input or follows a special or user-defined token, even one
            // that already starts with a space. The normalizer runs once per stretch between added
            // tokens, which is exactly that; Metaspace's own prepend skips text already starting
            // with ▁, so " Hello" would get one ▁ where the reference has two.
            tok.with_normalizer(Some(Prepend::new("▁".into())));
        }
    }
    // Decode: map every ▁ to a space, reassemble byte-fallback bytes, fuse — stripping nothing:
    // the concatenation of llama.cpp's `token_to_piece` with no `lstrip`, which is how its server
    // turns a reply into text, so a reply keeps its leading space. Every caller here decodes
    // generated ids. (`detokenize` additionally drops the first piece's leading space when the
    // sequence does not start with a skipped BOS; HF's `decode` cannot tell a sequence's start
    // from a window into a reply, and nothing here decodes a whole BOS-less sequence.)
    //
    // The ▁ → space step is a `Replace` decoder rather than Metaspace's because the grammar
    // engine reads the decoder to learn each token's bytes: `toktrie_hf_tokenizers` takes the
    // space character only from a `Replace("▁", " ")`, and otherwise hands the constraint every
    // ▁ as its UTF-8 bytes, so a forced JSON tool call could not contain a space.
    tok.with_decoder(Some(DecoderSequence::new(vec![
        DecoderWrapper::Replace(Replace::new("▁", " ").map_err(|e| anyhow!("replace: {e}"))?),
        DecoderWrapper::ByteFallback(ByteFallback::default()),
        DecoderWrapper::Fuse(Fuse::default()),
    ])));
    // CONTROL tokens (type 3, e.g. <bos>/<start_of_turn>/<end_of_turn>) encode atomically as
    // special; USER_DEFINED (type 4) as normal added tokens — see [`register_token_types`].
    register_token_types(md, &token_strs, &mut tok)?;
    Ok(tok)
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
    let mut ids = tok
        .encode(text, false)
        .map_err(|e| anyhow!("encode: {e}"))?
        .get_ids()
        .to_vec();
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
