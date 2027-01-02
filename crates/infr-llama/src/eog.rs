//! The token ids that end a generation.
use crate::{Config, md_str, md_u32, md_u64_arr};
use anyhow::Result;
use tknz::{TokenId, Tokenizer};

/// The model's primary EOS token id from `tokenizer.ggml.eos_token_id`, or llama.cpp's
/// per-tokenizer-model fallback when the file omits it (`llama_vocab::impl::load`): `2` for
/// SentencePiece (`llama`, `plamo2`, `plamo3`), `11` for GPT-2-family BPE (`gpt2`, `hybriddna`,
/// `whitespace`), `1` for `t5`, and `None` for any other or absent `tokenizer.ggml.model`.
///
/// # Errors
///
/// Returns an error if `tokenizer.ggml.eos_token_id` or `tokenizer.ggml.model` has an unexpected
/// metadata type, or if `tokenizer.ggml.eos_token_id` is negative or overflows `u32`.
pub fn eos_token_id(md: &infr_core::Metadata) -> Result<Option<u32>> {
    if let Some(id) = md_u32(md, "tokenizer.ggml.eos_token_id")? {
        return Ok(Some(id));
    }
    Ok(match md_str(md, "tokenizer.ggml.model")? {
        Some("llama" | "plamo2" | "plamo3") => Some(2),
        Some("gpt2" | "hybriddna" | "whitespace") => Some(11),
        Some("t5") => Some(1),
        _ => None,
    })
}

/// The token texts llama.cpp treats as end-of-generation wherever a vocabulary has them
/// (`llama_vocab::impl::load`, the `special_eog_ids` loop), verbatim. A declared EOS that is not
/// the turn terminator is common, and without the terminator in the stop set the model runs on
/// into an invented next turn.
///
/// Cohere2MoE's `<|END_TEXT|>` and `<|END_OF_TURN_TOKEN|>` are not here, as they are not in
/// llama.cpp's list. A constrained Cohere2MoE reply ends on its grammar's own terminal
/// (`<|END_TEXT|>`, `<|END_ACTION|>`, or the answer's closing brace), where the grammar allows
/// nothing more, and never writes `<|END_OF_TURN_TOKEN|>`: so `<|END_TEXT|>` is a grammar terminal
/// named by token id, never a stop (see [`crate::grammar`]). A free reply ends on the GGUF's own
/// `eos_token_id`.
const EOG_TOKEN_TEXTS: &[&str] = &[
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
];

/// The stop names infr used before it followed [`EOG_TOKEN_TEXTS`]: what a GGUF without
/// `tokenizer.ggml.token_type` still gets, since nothing there says which matches are control
/// tokens (see [`eog_ids`]).
const UNTYPED_EOG_TOKEN_TEXTS: &[&str] = &["<|im_end|>", "<|endoftext|>", "<|eot_id|>"];

/// Append the end-of-generation ids to `cfg.eos_ids` so generation stops on any of them, not just
/// the GGUF `eos`: the GGUF's own `eot` / `eom` ids, and the [`EOG_TOKEN_TEXTS`] entries the
/// vocabulary has as control tokens.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn add_chat_eos(
    cfg: &mut Config,
    tokenizer: &Tokenizer,
    md: &infr_core::Metadata,
) -> Result<()> {
    for id in eog_ids(tokenizer, md, cfg.vocab)? {
        if !cfg.eos_ids.contains(&id) {
            cfg.eos_ids.push(id);
        }
    }
    Ok(())
}

/// The ids [`add_chat_eos`] adds, before de-duplication against the GGUF `eos`. `vocab` is the
/// model's vocabulary (its logit width): an `eot` / `eom` id at or past it can never be sampled, and
/// is ignored as llama.cpp ignores it.
///
/// Deliberately narrower than llama.cpp, which matches [`EOG_TOKEN_TEXTS`] by text alone and then
/// forces the matched token to CONTROL. Here a text match counts only when the GGUF already types
/// that token CONTROL or USER_DEFINED (`tokenizer.ggml.token_type` 3 / 4). A NORMAL token is
/// ordinary text the model prints — Qwen's `</s>` is one — and stopping on it would cut a reply off
/// at a literal `</s>` (HTML, or a reply about tokens). Without a `token_type` array no match can be
/// told apart from text, so only [`UNTYPED_EOG_TOKEN_TEXTS`] is used: exactly the stop set such a
/// file had before, so it neither gains nor loses a stop. Ids the GGUF declares in its `eot` /
/// `eom` keys count whatever their type.
///
/// llama.cpp's two exceptions to its own text list are kept: `<|end|>` ends a MESSAGE, not the
/// generation, in a vocabulary that also stops on `<|return|>`/`<|flush|>` and `<|call|>`/
/// `<|calls|>` (o200k_harmony, solar-open), and `</s>` is not a stop in one that stops on
/// `<|tool_response>` (gemma4). Unlike llama.cpp they only ever drop a text-list match, never an id
/// the GGUF declares in its `eos` / `eot` / `eom` keys.
///
/// One GGUF bug is corrected to match llama.cpp: Gemma 4 GGUFs (`gemma-4-E2B-it`, `gemma-4-12b-it`)
/// leave `<eos>` typed NORMAL (1) in `tokenizer.ggml.token_type` while declaring `<turn|>` as
/// `eos_token_id`; `llama_vocab::impl::load` still puts `<eos>` in `special_eog_ids` (and
/// overrides it to CONTROL), so `<eos>` counts here on `gemma4` vocabularies regardless of its
/// token type.
pub fn eog_ids(tokenizer: &Tokenizer, md: &infr_core::Metadata, vocab: usize) -> Result<Vec<u32>> {
    let types = md_u64_arr(md, "tokenizer.ggml.token_type")?;
    let names = if types.is_some() {
        EOG_TOKEN_TEXTS
    } else {
        UNTYPED_EOG_TOKEN_TEXTS
    };
    let is_control = |id: u32| {
        types.is_none_or(|t| {
            t.get(id as usize)
                .and_then(infr_core::MetaValue::as_u64)
                .is_some_and(|ty| ty == 3 || ty == 4)
        })
    };
    let gemma4 = md_str(md, "tokenizer.ggml.model")? == Some("gemma4")
        || (types.is_some()
            && tokenizer
                .token_to_id("<|tool_response>")
                .map(TokenId::as_u32)
                .is_some_and(is_control));
    let matched: Vec<(&str, u32)> = names
        .iter()
        .filter_map(|&name| Some((name, tokenizer.token_to_id(name)?.as_u32())))
        .filter(|&(name, id)| is_control(id) || (gemma4 && name == "<eos>"))
        .collect();
    let has = |name: &str| matched.iter().any(|&(n, _)| n == name);
    let harmony = (has("<|call|>") || has("<|calls|>")) && (has("<|return|>") || has("<|flush|>"));
    let mut ids: Vec<u32> = matched
        .iter()
        .filter(|&&(name, _)| !(harmony && name == "<|end|>") && !(gemma4 && name == "</s>"))
        .map(|&(_, id)| id)
        .collect();
    for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
        if let Some(id) = md_u32(md, key)?.filter(|&id| (id as usize) < vocab) {
            ids.push(id);
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod eog_tests {
    use super::*;
    use infr_core::{MetaValue, Metadata};
    use tknz::{BpeConfig, BpeModel, TokenKind, Vocab};

    /// A tokenizer whose vocabulary is exactly `names`, id = position.
    fn vocab(names: &[&str]) -> Tokenizer {
        let mut vb = Vocab::builder();
        for &n in names {
            vb.add_token(n, TokenKind::Normal, None).unwrap();
        }
        let model = BpeModel::without_merges(vb.build().unwrap(), BpeConfig::default()).unwrap();
        Tokenizer::builder(model).build().unwrap()
    }

    fn sorted(mut v: Vec<u32>) -> Vec<u32> {
        v.sort_unstable();
        v
    }

    /// Metadata typing every token of a `n`-token vocabulary NORMAL (1) except `control`.
    fn typed(n: usize, control: &[usize]) -> Metadata {
        let mut md = Metadata::default();
        let types = (0..n)
            .map(|i| MetaValue::U64(if control.contains(&i) { 3 } else { 1 }))
            .collect();
        md.kv
            .insert("tokenizer.ggml.token_type".into(), MetaValue::Arr(types));
        md
    }

    /// The stop set follows llama.cpp's end-of-generation rules (`llama_vocab::impl::load`): its
    /// whole text list, the GGUF's own `eot` / `eom` ids, and its two exceptions. A Gemma
    /// `<end_of_turn>` or a Phi-3 `<|end|>` under a different declared EOS is a stop too.
    #[test]
    fn eog_ids_follow_the_reference_rules() {
        // Gemma-3 / Phi-3 / Llama-3.1 terminators — each under its own name.
        let tok = vocab(&["a", "<end_of_turn>", "<|end|>", "<|eom_id|>", "b"]);
        assert_eq!(
            sorted(eog_ids(&tok, &typed(5, &[1, 2, 3]), 5).unwrap()),
            [1, 2, 3]
        );

        // `eot` / `eom` keys name ids whatever their type; one past the MODEL's vocabulary is
        // ignored even when the tokenizer has a token there.
        let tok = vocab(&["a", "b", "<my_eot>", "<my_eom>", "c"]);
        let mut md = typed(5, &[]);
        md.kv
            .insert("tokenizer.ggml.eot_token_id".into(), MetaValue::U64(2));
        md.kv
            .insert("tokenizer.ggml.eom_token_id".into(), MetaValue::U64(3));
        assert_eq!(sorted(eog_ids(&tok, &md, 5).unwrap()), [2, 3]);
        md.kv
            .insert("tokenizer.ggml.eom_token_id".into(), MetaValue::U64(4));
        assert_eq!(eog_ids(&tok, &md, 4).unwrap(), [2]);

        // o200k_harmony: `<|end|>` closes a message, `<|return|>` / `<|call|>` end generation.
        let tok = vocab(&["<|end|>", "<|return|>", "<|call|>"]);
        assert_eq!(
            sorted(eog_ids(&tok, &typed(3, &[0, 1, 2]), 3).unwrap()),
            [1, 2]
        );
        // gemma4: `<|tool_response>` stops, `</s>` does not.
        let tok = vocab(&["</s>", "<|tool_response>", "<turn|>"]);
        let md = typed(3, &[0, 1, 2]);
        assert_eq!(sorted(eog_ids(&tok, &md, 3).unwrap()), [1, 2]);
        // …but an exception never drops an id the GGUF declares.
        let mut md = md;
        md.kv
            .insert("tokenizer.ggml.eot_token_id".into(), MetaValue::U64(0));
        assert_eq!(sorted(eog_ids(&tok, &md, 3).unwrap()), [0, 1, 2]);
    }

    /// A text-list match stops generation only when the GGUF types it as a control token. Qwen's
    /// `</s>` is a NORMAL token the model prints as text; llama.cpp stops on it anyway (it forces
    /// every text match to CONTROL), which would end a reply at a literal `</s>`.
    #[test]
    fn a_normal_token_on_the_list_is_not_a_stop() {
        let tok = vocab(&["a", "</s>", "<|im_end|>"]);
        assert_eq!(eog_ids(&tok, &typed(3, &[2]), 3).unwrap(), [2]);
        // No `token_type` at all: the stop names a file like that always had, nothing more.
        assert_eq!(eog_ids(&tok, &Metadata::default(), 3).unwrap(), [2]);
        let tok = vocab(&["a", "<end_of_turn>"]);
        assert!(eog_ids(&tok, &Metadata::default(), 2).unwrap().is_empty());
    }

    /// Wrong-typed or out-of-range EOG metadata keys (`token_type`, `eot_token_id`,
    /// `eom_token_id`) return an error naming the key rather than silently falling back to the
    /// untyped stop list or dropping the id.
    #[test]
    fn mistyped_or_overflowing_eog_metadata_is_refused() {
        let tok = vocab(&["a", "<|im_end|>", "<end_of_turn>"]);

        // `token_type` not an array.
        let mut md = Metadata::default();
        md.kv.insert(
            "tokenizer.ggml.token_type".into(),
            MetaValue::Str("control".into()),
        );
        let msg = eog_ids(&tok, &md, 3).unwrap_err().to_string();
        assert!(
            msg.contains("tokenizer.ggml.token_type") && msg.contains("not an array"),
            "{msg}"
        );

        // `token_type` containing a non-integer element.
        let mut md = Metadata::default();
        md.kv.insert(
            "tokenizer.ggml.token_type".into(),
            MetaValue::Arr(vec![
                MetaValue::U64(1),
                MetaValue::Str("3".into()),
                MetaValue::U64(3),
            ]),
        );
        let msg = eog_ids(&tok, &md, 3).unwrap_err().to_string();
        assert!(
            msg.contains("tokenizer.ggml.token_type[1]") && msg.contains("not a non-negative"),
            "{msg}"
        );

        // `token_type` containing a negative integer element.
        let mut md = Metadata::default();
        md.kv.insert(
            "tokenizer.ggml.token_type".into(),
            MetaValue::Arr(vec![MetaValue::I64(-1), MetaValue::U64(3)]),
        );
        let msg = eog_ids(&tok, &md, 3).unwrap_err().to_string();
        assert!(
            msg.contains("tokenizer.ggml.token_type[0]") && msg.contains("negative"),
            "{msg}"
        );

        // `eot_token_id` and `eom_token_id`: wrong type, negative, and > u32::MAX.
        for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            let mut md = Metadata::default();
            md.kv.insert(key.into(), MetaValue::Str("1".into()));
            let msg = eog_ids(&tok, &md, 3).unwrap_err().to_string();
            assert!(msg.contains(key) && msg.contains("not a"), "{msg}");

            let mut md = Metadata::default();
            md.kv.insert(key.into(), MetaValue::I64(-2));
            let msg = eog_ids(&tok, &md, 3).unwrap_err().to_string();
            assert!(msg.contains(key) && msg.contains("negative"), "{msg}");

            let over = u64::from(u32::MAX) + 1;
            let mut md = Metadata::default();
            md.kv.insert(key.into(), MetaValue::U64(over));
            let msg = eog_ids(&tok, &md, 3).unwrap_err().to_string();
            assert!(
                msg.contains(key) && msg.contains(&over.to_string()) && msg.contains("u32::MAX"),
                "{msg}"
            );
        }
    }

    /// When `tokenizer.ggml.eos_token_id` is absent, `eos_token_id` falls back by
    /// `tokenizer.ggml.model` instead of hardcoding id 2 (which is an ordinary token in
    /// byte-level BPE vocabularies). An explicit key always wins, and mistyped metadata is
    /// refused.
    #[test]
    fn eos_token_id_defaults_by_tokenizer_model() {
        // Explicit `eos_token_id` wins over the model default.
        let mut md = Metadata::default();
        md.kv
            .insert("tokenizer.ggml.model".into(), MetaValue::Str("gpt2".into()));
        md.kv.insert(
            "tokenizer.ggml.eos_token_id".into(),
            MetaValue::U64(151_645),
        );
        assert_eq!(eos_token_id(&md).unwrap(), Some(151_645));

        // Missing `eos_token_id`: defaults follow `tokenizer.ggml.model`.
        let cases: &[(&str, Option<u32>)] = &[
            ("llama", Some(2)),
            ("plamo2", Some(2)),
            ("plamo3", Some(2)),
            ("gpt2", Some(11)),
            ("hybriddna", Some(11)),
            ("whitespace", Some(11)),
            ("t5", Some(1)),
            ("gemma4", None),
            ("bert", None),
            ("rwkv", None),
            ("no_vocab", None),
            ("none", None),
            ("test", None),
        ];
        for &(model, want) in cases {
            let mut md = Metadata::default();
            md.kv
                .insert("tokenizer.ggml.model".into(), MetaValue::Str(model.into()));
            assert_eq!(eos_token_id(&md).unwrap(), want, "model={model}");
        }

        // Absent `tokenizer.ggml.model` as well: no guessed EOS.
        assert_eq!(eos_token_id(&Metadata::default()).unwrap(), None);

        // Mistyped `eos_token_id` or `model` is refused naming the key.
        let mut bad_eos = Metadata::default();
        bad_eos.kv.insert(
            "tokenizer.ggml.eos_token_id".into(),
            MetaValue::Str("2".into()),
        );
        let msg = eos_token_id(&bad_eos).unwrap_err().to_string();
        assert!(msg.contains("tokenizer.ggml.eos_token_id"), "{msg}");

        let mut bad_model = Metadata::default();
        bad_model
            .kv
            .insert("tokenizer.ggml.model".into(), MetaValue::U64(1));
        let msg = eos_token_id(&bad_model).unwrap_err().to_string();
        assert!(msg.contains("tokenizer.ggml.model"), "{msg}");
    }

    /// Kimi-K2 / Kimi-K2.5 vocabularies stop on `[EOS]`, `[EOT]`, and `<|im_end|>`, while
    /// role/header markers (`<|im_system|>`, `<|im_user|>`, `<|im_assistant|>`, `<|im_middle|>`)
    /// and `[PAD]` are not added by `add_chat_eos`. Matches `llama_vocab::impl::load` (`llama-vocab.cpp`).
    #[test]
    fn kimi_k2_eog_markers_stop_without_matching_turn_headers() {
        let tok = vocab(&[
            "a",
            "[PAD]",
            "[EOS]",
            "[EOT]",
            "<|im_end|>",
            "<|im_system|>",
            "<|im_user|>",
            "<|im_assistant|>",
            "<|im_middle|>",
        ]);
        let mut md = typed(9, &[1, 2, 3, 4, 5, 6, 7, 8]);
        md.kv
            .insert("tokenizer.ggml.eos_token_id".into(), MetaValue::U64(2));
        md.kv.insert(
            "tokenizer.ggml.pre".into(),
            MetaValue::Str("kimi-k2".into()),
        );

        assert_eq!(sorted(eog_ids(&tok, &md, 9).unwrap()), [2, 3, 4]);

        let mut cfg = crate::Config {
            deepseek2: true,
            vocab: 9,
            eos_ids: vec![eos_token_id(&md).unwrap().unwrap()],
            ..Default::default()
        };
        add_chat_eos(&mut cfg, &tok, &md).unwrap();
        assert_eq!(sorted(cfg.eos_ids), [2, 3, 4]);
    }

    /// Gemma 4 GGUFs (`gemma-4-E2B-it`, `gemma-4-12b-it`) declare `<turn|>` as `eos_token_id`
    /// and leave `<eos>` (id 1) typed NORMAL (1) in `tokenizer.ggml.token_type`. Like
    /// `llama_vocab::impl::load`, `eog_ids` and `add_chat_eos` still include `<eos>` while
    /// leaving Gemma 4's normal `</s>` out of the stop set.
    #[test]
    fn gemma4_normal_typed_eos_is_still_an_eog_stop() {
        let tok = vocab(&[
            "<pad>",
            "<eos>",
            "<bos>",
            "<|tool_response>",
            "<turn|>",
            "</s>",
        ]);
        let mut md = typed(6, &[0, 2, 4]);
        // `<|tool_response>` is USER_DEFINED (4) in Gemma 4 GGUFs; `<eos>` (1) and `</s>` (5)
        // are NORMAL (1).
        if let Some(MetaValue::Arr(types)) = md.kv.get_mut("tokenizer.ggml.token_type") {
            types[3] = MetaValue::U64(4);
        }
        md.kv.insert(
            "tokenizer.ggml.model".into(),
            MetaValue::Str("gemma4".into()),
        );
        md.kv
            .insert("tokenizer.ggml.eos_token_id".into(), MetaValue::U64(4));

        assert_eq!(sorted(eog_ids(&tok, &md, 6).unwrap()), [1, 3, 4]);

        let mut cfg = crate::Config {
            gemma4: true,
            vocab: 6,
            eos_ids: vec![eos_token_id(&md).unwrap().unwrap()],
            ..Default::default()
        };
        add_chat_eos(&mut cfg, &tok, &md).unwrap();
        assert_eq!(sorted(cfg.eos_ids), [1, 3, 4]);
    }

    /// MiniMax M2 vocabularies stop on `[e~[` (`llama-vocab.cpp`, `MiniMax-M2.jinja`), while
    /// turn/role prefixes (`]~!b[`, `]~b]system`, `]~b]user`, `]~b]ai`, `]~b]tool`) are not EOG
    /// markers.
    #[test]
    fn minimax_m2_eog_markers_stop_without_matching_turn_headers() {
        let tok = vocab(&[
            "a",
            "[e~[",
            "]~!b[",
            "]~b]system",
            "]~b]user",
            "]~b]ai",
            "]~b]tool",
        ]);
        let mut md = typed(7, &[1, 2, 3, 4, 5, 6]);
        md.kv
            .insert("tokenizer.ggml.eos_token_id".into(), MetaValue::U64(1));
        md.kv.insert(
            "tokenizer.ggml.pre".into(),
            MetaValue::Str("minimax-m2".into()),
        );

        assert_eq!(eog_ids(&tok, &md, 7).unwrap(), [1]);

        let mut cfg = crate::Config {
            minimax_m2: true,
            vocab: 7,
            eos_ids: vec![eos_token_id(&md).unwrap().unwrap()],
            ..Default::default()
        };
        add_chat_eos(&mut cfg, &tok, &md).unwrap();
        assert_eq!(cfg.eos_ids, [1]);
    }

    /// Hunyuan-MoE (`<|eos|>` as `eos_token_id`) and Hunyuan-Dense (`<｜hy_place▁holder▁no▁2｜>` as
    /// `eos_token_id` + `eot_token_id`) stop on their declared EOG markers without adding turn
    /// wrappers (`<|extra_0|>`, `<|extra_4|>`, `<|startoftext|>`, `<｜hy_User｜>`,
    /// `<｜hy_Assistant｜>`, `<｜hy_place▁holder▁no▁3｜>`), matching `llama-vocab.cpp`.
    #[test]
    fn hunyuan_eog_markers_follow_declared_eos_and_eot_without_matching_turn_tags() {
        // Hunyuan-MoE: `<|eos|>` declared as `eos_token_id`.
        let tok_moe = vocab(&[
            "a",
            "<|startoftext|>",
            "<|eos|>",
            "<|extra_0|>",
            "<|extra_4|>",
        ]);
        let mut md_moe = typed(5, &[1, 2, 3, 4]);
        md_moe
            .kv
            .insert("tokenizer.ggml.eos_token_id".into(), MetaValue::U64(2));
        md_moe.kv.insert(
            "tokenizer.ggml.pre".into(),
            MetaValue::Str("hunyuan".into()),
        );
        assert!(eog_ids(&tok_moe, &md_moe, 5).unwrap().is_empty());
        let mut cfg_moe = crate::Config {
            hunyuan_moe: true,
            vocab: 5,
            eos: eos_token_id(&md_moe).unwrap(),
            eos_ids: vec![eos_token_id(&md_moe).unwrap().unwrap()],
            ..Default::default()
        };
        add_chat_eos(&mut cfg_moe, &tok_moe, &md_moe).unwrap();
        assert_eq!(cfg_moe.eos_ids, [2]);
        assert!(cfg_moe.is_eos(2) && !cfg_moe.is_eos(3) && !cfg_moe.is_eos(4));

        // Hunyuan-Dense: `eod_token_id` + `eot_token_id` declared in metadata.
        let tok_dense = vocab(&[
            "a",
            "<｜hy_User｜>",
            "<｜hy_Assistant｜>",
            "<｜hy_place▁holder▁no▁2｜>",
            "<｜hy_place▁holder▁no▁3｜>",
            "<｜hy_eot｜>",
        ]);
        let mut md_dense = typed(6, &[1, 2, 3, 4, 5]);
        md_dense
            .kv
            .insert("tokenizer.ggml.eos_token_id".into(), MetaValue::U64(3));
        md_dense
            .kv
            .insert("tokenizer.ggml.eot_token_id".into(), MetaValue::U64(5));
        md_dense.kv.insert(
            "tokenizer.ggml.pre".into(),
            MetaValue::Str("hunyuan-dense".into()),
        );
        assert_eq!(eog_ids(&tok_dense, &md_dense, 6).unwrap(), [5]);
        let mut cfg_dense = crate::Config {
            hunyuan_dense: true,
            vocab: 6,
            eos: eos_token_id(&md_dense).unwrap(),
            eos_ids: vec![eos_token_id(&md_dense).unwrap().unwrap()],
            ..Default::default()
        };
        add_chat_eos(&mut cfg_dense, &tok_dense, &md_dense).unwrap();
        assert_eq!(sorted(cfg_dense.eos_ids.clone()), [3, 5]);
        assert!(
            cfg_dense.is_eos(3)
                && cfg_dense.is_eos(5)
                && !cfg_dense.is_eos(1)
                && !cfg_dense.is_eos(2)
                && !cfg_dense.is_eos(4)
        );
    }
}
