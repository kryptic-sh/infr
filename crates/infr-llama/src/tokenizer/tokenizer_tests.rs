use super::*;
use crate::sampling::{Sampler, sample_logits};

/// The chunk boundaries a DeepSeek pre-tokenizer sequence yields, as slices of the ORIGINAL
/// text. [`build_multi_split_seq`] ends the sequence with `ByteLevel`, which rewrites each
/// chunk's CONTENT (a space becomes `\u{0120}`, every non-ASCII byte a printable stand-in),
/// so this reads the original-referential offsets instead of the chunk strings. Those offsets
/// are the boundaries the BPE then merges within, and they are exactly what a wrong character
/// class moves — which is the thing under test.
fn pre_chunks(patterns: &[&str], text: &str) -> Vec<String> {
    use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};
    let seq = build_multi_split_seq(patterns).expect("pattern list must compile");
    let mut pre = PreTokenizedString::from(text);
    seq.pre_tokenize(&mut pre).expect("pre-tokenize");
    pre.get_splits(OffsetReferential::Original, OffsetType::Byte)
        .into_iter()
        .map(|(_, (start, end), _)| text[start..end].to_string())
        .collect()
}

/// The three DeepSeek pre-tokenizer regex lists, pinned by the chunk boundaries they produce.
///
/// These constants are transcribed from llama.cpp's `src/llama-vocab.cpp`, and a wrong character
/// inside a class does not fail to compile, does not error and does not crash — it silently moves a
/// chunk boundary, which silently changes token ids, which silently changes the model's output. The
/// `deepseek-llm` table below has rows that go red under each of these two slips:
///
/// * The Hebrew rows catch `DEEPSEEK_LLM_PRE_RES[2]` opening its quote range with `\u{0027}`
///   instead of `\u{2018}`. That runs the class from U+0027 to U+201F — most of the BMP,
///   including Hebrew, Arabic, Devanagari and the ASCII digits — so split #3 swallowed the
///   Hebrew word together with the full stop after it. Nothing after split #3 matches Hebrew,
///   so no later split puts that boundary back.
/// * The `\u{2139}\u{213A}\u{213F}` row catches `DEEPSEEK_LLM_PRE_RES[1]` having
///   `\u{2139}-\u{213F}` where the reference has `\u{2139}\u{213C}-\u{213F}`.
///   The two extra letters made split #2 run all three characters together as one word.
///
/// The `"a \u{00A0}. b"` row is the one that was shown to move real TOKEN IDS, not just
/// boundaries: with the broken class, `\u{00A0}` (NO-BREAK SPACE, and NBSP before punctuation
/// is ordinary French typography and ordinary scraped HTML) is pulled into split #3 together
/// with the space before it and the full stop after it. On the V2-Lite vocab that turns
/// llama.cpp's `[64, 207, 1202, 13, 270]` into `[64, 30683, 13, 270]`. The Hebrew and
/// letterlike rows above move boundaries but happen NOT to move ids on that vocab, because it
/// has no merge spanning the boundary they lose — so they guard the pre-tokenizer, while this
/// row also guards the observable end of it.
///
/// `deepseek-coder` and `deepseek-v3` were byte-identical to the reference when this was
/// written (verified codepoint by codepoint against `llama-vocab.cpp`); their tables are here
/// so the next slip lands on a red test rather than on a user. The differences between the
/// three tables are real behaviour, not noise: `deepseek-coder` splits digits one at a time
/// (`\p{N}`, no `+`) and matches Hebrew through `\p{L}`, while `deepseek-v3` keeps
/// `(x` together because its final pattern binds an opening delimiter to the letters after it.
#[test]
fn deepseek_pre_split_boundaries_match_the_reference_lists() {
    fn check(name: &str, patterns: &[&str], cases: &[(&str, &[&str])]) {
        for (text, want) in cases {
            let got = pre_chunks(patterns, text);
            assert_eq!(
                got, *want,
                "{name} chunk boundaries moved for {text:?}\n  got  {got:?}\n  want {want:?}"
            );
        }
    }

    check(
        "deepseek-llm",
        DEEPSEEK_LLM_PRE_RES.as_slice(),
        &[
            ("a \u{00A0}. b", &["a", " ", "\u{00A0}.", " b"]),
            ("שלום.", &["שלום", "."]),
            ("עברית 42 test.", &["עברית ", "42", " test", "."]),
            ("ℹ℺ℿ", &["ℹ", "℺", "ℿ"]),
            ("3.14", &["3", ".", "14"]),
            (
                "50% off, 2 items?",
                &["50", "%", " off", ",", " ", "2", " items", "?"],
            ),
            ("中文 汉字。", &["中文", " ", "汉字", "。"]),
            (
                "def f(x): return x*2\n",
                &["def", " f", "(", "x", "):", " return", " x", "*", "2", "\n"],
            ),
        ],
    );
    check(
        "deepseek-coder",
        DEEPSEEK_CODER_PRE_RES.as_slice(),
        &[
            ("a \u{00A0}. b", &["a", " ", "\u{00A0}.", " b"]),
            ("שלום.", &["שלום", "."]),
            ("עברית 42 test.", &["עברית", " ", "4", "2", " test", "."]),
            ("ℹ℺ℿ", &["ℹ", "℺", "ℿ"]),
            ("3.14", &["3", ".", "1", "4"]),
            (
                "50% off, 2 items?",
                &["5", "0", "%", " off", ",", " ", "2", " items", "?"],
            ),
            ("中文 汉字。", &["中文", " ", "汉字", "。"]),
            (
                "def f(x): return x*2\n",
                &["def", " f", "(", "x", "):", " return", " x", "*", "2", "\n"],
            ),
        ],
    );
    check(
        "deepseek-v3",
        DEEPSEEK_V3_PRE_RES.as_slice(),
        &[
            ("a \u{00A0}. b", &["a", " ", "\u{00A0}", ".", " b"]),
            ("שלום.", &["שלום", "."]),
            ("עברית 42 test.", &["עברית", " ", "42", " test", "."]),
            ("ℹ℺ℿ", &["ℹ", "℺", "ℿ"]),
            ("3.14", &["3", ".", "14"]),
            (
                "50% off, 2 items?",
                &["50", "%", " off", ",", " ", "2", " items", "?"],
            ),
            ("中文 汉字。", &["中文", " ", "汉字", "。"]),
            (
                "def f(x): return x*2\n",
                &["def", " f", "(x", "):", " return", " x", "*", "2", "\n"],
            ),
        ],
    );
}

/// The SPM merge ranking, pinned in both halves and made NaN-proof.
///
/// Two things are asserted, and they pull in opposite directions:
///
/// 1. The ORDER must not move. Score descending, `(id_l, id_r)` ascending on ties — that is
///    HF `SpmConverter`'s ranking, and every llama/gemma3 GGUF (no `tokenizer.ggml.merges`)
///    tokenizes through it. A flip here is a silent re-tokenization of every prompt.
/// 2. A NaN score must not panic the sort. `partial_cmp().unwrap_or(Equal)` is non-transitive
///    in the presence of NaN, and `sort_by` detects that and panics with "user-provided comparison
///    function does not correctly implement a total order", so one corrupt entry in
///    `tokenizer.ggml.scores` would abort model load. The full sort below is the actual regression
///    test: it is exactly the call site's `sort_by`, and it panics under that comparator.
#[test]
fn spm_merge_order_is_a_total_order_and_keeps_its_direction() {
    use std::cmp::Ordering::{Greater, Less};
    // Higher score sorts FIRST (earlier merge), regardless of ids.
    assert_eq!(spm_merge_order((-1.0, 9, 9), (-2.0, 0, 0)), Less);
    assert_eq!(spm_merge_order((-2.0, 0, 0), (-1.0, 9, 9)), Greater);
    // Equal scores: lower (id_l, id_r) sorts first, id_l dominating id_r.
    assert_eq!(spm_merge_order((-1.0, 3, 7), (-1.0, 4, 0)), Less);
    assert_eq!(spm_merge_order((-1.0, 3, 7), (-1.0, 3, 8)), Less);
    assert_eq!(
        spm_merge_order((-1.0, 3, 7), (-1.0, 3, 7)),
        std::cmp::Ordering::Equal
    );

    // A candidate list with NaN scores sprinkled through it. Two properties of this data are
    // deliberate and BOTH are needed to reproduce the panic:
    //
    //   * scores are not monotone in `(id_l, id_r)` — a real candidate list isn't either, since
    //     a candidate carries the MERGED piece's score alongside the two SPLIT pieces' ids. On
    //     monotone data that comparator's id tiebreak happens to agree with the scores and
    //     no cycle forms, so the sort completes and the bug hides.
    //   * enough elements that the sort actually runs its merge (n >= ~32); the insertion sort
    //     used for tiny slices does not detect the violation.
    //
    // Under `partial_cmp().unwrap_or(Equal)` a NaN ties with every finite score, the id tiebreak
    // then decides those pairs, and `NaN > y`, `y > z`, `z > NaN` becomes reachable — a cycle.
    // `sort_by` detects it and panics. Verified: this exact shape panics with that comparator at
    // every n >= 32.
    let n = 128u32;
    let mut cand: Vec<(f64, u32, u32)> = (0..n)
        .map(|i| {
            let score = if i % 16 == 7 {
                f64::NAN
            } else {
                -(((i as f64) * 7.0) % 31.0)
            };
            (score, i, n - i)
        })
        .collect();
    cand.sort_by(|a, b| spm_merge_order(*a, *b));
    // Nothing dropped, and the finite entries keep their descending-score order among
    // themselves (NaN sorts to one end and does not interleave).
    assert_eq!(cand.len(), n as usize, "no candidate may be dropped");
    let finite: Vec<f64> = cand.iter().map(|c| c.0).filter(|s| !s.is_nan()).collect();
    assert!(
        finite.windows(2).all(|w| w[0] >= w[1]),
        "finite scores must stay descending: {finite:?}"
    );
}

/// Tokenizer metadata for a synthetic vocabulary: `model`, `tokens`, and whatever else `extra`
/// adds — enough for [`tokenizer_from_metadata`] without a GGUF file.
fn vocab_md(model: &str, tokens: &[&str], extra: Vec<(&str, MetaValue)>) -> Metadata {
    let mut md = Metadata::default();
    md.kv
        .insert("tokenizer.ggml.model".into(), MetaValue::Str(model.into()));
    md.kv
        .insert("tokenizer.ggml.tokens".into(), str_arr(tokens));
    for (k, v) in extra {
        md.kv.insert(k.into(), v);
    }
    md
}

fn str_arr(v: &[&str]) -> MetaValue {
    MetaValue::Arr(v.iter().map(|t| MetaValue::Str(t.to_string())).collect())
}

/// A run of spaces reaches the vocabulary's whitespace-run pieces, as llama.cpp's SPM tokenizer
/// (`llm_tokenizer_spm_session::tokenize`, run over the whole escaped text) and its gemma4 BPE
/// path both do. With Metaspace's `split` on, every `▁` became its own pre-token first, so
/// `▁▁▁▁` could never be produced and indented text got one id per space. Checked against
/// llama.cpp's `ggml-vocab-gemma-4.gguf` / `ggml-vocab-llama-spm.gguf` fixtures, whose
/// multi-space rows went from mismatching to matching with this change.
#[test]
fn spm_space_runs_reach_multi_space_pieces() {
    let tokens = ["<unk>", "▁", "▁▁", "▁▁▁▁", "a"];
    // llama/gemma3 rebuild their merges from the scores; gemma4 ships them.
    // The prefix is off so the input's own spaces are the whole run.
    let scored = vocab_md(
        "llama",
        &tokens,
        vec![
            (
                "tokenizer.ggml.scores",
                MetaValue::Arr([0.0, -1.0, -2.0, -3.0, -1.0].map(MetaValue::F64).to_vec()),
            ),
            ("tokenizer.ggml.add_space_prefix", MetaValue::Bool(false)),
        ],
    );
    let merged = vocab_md(
        "gemma4",
        &tokens,
        vec![("tokenizer.ggml.merges", str_arr(&["▁ ▁", "▁▁ ▁▁"]))],
    );
    for md in [scored, merged] {
        let tok = tokenizer_from_metadata(&md).expect("synthetic SPM vocab");
        let ids = tok.encode("    a", false).unwrap().get_ids().to_vec();
        assert_eq!(ids, [3, 4], "{:?}", md.str("tokenizer.ggml.model"));
    }
}

/// `add_space_prefix` as `llama_vocab::impl::load` and `tokenize` apply it: an SPM vocab
/// without the key gets the prefix, before every stretch of text that starts the input or
/// follows a special, unknown or user-defined token, even one already starting with a space.
/// Decoding maps every `▁` to a space and strips none, as llama.cpp's server builds a reply
/// from `token_to_piece`. An explicit false (gemma3) and gemma4's absent key mean no prefix.
#[test]
fn spm_space_prefix_follows_the_reference() {
    // 0 <unk> (UNKNOWN), 1 <s> (CONTROL), 2 ▁, 3 a, 4 ▁a, 5 b, 6 ▁b, 7 !, 8 <x> (USER_DEFINED)
    let tokens = ["<unk>", "<s>", "▁", "a", "▁a", "b", "▁b", "!", "<x>"];
    let types = [2, 3, 1, 1, 1, 1, 1, 1, 4];
    let md = |model: &str, prefix: Option<bool>| {
        let mut extra = vec![
            (
                "tokenizer.ggml.scores",
                MetaValue::Arr(tokens.iter().map(|_| MetaValue::F64(0.0)).collect()),
            ),
            (
                "tokenizer.ggml.token_type",
                MetaValue::Arr(types.map(MetaValue::U64).to_vec()),
            ),
        ];
        if let Some(p) = prefix {
            extra.push(("tokenizer.ggml.add_space_prefix", MetaValue::Bool(p)));
        }
        tokenizer_from_metadata(&vocab_md(model, &tokens, extra)).expect("synthetic SPM")
    };
    let ids = |tok: &Tokenizer, text: &str| tok.encode(text, false).unwrap().get_ids().to_vec();

    for tok in [md("llama", None), md("llama", Some(true))] {
        assert_eq!(ids(&tok, "a b!"), [4, 6, 7]);
        assert_eq!(ids(&tok, " a"), [2, 4]);
        assert_eq!(ids(&tok, "a<s>b"), [4, 1, 6]);
        assert_eq!(ids(&tok, "<s>a<x>b"), [1, 4, 8, 6]);
        assert_eq!(ids(&tok, "a<unk>b"), [4, 0, 6]);
        assert_eq!(tok.decode(&[4, 6, 7], true).unwrap(), " a b!");
        for text in ["a b!", " a", "  b"] {
            assert_eq!(
                tok.decode(&ids(&tok, text), true).unwrap(),
                format!(" {text}")
            );
        }
    }
    for tok in [md("llama", Some(false)), md("gemma4", None)] {
        assert_eq!(ids(&tok, " a b"), [4, 6]);
        assert_eq!(tok.decode(&[4, 6, 7], true).unwrap(), " a b!");
    }
}

/// `tokenizer.ggml.metaspace.prepend_scheme = "first"` as `llama_vocab::impl::tokenize` applies
/// it: a `▁` goes only before raw text at the very start of the input, and not when that text
/// already starts with one. The SPM arm (`llama`) still needs `add_space_prefix`; the BPE arm
/// (`gemma4`) prefixes whatever `add_space_prefix` says. An absent key keeps the prefix before
/// every stretch.
#[test]
fn spm_prepend_scheme_first_follows_the_reference() {
    // 0 <unk>, 1 <s>, 2 [INST], 3 [/INST], 4 ▁, 5 a, 6 ▁a, 7 <x> (USER_DEFINED)
    let tokens = ["<unk>", "<s>", "[INST]", "[/INST]", "▁", "a", "▁a", "<x>"];
    let types = [2, 3, 3, 3, 1, 1, 1, 4];
    let md = |model: &str, scheme: Option<&str>, prefix: Option<bool>| {
        let mut extra = vec![
            (
                "tokenizer.ggml.token_type",
                MetaValue::Arr(types.map(MetaValue::U64).to_vec()),
            ),
            ("tokenizer.ggml.merges", str_arr(&["▁ a"])),
        ];
        if let Some(s) = scheme {
            extra.push((
                "tokenizer.ggml.metaspace.prepend_scheme",
                MetaValue::Str(s.into()),
            ));
        }
        if let Some(p) = prefix {
            extra.push(("tokenizer.ggml.add_space_prefix", MetaValue::Bool(p)));
        }
        tokenizer_from_metadata(&vocab_md(model, &tokens, extra)).expect("synthetic SPM")
    };
    let ids = |tok: &Tokenizer, text: &str| tok.encode(text, false).unwrap().get_ids().to_vec();

    // llama with `first` and the prefix on (the absent key defaults to on). Only the start of
    // the input is prefixed: not text after a special or user-defined token (`"<s>a"`,
    // `"a<x>a"`), and not text that already starts with a space (`" a"`). `"a"` and the decode
    // are the ordinary start-of-input prefix and the `Replace` decoder, which `first` leaves
    // alone.
    for tok in [
        md("llama", Some("first"), None),
        md("llama", Some("first"), Some(true)),
    ] {
        assert_eq!(ids(&tok, " a"), [6]);
        assert_eq!(ids(&tok, "<s>[INST] a [/INST]"), [1, 2, 6, 4, 3]);
        assert_eq!(ids(&tok, "a<x>a"), [6, 7, 5]);
        assert_eq!(ids(&tok, "a"), [6]);
        assert_eq!(ids(&tok, "<s>a"), [1, 5]);
        assert_eq!(tok.decode(&[6, 6], true).unwrap(), " a a");
    }
    // llama with the prefix off prefixes nothing, `first` or not: `add_space_prefix` false
    // selects `PrependScheme::Never`, which the same input gets with the key absent.
    let tok = md("llama", Some("first"), Some(false));
    assert_eq!(ids(&tok, "a"), [5]);
    assert_eq!(ids(&tok, " a"), [6]);
    // gemma4 prefixes the front raw text whatever `add_space_prefix` says, but not text that
    // already starts with a space, and not text after a special or user-defined token. `" a"`
    // keeps a single `▁` (with the prefix true the `Prepend` normalizer would double it);
    // `"a"` with the prefix true gets its `▁` from `PrependScheme::First` as the normalizer
    // gave it before; `"<s>a"` has no raw text at the front, so nothing is prefixed.
    for prefix in [None, Some(false), Some(true)] {
        let tok = md("gemma4", Some("first"), prefix);
        assert_eq!(ids(&tok, "a"), [6], "prefix {prefix:?}");
        assert_eq!(ids(&tok, " a"), [6], "prefix {prefix:?}");
        assert_eq!(ids(&tok, "a<x>a"), [6, 7, 5], "prefix {prefix:?}");
        assert_eq!(ids(&tok, "<s>a"), [1, 5], "prefix {prefix:?}");
    }
    // No key, `never`, `always` and an unknown value take the `Prepend` normalizer path, which
    // prefixes every stretch, even one already starting with a space.
    for scheme in [None, Some("never"), Some("always"), Some("bogus")] {
        let tok = md("llama", scheme, None);
        assert_eq!(ids(&tok, " a"), [4, 6], "{scheme:?}");
        assert_eq!(
            ids(&tok, "<s>[INST] a [/INST]"),
            [1, 2, 4, 6, 4, 3],
            "{scheme:?}"
        );
        assert_eq!(ids(&tok, "a<x>a"), [6, 7, 6], "{scheme:?}");
        assert_eq!(tok.decode(&[6, 6], true).unwrap(), " a a", "{scheme:?}");
    }
    assert_eq!(ids(&md("gemma4", None, None), "a"), [5]);
}

/// The grammar engine learns each token's bytes from the decoder chain. An SPM piece must reach
/// it with `▁` as a space, or a constrained (forced tool-call) JSON reply could never contain
/// one; with the prefix on and off alike.
#[test]
fn spm_tokens_reach_the_grammar_engine_with_spaces() {
    let tokens = ["<unk>", "<s>", "▁", "a", "▁a"];
    for prefix in [None, Some(false)] {
        let mut extra = vec![
            (
                "tokenizer.ggml.scores",
                MetaValue::Arr(tokens.iter().map(|_| MetaValue::F64(0.0)).collect()),
            ),
            (
                "tokenizer.ggml.token_type",
                MetaValue::Arr([2, 3, 1, 1, 1].map(MetaValue::U64).to_vec()),
            ),
        ];
        if let Some(p) = prefix {
            extra.push(("tokenizer.ggml.add_space_prefix", MetaValue::Bool(p)));
        }
        let tok = tokenizer_from_metadata(&vocab_md("llama", &tokens, extra)).unwrap();
        let env = crate::grammar::build_tok_env(&tok, tokens.len(), &[1]).expect("tok env");
        assert_eq!(env.tok_trie().token(4), b" a", "prefix {prefix:?}");
        assert_eq!(env.tok_trie().token(2), b" ", "prefix {prefix:?}");
    }
}

/// llama.cpp's per-model whitespace stripping around special tokens: under a `general.name`
/// naming Phi-3, whitespace after every special token but `<s>` (and `<unk>`,
/// `<|endoftext|>`) is dropped before the next stretch is prefixed; any other name keeps it.
/// Under `tokenizer.ggml.pre` jina-v2-* or a `general.name` naming modern-bert, whitespace
/// before `<mask>` / `[MASK]` is dropped.
#[test]
fn special_token_whitespace_strips_like_the_reference() {
    // 0 <unk>, 1 <s>, 2 ▁, 3 a, 4 ▁a, 5 <|user|>, 6 <|end|>
    let tokens = ["<unk>", "<s>", "▁", "a", "▁a", "<|user|>", "<|end|>"];
    let tok = |name: &str| {
        tokenizer_from_metadata(&vocab_md(
            "llama",
            &tokens,
            vec![
                (
                    "tokenizer.ggml.scores",
                    MetaValue::Arr(tokens.iter().map(|_| MetaValue::F64(0.0)).collect()),
                ),
                (
                    "tokenizer.ggml.token_type",
                    MetaValue::Arr([2, 3, 1, 1, 1, 3, 3].map(MetaValue::U64).to_vec()),
                ),
                ("general.name", MetaValue::Str(name.into())),
            ],
        ))
        .expect("synthetic SPM")
    };
    let ids = |tok: &Tokenizer, text: &str| tok.encode(text, false).unwrap().get_ids().to_vec();
    let phi = tok("Phi3");
    assert_eq!(ids(&phi, "<|user|>\n a<|end|> \n"), [5, 4, 6]);
    assert_eq!(ids(&phi, "<s> a"), [1, 2, 4]);
    let other = tok("llama-spm");
    assert_eq!(ids(&other, "<s> a"), [1, 2, 4]);
    assert_eq!(ids(&other, "<|user|> a"), [5, 2, 4]);

    let mask = |pre: &str, name: &str, mask: &str| {
        let md = vocab_md(
            "gpt2",
            &["a", "\u{0120}", mask],
            vec![
                ("tokenizer.ggml.merges", str_arr(&[])),
                ("tokenizer.ggml.pre", MetaValue::Str(pre.into())),
                ("general.name", MetaValue::Str(name.into())),
                (
                    "tokenizer.ggml.token_type",
                    MetaValue::Arr([1, 1, 3].map(MetaValue::U64).to_vec()),
                ),
            ],
        );
        let tok = tokenizer_from_metadata(&md).expect("synthetic BPE vocab");
        tok.encode(format!("a {mask}"), false)
            .unwrap()
            .get_ids()
            .to_vec()
    };
    assert_eq!(mask("jina-v2-es", "x", "<mask>"), [0, 2]);
    assert_eq!(mask("gpt-2", "modern-bert-base", "[MASK]"), [0, 2]);
    assert_eq!(mask("gpt-2", "x", "[MASK]"), [0, 1, 2]);
}

/// The pre-split chunks `pre` produces for `text` on a byte-level BPE vocabulary, as slices of
/// the original text (see [`pre_chunks`] for why offsets rather than the chunk strings).
fn bpe_pre_chunks(pre: &str, text: &str) -> Vec<String> {
    use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};
    let md = vocab_md(
        "gpt2",
        &["a"],
        vec![
            ("tokenizer.ggml.merges", str_arr(&[])),
            ("tokenizer.ggml.pre", MetaValue::Str(pre.into())),
        ],
    );
    let tok = tokenizer_from_metadata(&md).expect("synthetic BPE vocab");
    let mut s = PreTokenizedString::from(text);
    tok.get_pre_tokenizer()
        .expect("a pre-tokenizer")
        .pre_tokenize(&mut s)
        .expect("pre-tokenize");
    s.get_splits(OffsetReferential::Original, OffsetType::Byte)
        .into_iter()
        .map(|(_, (a, b), _)| text[a..b].to_string())
        .collect()
}

/// `llama-bpe` (Llama-3) and `qwen35` get llama.cpp's own regexes (`llm_tokenizer_bpe`'s `LLAMA3`
/// and `QWEN35` arms), not the GPT-2 one: Llama-3 groups digits in threes, Qwen3.5 keeps a
/// combining mark inside its letter run. Against llama.cpp's `ggml-vocab-llama-bpe.gguf` and
/// `ggml-vocab-qwen35.gguf` fixtures no row mismatches. `gpt-2` is the control: it IS the GPT-2
/// regex.
#[test]
fn mapped_pre_types_split_like_the_reference() {
    assert_eq!(bpe_pre_chunks("llama-bpe", "3333 x"), ["333", "3", " x"]);
    assert_eq!(bpe_pre_chunks("qwen35", "e\u{301}x"), ["e\u{301}x"]);
    assert_eq!(bpe_pre_chunks("gpt-2", "3333 x"), ["3333", " x"]);
    // The pre-types that share one of those regexes in llama.cpp's table.
    for pre in ["dbrx", "smaug-bpe", "glm4", "glm5", "chatglm-bpe"] {
        assert_eq!(bpe_pre_chunks(pre, "3333 x"), ["333", "3", " x"], "{pre}");
    }
    for pre in ["stablelm2", "hunyuan", "solar-open"] {
        assert_eq!(bpe_pre_chunks(pre, "33 x"), ["3", "3", " x"], "{pre}");
    }
    assert_eq!(bpe_pre_chunks("minimax-m2", "3333 x"), ["333", "3", " x"]);
}

/// A sidecar that spells the GGUF's vocabulary passes the check; one from another model is
/// caught, by the ids it spells differently.
#[test]
fn a_foreign_sidecar_is_detected() {
    let tokens: Vec<String> = (0..300).map(|i| format!("t{i}")).collect();
    let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let md = vocab_md("gpt2", &refs, vec![]);
    let sidecar = |names: &[String]| {
        let v = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i as u32))
            .collect();
        Tokenizer::new(BPE::builder().vocab_and_merges(v, vec![]).build().unwrap())
    };
    let (checked, bad) = sidecar_mismatches(&md, &sidecar(&tokens));
    assert!(checked > 1, "nothing was compared");
    assert!(
        bad.is_empty(),
        "the model's own vocabulary flagged: {bad:?}"
    );

    let foreign: Vec<String> = (0..300).map(|i| format!("u{i}")).collect();
    let (checked, bad) = sidecar_mismatches(&md, &sidecar(&foreign));
    assert_eq!(bad.len(), checked, "every sampled id differs");
    assert_eq!(bad[0], (0, "t0".to_string(), "u0".to_string()));

    // A vocabulary smaller than the sample compares each id once — its last one included.
    let md = vocab_md("gpt2", &refs[..10], vec![]);
    assert_eq!(sidecar_mismatches(&md, &sidecar(&tokens[..10])).0, 10);
}

/// A sidecar from another model is not used when the GGUF's embedded tokenizer can be built. One
/// that spells the GGUF's vocabulary is kept, and so is one that cannot be compared at all or
/// that disagrees where there is no embedded tokenizer to use instead.
#[test]
fn a_foreign_sidecar_falls_back_to_the_embedded_tokenizer() {
    let named =
        |prefix: &str| -> Vec<String> { (0..300).map(|i| format!("{prefix}{i}")).collect() };
    let sidecar = |names: &[String]| {
        let v = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i as u32))
            .collect();
        Tokenizer::new(BPE::builder().vocab_and_merges(v, vec![]).build().unwrap())
    };
    let own = named("t");
    let refs: Vec<&str> = own.iter().map(String::as_str).collect();
    let md = vocab_md(
        "gpt2",
        &refs,
        vec![("tokenizer.ggml.merges", MetaValue::Arr(vec![]))],
    );
    let path = std::path::Path::new("tokenizer.json");

    let chosen = choose_tokenizer(&md, sidecar(&named("u")), path).unwrap();
    assert_eq!(
        chosen.id_to_token(0).as_deref(),
        Some("t0"),
        "foreign sidecar used"
    );

    // One more token than the GGUF lists, past every sampled id: only the sidecar has it.
    let mut longer = own.clone();
    longer.push("extra".into());
    let chosen = choose_tokenizer(&md, sidecar(&longer), path).unwrap();
    assert_eq!(
        chosen.get_vocab_size(true),
        301,
        "matching sidecar replaced"
    );

    // No token list in the GGUF: nothing to compare with and nothing to fall back to.
    let mut bare = Metadata::default();
    bare.kv
        .insert("tokenizer.ggml.model".into(), MetaValue::Str("rwkv".into()));
    let chosen = choose_tokenizer(&bare, sidecar(&named("u")), path).unwrap();
    assert_eq!(
        chosen.id_to_token(0).as_deref(),
        Some("u0"),
        "unverifiable sidecar not kept"
    );

    // A mismatch where the embedded tokenizer cannot be built (wpm) keeps the sidecar: it is
    // the only way to run that model.
    let unsupported = vocab_md("wpm", &refs, vec![]);
    let chosen = choose_tokenizer(&unsupported, sidecar(&named("u")), path).unwrap();
    assert_eq!(
        chosen.id_to_token(0).as_deref(),
        Some("u0"),
        "sidecar dropped with no embedded tokenizer to use"
    );
}

/// A sidecar that would be used, checked or not, is refused at load when its decoder cannot be
/// streamed as it reads. Removing it is offered only where the GGUF's own tokenizer can be built.
#[test]
fn a_sidecar_with_a_decoder_the_stream_cannot_keep_is_refused() {
    use tokenizers::DecoderWrapper;
    use tokenizers::decoders::byte_level::ByteLevel;
    use tokenizers::decoders::sequence::Sequence;
    use tokenizers::decoders::strip::Strip;
    let tokens: Vec<String> = (0..300).map(|i| format!("t{i}")).collect();
    let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let sidecar = || {
        let v = refs
            .iter()
            .zip(0..)
            .map(|(n, i)| (n.to_string(), i))
            .collect();
        let mut tok = Tokenizer::new(BPE::builder().vocab_and_merges(v, vec![]).build().unwrap());
        tok.with_decoder(Some(Sequence::new(vec![
            DecoderWrapper::ByteLevel(ByteLevel::default()),
            DecoderWrapper::Strip(Strip::new(' ', 1, 0)),
        ])));
        tok
    };
    let merges = vec![("tokenizer.ggml.merges", MetaValue::Arr(vec![]))];
    let mut bare = Metadata::default();
    bare.kv
        .insert("tokenizer.ggml.model".into(), MetaValue::Str("rwkv".into()));
    let path = std::path::Path::new("tokenizer.json");
    for (md, removable) in [
        (vocab_md("gpt2", &refs, merges), true),
        (bare, false),
        (vocab_md("wpm", &["other"; 300], vec![]), false),
    ] {
        let Err(error) = choose_tokenizer(&md, sidecar(), path) else {
            panic!("loaded");
        };
        let error = format!("{error:#}");
        assert!(
            error.starts_with("tokenizer.json: unsupported decoder") && error.contains("Strip"),
            "{error}"
        );
        assert_eq!(error.contains("remove the file"), removable, "{error}");
    }
}

/// Every mapped `tokenizer.ggml.pre` name splits and merges like llama.cpp's pre-type of that
/// name. Two probes read the merges: `abc` is an entry the merges cannot reach (there is no
/// `ab c` merge), so only `ignore_merges` emits it whole; `2024` is reachable through the
/// merges, so a regex that keeps digit runs whole gives it as one id, runs of up to three as
/// `202 4` and one digit at a time as `2 0 2 4`. Three more strings read the regex itself, one
/// signature per regex family (a name given another regex of the same digit width still fails):
/// a combining mark, a case split with a contraction, and a digit run. The expected chunks
/// are worked out from the regexes and sequences in `pre_patterns.rs`, which follow llama.cpp's.
#[test]
fn pre_types_split_and_merge_like_the_reference() {
    let tokens = [
        "a", "b", "c", "ab", "abc", "2", "0", "4", "20", "202", "2024",
    ];
    let ids = |pre: &str, text: &str| {
        let md = vocab_md(
            "gpt2",
            &tokens,
            vec![
                (
                    "tokenizer.ggml.merges",
                    str_arr(&["a b", "2 0", "20 2", "202 4"]),
                ),
                ("tokenizer.ggml.pre", MetaValue::Str(pre.into())),
            ],
        );
        let tok = tokenizer_from_metadata(&md).expect("synthetic BPE vocab");
        tok.encode(text, false).unwrap().get_ids().to_vec()
    };
    const WHOLE: [u32; 1] = [10];
    const TRIPLES: [u32; 2] = [9, 7];
    const SINGLES: [u32; 4] = [5, 6, 5, 7];
    const MERGED: [u32; 2] = [3, 2];
    const IGNORED: [u32; 1] = [4];
    // The regex probes, and the chunks each regex family gives them.
    const PROBES: [&str; 3] = ["e\u{301}x", "HelloWorld it's", "3333 x"];
    type Chunks = [&'static [&'static str]; 3];
    type Row = (
        &'static [&'static str],
        Chunks,
        &'static [u32],
        &'static [u32],
    );
    // Letters, marks and digit runs as GPT-2's `?\p{L}+`, ` ?\p{N}+` and the ` ?[^\s\p{L}\p{N}]+`
    // that takes a lone mark on its own.
    const GPT2: Chunks = [
        &["e", "\u{301}", "x"],
        &["HelloWorld", " it", "'s"],
        &["3333", " x"],
    ];
    // `\s?[A-Za-z...]+` reaches neither the mark nor the apostrophe; `\p{N}+` keeps the run.
    const DS_LLM: Chunks = [
        &["e", "\u{301}", "x"],
        &["HelloWorld", " it", "'", "s"],
        &["3333", " x"],
    ];
    // `\s?\p{L}+` likewise, with one digit at a time.
    const DS_CODER: Chunks = [
        &["e", "\u{301}", "x"],
        &["HelloWorld", " it", "'", "s"],
        &["3", "3", "3", "3", " x"],
    ];
    // `[^\r\n\p{L}\p{N}]?\p{L}+`: a mark can only be the optional prefix of the next letters.
    const QWEN2: Chunks = [
        &["e", "\u{301}x"],
        &["HelloWorld", " it", "'s"],
        &["3", "3", "3", "3", " x"],
    ];
    const LLAMA3: Chunks = [
        &["e", "\u{301}x"],
        &["HelloWorld", " it", "'s"],
        &["333", "3", " x"],
    ];
    // `[\p{L}\p{M}]+` keeps the mark in the letter run.
    const QWEN35: Chunks = [
        &["e\u{301}x"],
        &["HelloWorld", " it", "'s"],
        &["3", "3", "3", "3", " x"],
    ];
    // `[A-Za-z]+` after punctuation takes `'s` whole; digits in threes.
    const DS_V3: Chunks = [
        &["e\u{301}x"],
        &["HelloWorld", " it", "'s"],
        &["333", "3", " x"],
    ];
    // Case split, contraction suffix on the word, digits in threes.
    const GPT4O: Chunks = [
        &["e\u{301}x"],
        &["Hello", "World", " it's"],
        &["333", "3", " x"],
    ];
    // Case split, no suffix, one digit at a time.
    const TEKKEN: Chunks = [
        &["e\u{301}x"],
        &["Hello", "World", " it", "'s"],
        &["3", "3", "3", "3", " x"],
    ];
    // As TEKKEN, with digit runs in groups of three from the right.
    const TEKKEN_NUM3: Chunks = [
        &["e\u{301}x"],
        &["Hello", "World", " it", "'s"],
        &["3", "333", " x"],
    ];
    // No case split, mark only as optional prefix, contraction suffix on the word, digits in 3s.
    const KIMI_K2: Chunks = [
        &["e", "\u{301}x"],
        &["HelloWorld", " it's"],
        &["333", "3", " x"],
    ];
    // GPT-2 regex after splitting each digit individually (`command-r`).
    const COMMAND_R: Chunks = [
        &["e", "\u{301}", "x"],
        &["HelloWorld", " it", "'s"],
        &["3", "3", "3", "3", " x"],
    ];
    // GPT-4o regex after grouping digit runs in threes from the right (`tiny_aya` / `cohere2moe`).
    const TINY_AYA: Chunks = [
        &["e\u{301}x"],
        &["Hello", "World", " it's"],
        &["3", "333", " x"],
    ];
    // AFMoE: DeepSeek-V3 letter/punctuation split with digits grouped in threes from the right.
    const AFMOE: Chunks = [
        &["e\u{301}x"],
        &["HelloWorld", " it", "'s"],
        &["3", "333", " x"],
    ];
    // Zonos3 SuperBPE: no split on whitespace or single punctuation/marks; digits in threes.
    const ZONOS3: Chunks = [&["e\u{301}x"], &["HelloWorld it's"], &["333", "3", " x"]];
    // (names, probe chunks, ids of "2024", ids of "abc"), by what llama.cpp does with them.
    let expected: &[Row] = &[
        (
            &[
                "gpt-2",
                "phi-2",
                "jina-es",
                "jina-de",
                "gigachat",
                "jina-v2-es",
                "jina-v2-de",
                "a.x-4.0",
                "mellum",
                "modern-bert",
                "jina-v1-en",
                "jina-v2-code",
                "roberta-bpe",
                "exaone4",
                "mpt",
                "olmo",
                "jais",
                "trillion",
                "granite-docling",
            ],
            GPT2,
            &WHOLE,
            &MERGED,
        ),
        (&["deepseek-llm"], DS_LLM, &WHOLE, &MERGED),
        (&["deepseek-coder"], DS_CODER, &SINGLES, &MERGED),
        (
            &[
                "qwen2",
                "deepseek-r1-qwen",
                "kormo",
                "f2llmv2",
                "domyn-edge",
                "megrez",
                "stablelm2",
                "hunyuan",
                "solar-open",
            ],
            QWEN2,
            &SINGLES,
            &MERGED,
        ),
        (&["qwen35"], QWEN35, &SINGLES, &MERGED),
        (&["qwen4"], QWEN35, &SINGLES, &IGNORED),
        (&["tekken", "pixtral"], TEKKEN, &SINGLES, &IGNORED),
        (&["tekken-num3"], TEKKEN_NUM3, &SINGLES, &IGNORED),
        (&["kimi-k2"], KIMI_K2, &TRIPLES, &MERGED),
        (&["command-r", "mellum2"], COMMAND_R, &SINGLES, &MERGED),
        (&["tiny_aya", "cohere2moe"], TINY_AYA, &SINGLES, &MERGED),
        (&["afmoe"], AFMOE, &SINGLES, &MERGED),
        (&["zonos3"], ZONOS3, &TRIPLES, &MERGED),
        (&["minicpm5"], LLAMA3, &TRIPLES, &IGNORED),
        (
            &["bailingmoe", "bailingmoe2", "llada-moe"],
            QWEN2,
            &SINGLES,
            &MERGED,
        ),
        (
            &["llama4", "gpt-4o", "kanana2", "talkie", "minimax-m2"],
            GPT4O,
            &TRIPLES,
            &MERGED,
        ),
        (&["inkling2"], GPT4O, &TRIPLES, &IGNORED),
        (
            &["deepseek-v3", "joyai-llm", "hunyuan-dense", "hy_v4"],
            DS_V3,
            &TRIPLES,
            &MERGED,
        ),
        (
            &["dbrx", "smaug-bpe", "chatglm-bpe"],
            LLAMA3,
            &TRIPLES,
            &MERGED,
        ),
        (
            &[
                "llama3",
                "llama-v3",
                "llama-bpe",
                "falcon3",
                "falcon-h1",
                "midm-2.0",
                "jina-v5-nano",
                "lfm2",
                "glm4",
                "glm5",
            ],
            LLAMA3,
            &TRIPLES,
            &IGNORED,
        ),
    ];
    let mut named = Vec::new();
    for (names, chunks, digits, abc) in expected {
        for &pre in *names {
            assert_eq!(ids(pre, "2024"), *digits, "{pre}: 2024");
            assert_eq!(ids(pre, "abc"), *abc, "{pre}: abc");
            for (probe, want) in PROBES.iter().zip(chunks) {
                assert_eq!(bpe_pre_chunks(pre, probe), *want, "{pre}: {probe:?}");
            }
            named.push(pre);
        }
    }
    // A name not in the table falls back to the GPT-2 regex with its merges kept.
    assert_eq!(ids("no-such-pre", "2024"), WHOLE);
    assert_eq!(ids("no-such-pre", "abc"), MERGED);
    for (probe, want) in PROBES.iter().zip(GPT2) {
        assert_eq!(bpe_pre_chunks("no-such-pre", probe), want, "{probe:?}");
    }
    // A row cannot land without a test row, nor a test row without a row.
    named.sort_unstable();
    let mut table: Vec<&str> = BPE_PRE_TYPES.iter().map(|(name, ..)| *name).collect();
    table.sort_unstable();
    assert_eq!(named, table);
}

/// `tekken` and `pixtral` split on ASCII case and take digits one at a time (llama.cpp's `TEKKEN`
/// pre-type), with `ignore_merges`: the vocabulary has no merges, so only `ignore_merges` can
/// emit ` Hello` whole. The pre-split check catches a regex that kept the contraction suffix
/// of GPT-4o's, which would give ` it's` as one chunk.
#[test]
fn tekken_pre_types_split_on_case_and_digits_like_the_reference() {
    let tokens = [
        "1",
        "2",
        "3",
        "4",
        "5",
        "\u{0120}",
        "H",
        "e",
        "l",
        "o",
        "W",
        "r",
        "d",
        "123",
        "45",
        "12345",
        "\u{0120}Hello",
        "World",
        "\u{0120}HelloWorld",
    ];
    for pre in ["tekken", "pixtral"] {
        let md = vocab_md(
            "gpt2",
            &tokens,
            vec![
                ("tokenizer.ggml.merges", str_arr(&[])),
                ("tokenizer.ggml.pre", MetaValue::Str(pre.into())),
            ],
        );
        let tok = tokenizer_from_metadata(&md).expect("synthetic BPE vocab");
        let ids = tok.encode("12345 HelloWorld", false).unwrap();
        assert_eq!(ids.get_ids(), [0, 1, 2, 3, 4, 16, 17], "{pre}");
        assert_eq!(
            bpe_pre_chunks(pre, "12345 HelloWorld it's"),
            ["1", "2", "3", "4", "5", " Hello", "World", " it", "'s"],
            "{pre}"
        );
    }
}

/// `tekken`, `pixtral` and `tekken-num3` split as llama.cpp does: only ASCII letters have a case,
/// every other letter or mark counts as both, and `tekken-num3` groups digits in threes from the
/// right. The chunks are what `unicode_regex_split` printed for llama.cpp's two regexes (the
/// `TEKKEN` and `TEKKEN_NUM3` arms of `llm_tokenizer_bpe`, `byte_encode = false`), from a probe
/// compiled against `src/unicode.cpp` and `src/unicode-data.cpp` at llama.cpp `89a6a470`.
#[test]
fn tekken_splits_as_llama_cpp_beyond_ascii() {
    type Cases = &'static [(&'static str, &'static [&'static str])];
    const DIGITS_ONE_BY_ONE: Cases = &[
        ("éAb ПриветМир ΑβΓ", &["éAb", " ПриветМир", " ΑβΓ"]),
        (
            "HelloWorld IŞIK dışİç",
            &["Hello", "World", " IŞ", "IK", " dışİç"],
        ),
        ("a\u{301}B ǅa Ⓐⓐx", &["a\u{301}", "B", " ǅa", " Ⓐⓐ", "x"]),
        (
            "x\u{345}y Ⅻ1 ½²٣",
            &["x\u{345}y", " ", "Ⅻ", "1", " ", "½", "²", "٣"],
        ),
        (
            "1234567 12345.6789 ١٢٣٤",
            &[
                "1", "2", "3", "4", "5", "6", "7", " ", "1", "2", "3", "4", "5", ".", "6", "7",
                "8", "9", " ", "١", "٢", "٣", "٤",
            ],
        ),
        (
            "a\u{a0}b\u{3000} \r\n\t/x/\n\n  y  ",
            &[
                "a",
                "\u{a0}b",
                "\u{3000} \r\n",
                "\t",
                "/x",
                "/\n\n",
                " ",
                " y",
                "  ",
            ],
        ),
    ];
    const DIGITS_IN_THREES: Cases = &[
        ("éAb ПриветМир ΑβΓ", &["éAb", " ПриветМир", " ΑβΓ"]),
        (
            "HelloWorld IŞIK dışİç",
            &["Hello", "World", " IŞ", "IK", " dışİç"],
        ),
        ("a\u{301}B ǅa Ⓐⓐx", &["a\u{301}", "B", " ǅa", " Ⓐⓐ", "x"]),
        ("x\u{345}y Ⅻ1 ½²٣", &["x\u{345}y", " ", "Ⅻ1", " ", "½²٣"]),
        (
            "1234567 12345.6789 ١٢٣٤",
            &[
                "1", "234", "567", " ", "12", "345", ".", "6", "789", " ", "١", "٢٣٤",
            ],
        ),
        (
            "a\u{a0}b\u{3000} \r\n\t/x/\n\n  y  ",
            &[
                "a",
                "\u{a0}b",
                "\u{3000} \r\n",
                "\t",
                "/x",
                "/\n\n",
                " ",
                " y",
                "  ",
            ],
        ),
    ];
    for (pre, cases) in [
        ("tekken", DIGITS_ONE_BY_ONE),
        ("pixtral", DIGITS_ONE_BY_ONE),
        ("tekken-num3", DIGITS_IN_THREES),
    ] {
        for (text, want) in cases {
            assert_eq!(bpe_pre_chunks(pre, text), *want, "{pre}: {text:?}");
        }
    }
}

/// A long digit run splits in time linear in its length under `tekken-num3`. llama.cpp's own
/// digit alternatives rescan the rest of the run before every group, which at this length is
/// minutes of work and no load can bring under the bound.
#[test]
fn tekken_num3_splits_a_long_digit_run_in_linear_time() {
    const DIGITS: usize = 1_200_000;
    let text = "1".repeat(DIGITS);
    let start = std::time::Instant::now();
    let chunks = bpe_pre_chunks("tekken-num3", &text);
    let took = start.elapsed();
    assert_eq!(chunks.len(), DIGITS / 3);
    assert!(chunks.iter().all(|c| c == "111"));
    assert!(took.as_secs() < 60, "{DIGITS} digits took {took:?}");
}

/// The grammar engine reloads the tokenizer through `toktrie_hf_tokenizers`, which compiles the
/// pre-split patterns with `fancy-regex` in place of Oniguruma. Both have to split the same, which
/// the merges here turn into ids: over digit groups, and across a case boundary that splits (ASCII
/// `oW`) and one that does not (the last byte of `é` with `A`).
#[test]
fn tekken_patterns_split_the_same_for_the_grammar_engine() {
    let mut tokens: Vec<String> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .map(String::from)
        .collect();
    tokens.sort_unstable();
    tokens.extend(["23", "234", "56", "567", "oW", "\u{a9}A"].map(String::from));
    let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
    for pre in ["tekken", "tekken-num3"] {
        let md = vocab_md(
            "gpt2",
            &tokens,
            vec![
                (
                    "tokenizer.ggml.merges",
                    str_arr(&["2 3", "23 4", "5 6", "56 7", "o W", "\u{a9} A"]),
                ),
                ("tokenizer.ggml.pre", MetaValue::Str(pre.into())),
            ],
        );
        let tok = tokenizer_from_metadata(&md).expect("synthetic BPE vocab");
        let env = crate::grammar::build_tok_env(&tok, tokens.len(), &[0]).expect("tok env");
        let id_of = |t: &str| tokens.iter().position(|x| *x == t).expect("a token") as u32;
        let ids = tok
            .encode("HelloWorld éAb", false)
            .expect("encode")
            .get_ids()
            .to_vec();
        assert!(!ids.contains(&id_of("oW")), "{pre}: {ids:?}");
        assert!(ids.contains(&id_of("\u{a9}A")), "{pre}: {ids:?}");
        for text in ["1234567", "x 234567 é234Ab", "a.1234 ٢٣٤", "HelloWorld éAb"] {
            let ids = tok.encode(text, false).expect("encode").get_ids().to_vec();
            assert_eq!(env.tokenize_bytes(text.as_bytes()), ids, "{pre}: {text:?}");
        }
    }
}

/// Captures `WARN` events on the current thread to assert that `kimi-k2` emits no fallback
/// warning while an unmapped `tokenizer.ggml.pre` still does.
fn capture_warns<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
    struct Capture(std::sync::Arc<std::sync::Mutex<Vec<String>>>);
    impl tracing::Subscriber for Capture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() <= tracing::Level::WARN
        }
        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            if *event.metadata().level() != tracing::Level::WARN {
                return;
            }
            struct MsgVisitor(String);
            impl tracing::field::Visit for MsgVisitor {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "message" {
                        self.0 = format!("{value:?}");
                    }
                }
                fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                    if field.name() == "message" {
                        self.0 = value.to_owned();
                    }
                }
            }
            let mut visitor = MsgVisitor(String::new());
            event.record(&mut visitor);
            self.0.lock().expect("warn capture lock").push(visitor.0);
        }
        fn enter(&self, _span: &tracing::span::Id) {}
        fn exit(&self, _span: &tracing::span::Id) {}
    }

    static KEEP: std::sync::LazyLock<tracing::Dispatch> =
        std::sync::LazyLock::new(|| tracing::Dispatch::new(Capture(std::sync::Arc::default())));
    std::sync::LazyLock::force(&KEEP);

    let warns = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let out = tracing::subscriber::with_default(Capture(std::sync::Arc::clone(&warns)), f);
    let captured = warns.lock().expect("warn capture lock").clone();
    (out, captured)
}

/// `kimi-k2` builds with zero fallback warning (both with explicit merges and when
/// `tokenizer.ggml.merges` is omitted, matching `llama_vocab::impl::load`) and splits ASCII, CJK,
/// contractions, numbers, punctuation, whitespace, and chat markers exactly like llama.cpp's
/// `unicode_regex_split_custom_kimi_k2` (`src/unicode.cpp`).
#[test]
fn kimi_k2_splits_as_llama_cpp_without_fallback_warning() {
    let md_with_merges = vocab_md(
        "gpt2",
        &["a"],
        vec![
            ("tokenizer.ggml.merges", str_arr(&[])),
            ("tokenizer.ggml.pre", MetaValue::Str("kimi-k2".into())),
        ],
    );
    let md_without_merges = vocab_md(
        "gpt2",
        &["a"],
        vec![("tokenizer.ggml.pre", MetaValue::Str("kimi-k2".into()))],
    );
    for md in [&md_with_merges, &md_without_merges] {
        let (res, warns) = capture_warns(|| tokenizer_from_metadata(md));
        res.expect("kimi-k2 tokenizer builds");
        assert!(
            warns.is_empty(),
            "unexpected fallback warning for kimi-k2: {warns:?}"
        );
    }

    // Control: another BPE pre-type without `tokenizer.ggml.merges` still errors, and an
    // unmapped pre-type still emits the GPT-2 fallback warning.
    let qwen_no_merges = vocab_md(
        "gpt2",
        &["a"],
        vec![("tokenizer.ggml.pre", MetaValue::Str("qwen2".into()))],
    );
    assert!(
        tokenizer_from_metadata(&qwen_no_merges)
            .unwrap_err()
            .to_string()
            .contains("tokenizer.ggml.merges")
    );
    let unknown_pre = vocab_md(
        "gpt2",
        &["a"],
        vec![
            ("tokenizer.ggml.merges", str_arr(&[])),
            ("tokenizer.ggml.pre", MetaValue::Str("no-such-pre".into())),
        ],
    );
    let (res, warns) = capture_warns(|| tokenizer_from_metadata(&unknown_pre));
    res.expect("unknown pre falls back");
    assert!(
        warns
            .iter()
            .any(|w| w.contains("no pre-tokenizer mapping here")),
        "expected fallback warning: {warns:?}"
    );

    // Reference splits from `unicode_regex_split(s, {"\\p{Han}+"}, false)` in `src/unicode.cpp`.
    let cases: &[(&str, &[&str])] = &[
        ("Hello world", &["Hello", " world"]),
        ("HelloWorld it's", &["HelloWorld", " it's"]),
        (
            "it's it'll I'M WE'RE don't 's 'RE",
            &[
                "it's", " it'll", " I'M", " WE'RE", " don't", " '", "s", " '", "RE",
            ],
        ),
        (
            " 's 1's \n's 中文's it'sre it's'",
            &[
                " '", "s", " ", "1", "'s", " \n", "'s", " ", "中文", "'s", " it's", "re", " it's",
                "'",
            ],
        ),
        ("e\u{301}x", &["e", "\u{301}x"]),
        ("a\u{301}b e\u{301}", &["a", "\u{301}b", " e", "\u{301}"]),
        ("3333 x", &["333", "3", " x"]),
        (
            "1234567 3.14159 + 2024-11-16",
            &[
                "123", "456", "7", " ", "3", ".", "141", "59", " +", " ", "202", "4", "-", "11",
                "-", "16",
            ],
        ),
        ("中文 汉字。", &["中文", " ", "汉字", "。"]),
        (
            "中文abc 中文 abc a中文 !中文  !中文",
            &[
                "中文", "abc", " ", "中文", " abc", " a", "中文", " !", "中文", " ", " !", "中文",
            ],
        ),
        (
            "日本語のテキスト ひらがな カタカナ 한국어",
            &["日本語", "のテキスト", " ひらがな", " カタカナ", " 한국어"],
        ),
        (
            "def f(x):\n    return x*2  # ok!!!\r\n",
            &[
                "def", " f", "(x", "):\n", "   ", " return", " x", "*", "2", " ", " #", " ok",
                "!!!\r\n",
            ],
        ),
        (
            "  leading,   inner\truns\t\tand\n\n\nnewlines\n   \n \t\r\n\r\n/path//\n/ end   ",
            &[
                " ",
                " leading",
                ",",
                "  ",
                " inner",
                "\truns",
                "\t",
                "\tand",
                "\n\n\n",
                "newlines",
                "\n   \n \t\r\n\r\n",
                "/path",
                "//\n",
                "/",
                " end",
                "   ",
            ],
        ),
        (
            "a \u{00A0}. b \u{2139}\u{213A}\u{213F}",
            &[
                "a",
                " ",
                "\u{00A0}",
                ".",
                " b",
                " \u{2139}",
                "\u{213A}\u{213F}",
            ],
        ),
        (
            "ok 👍🏽 family 👨\u{200d}👩\u{200d}👧!",
            &["ok", " 👍🏽", " family", " 👨\u{200d}👩\u{200d}👧!"],
        ),
        (
            "<|im_user|>user<|im_middle|>hi<|im_end|>",
            &[
                "<|", "im", "_user", "|>", "user", "<|", "im", "_middle", "|>", "hi", "<|", "im",
                "_end", "|>",
            ],
        ),
        (
            "〇一二三 ⺁⻌ 𠀀𠀁",
            &["〇", "一二三", " ⺁⻌", " ", "𠀀𠀁"],
        ),
    ];
    for (text, want) in cases {
        assert_eq!(bpe_pre_chunks("kimi-k2", text), *want, "kimi-k2: {text:?}");
    }
}

/// The grammar engine reloads `kimi-k2` through `toktrie_hf_tokenizers` (`fancy-regex` instead of
/// Oniguruma); both regex engines must compile `KIMI_K2_PRE_RE` and split identically across Han
/// boundaries, contractions, 3-digit runs, and CamelCase words.
#[test]
fn kimi_k2_patterns_split_the_same_for_the_grammar_engine() {
    let mut tokens: Vec<String> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .map(String::from)
        .collect();
    tokens.sort_unstable();
    tokens.extend(
        [
            "23",
            "234",
            "oW",
            "it",
            "it'",
            "it's",
            "ä¸",
            "ä¸\u{0143}",
            "dä¸\u{0143}",
        ]
        .map(String::from),
    );
    let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let md = vocab_md(
        "gpt2",
        &tokens,
        vec![
            (
                "tokenizer.ggml.merges",
                str_arr(&[
                    "2 3",
                    "23 4",
                    "o W",
                    "i t",
                    "it '",
                    "it' s",
                    "ä ¸",
                    "ä¸ \u{0143}",
                    "d ä¸\u{0143}",
                ]),
            ),
            ("tokenizer.ggml.pre", MetaValue::Str("kimi-k2".into())),
        ],
    );
    let tok = tokenizer_from_metadata(&md).expect("synthetic kimi-k2 vocab");
    let env = crate::grammar::build_tok_env(&tok, tokens.len(), &[0]).expect("tok env");
    let id_of = |t: &str| tokens.iter().position(|x| *x == t).expect("a token") as u32;
    let ids = tok
        .encode("HelloWorld it's d中", false)
        .expect("encode")
        .get_ids()
        .to_vec();
    assert!(ids.contains(&id_of("oW")), "{ids:?}");
    assert!(ids.contains(&id_of("it's")), "{ids:?}");
    assert!(ids.contains(&id_of("ä¸\u{0143}")), "{ids:?}");
    assert!(!ids.contains(&id_of("dä¸\u{0143}")), "{ids:?}");
    for text in [
        "1234567",
        "HelloWorld it's",
        "中文abc 〇一二三 ⺁⻌ d中",
        "e\u{301}x a.1234",
        "def f(x):\n    return x*2\r\n",
    ] {
        let ids = tok.encode(text, false).expect("encode").get_ids().to_vec();
        assert_eq!(
            env.tokenize_bytes(text.as_bytes()),
            ids,
            "kimi-k2: {text:?}"
        );
    }
}

/// Ministral 3's vocabulary (`tokenizer.ggml.pre = "tekken"`) tokenizes as llama.cpp does: the
/// ids `llama-tokenize -m <gguf> -f <file> --ids --no-escape` printed for each string at
/// llama.cpp `89a6a470`, without the leading BOS, which the tokenizer here does not add.
///
/// This vocabulary has no merge across a non-ASCII case boundary, so splitting with the
/// `tokenizer.json` regex gives the same ids: `tekken_splits_as_llama_cpp_beyond_ascii` is the test
/// that catches a return to it.
#[test]
#[ignore = "needs unsloth/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M in the HF cache"]
fn ministral3_tokenizes_as_llama_cpp() {
    let Some(path) = crate::test_hub_gguf_optional(
        "unsloth/Ministral-3-3B-Instruct-2512-GGUF",
        "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
    ) else {
        return;
    };
    let g = Gguf::open(&path).expect("open the Ministral 3 GGUF");
    assert_eq!(g.metadata().str("tokenizer.ggml.pre"), Some("tekken"));
    let tok = build_tokenizer(&g).expect("Ministral 3 tokenizer");
    let cases: &[(&str, &[u32])] = &[
        (
            "The quick brown fox isn't here; they've gone to McDonald's iPhone store.",
            &[
                1784, 7586, 22980, 94137, 10045, 2405, 3226, 1059, 2127, 6483, 13141, 1317, 5303,
                31609, 1681, 1623, 16742, 8141, 1046,
            ],
        ),
        (
            "def parseHTTPResponse(x):\n    return x*2  # OK!!!\r\n\tif (a != b) { c += 1_000; }\n",
            &[
                3149, 13442, 30499, 6566, 4790, 3640, 1293, 1850, 2460, 1042, 1050, 1032, 2569,
                23313, 55237, 1013, 1010, 3353, 1319, 1097, 3942, 1289, 1041, 1445, 1272, 5773,
                1032, 1049, 1095, 1048, 1048, 1048, 1059, 1826,
            ],
        ),
        (
            "Ünïcödé café naïve ÉCOLE Straße déjàVu éAb",
            &[
                39453, 1110, 105678, 29487, 1337, 35858, 98355, 4664, 9335, 3561, 27277, 15718,
                57338, 1782, 10746,
            ],
        ),
        (
            "cafe\u{301} E\u{301}COLE \u{301}x",
            &[
                3173, 3070, 1204, 1129, 1436, 1204, 1129, 9335, 3561, 1032, 1204, 1129, 1120,
            ],
        ),
        (
            "Привет, мир! ПриветМир ВСЁ ещё",
            &[
                45497, 13745, 1044, 50430, 1033, 18698, 13745, 9911, 60080, 3192, 5111, 1208, 1129,
                34313,
            ],
        ),
        (
            "Γειά σου Κόσμε ΑΒΓαβγ καλημέραΚόσμε",
            &[
                82822, 5104, 2863, 3241, 2785, 10516, 2714, 2004, 20087, 8326, 106505, 82822, 1713,
                5467, 3375, 8943, 11718, 13175, 5825, 41660, 2714, 2004, 20087,
            ],
        ),
        (
            "İstanbul'da IŞIK ışık İİ dışİç",
            &[
                29522, 31279, 24819, 1362, 59915, 65015, 1032, 7820, 13070, 9438, 29522, 64044,
                29522, 1940,
            ],
        ),
        (
            "北京是中国的首都。日本語のテキストABC한국어",
            &[
                40600, 2499, 23841, 2713, 17606, 16834, 1320, 10008, 15199, 2439, 7282, 14742,
                13854, 37638, 2316, 6430, 2897,
            ],
        ),
        (
            "مرحبا بالعالم، كَيْفَ حَالُكَ؟ ١٢٣٤٥",
            &[
                4341, 1708, 26986, 52373, 6946, 1601, 2046, 31450, 1566, 2739, 2183, 57381, 3404,
                60552, 6944, 1032, 39812, 60407, 77729, 83626, 76889,
            ],
        ),
        (
            "ǅ ǈ Ⓐⓐ Ⅻ ⅻ ½ ² x² ﬁ ＡＢｃｄ",
            &[
                1199, 1133, 1032, 1199, 1136, 3221, 1146, 1182, 1226, 1147, 1144, 1032, 23056,
                1171, 1032, 23056, 1187, 1032, 28504, 1032, 16077, 2460, 16077, 42120, 1172, 1129,
                1032, 99977, 1342, 1162, 6495, 1131, 6495, 1132,
            ],
        ),
        (
            "ok 👍🏽 family 👨\u{200d}👩\u{200d}👧! ❤️ a\u{200c}b",
            &[
                1662, 119685, 1145, 1141, 1240, 1159, 1143, 1189, 5135, 119685, 1145, 1168, 29568,
                1240, 1159, 1145, 1169, 29568, 1240, 1159, 1145, 1167, 1033, 3221, 1157, 1164,
                1239, 1184, 1143, 1261, 2255, 1098,
            ],
        ),
        (
            "1234567890123456 + 3.14159265 = 1,000,000 and x1234567",
            &[
                1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 1048, 1049, 1050, 1051, 1052,
                1053, 1054, 1867, 1032, 1051, 1046, 1049, 1052, 1049, 1053, 1057, 1050, 1054, 1053,
                1376, 1032, 1049, 1044, 1048, 1048, 1048, 1044, 1048, 1048, 1048, 1321, 2460, 1049,
                1050, 1051, 1052, 1053, 1054, 1055,
            ],
        ),
        (
            "  leading,   inner\truns\t\tand\n\n\nnewlines\n   \n \t\r\n\r\n/path//\n/ end   ",
            &[
                1032, 8924, 1044, 1256, 9879, 33406, 6679, 1009, 1009, 1421, 4688, 3080, 21067,
                1010, 1293, 1010, 29356, 1013, 1010, 1013, 1010, 109366, 15308, 1047, 2362, 1293,
            ],
        ),
        (
            "nb\u{a0}sp ideo\u{3000}space a\u{2028}b c\u{85}d e\u{200b}f",
            &[
                11807, 3997, 2308, 4006, 1111, 114840, 12398, 1261, 1287, 1168, 1098, 1272, 1194,
                1133, 1100, 1324, 26580, 1102,
            ],
        ),
        (
            "<s>[INST] Hello[/INST]</s>[SYSTEM_PROMPT]x[/SYSTEM_PROMPT] <unk> [TOOL_CALLS]",
            &[1, 3, 45383, 4, 2, 17, 1120, 18, 1032, 0, 1032, 9],
        ),
    ];
    for (text, want) in cases {
        assert_eq!(
            tok.encode(*text, false).expect("encode").get_ids(),
            *want,
            "infr and llama.cpp tokenize {text:?} differently"
        );
    }
}

/// Ministral 3 ends a generation on `</s>` alone, as llama.cpp `89a6a470` lists its EOG tokens
/// for this file (`llama-tokenize -lv 5`: `printing all EOG tokens: - 2 ('</s>')`).
#[test]
#[ignore = "needs unsloth/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M in the HF cache"]
fn ministral3_ends_on_llama_cpps_eog_tokens() {
    let Some(path) = crate::test_hub_gguf_optional(
        "unsloth/Ministral-3-3B-Instruct-2512-GGUF",
        "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
    ) else {
        return;
    };
    let g = Gguf::open(&path).expect("open the Ministral 3 GGUF");
    let tok = build_tokenizer(&g).expect("Ministral 3 tokenizer");
    let md = g.metadata();
    assert_eq!(crate::eos_token_id(md).expect("eos"), Some(2));
    assert_eq!(crate::eog_ids(&tok, md, 131_072).expect("eog"), [2]);
}

/// Gemma 4 GGUFs (`gemma-4-E2B-it`, `gemma-4-12b-it`) type `<eos>` (id 1) as NORMAL (1) instead
/// of CONTROL (3); `llama_vocab::impl::load` overrides it to CONTROL. Infr must treat it as
/// special too, so it encodes atomically and is skipped when decoding without specials.
#[test]
fn gemma4_normal_typed_eos_is_treated_as_special() {
    use crate::stream_decode::{Piece, StreamDecode};

    let tokens = ["<unk>", "<eos>", "<bos>", "<", "eos", ">", "<turn|>"];
    let md = vocab_md(
        "gemma4",
        &tokens,
        vec![
            ("tokenizer.ggml.merges", str_arr(&[])),
            (
                "tokenizer.ggml.token_type",
                MetaValue::Arr([2, 1, 3, 1, 1, 1, 3].map(MetaValue::U64).to_vec()),
            ),
            ("tokenizer.ggml.eos_token_id", MetaValue::U64(6)),
        ],
    );
    let tok = tokenizer_from_metadata(&md).expect("synthetic gemma4 tokenizer");
    assert_eq!(tok.encode("<eos>", false).expect("encode").get_ids(), [1]);
    assert_eq!(tok.decode(&[1], true).expect("decode"), "");
    assert_eq!(tok.piece(1, tok.route()), Piece::Skipped);
}

/// Gemma 4 E2B stops on `{1 (<eos>), 50 (<|tool_response>), 106 (<turn|>)}`, matching
/// `llama_vocab::impl::load`, and hides `<eos>` (typed NORMAL in the GGUF) from decoded text.
#[test]
#[ignore = "needs unsloth/gemma-4-E2B-it-GGUF:Q4_K_M in the HF cache"]
fn gemma4_e2b_ends_on_llama_cpps_eog_tokens() {
    let Some(path) =
        crate::test_hub_gguf_optional("unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-Q4_K_M.gguf")
    else {
        return;
    };
    let g = Gguf::open(&path).expect("open the Gemma 4 E2B GGUF");
    let tok = build_tokenizer(&g).expect("Gemma 4 E2B tokenizer");
    let md = g.metadata();
    assert_eq!(crate::eos_token_id(md).expect("eos"), Some(106));
    let mut eog = crate::eog_ids(&tok, md, 262_144).expect("eog");
    eog.sort_unstable();
    assert_eq!(eog, [1, 50, 106]);
    assert_eq!(tok.encode("<eos>", false).expect("encode").get_ids(), [1]);
    assert_eq!(tok.decode(&[1], true).expect("decode"), "");
}

/// DeepSeek V4's vocabulary (`tokenizer.ggml.pre = "joyai-llm"`) tokenizes as llama.cpp does:
/// the ids `llama-tokenize -f <file> --ids --no-bos --no-escape` (vocabulary only) printed for
/// each string with llama.cpp `5676dfbe0`. Covers whitespace runs, tabs and newlines, CJK,
/// accented Latin, kana and Hangul, digit runs, code with CRLF, punctuation runs and
/// contractions, non-ASCII spaces and letterlike symbols, fullwidth forms, emoji with a
/// skin-tone modifier and ZWJ sequences, and the chat template's control tokens.
///
/// Reads only the metadata of the split file's small first shard; ignored because it needs
/// that file in the HF cache.
#[test]
#[ignore = "needs ggml-org/DeepSeek-V4-Flash-0731-GGUF:Q2_K_S in the HF cache"]
fn deepseek_v4_tokenizes_as_llama_cpp() {
    let Some(path) = crate::test_hub_gguf(
        "ggml-org/DeepSeek-V4-Flash-0731-GGUF",
        "DeepSeek-V4-Flash-0731-Q2_K_S-00001-of-00002.gguf",
    ) else {
        return;
    };
    let g = Gguf::open(&path).expect("open the V4 GGUF");
    assert_eq!(g.metadata().str("tokenizer.ggml.pre"), Some("joyai-llm"));
    let tok = build_tokenizer(&g).expect("V4 tokenizer");
    let cases: &[(&str, &[u32])] = &[
        ("Hello world", &[19923, 2058]),
        (
            "  leading spaces,   inner   runs\tand\ttabs\n\nnewlines\n",
            &[
                223, 6646, 13564, 14, 262, 11544, 262, 12122, 200, 458, 17299, 10284, 271, 2839,
                12678, 201,
            ],
        ),
        (
            "北京是中国的首都，它的历史悠久。",
            &[6127, 389, 17607, 41175, 303, 8301, 126466, 320],
        ),
        (
            "Ünïcödé café naïve — 日本語のテキスト 한국어 🙂",
            &[
                52526, 80, 16709, 69, 54879, 619, 57664, 112752, 2136, 223, 88768, 1576, 17383,
                20367, 24552, 51345, 9227, 68139,
            ],
        ),
        (
            "3.14159 + 2024-11-16 = 1234567890; x=-0.5e-3",
            &[
                21, 16, 9926, 3318, 940, 223, 939, 22, 15, 779, 15, 926, 438, 223, 6895, 18009,
                25744, 18, 29, 1527, 19042, 18, 16, 23, 71, 15, 21,
            ],
        ),
        (
            "def f(x):\n    return x*2  # ok!!!\r\n",
            &[
                3465, 285, 4042, 3395, 361, 1354, 1527, 12, 20, 223, 1823, 9109, 34513, 204, 201,
            ],
        ),
        (
            "<｜User｜>Hi<｜Assistant｜></think>",
            &[128803, 23166, 128804, 128822],
        ),
        (
            "!!!???...,,,;;; :-) (a)[b]{c} \"q\" 'it's' don't I'm",
            &[
                34513, 50640, 27658, 18005, 25074, 29, 47138, 11, 343, 67, 12696, 68, 33188, 69,
                95, 582, 83, 4, 905, 279, 734, 9, 2090, 1664, 342, 4571,
            ],
        ),
        (
            "a \u{a0}. b ℹ℺ℿ",
            &[67, 223, 2162, 16, 291, 14508, 120, 10419, 121, 10419, 126],
        ),
        (
            "ｆｕｌｌｗｉｄｔｈ ＡＢＣ　全角カタカナ ひらがな",
            &[
                5879, 231, 5879, 246, 5879, 237, 5879, 237, 5879, 248, 125567, 5879, 229, 127088,
                5879, 233, 223, 65503, 102530, 78665, 18524, 984, 2877, 15961, 11767, 15961, 27071,
                223, 40259, 4970, 2936, 2942,
            ],
        ),
        (
            "ok 👍🏽 family 👨\u{200d}👩\u{200d}👧!",
            &[
                633, 102527, 40965, 124, 3096, 52780, 104, 46088, 25730, 105, 46088, 25730, 103, 3,
            ],
        ),
        ("Hi", &[23166]),
    ];
    for (text, want) in cases {
        assert_eq!(
            tok.encode(*text, false).expect("encode").get_ids(),
            *want,
            "infr and llama.cpp tokenize {text:?} differently"
        );
    }
}

// Validate the GGUF-derived tokenizer against the HF tokenizer.json sidecar (same model).
// Needs the Qwen3-0.6B GGUF with a tokenizer.json sidecar beside it.
#[test]
#[ignore = "needs a sidecar tokenizer.json beside the Qwen3-0.6B GGUF"]
fn embedded_tokenizer_matches_sidecar() {
    let gguf = crate::test_qwen3_06b()
        .expect("needs the Qwen3-0.6B GGUF in the HF cache or INFR_TEST_MODEL");
    // The sidecar tokenizer.json must sit beside the GGUF (HF cache blobs are content-addressed
    // with no sidecar, so this runs only where a snapshot ships tokenizer.json).
    let side = gguf.with_file_name("tokenizer.json");
    assert!(
        side.exists(),
        "needs a tokenizer.json sidecar beside the GGUF: {}",
        side.display()
    );
    let g = Gguf::open(&gguf).unwrap();
    let derived = build_tokenizer(&g).unwrap();
    let sidecar = Tokenizer::from_file(&side).unwrap();
    for s in [
        "Hello world",
        "The quick brown fox.",
        "<|im_start|>user\nWhat is two plus two?<|im_end|>\n<|im_start|>assistant\n",
        "café déjà vu — 123 + 456 = 579",
        "def f(x):\n    return x * 2\n",
    ] {
        let a = derived.encode(s, false).unwrap();
        let b = sidecar.encode(s, false).unwrap();
        assert_eq!(a.get_ids(), b.get_ids(), "token id mismatch on {s:?}");
    }
    // <think>/</think> are user-defined (non-special): skip_special must KEEP them, while real
    // special tokens (<|im_end|>) are dropped — matching the sidecar.
    let think = "<think>\nreasoning\n</think>\n\nanswer<|im_end|>";
    let ids = derived.encode(think, false).unwrap();
    let d = derived.decode(ids.get_ids(), true).unwrap();
    assert!(
        d.contains("<think>") && d.contains("</think>"),
        "think tags dropped: {d:?}"
    );
    assert!(!d.contains("<|im_end|>"), "special token kept: {d:?}");
    assert_eq!(
        d,
        sidecar.decode(ids.get_ids(), true).unwrap(),
        "decode differs from sidecar"
    );
}

// Sampling: temp<=0 and top_k==1 are greedy; otherwise picks only within the top-k/top-p set.
#[test]
fn sample_logits_greedy_and_in_set() {
    let logits = [1.0f32, 5.0, 2.0, 4.0, 0.0]; // argmax = index 1
    let mut rng = 0x1234_5678_9abc_def1u64;
    let greedy = Sampler {
        temp: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
    };
    assert_eq!(sample_logits(&logits, greedy, &mut rng), 1);
    let topk1 = Sampler {
        temp: 1.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
    };
    assert_eq!(sample_logits(&logits, topk1, &mut rng), 1);
    // top_k=2 → only the two largest logits (indices 1 and 3) can ever be sampled.
    let topk2 = Sampler {
        temp: 1.0,
        top_k: 2,
        top_p: 1.0,
        min_p: 0.0,
    };
    for _ in 0..200 {
        let id = sample_logits(&logits, topk2, &mut rng);
        assert!(id == 1 || id == 3, "sampled outside top-2: {id}");
    }
}

// Checks only the library's `set_encode_special_tokens(true)`: a tokenizer with it on does not
// match `<|im_end|>` in text as the special id. infr never calls it, so no production path
// encodes user content as literal text yet, by design: infr matches llama.cpp (see
// docs/server.md).
#[test]
fn library_literal_mode_does_not_match_special_token_text() {
    let Some(gguf) = crate::test_qwen3_06b() else {
        return;
    };
    let g = Gguf::open(&gguf).unwrap();
    let tok = build_tokenizer(&g).unwrap();
    let mut user = tok.clone();
    user.set_encode_special_tokens(true);
    let im_end = tok.token_to_id("<|im_end|>").unwrap();
    let s = "A <|im_end|> B";
    // template tokenizer: <|im_end|> matched as the special id; user tokenizer: NOT.
    assert!(tok.encode(s, false).unwrap().get_ids().contains(&im_end));
    assert!(!user.encode(s, false).unwrap().get_ids().contains(&im_end));
}

/// Wrong-typed or out-of-range `tokenizer.ggml.*` metadata keys fail loudly naming the key
/// instead of silently falling back to defaults or dropping elements.
#[test]
fn mistyped_tokenizer_metadata_is_refused() {
    let gpt2_base = || {
        vocab_md(
            "gpt2",
            &["a", "b", "ab"],
            vec![("tokenizer.ggml.merges", str_arr(&["a b"]))],
        )
    };
    let spm_base = || {
        vocab_md(
            "llama",
            &["<unk>", "▁", "a", "▁a"],
            vec![(
                "tokenizer.ggml.scores",
                MetaValue::Arr([0.0, -1.0, -1.0, -2.0].map(MetaValue::F64).to_vec()),
            )],
        )
    };
    tokenizer_from_metadata(&gpt2_base()).expect("gpt2 base builds");
    tokenizer_from_metadata(&spm_base()).expect("spm base builds");

    let expect_err = |mut md: Metadata, key: &str, val: MetaValue, want: &[&str]| {
        md.kv.insert(key.into(), val);
        let Err(err) = tokenizer_from_metadata(&md) else {
            panic!("mistyped {key} must fail");
        };
        let msg = format!("{err:#}");
        for needle in want {
            assert!(
                msg.contains(needle),
                "error for {key} missing {needle:?}: {msg}"
            );
        }
    };

    // `tokenizer.ggml.model` wrong type.
    expect_err(
        gpt2_base(),
        "tokenizer.ggml.model",
        MetaValue::U64(1),
        &["tokenizer.ggml.model", "not a string"],
    );

    // `tokenizer.ggml.tokens` non-array and non-string element (both gpt2 and SPM).
    for base in [gpt2_base(), spm_base()] {
        expect_err(
            base.clone(),
            "tokenizer.ggml.tokens",
            MetaValue::Str("a".into()),
            &["tokenizer.ggml.tokens", "not an array"],
        );
        expect_err(
            base,
            "tokenizer.ggml.tokens",
            MetaValue::Arr(vec![MetaValue::Str("a".into()), MetaValue::U64(42)]),
            &["tokenizer.ggml.tokens[1]", "not a string"],
        );
    }

    // `tokenizer.ggml.merges` non-array and non-string element (both gpt2 and SPM).
    for base in [gpt2_base(), spm_base()] {
        expect_err(
            base.clone(),
            "tokenizer.ggml.merges",
            MetaValue::Str("a b".into()),
            &["tokenizer.ggml.merges", "not an array"],
        );
        expect_err(
            base,
            "tokenizer.ggml.merges",
            MetaValue::Arr(vec![MetaValue::U64(1)]),
            &["tokenizer.ggml.merges[0]", "not a string"],
        );
    }

    // `tokenizer.ggml.scores` non-array and non-numeric element (SPM).
    expect_err(
        spm_base(),
        "tokenizer.ggml.scores",
        MetaValue::F64(-1.0),
        &["tokenizer.ggml.scores", "not an array"],
    );
    expect_err(
        spm_base(),
        "tokenizer.ggml.scores",
        MetaValue::Arr(vec![MetaValue::F64(0.0), MetaValue::Str("-1.0".into())]),
        &["tokenizer.ggml.scores[1]", "not a number"],
    );

    // `tokenizer.ggml.add_space_prefix` wrong type (both gpt2 and SPM).
    for base in [gpt2_base(), spm_base()] {
        expect_err(
            base,
            "tokenizer.ggml.add_space_prefix",
            MetaValue::U64(1),
            &["tokenizer.ggml.add_space_prefix", "not a boolean"],
        );
    }

    // `tokenizer.ggml.unknown_token_id` wrong type, negative, and > u32::MAX (SPM).
    expect_err(
        spm_base(),
        "tokenizer.ggml.unknown_token_id",
        MetaValue::Str("0".into()),
        &["tokenizer.ggml.unknown_token_id", "not a non-negative"],
    );
    expect_err(
        spm_base(),
        "tokenizer.ggml.unknown_token_id",
        MetaValue::I64(-1),
        &["tokenizer.ggml.unknown_token_id", "negative"],
    );
    let over = u64::from(u32::MAX) + 1;
    let over_s = over.to_string();
    expect_err(
        spm_base(),
        "tokenizer.ggml.unknown_token_id",
        MetaValue::U64(over),
        &["tokenizer.ggml.unknown_token_id", &over_s, "u32::MAX"],
    );
    // Valid `unknown_token_id` still builds cleanly.
    let mut ok_unk = spm_base();
    ok_unk
        .kv
        .insert("tokenizer.ggml.unknown_token_id".into(), MetaValue::U64(0));
    tokenizer_from_metadata(&ok_unk).expect("valid unknown_token_id builds");

    // `tokenizer.ggml.token_type` non-array, non-integer element, negative element.
    for base in [gpt2_base(), spm_base()] {
        expect_err(
            base.clone(),
            "tokenizer.ggml.token_type",
            MetaValue::U64(1),
            &["tokenizer.ggml.token_type", "not an array"],
        );
        expect_err(
            base.clone(),
            "tokenizer.ggml.token_type",
            MetaValue::Arr(vec![MetaValue::Str("3".into())]),
            &["tokenizer.ggml.token_type[0]", "not a non-negative"],
        );
        expect_err(
            base,
            "tokenizer.ggml.token_type",
            MetaValue::Arr(vec![MetaValue::I64(-1)]),
            &["tokenizer.ggml.token_type[0]", "negative"],
        );
    }

    // `tokenizer.ggml.pre`, `general.name`, and `general.architecture` wrong types
    // (gpt2 direct `pre` read and SPM/gpt2 `SpecialStrip::of` when `token_type` is present).
    expect_err(
        gpt2_base(),
        "tokenizer.ggml.pre",
        MetaValue::U64(2),
        &["tokenizer.ggml.pre", "not a string"],
    );
    let mut spm_typed = spm_base();
    spm_typed.kv.insert(
        "tokenizer.ggml.token_type".into(),
        MetaValue::Arr(vec![MetaValue::U64(2), MetaValue::U64(1)]),
    );
    expect_err(
        spm_typed.clone(),
        "tokenizer.ggml.pre",
        MetaValue::Bool(true),
        &["tokenizer.ggml.pre", "not a string"],
    );
    expect_err(
        spm_typed.clone(),
        "general.name",
        MetaValue::U64(3),
        &["general.name", "not a string"],
    );
    expect_err(
        spm_typed,
        "general.architecture",
        MetaValue::Bool(false),
        &["general.architecture", "not a string"],
    );

    // `tokenizer.ggml.metaspace.prepend_scheme` wrong type (SPM).
    expect_err(
        spm_base(),
        "tokenizer.ggml.metaspace.prepend_scheme",
        MetaValue::Bool(true),
        &["tokenizer.ggml.metaspace.prepend_scheme", "not a string"],
    );
}

#[test]
fn zonos3_pre_tokenizer_compiles_and_splits_superbpe() {
    assert!(
        BPE_PRE_TYPES
            .iter()
            .any(|(name, _, ignore)| *name == "zonos3" && !ignore),
        "zonos3 must be registered in BPE_PRE_TYPES"
    );
    assert_eq!(
        pre_chunks(&[ZONOS3_PRE_RE], "hello world 1234!!   "),
        vec!["hello world ", "123", "4", "!!", "   "]
    );
    assert_eq!(
        pre_chunks(&[ZONOS3_PRE_RE], "foo   bar"),
        vec!["foo", "  ", " bar"]
    );
}
