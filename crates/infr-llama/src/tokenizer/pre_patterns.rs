//! The pre-tokenizer split patterns of the `tokenizer.ggml.pre` types.

/// Qwen2/Qwen3 pre-tokenizer regex (same string the HF `tokenizer.json` uses) — applied via a
/// Split before ByteLevel. Differs from the default GPT-2 ByteLevel regex (punctuation/number runs),
/// which is what made a naive ByteLevel produce different token ids.
pub(super) const QWEN2_PRE_RE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Llama-3 pre-tokenizer regex (llama.cpp's `LLAMA3` pre-type: `llama-bpe` and its aliases), the
/// original split from the model's `tokenizer.json`. Same shape as `QWEN2_PRE_RE` except that
/// numbers group in runs of up to three digits rather than one.
pub(super) const LLAMA3_PRE_RE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen3.5 pre-tokenizer regex (llama.cpp's `QWEN35` pre-type), the original split from the model's
/// `tokenizer.json`. `QWEN2_PRE_RE` with combining marks (`\p{M}`) kept inside letter runs.
pub(super) const QWEN35_PRE_RE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// DeepSeek-LLM (V1) pre-tokenizer patterns — 6 successive splits applied in order
/// (llama.cpp's `DEEPSEEK_LLM` pre-type, `src/llama-vocab.cpp`). See docs/models/deepseek.md §0.2.
pub(super) const DEEPSEEK_LLM_PRE_RES: [&str; 6] = [
    r"[\r\n]",
    r"\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
    r"\s?[!-/:-~！-／：-～‘-‟　-。]+",
    r"\s+$",
    r"[一-龥ࠀ-一가-퟿]+",
    r"\p{N}+",
];

/// DeepSeek-Coder pre-tokenizer patterns — 5 successive splits
/// (llama.cpp's `DEEPSEEK_CODER` pre-type).
pub(super) const DEEPSEEK_CODER_PRE_RES: [&str; 5] = [
    r"[\r\n]",
    r"\s?\p{L}+",
    r"\s?\p{P}+",
    r"[一-龥ࠀ-一가-퟿]+",
    r"\p{N}",
];

/// DeepSeek-V3 pre-tokenizer patterns — 3 successive splits
/// (llama.cpp's `DEEPSEEK3_LLM` pre-type, also used by V4).
pub(super) const DEEPSEEK_V3_PRE_RES: [&str; 3] = [
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
];

/// Llama 4 pre-tokenizer regex (`tokenizer.ggml.pre == "llama4"` → llama.cpp's `GPT4O` pre-type,
/// the original split from the model's `tokenizer.json`). Applied via a Split before ByteLevel,
/// exactly like `QWEN2_PRE_RE`. Numbers group in runs of up to 3 digits (`\p{N}{1,3}`), and the
/// letter runs are split by case (upper-run then lower-run) — distinct from the Qwen regex.
pub(super) const LLAMA4_PRE_RE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp's Tekken split around its digit alternative(s).
///
/// This is not the regex of Mistral's `tokenizer.json`, which splits letter runs on
/// `\p{Lu}`/`\p{Ll}`: llama.cpp runs an expanded form whose two cases are "a letter or mark other
/// than `a-z`" and "other than `A-Z`", so only ASCII letters have a case and every other letter or
/// mark counts as both.
macro_rules! tekken_pre_re {
    ($digits:literal) => {
        concat!(
            r"[^\r\n\p{L}\p{N}]?[[\p{L}\p{M}]&&[^a-z]]*[[\p{L}\p{M}]&&[^A-Z]]+",
            r"|[^\r\n\p{L}\p{N}]?[[\p{L}\p{M}]&&[^a-z]]+[[\p{L}\p{M}]&&[^A-Z]]*",
            "|",
            $digits,
            r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )
    };
}

/// Tekken pre-tokenizer regex (`tokenizer.ggml.pre` `tekken` and `pixtral` → llama.cpp's `TEKKEN`
/// pre-type): every digit is its own pre-token.
pub(super) const TEKKEN_PRE_RE: &str = tekken_pre_re!(r"\p{N}");

/// Tekken with digit runs in groups of three counted from the right (`tokenizer.ggml.pre`
/// `tekken-num3` → llama.cpp's `TEKKEN_NUM3` pre-type). llama.cpp's digit alternatives carry no
/// lookbehind, so they look ahead to the end of the run before every group, which is quadratic in
/// the run's length. The lookbehind here does that once, at the run's start: no other alternative
/// consumes a digit, so what is left inside a run is always a multiple of three.
pub(super) const TEKKEN_NUM3_PRE_RE: &str =
    tekken_pre_re!(r"(?<!\p{N})\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,3}");

/// Kimi-K2 / Kimi-K2.5 pre-tokenizer regex (`tokenizer.ggml.pre` `kimi-k2` → llama.cpp's
/// `KIMI_K2` pre-type, `unicode_regex_split_custom_kimi_k2` in `src/unicode.cpp`).
///
/// This mirrors `unicode.cpp`'s custom K2 splitter rather than `tokenization_kimi.py`: the
/// C++ splitter keeps non-Han letter runs whole instead of splitting by case, leaves combining
/// marks (`\p{M}`) outside letter runs (attaching one only as an optional leading non-letter),
/// attaches contractions only to the end of a non-Han letter run, and matches Han codepoints
/// through `unicode_cpt_is_han` (the 9 CJK Unified and Compatibility Ideographs blocks, excluding
/// `〇` U+3007 and CJK radicals).
macro_rules! kimi_k2_pre_re {
    ($han:literal) => {
        concat!(
            "[",
            $han,
            "]+",
            r"|[^\r\n\p{L}\p{N}]?[[\p{L}]&&[^",
            $han,
            r"]]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?",
            r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )
    };
}

pub(super) const KIMI_K2_PRE_RE: &str = kimi_k2_pre_re!(
    r"\x{3400}-\x{4DBF}\x{4E00}-\x{9FFF}\x{F900}-\x{FAFF}\x{20000}-\x{2A6DF}\x{2A700}-\x{2B73F}\x{2B740}-\x{2B81F}\x{2B820}-\x{2CEAF}\x{2CEB0}-\x{2EBEF}\x{2F800}-\x{2FA1F}"
);

/// Command-R / Cohere pre-tokenizer patterns (`tokenizer.ggml.pre == "command-r"` → llama.cpp's
/// `LLAMA_VOCAB_PRE_TYPE_COMMAND_R`): split individual digits first, then the GPT-2 regex.
pub(super) const COMMAND_R_PRE_RES: [&str; 2] = [
    r"\p{N}",
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
];

/// Tiny Aya / Cohere2MoE pre-tokenizer patterns (`tokenizer.ggml.pre` `"tiny_aya"` and
/// `"cohere2moe"` → llama.cpp's `LLAMA_VOCAB_PRE_TYPE_TINY_AYA`): split digit runs into groups
/// of three from the right, then the GPT-4o / Llama-4 regex.
pub(super) const TINY_AYA_PRE_RES: [&str; 2] = [r"\d{1,3}(?=(?:\d{3})*\b)", LLAMA4_PRE_RE];

/// BailingMoe / BailingMoe2 / LLaDA-MoE pre-tokenizer regex (`tokenizer.ggml.pre` `"bailingmoe"`,
/// `"bailingmoe2"`, and `"llada-moe"` → llama.cpp's `LLAMA_VOCAB_PRE_TYPE_BAILINGMOE`).
pub(super) const BAILINGMOE_PRE_RE: &str = r"'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";

/// MiniCPM5 pre-tokenizer patterns (`tokenizer.ggml.pre == "minicpm5"` → llama.cpp's
/// `LLAMA_VOCAB_PRE_TYPE_MINICPM5`): split numbers in runs of up to three digits, then the
/// Llama-3-style BPE regex.
pub(super) const MINICPM5_PRE_RES: [&str; 2] = [
    r"\p{N}{1,3}",
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// AFMoE pre-tokenizer patterns (`tokenizer.ggml.pre == "afmoe"` → llama.cpp's
/// `LLAMA_VOCAB_PRE_TYPE_AFMOE`): group digits in threes from the right, split CJK/Asian script
/// runs, then the DeepSeek-V3-style BPE pattern.
pub(super) const AFMOE_PRE_RES: [&str; 3] = [
    r"\d{1,3}(?=(?:\d{3})*\b)",
    "[一-鿿㐀-䶿豈-﫿぀-ゟ゠-ヿ･-ﾟ⼀-⿟เ-๿຀-໿ក-៿က-႟ꩠ-ꩿꧠ-꧿가-힯ᄀ-ᇿ]+",
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
];

/// Zonos3 SuperBPE pre-tokenizer regex (`tokenizer.ggml.pre == "zonos3"` → llama.cpp's
/// `LLAMA_VOCAB_PRE_TYPE_ZONOS3`): no split on whitespace, tokens can span several words.
pub(super) const ZONOS3_PRE_RE: &str = r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)";
