//! Crate-level glue: GGUF metadata helpers, chat-eos detection, streaming detok, the GPU probe,
//! per-layer-embedding loader, and test helpers. Split out of `lib.rs` (no logic change).
use crate::*;
use anyhow::{anyhow, Result};
use infr_core::WeightSource;
use infr_gguf::Gguf;
use tokenizers::Tokenizer;

/// Qwen2/Qwen3 pre-tokenizer regex (same string the HF `tokenizer.json` uses) — applied via a
/// Split before ByteLevel. Differs from the default GPT-2 ByteLevel regex (punctuation/number runs),
/// which is what made a naive ByteLevel produce different token ids.
pub(crate) const QWEN2_PRE_RE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Llama-3 pre-tokenizer regex (llama.cpp's `LLAMA3` pre-type: `llama-bpe` and its aliases), the
/// original split from the model's `tokenizer.json`. Same shape as `QWEN2_PRE_RE` except that
/// numbers group in runs of up to three digits rather than one.
pub(crate) const LLAMA3_PRE_RE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen3.5 pre-tokenizer regex (llama.cpp's `QWEN35` pre-type), the original split from the model's
/// `tokenizer.json`. `QWEN2_PRE_RE` with combining marks (`\p{M}`) kept inside letter runs.
pub(crate) const QWEN35_PRE_RE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// DeepSeek-LLM (V1) pre-tokenizer patterns — 6 successive splits applied in order
/// (llama.cpp's `DEEPSEEK_LLM` pre-type, `src/llama-vocab.cpp`). See docs/models/deepseek.md §0.2.
pub(crate) const DEEPSEEK_LLM_PRE_RES: [&str; 6] = [
    r"[\r\n]",
    r"\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
    r"\s?[!-/:-~！-／：-～‘-‟　-。]+",
    r"\s+$",
    r"[一-龥ࠀ-一가-퟿]+",
    r"\p{N}+",
];

/// DeepSeek-Coder pre-tokenizer patterns — 5 successive splits
/// (llama.cpp's `DEEPSEEK_CODER` pre-type).
pub(crate) const DEEPSEEK_CODER_PRE_RES: [&str; 5] = [
    r"[\r\n]",
    r"\s?\p{L}+",
    r"\s?\p{P}+",
    r"[一-龥ࠀ-一가-퟿]+",
    r"\p{N}",
];

/// DeepSeek-V3 pre-tokenizer patterns — 3 successive splits
/// (llama.cpp's `DEEPSEEK3_LLM` pre-type, also used by V4).
pub(crate) const DEEPSEEK_V3_PRE_RES: [&str; 3] = [
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
];

/// Llama 4 pre-tokenizer regex (`tokenizer.ggml.pre == "llama4"` → llama.cpp's `GPT4O` pre-type,
/// the original split from the model's `tokenizer.json`). Applied via a Split before ByteLevel,
/// exactly like `QWEN2_PRE_RE`. Numbers group in runs of up to 3 digits (`\p{N}{1,3}`), and the
/// letter runs are split by case (upper-run then lower-run) — distinct from the Qwen regex.
pub(crate) const LLAMA4_PRE_RE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Tekken pre-tokenizer regex (`tokenizer.ggml.pre` `tekken` and `pixtral` → llama.cpp's `TEKKEN`
/// pre-type, the original split from Mistral's `tokenizer.json`). `LLAMA4_PRE_RE` without the
/// contraction suffixes on the letter runs, and with every digit its own pre-token (`\p{N}`, not
/// `\p{N}{1,3}`).
pub(crate) const TEKKEN_PRE_RE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Build the gemma4 E2B per-layer-embedding host-gather metadata from the GGUF. `None` for models
/// without per-layer embeddings. The big `per_layer_token_embd` table stays quantized in the mmap
/// and is gathered + dequanted per token at forward time (mirrors llama.cpp, which classifies
/// input embeddings as CPU-resident: "very little benefit to offloading the input layer"). The
/// `per_layer_model_proj` / `per_layer_proj_norm` weights are NOT loaded here — they're small
/// enough to native-upload to VRAM like any other weight (see `wload`/`wpush` in `seam.rs`)
/// and the projection + RMSNorm now run as GPU graph ops instead of a host GEMV. Shared by the GPU
/// and CPU loaders.
pub(crate) struct PerLayerEmbd {
    pub(crate) npl: usize,                       // per-layer embedding width (256)
    pub(crate) n_layer: usize,                   // number of layers (35)
    pub(crate) tok_embd_dtype: infr_core::DType, // per_layer_token_embd dtype (gathered per token from the gguf)
    pub(crate) tok_embd_row_bytes: usize,        // bytes per token row (npl*n_layer elements)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn build_per_layer_embd(g: &Gguf, cfg: &Config) -> Result<Option<PerLayerEmbd>> {
    if cfg.n_embd_per_layer == 0 {
        return Ok(None);
    }
    let te = g
        .tensors()
        .iter()
        .find(|t| t.name == "per_layer_token_embd.weight")
        .ok_or_else(|| anyhow!("per_layer_token_embd.weight not found"))?;
    // Bytes per token row = total bytes / vocab (te shape is GGUF [npl*n_layer, vocab]).
    let [te_width, te_vocab] = te.shape.as_slice() else {
        anyhow::bail!(
            "per_layer_token_embd.weight must be 2-D [n_embd_per_layer * n_layer, vocab], got \
             rank {} ({:?})",
            te.shape.len(),
            te.shape,
        );
    };
    let (te_width, te_vocab) = (*te_width, *te_vocab);
    // Every id the model accepts is gathered from this table, on the host and on the GPU alike,
    // so a table shorter than `token_embd.weight` would be read past its end. llama.cpp's gemma4
    // loader requires `n_vocab` rows, so such a file is malformed.
    if te_vocab < cfg.vocab {
        anyhow::bail!(
            "per_layer_token_embd.weight has {te_vocab} rows, fewer than the {} of \
             token_embd.weight",
            cfg.vocab
        );
    }
    if te_vocab == 0 {
        anyhow::bail!("per_layer_token_embd.weight has no rows");
    }
    // Each gather reads one row of `npl * n_layer` elements at `tok_embd_row_bytes` stride, so
    // any other width puts every row after the first at the wrong offset.
    let want_width = cfg.n_embd_per_layer * cfg.n_layer;
    if te_width != want_width {
        anyhow::bail!(
            "per_layer_token_embd.weight is {te_width} wide, expected {want_width} \
             (n_embd_per_layer * n_layer)"
        );
    }
    // `nbytes / rows` is the row size: the width check pins ne[0], the loader refuses a quantised
    // tensor whose rows are not whole blocks, and the zero-rows check rules out the divide.
    Ok(Some(PerLayerEmbd {
        npl: cfg.n_embd_per_layer,
        n_layer: cfg.n_layer,
        tok_embd_dtype: te.dtype,
        tok_embd_row_bytes: te.nbytes / te_vocab,
    }))
}

/// A GGUF holding only an f32 `per_layer_token_embd.weight` of `rows` rows, `width` wide, each
/// row filled with its own index, for the tests of the per-layer table's loader and gather.
#[cfg(test)]
pub(crate) fn per_layer_table_gguf(width: usize, rows: usize) -> infr_testkit::gguf::TempGguf {
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
    let values = (0..rows).flat_map(|r| vec![r as f32; width]).collect();
    TempGguf::write(
        "per-layer-table",
        &SyntheticModel {
            meta: vec![],
            tensors: vec![TensorSpec::new(
                "per_layer_token_embd.weight",
                vec![width, rows],
                Fill::Exact(values),
            )],
        },
    )
}

#[cfg(test)]
mod per_layer_embd_tests {
    use super::*;

    /// A per-layer table one row short of `token_embd.weight` is refused at load, naming both
    /// counts; one as long loads.
    #[test]
    fn a_short_per_layer_table_is_refused() {
        let (npl, n_layer, vocab) = (4, 2, 16);
        let cfg = Config {
            n_embd_per_layer: npl,
            n_layer,
            vocab,
            ..Config::default()
        };
        let full = per_layer_table_gguf(npl * n_layer, vocab);
        let g = Gguf::open(full.path()).expect("open GGUF fixture");
        let ple = build_per_layer_embd(&g, &cfg)
            .expect("a full table loads")
            .expect("gemma4 E2B has a per-layer table");
        assert_eq!(ple.tok_embd_row_bytes, npl * n_layer * 4);

        let short = per_layer_table_gguf(npl * n_layer, vocab - 1);
        let g = Gguf::open(short.path()).expect("open GGUF fixture");
        let Err(e) = build_per_layer_embd(&g, &cfg) else {
            panic!("a short per-layer table loaded");
        };
        let msg = e.to_string();
        assert!(msg.contains("15 rows") && msg.contains("16"), "{msg}");
    }

    /// A per-layer table whose width is not `n_embd_per_layer * n_layer` is refused at load,
    /// naming the tensor, the width it has and the width expected.
    #[test]
    fn a_per_layer_table_of_the_wrong_width_is_refused() {
        let (npl, n_layer, vocab) = (4, 2, 16);
        let cfg = Config {
            n_embd_per_layer: npl,
            n_layer,
            vocab,
            ..Config::default()
        };
        let wide = per_layer_table_gguf(npl * n_layer + 1, vocab);
        let g = Gguf::open(wide.path()).expect("open GGUF fixture");
        let Err(e) = build_per_layer_embd(&g, &cfg) else {
            panic!("a per-layer table of the wrong width loaded");
        };
        let msg = e.to_string();
        assert!(
            msg.contains("per_layer_token_embd.weight is 9 wide, expected 8 "),
            "{msg}"
        );
    }

    /// A per-layer table of zero rows is refused with an error, not a division by zero, when the
    /// vocabulary is zero too (the rows check alone lets that pair through).
    #[test]
    fn a_per_layer_table_of_zero_rows_is_refused() {
        let (npl, n_layer) = (4, 2);
        let cfg = Config {
            n_embd_per_layer: npl,
            n_layer,
            vocab: 0,
            ..Config::default()
        };
        let empty = per_layer_table_gguf(npl * n_layer, 0);
        let g = Gguf::open(empty.path()).expect("open GGUF fixture");
        let Err(e) = build_per_layer_embd(&g, &cfg) else {
            panic!("a per-layer table of zero rows loaded");
        };
        assert!(e.to_string().contains("no rows"), "{e}");
    }

    /// A `per_layer_token_embd.weight` that is not 2-D (0-D, 1-D, or 3-D) is refused with an
    /// explicit rank error instead of panicking on `shape.last().unwrap()` or miscomputing stride.
    #[test]
    fn a_non_2d_per_layer_table_is_refused() {
        use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
        let (npl, n_layer, vocab) = (4, 2, 16);
        let cfg = Config {
            n_embd_per_layer: npl,
            n_layer,
            vocab,
            ..Config::default()
        };
        let width = npl * n_layer;
        for (tag, shape) in [
            ("ple-0d", vec![]),
            ("ple-1d", vec![width]),
            ("ple-3d", vec![width, 2, vocab]),
        ] {
            let numel: usize = shape.iter().product();
            let tmp = TempGguf::write(
                tag,
                &SyntheticModel {
                    meta: vec![],
                    tensors: vec![TensorSpec::new(
                        "per_layer_token_embd.weight",
                        shape.clone(),
                        Fill::Exact(vec![0.0; numel]),
                    )],
                },
            );
            let g = Gguf::open(tmp.path()).expect("open GGUF fixture");
            let Err(e) = build_per_layer_embd(&g, &cfg) else {
                panic!("{tag}: shape {shape:?} must be refused");
            };
            let msg = e.to_string();
            assert!(
                msg.contains("must be 2-D") && msg.contains(&format!("rank {}", shape.len())),
                "{tag}: unexpected error: {msg}"
            );
        }
    }
}

/// Where a streaming decode stands in its accumulator: the HF `TextStreamer` / vLLM
/// `prefix_offset` / `read_offset` pair. `acc[read..]` has not been emitted yet; `acc[prefix..read]`
/// is the last emitted stretch, decoded again as left context so that a decoder whose output
/// depends on the tokens before it (a Metaspace leading space, a byte-fallback sequence) produces
/// the same text for the new tokens that decoding the whole sequence would.
#[derive(Debug, Default)]
pub(crate) struct StreamOffsets {
    prefix: usize,
    read: usize,
}

/// The one decoder call streaming makes, behind a trait so a test can count the ids it is handed —
/// the work this module exists to keep linear.
pub(crate) trait StreamDecode {
    /// `ids` decoded with special tokens skipped, or `None` when the decoder fails.
    fn decode_ids(&self, ids: &[u32]) -> Option<String>;
}

impl StreamDecode for Tokenizer {
    fn decode_ids(&self, ids: &[u32]) -> Option<String> {
        self.decode(ids, true).ok()
    }
}

/// UTF-8-safe incremental detokenizer for streaming: appends `id` to `acc` and emits the text it
/// completes — holding back a trailing `�` (a multi-byte char split across tokens) until it
/// completes. Mirrors the GPU path's streamer.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn stream_token(
    tokenizer: &impl StreamDecode,
    acc: &mut Vec<u32>,
    at: &mut StreamOffsets,
    id: u32,
    on_piece: &mut impl FnMut(&str),
) {
    acc.push(id);
    emit_decoded_suffix(tokenizer, acc, at, true, on_piece);
}

/// Like [`stream_token`], but commits a whole SPAN of ids at once. Callers that already hold every
/// id of a chunk (diffusion's per-block `on_block` — the whole block's tokens are decided together)
/// use this so the new ids are decoded ONCE per span instead of once per id. Same UTF-8 holdback
/// semantics and same emitted bytes as feeding the ids through [`stream_token`] one at a time —
/// only the number of `decode` calls (and `on_piece` chunk boundaries) differs.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn stream_tokens(
    tokenizer: &impl StreamDecode,
    acc: &mut Vec<u32>,
    at: &mut StreamOffsets,
    ids: &[u32],
    on_piece: &mut impl FnMut(&str),
) {
    if ids.is_empty() {
        return;
    }
    acc.extend_from_slice(ids);
    emit_decoded_suffix(tokenizer, acc, at, true, on_piece);
}

/// Ends a stream: with `flush`, emits what [`emit_decoded_suffix`] is still holding back (an
/// incomplete UTF-8 tail, as the decoder's U+FFFD replacement), so a reply that ends inside a
/// character keeps those bytes, as llama.cpp's non-streamed reply does. Without it nothing is
/// emitted, which is what a streamed reply does (llama.cpp's final chunk is empty).
///
/// Every holder of a [`StreamOffsets`] calls this after its decode; `flush` comes from
/// [`tail_flush`] where a request is in hand.
pub(crate) fn finish_stream(
    tokenizer: &impl StreamDecode,
    acc: &[u32],
    at: &mut StreamOffsets,
    flush: bool,
    on_piece: &mut impl FnMut(&str),
) {
    if flush {
        emit_decoded_suffix(tokenizer, acc, at, false, on_piece);
    }
}

/// Whether the decode of `req` should flush its held tail: the request asked for it
/// ([`RequestCtx::with_tail_flush`](crate::sampling::RequestCtx::with_tail_flush)) and was not
/// stopped. Evaluated after the decode on every path, so a stop-sequence hit or a cancel skips
/// the flush.
pub(crate) fn tail_flush(req: Option<&crate::sampling::RequestCtx>) -> bool {
    req.is_some_and(|r| r.flushes_tail() && !r.aborted())
}

/// Shared tail of [`stream_token`]/[`stream_tokens`]: decode the unemitted tokens together with the
/// last emitted stretch, emit what they add to it, and, when `hold_incomplete`, hold back a trailing
/// `�` (a multi-byte char split across the token boundary) until it completes. [`finish_stream`]
/// passes false to emit it.
///
/// Only `acc[at.prefix..]` is decoded, never the whole accumulator. Re-decoding everything per
/// token made a reply's detokenization quadratic in its length, paid while the GPU waits.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn emit_decoded_suffix(
    tokenizer: &impl StreamDecode,
    acc: &[u32],
    at: &mut StreamOffsets,
    hold_incomplete: bool,
    on_piece: &mut impl FnMut(&str),
) {
    let Some(text) = tokenizer.decode_ids(&acc[at.prefix..]) else {
        return;
    };
    if hold_incomplete && text.ends_with('\u{FFFD}') {
        return;
    }
    let seen = if at.read > at.prefix {
        match tokenizer.decode_ids(&acc[at.prefix..at.read]) {
            Some(s) => s.len(),
            None => return,
        }
    } else {
        0
    };
    if text.len() > seen && text.is_char_boundary(seen) {
        on_piece(&text[seen..]);
        at.prefix = at.read;
        at.read = acc.len();
    }
}

/// Run `f` with per-op GPU profiling suppressed for its duration, restoring the prior state
/// afterward. Every backend's `warmup()` / startup path (`chat::vulkan`, `chat::diffusion`,
/// `parallel::init_slots`, `bench_vulkan`) needs this: the per-op profiling recorders read
/// `INFR_PROF_OPS` at CONSTRUCTION, and a throwaway warmup submit would otherwise pollute a later
/// bench's per-op aggregate. Extracted so the call sites can't drift (the Metal path deliberately
/// does NOT use it — the Metal backend reads its profile env at construction inside the warmup
/// generate itself; see `chat::metal`).
///
/// Toggles the process-global [`infr_prof_rt::set_profiling_suppressed`] flag (which the Vulkan
/// recorder ANDs into its `INFR_PROF_OPS` check) rather than mutating the `INFR_PROF_OPS` env var —
/// mutating the env table around a rayon-parallel forward is a data race, and `set_var` is
/// `unsafe` under edition 2024.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn with_profiling_suppressed<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            infr_prof_rt::set_profiling_suppressed(self.0);
        }
    }
    let _guard = Restore(infr_prof_rt::set_profiling_suppressed(true));
    f()
}

// Chat-template rendering (`render_chat_jinja`, `render_chat_user`) lives in the shared `infr-chat`
// crate — imported at the top of this module. There is NO fabricated-ChatML fallback: infr supports
// only models that ship a `tokenizer.chat_template`, so a missing/broken template is a hard error.

/// The error surfaced when a GGUF has no usable chat template (none embedded, or it failed to render).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn no_template_err() -> anyhow::Error {
    anyhow!(
        "model GGUF has no usable chat template (no `tokenizer.chat_template`, or it failed to \
         render — set INFR_DEBUG_CHAT=1 for details). infr requires an instruct model with an \
         embedded chat template."
    )
}

/// Locate the Qwen3-0.6B Q4_K_M GGUF in the HF Hub cache (or `INFR_TEST_MODEL`) for the model-backed
/// unit tests; `None` → the test self-skips. We use the shared HF cache everywhere now (no bespoke
/// local model dir).
#[cfg(test)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn test_qwen3_06b() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_MODEL") {
        // Never missing, but a value of the variable that is refused is refused here too.
        return infr_testkit::required_model(Some(std::path::PathBuf::from(p)), "INFR_TEST_MODEL");
    }
    test_hub_gguf("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf")
}

/// `file` from `repo` in the HF Hub cache, resolved exactly as `infr` itself finds the cache
/// (`HF_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME`, the home directory on every platform), or `None`
/// when it is not downloaded.
#[cfg(test)]
fn hub_cache_file(repo: &str, file: &str) -> Option<std::path::PathBuf> {
    infr_hub::Store::discover()
        .ok()
        .and_then(|s| s.snapshot_file(repo, file))
}

/// [`hub_cache_file`] for a required model: `None` means the test skips, but where
/// `INFR_TEST_REQUIRE_MODELS` requires models (the CI golden jobs set it) a missing file panics
/// instead, naming it — so a wrong cache path or a failed download cannot report green. The caller
/// prints its own skip line.
#[cfg(test)]
pub(crate) fn test_hub_gguf(repo: &str, file: &str) -> Option<std::path::PathBuf> {
    let policy = infr_testkit::RequireModels::from_env();
    let found = hub_cache_file(repo, file);
    if found.is_none() {
        if let Err(why) = policy.without_required(&format!("{repo}/{file}")) {
            panic!("{why}");
        }
    }
    found
}

/// [`hub_cache_file`] for a model deliberately OUTSIDE the CI golden set — one too big for the job
/// to download (the 17 GiB MoE). A model absent from every runner by design skips rather than fail
/// every run, unless `INFR_TEST_REQUIRE_MODELS` asks for optional models too. The skip line is
/// printed here, naming the test, so the callers print none of their own. The name is the calling
/// thread's, so this must be called on the test's own thread.
#[cfg(test)]
pub(crate) fn test_hub_gguf_optional(repo: &str, file: &str) -> Option<std::path::PathBuf> {
    infr_testkit::optional_model(hub_cache_file(repo, file), repo, file)
}

/// The token texts llama.cpp treats as end-of-generation wherever a vocabulary has them
/// (`llama_vocab::impl::load`, the `special_eog_ids` loop), verbatim. A declared EOS that is not
/// the turn terminator is common, and without the terminator in the stop set the model runs on
/// into an invented next turn.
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
pub(crate) fn add_chat_eos(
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
pub(crate) fn eog_ids(
    tokenizer: &Tokenizer,
    md: &infr_core::Metadata,
    vocab: usize,
) -> Result<Vec<u32>> {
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
    let matched: Vec<(&str, u32)> = names
        .iter()
        .filter_map(|&name| Some((name, tokenizer.token_to_id(name)?)))
        .filter(|&(_, id)| is_control(id))
        .collect();
    let has = |name: &str| matched.iter().any(|&(n, _)| n == name);
    let harmony = (has("<|call|>") || has("<|calls|>")) && (has("<|return|>") || has("<|flush|>"));
    let gemma4 = has("<|tool_response>");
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

/// Short human-readable kind name of a GGUF metadata value, for type-mismatch errors (never
/// dumping the contents of an array or string).
pub(crate) fn meta_value_kind(v: &infr_core::MetaValue) -> &'static str {
    match v {
        infr_core::MetaValue::Bool(_) => "a boolean",
        infr_core::MetaValue::U64(_) => "an unsigned integer",
        infr_core::MetaValue::I64(_) => "a signed integer",
        infr_core::MetaValue::F64(_) => "a float",
        infr_core::MetaValue::Str(_) => "a string",
        infr_core::MetaValue::Arr(_) => "an array",
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn md_u64(md: &infr_core::Metadata, key: &str) -> Result<Option<u64>> {
    let Some(v) = md.get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::U64(n) => Ok(Some(*n)),
        infr_core::MetaValue::I64(n) if *n >= 0 => Ok(Some(*n as u64)),
        infr_core::MetaValue::I64(n) => {
            anyhow::bail!("{key} is negative ({n}), expected a non-negative integer")
        }
        other => anyhow::bail!(
            "{key} is {}, not a non-negative integer",
            meta_value_kind(other)
        ),
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn meta_u64(g: &Gguf, key: &str) -> Result<Option<u64>> {
    md_u64(g.metadata(), key)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn md_u32(md: &infr_core::Metadata, key: &str) -> Result<Option<u32>> {
    let Some(n) = md_u64(md, key)? else {
        return Ok(None);
    };
    u32::try_from(n)
        .map(Some)
        .map_err(|_| anyhow!("{key} is {n}, exceeds u32::MAX ({})", u32::MAX))
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn meta_u32(g: &Gguf, key: &str) -> Result<Option<u32>> {
    md_u32(g.metadata(), key)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn md_u8(md: &infr_core::Metadata, key: &str) -> Result<Option<u8>> {
    let Some(n) = md_u64(md, key)? else {
        return Ok(None);
    };
    u8::try_from(n)
        .map(Some)
        .map_err(|_| anyhow!("{key} is {n}, exceeds u8::MAX ({})", u8::MAX))
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn meta_u8(g: &Gguf, key: &str) -> Result<Option<u8>> {
    md_u8(g.metadata(), key)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn meta_f64(g: &Gguf, key: &str) -> Result<Option<f64>> {
    let Some(v) = g.metadata().get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::F64(x) => Ok(Some(*x)),
        infr_core::MetaValue::U64(n) => Ok(Some(*n as f64)),
        infr_core::MetaValue::I64(n) => Ok(Some(*n as f64)),
        other => anyhow::bail!("{key} is {}, not a number", meta_value_kind(other)),
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn md_bool(md: &infr_core::Metadata, key: &str) -> Result<Option<bool>> {
    let Some(v) = md.get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::Bool(b) => Ok(Some(*b)),
        other => anyhow::bail!("{key} is {}, not a boolean", meta_value_kind(other)),
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn meta_bool(g: &Gguf, key: &str) -> Result<Option<bool>> {
    md_bool(g.metadata(), key)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn md_str<'a>(md: &'a infr_core::Metadata, key: &str) -> Result<Option<&'a str>> {
    let Some(v) = md.get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::Str(s) => Ok(Some(s.as_str())),
        other => anyhow::bail!("{key} is {}, not a string", meta_value_kind(other)),
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn md_arr<'a>(
    md: &'a infr_core::Metadata,
    key: &str,
) -> Result<Option<&'a [infr_core::MetaValue]>> {
    let Some(v) = md.get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::Arr(a) => Ok(Some(a.as_slice())),
        other => anyhow::bail!("{key} is {}, not an array", meta_value_kind(other)),
    }
}

/// Read `key` as an array of non-negative integers, validating every element so a mistyped array
/// or negative entry fails with `key` (and index) rather than silently falling back. Returns
/// `Ok(None)` when `key` is absent.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn md_u64_arr<'a>(
    md: &'a infr_core::Metadata,
    key: &str,
) -> Result<Option<&'a [infr_core::MetaValue]>> {
    let Some(arr) = md_arr(md, key)? else {
        return Ok(None);
    };
    for (i, v) in arr.iter().enumerate() {
        match v {
            infr_core::MetaValue::U64(_) => {}
            infr_core::MetaValue::I64(n) if *n >= 0 => {}
            infr_core::MetaValue::I64(n) => {
                anyhow::bail!("{key}[{i}] is negative ({n}), expected a non-negative integer");
            }
            other => {
                anyhow::bail!(
                    "{key}[{i}] is {}, not a non-negative integer",
                    meta_value_kind(other)
                );
            }
        }
    }
    Ok(Some(arr))
}

/// The length rule of llama.cpp's `get_key_or_arr(.., n_layer_all)`: a per-layer metadata array has
/// exactly `block_count` entries, so a longer one is refused as a shorter one is.
pub(crate) fn check_per_layer_len(key: &str, len: usize, n_layer_all: usize) -> Result<()> {
    if len != n_layer_all {
        anyhow::bail!("{key} has {len} entries; block_count is {n_layer_all}");
    }
    Ok(())
}

/// llama.cpp's `get_key_or_arr` for a per-layer float array: a numeric scalar broadcast to
/// `n_layer_all` entries, or an array of exactly `n_layer_all` numeric entries (`block_count`,
/// which counts any NextN layers: the reference compares against `n_layer_all`, and throws "wrong
/// array length" on a longer array as on a shorter one). Absent returns `Ok(None)`; a wrong type
/// on the value or any element, or a wrong length, is an error naming `key`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn meta_f32_per_layer(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
) -> Result<Option<Vec<f32>>> {
    let Some(v) = g.metadata().get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::Arr(a) => {
            check_per_layer_len(key, a.len(), n_layer_all)?;
            let mut out = Vec::with_capacity(n_layer_all);
            for (i, e) in a.iter().enumerate() {
                let Some(x) = e.as_f64() else {
                    anyhow::bail!("{key}[{i}] is {}, not a number", meta_value_kind(e));
                };
                out.push(x as f32);
            }
            Ok(Some(out))
        }
        other => {
            let Some(x) = other.as_f64() else {
                anyhow::bail!(
                    "{key} is {}, not a number or numeric array",
                    meta_value_kind(other)
                );
            };
            Ok(Some(vec![x as f32; n_layer_all]))
        }
    }
}

#[cfg(test)]
mod eog_tests {
    use super::*;
    use infr_core::{MetaValue, Metadata};
    use tokenizers::models::bpe::BPE;

    /// A tokenizer whose vocabulary is exactly `names`, id = position.
    fn vocab(names: &[&str]) -> Tokenizer {
        let v = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.to_string(), i as u32))
            .collect();
        Tokenizer::new(BPE::builder().vocab_and_merges(v, vec![]).build().unwrap())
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

    /// The stop set follows llama.cpp's end-of-generation rules (`llama_vocab::impl::load`):
    /// its whole text list rather than three names, the GGUF's own `eot` / `eom` ids, and its two
    /// exceptions. A Gemma `<end_of_turn>` or a Phi-3 `<|end|>` under a different declared EOS
    /// used to be no stop at all.
    #[test]
    fn eog_ids_follow_the_reference_rules() {
        // Gemma-3 / Phi-3 / Llama-3.1 terminators — none of them in the old three-name list.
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

    /// `md_u32` and `md_u8` accept values up to their type's maximum and reject overflow with the
    /// key name and offending value.
    #[test]
    fn narrowed_meta_integer_helpers_enforce_bounds() {
        let mut md = Metadata::default();
        assert_eq!(md_u32(&md, "k32").unwrap(), None);
        assert_eq!(md_u8(&md, "k8").unwrap(), None);

        md.kv
            .insert("k32".into(), MetaValue::U64(u64::from(u32::MAX)));
        assert_eq!(md_u32(&md, "k32").unwrap(), Some(u32::MAX));
        let over32 = u64::from(u32::MAX) + 1;
        md.kv.insert("k32".into(), MetaValue::U64(over32));
        let msg = md_u32(&md, "k32").unwrap_err().to_string();
        assert!(
            msg.contains("k32") && msg.contains(&over32.to_string()) && msg.contains("u32::MAX"),
            "{msg}"
        );

        md.kv
            .insert("k8".into(), MetaValue::U64(u64::from(u8::MAX)));
        assert_eq!(md_u8(&md, "k8").unwrap(), Some(u8::MAX));
        let over8 = u64::from(u8::MAX) + 1;
        md.kv.insert("k8".into(), MetaValue::U64(over8));
        let msg = md_u8(&md, "k8").unwrap_err().to_string();
        assert!(
            msg.contains("k8") && msg.contains(&over8.to_string()) && msg.contains("u8::MAX"),
            "{msg}"
        );
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use std::cell::Cell;
    use tokenizers::decoders::byte_fallback::ByteFallback;
    use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
    use tokenizers::decoders::fuse::Fuse;
    use tokenizers::decoders::sequence::Sequence as DecoderSequence;
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::DecoderWrapper;

    /// A byte-level BPE with one token per byte and no merges, so every multi-byte character is
    /// split across tokens.
    fn byte_level() -> Tokenizer {
        let mut chars: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        chars.sort_unstable();
        let vocab = chars
            .iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), i as u32))
            .collect();
        let mut tok = Tokenizer::new(
            BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tok.with_pre_tokenizer(Some(ByteLevel::default()));
        tok.with_decoder(Some(ByteLevelDecoder::default()));
        tok
    }

    /// A SentencePiece vocabulary as a GGUF describes it: `▁`-prefixed pieces, `<0xXX>` byte
    /// pieces (so a multi-byte character can span several tokens) and a CONTROL `<s>` that decoding
    /// skips.
    fn spm_metadata(add_space_prefix: bool) -> infr_core::Metadata {
        use infr_core::MetaValue;
        let mut pieces: Vec<String> = ["<unk>", "<s>", "▁", "▁Hello", "▁world", "!", "a"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        pieces.extend((0..=255u8).map(|b| format!("<0x{b:02X}>")));
        let types = pieces
            .iter()
            .map(|p| {
                MetaValue::U64(match p.as_str() {
                    "<s>" => 3,
                    p if p.starts_with("<0x") => 6,
                    _ => 1,
                })
            })
            .collect();
        let mut md = infr_core::Metadata::default();
        for (k, v) in [
            ("tokenizer.ggml.model", MetaValue::Str("llama".into())),
            ("tokenizer.ggml.token_type", MetaValue::Arr(types)),
            (
                "tokenizer.ggml.scores",
                MetaValue::Arr(pieces.iter().map(|_| MetaValue::F64(0.0)).collect()),
            ),
            (
                "tokenizer.ggml.tokens",
                MetaValue::Arr(pieces.into_iter().map(MetaValue::Str).collect()),
            ),
            (
                "tokenizer.ggml.add_space_prefix",
                MetaValue::Bool(add_space_prefix),
            ),
        ] {
            md.kv.insert(k.into(), v);
        }
        md
    }

    /// That vocabulary built by the loader itself, so the decoder chain is the one an SPM GGUF
    /// really gets.
    fn spm_gguf(add_space_prefix: bool) -> Tokenizer {
        crate::tokenizer::tokenizer_from_metadata(&spm_metadata(add_space_prefix)).unwrap()
    }

    /// The same vocabulary with the decoder an HF Llama-2 `tokenizer.json` ships: `▁` → space,
    /// byte fallback, fuse, then strip ONE leading space. The strip runs on the fused text, so the
    /// first token's space is dropped and every later one is kept — a decoder whose output depends
    /// on where the decode starts, which is what a windowed decode has to get right.
    fn spm_sidecar() -> Tokenizer {
        use tokenizers::decoders::strip::Strip;
        use tokenizers::normalizers::replace::Replace;
        let mut tok = spm_gguf(false);
        tok.with_decoder(Some(DecoderSequence::new(vec![
            DecoderWrapper::Replace(Replace::new("▁", " ").unwrap()),
            DecoderWrapper::ByteFallback(ByteFallback::default()),
            DecoderWrapper::Fuse(Fuse::default()),
            DecoderWrapper::Strip(Strip::new(' ', 1, 0)),
        ])));
        tok
    }

    /// The previous algorithm, kept as the oracle: decode the whole accumulator on every token and
    /// emit what lies past the last emitted byte.
    fn full_decode_stream(tok: &Tokenizer, ids: &[u32]) -> Vec<String> {
        let mut chunks = Vec::new();
        let mut printed = 0usize;
        for n in 1..=ids.len() {
            let full = tok.decode(&ids[..n], true).unwrap();
            if !full.ends_with('\u{FFFD}') && full.len() > printed && full.is_char_boundary(printed)
            {
                chunks.push(full[printed..].to_string());
                printed = full.len();
            }
        }
        chunks
    }

    fn incremental_stream(tok: &impl StreamDecode, ids: &[u32]) -> Vec<String> {
        let mut chunks = Vec::new();
        let (mut acc, mut at) = (Vec::new(), StreamOffsets::default());
        for &id in ids {
            stream_token(tok, &mut acc, &mut at, id, &mut |p: &str| {
                chunks.push(p.to_string())
            });
        }
        chunks
    }

    /// Deterministic ids in `0..n` (xorshift), so a failure reproduces.
    fn random_ids(n: u32, len: usize, seed: u64) -> Vec<u32> {
        let mut rng = rngr::XorShift64::new(seed);
        (0..len)
            .map(|_| (rng.next_u64() % n as u64) as u32)
            .collect()
    }

    /// The incremental decode emits exactly what decoding the whole accumulator on every token
    /// did — the same chunks, so the same bytes — on the cases where it could differ: multi-byte
    /// characters split across tokens (held back until whole), the decoders SPM GGUFs get with and
    /// without `add_space_prefix`, a decoder whose output depends on where the decode starts (the
    /// Llama-2 `tokenizer.json` chain, see [`spm_sidecar`]), skipped special tokens, invalid byte
    /// runs, and long random streams.
    #[test]
    fn incremental_stream_matches_full_decode() {
        let bl = byte_level();
        let spms = [spm_gguf(false), spm_gguf(true), spm_sidecar()];
        let text = "héllo 😁 世界, naïve café — ok";
        let mut cases: Vec<(&Tokenizer, Vec<u32>)> =
            vec![(&bl, bl.encode(text, false).unwrap().get_ids().to_vec())];
        for spm in &spms {
            cases.push((spm, spm.encode(text, false).unwrap().get_ids().to_vec()));
            cases.push((spm, vec![2, 3, 1, 4, 1, 1, 5, 3]));
        }
        for seed in 1..=6u64 {
            cases.push((&bl, random_ids(bl.get_vocab_size(true) as u32, 600, seed)));
            for spm in &spms {
                cases.push((spm, random_ids(spm.get_vocab_size(true) as u32, 600, seed)));
            }
        }
        for (i, (tok, ids)) in cases.iter().enumerate() {
            let want = full_decode_stream(tok, ids);
            assert!(!want.is_empty(), "case {i} emitted nothing to compare");
            assert_eq!(incremental_stream(*tok, ids), want, "case {i}");
        }
    }

    /// Counts the ids handed to the decoder.
    struct Counting<'a>(&'a Tokenizer, Cell<usize>);

    impl StreamDecode for Counting<'_> {
        fn decode_ids(&self, ids: &[u32]) -> Option<String> {
            self.1.set(self.1.get() + ids.len());
            self.0.decode_ids(ids)
        }
    }

    /// Streaming a reply decodes a bounded number of ids per token, not the whole reply so far.
    /// At this length the whole-accumulator decode handed the decoder n(n+1)/2 ids — about two
    /// thousand per token on average.
    #[test]
    fn streaming_decode_work_is_linear() {
        let tok = byte_level();
        let n = 4000;
        let text = "fn main() { println!(\"héllo, 世界\"); } ".repeat(n / 30 + 1);
        let enc = tok.encode(text.as_str(), false).unwrap();
        let ids = &enc.get_ids()[..n];
        let counting = Counting(&tok, Cell::new(0));
        let out: String = incremental_stream(&counting, ids).concat();
        assert_eq!(
            out,
            tok.decode(ids, true).unwrap().trim_end_matches('\u{FFFD}')
        );
        let decoded = counting.1.get();
        assert!(
            decoded <= 8 * n,
            "{decoded} ids decoded to stream {n} tokens"
        );
    }

    /// `ids` streamed through [`stream_token`], then ended with [`finish_stream`] under `flush`:
    /// everything emitted, in order.
    fn stream_and_finish(tok: &impl StreamDecode, ids: &[u32], flush: bool) -> Vec<String> {
        let mut chunks = Vec::new();
        let (mut acc, mut at) = (Vec::new(), StreamOffsets::default());
        for &id in ids {
            stream_token(tok, &mut acc, &mut at, id, &mut |p: &str| {
                chunks.push(p.to_string())
            });
        }
        finish_stream(tok, &acc, &mut at, flush, &mut |p: &str| {
            chunks.push(p.to_string())
        });
        chunks
    }

    /// A reply that ends inside a multi-byte character keeps its bytes as the decoder's U+FFFD
    /// when the stream is told to flush, and emits nothing more when it is not.
    #[test]
    fn a_byte_level_stream_ending_mid_character_flushes_one_replacement() {
        let tok = byte_level();
        let ids = tok.encode("a世", false).unwrap().get_ids().to_vec();
        // The pre-tokenizer's prefix space, "a", then the three bytes of 世, a token each.
        assert_eq!(ids.len(), 5);
        let cut = &ids[..4]; // the first two bytes of 世
        assert_eq!(stream_and_finish(&tok, cut, true), [" ", "a", "\u{FFFD}"]);
        assert_eq!(stream_and_finish(&tok, cut, false), [" ", "a"]);
    }

    /// ByteFallback decodes each byte of an incomplete sequence to its own U+FFFD, so the flush
    /// emits one per held byte.
    #[test]
    fn an_spm_stream_ending_mid_character_flushes_one_replacement_per_byte() {
        let tok = spm_gguf(false);
        let byte = |b: u32| 7 + b; // `<0x00>` is id 7, after the seven pieces before the bytes
        let ids = [6, byte(0xE4), byte(0xB8)]; // "a", then the first two bytes of 世
        assert_eq!(
            stream_and_finish(&tok, &ids, true),
            ["a", "\u{FFFD}\u{FFFD}"]
        );
        assert_eq!(stream_and_finish(&tok, &ids, false), ["a"]);
    }

    /// A stream that ends on a whole character has nothing held, so flushing adds nothing.
    #[test]
    fn flushing_a_complete_stream_emits_nothing_more() {
        let byte_level = byte_level();
        let spm = spm_gguf(false);
        let whole = byte_level.encode("a世", false).unwrap().get_ids().to_vec();
        let spm_whole = [6, 7 + 0xE4, 7 + 0xB8, 7 + 0x96];
        for (tok, ids) in [(&byte_level, &whole[..]), (&spm, &spm_whole[..])] {
            let without = stream_and_finish(tok, ids, false);
            let want = tok.decode_ids(ids).unwrap();
            assert!(want.ends_with("a世"), "{want:?}");
            assert_eq!(without.concat(), want);
            assert_eq!(stream_and_finish(tok, ids, true), without);
        }
    }

    #[test]
    fn with_profiling_suppressed_restores_state_on_panic_unwind() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        let before = infr_prof_rt::set_profiling_suppressed(false);
        struct RestoreAfterTest(bool);
        impl Drop for RestoreAfterTest {
            fn drop(&mut self) {
                infr_prof_rt::set_profiling_suppressed(self.0);
            }
        }
        let _restore = RestoreAfterTest(before);

        assert!(!infr_prof_rt::profiling_suppressed());
        let res = catch_unwind(AssertUnwindSafe(|| {
            crate::with_profiling_suppressed(|| {
                assert!(infr_prof_rt::profiling_suppressed());
                panic!("simulated warmup panic");
            });
        }));
        assert!(res.is_err(), "panic must propagate");
        assert!(
            !infr_prof_rt::profiling_suppressed(),
            "profiling suppression must be restored to false after unwind"
        );

        // Nested suppression: inner panic must restore outer `true`, outer exit restores `false`.
        crate::with_profiling_suppressed(|| {
            assert!(infr_prof_rt::profiling_suppressed());
            let inner = catch_unwind(AssertUnwindSafe(|| {
                crate::with_profiling_suppressed(|| {
                    assert!(infr_prof_rt::profiling_suppressed());
                    panic!("nested panic");
                });
            }));
            assert!(inner.is_err());
            assert!(
                infr_prof_rt::profiling_suppressed(),
                "nested unwind must restore the outer suppressed=true state"
            );
        });
        assert!(
            !infr_prof_rt::profiling_suppressed(),
            "outer exit must restore false"
        );
    }
}
