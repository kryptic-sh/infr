//! The OpenAI-shaped renderer `infr serve` uses: prompts, constraints and token bytes from a
//! GGUF's tokenizer and chat template, without a loaded model.
use super::template_err;
use crate::{Route, StreamDecode, byte_level_bytes, hex_byte_token};
use anyhow::{Context, Result};

/// How the model at `path` writes its tool calls, for a caller with no [`OaiRenderer`]. The
/// vocabulary (the `tokenizer.json` at `tokenizer_path`, or the GGUF's) is only loaded when the
/// template is one that writes Mistral's calls, harmony's messages or Cohere2MoE's blocks.
///
/// # Errors
///
/// The GGUF, the template file or the tokenizer cannot be read.
pub fn output_format_of(
    path: &std::path::Path,
    tokenizer_path: Option<&std::path::Path>,
    ecfg: &crate::EngineConfig,
) -> Result<infr_chat::OutputFormat> {
    use infr_core::WeightSource;
    let file = ecfg
        .chat
        .template_file
        .as_deref()
        .map(infr_chat::load_template_file)
        .transpose()?;
    let gguf = infr_gguf::Gguf::open(path).context("open gguf")?;
    let template = file
        .as_deref()
        .or_else(|| gguf.metadata().str("tokenizer.chat_template"));
    if !template.is_some_and(infr_chat::OutputFormat::template_may_be_marked) {
        return Ok(infr_chat::OutputFormat::Tagged);
    }
    let tokenizer = crate::tokenizer::load_tokenizer(&gguf, tokenizer_path)?;
    Ok(infr_chat::OutputFormat::detect(template, &tokenizer))
}

/// Standalone OpenAI-shaped prompt renderer over a GGUF's own chat template — tool specs and prior
/// tool calls/results included (`infr_chat::render_chat_oai`). Model-independent: the serve-side
/// render for seam-backed [`ChatModel`](super::ChatModel)s, so serve never needs a loaded model
/// just to render.
pub struct OaiRenderer {
    gguf: infr_gguf::Gguf,
    tokenizer: tknz::Tokenizer,
    /// The tokenizer's route (see [`crate::decoder_route`]), which decides how a token's text
    /// maps back to bytes in [`token_bytes`].
    route: Route,
    eos: Option<u32>,
    /// All end-of-generation ids (`eos` plus chat/EOT/EOM stop tokens from `eog::eog_ids`),
    /// passed to `mskr` so constrained replies can terminate on any chat EOG token rather than
    /// masking them to `-inf`.
    eos_ids: Vec<u32>,
    /// Validated `tokenizer.ggml.bos_token_id`, if present in the GGUF. Checked at open time so
    /// [`Self::with_bos`] stays infallible and keeps its public signature.
    bos_id: Option<u32>,
    /// Whether [`Self::with_bos`] prepends the BOS token, validated from
    /// `tokenizer.ggml.add_bos_token` (or `tokenizer.ggml.model == "llama"` when absent) at open
    /// time so mistyped metadata fails on open instead of silently defaulting.
    add_bos: bool,
    /// How the model writes its tool calls, told at open time from the template and vocabulary.
    format: infr_chat::OutputFormat,
    /// Forced tool-call and `response_format` constraints, sharing one tokenizer environment
    /// across requests.
    tools: crate::grammar::ToolConstrainer,
    /// The engine configuration this renderer was opened with — `infr-chat`'s renderer reads
    /// `sampling.think` / `debug.chat` off it. Held as the `Arc` the caller resolved in
    /// `main()`, borrowed at the render site.
    ecfg: std::sync::Arc<crate::EngineConfig>,
    /// Override chat template loaded once at open from `ecfg.chat.template_file`, if set.
    chat_template: Option<String>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl OaiRenderer {
    pub fn open(path: &std::path::Path, ecfg: std::sync::Arc<crate::EngineConfig>) -> Result<Self> {
        Self::open_with_tokenizer(path, None, ecfg)
    }

    /// [`OaiRenderer::open`] for a model whose tokenizer is the `tokenizer.json` at
    /// `tokenizer_path` — pass the same path the model was loaded with, so the rendered prompt and
    /// the tool-call grammar use the vocabulary generation uses.
    pub fn open_with_tokenizer(
        path: &std::path::Path,
        tokenizer_path: Option<&std::path::Path>,
        ecfg: std::sync::Arc<crate::EngineConfig>,
    ) -> Result<Self> {
        let chat_template = ecfg
            .chat
            .template_file
            .as_deref()
            .map(infr_chat::load_template_file)
            .transpose()?;
        let gguf = infr_gguf::Gguf::open(path).context("open gguf")?;
        let tokenizer = crate::tokenizer::load_tokenizer(&gguf, tokenizer_path)?;
        // Raw metadata (NOT Config::from_gguf — that parser is dense-only and rejects qwen35).
        let eos = {
            use infr_core::WeightSource;
            crate::eos_token_id(gguf.metadata())?
        };
        let vocab = tokenizer.vocab_size();
        let mut eos_ids = Vec::new();
        if let Some(id) = eos
            && (id as usize) < vocab
        {
            eos_ids.push(id);
        }
        {
            use infr_core::WeightSource;
            for id in crate::eog_ids(&tokenizer, gguf.metadata(), vocab)? {
                if !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }
        }
        let bos_id = crate::meta_u32(&gguf, "tokenizer.ggml.bos_token_id")?;
        // A GGUF normally states this; without the key the fallback is "on" for SentencePiece
        // (`llama`) and "off" for everything else, which leaves the prompt alone rather than
        // prepending a token it may not know. That matches llama.cpp's `llama_vocab::load`
        // defaults for `llama`, plain `gpt2` BPE (Qwen, SmolLM), `t5` and `rwkv`, but not for:
        // `gpt2` with the `llama-bpe` pre-tokenizer group (Llama-3, Falcon3, LFM2, ...),
        // `tekken` or `chameleon`, and `bert`, where llama.cpp adds a BOS and this does not; and
        // the `gemma4` pre-tokenizer, where llama.cpp adds one even when the key says false.
        let add_bos = match crate::meta_bool(&gguf, "tokenizer.ggml.add_bos_token")? {
            Some(b) => b,
            None => {
                use infr_core::WeightSource;
                crate::md_str(gguf.metadata(), "tokenizer.ggml.model")? == Some("llama")
            }
        };
        let route = tokenizer.route();
        let format = {
            use infr_core::WeightSource;
            let template = chat_template
                .as_deref()
                .or_else(|| gguf.metadata().str("tokenizer.chat_template"));
            infr_chat::OutputFormat::detect(template, &tokenizer)
        };
        Ok(Self {
            gguf,
            tokenizer,
            route,
            eos,
            eos_ids,
            bos_id,
            add_bos,
            format,
            tools: crate::grammar::ToolConstrainer::for_format(format),
            ecfg,
            chat_template,
        })
    }

    /// How this model writes its tool calls.
    pub fn output_format(&self) -> infr_chat::OutputFormat {
        self.format
    }

    /// The engine configuration this renderer holds (see the `ecfg` field) — the serve adapter
    /// reads `sampling.max_new` off it for a request that names no budget.
    pub fn engine_cfg(&self) -> &std::sync::Arc<crate::EngineConfig> {
        &self.ecfg
    }

    /// `prompt` with the model's BOS token in front when the GGUF asks for one and the prompt does
    /// not already start with it — for raw text completion, where no chat template supplies it.
    pub fn with_bos(&self, prompt: &str) -> String {
        let bos = self
            .add_bos
            .then_some(self.bos_id)
            .flatten()
            .and_then(|id| self.tokenizer.id_to_token(tknz::TokenId::new(id)));
        match bos {
            Some(b) if !prompt.starts_with(b) => format!("{b}{prompt}"),
            _ => prompt.to_string(),
        }
    }

    /// Tokenize `text` for embeddings with the GGUF's `add_bos_token` / `add_eos_token` rules.
    pub fn encode_for_embedding(&self, text: &str) -> Result<Vec<u32>> {
        crate::tokenizer::encode_with_gguf_specials(&self.gguf, &self.tokenizer, self.eos, text)
    }

    pub fn render(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
    ) -> Result<String> {
        let enabled = infr_chat::thinking_enabled(&self.ecfg);
        self.render_thinking(messages, tools, infr_chat::ThinkingVars::flag(enabled))
    }

    /// The chat template prompts are rendered with: the override, else the file's own.
    fn template(&self) -> Option<&str> {
        use infr_core::WeightSource;
        self.chat_template
            .as_deref()
            .or_else(|| self.gguf.metadata().str("tokenizer.chat_template"))
    }

    /// What the chat template does with the thinking variables, `None` where it is not known
    /// (see [`infr_chat::thinking_support`]).
    pub fn thinking_support(&self) -> Option<std::sync::Arc<infr_chat::ThinkingSupport>> {
        infr_chat::thinking_support(self.template()?)
    }

    /// Whether the chat template renders a system message that follows other turns where it
    /// stands, `None` where it is not known (see [`infr_chat::takes_later_system`]).
    pub fn takes_later_system(&self) -> Option<bool> {
        infr_chat::takes_later_system(self.template()?)
    }

    /// Whether the chat template renders a `tool` result message, `None` where it is not known
    /// (see [`infr_chat::renders_tool_result`]).
    pub fn renders_tool_result(&self) -> Option<bool> {
        infr_chat::renders_tool_result(self.template()?)
    }

    /// Whether the chat template renders a `tool` result message when a system message stands
    /// between the call and the result, `None` where it is not known
    /// (see [`infr_chat::renders_tool_result_across_system`]).
    pub fn renders_tool_result_across_system(&self) -> Option<bool> {
        infr_chat::renders_tool_result_across_system(self.template()?)
    }

    /// Whether the model may reason, by its template and vocabulary
    /// (see [`infr_chat::may_reason`]).
    pub fn may_reason(&self) -> bool {
        let vocabulary_opens = infr_chat::REASONING_OPENERS
            .iter()
            .any(|m| self.tokenizer.token_to_id(m).is_some());
        infr_chat::may_reason(
            self.template(),
            self.thinking_support().is_some(),
            vocabulary_opens,
        )
    }

    /// [`Self::render`] with the reasoning one request asks for, whatever `sampling.think`
    /// says. Off is [`Self::render_no_think`].
    ///
    /// # Errors
    ///
    /// The chat template fails to render.
    pub fn render_as(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
        thinking: infr_chat::Thinking,
    ) -> Result<String> {
        if thinking == infr_chat::Thinking::Off {
            return self.render_no_think(messages, tools);
        }
        self.render_thinking(messages, tools, thinking.vars(None))
    }

    /// [`Self::render`] with the model's reasoning switched off for this one prompt, whatever
    /// `sampling.think` says — for a reply that must be nothing but grammar-constrained JSON.
    ///
    /// The switch is what [`Self::thinking_support`] found it to be, `enable_thinking` false
    /// where it found none. A template that ignores it still prefills an open `<think>`: that
    /// block is closed here, empty, the way thinking templates close it themselves when told not
    /// to think, so the reply starts at the answer.
    pub fn render_no_think(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
    ) -> Result<String> {
        let vars = infr_chat::Thinking::Off.vars(self.thinking_support().as_deref());
        Ok(close_prefilled_think(
            self.render_thinking(messages, tools, vars)?,
        ))
    }

    fn render_thinking(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
        thinking: infr_chat::ThinkingVars,
    ) -> Result<String> {
        infr_chat::render_chat_oai_thinking_with(
            &self.gguf,
            &self.tokenizer,
            self.eos,
            self.chat_template.as_deref(),
            messages,
            tools,
            true,
            &self.ecfg,
            thinking,
        )
        .map_err(|e| template_err(e, self.ecfg.chat.template_file.as_deref()))
    }

    /// Build the FORCED tool-call grammar constraint for this model's tokenizer (see
    /// [`crate::grammar::ToolConstrainer`]); `None` for auto/none/absent tool_choice. One call at
    /// most when `single_tool_call` is true (`parallel_tool_calls: false`), else as many as the
    /// format writes in one block.
    pub fn tool_constraint(
        &self,
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&infr_chat::ToolChoice>,
        single_tool_call: bool,
    ) -> Result<Option<crate::grammar::Constraint>> {
        let vocab = self.tokenizer.vocab_size();
        self.tools.constraint(
            &self.tokenizer,
            vocab,
            &self.eos_ids,
            tools,
            tool_choice,
            single_tool_call,
        )
    }

    /// The `response_format` constraint for this model's tokenizer: a JSON value matching
    /// `schema`, or tool calls when `tools` are offered and callable, limited to one call when
    /// `single_tool_call` is true (see [`crate::grammar::ToolConstrainer::response_constraint`]).
    ///
    /// # Errors
    ///
    /// The schema or a tool schema is refused by the grammar engine, or the tokenizer environment
    /// cannot be built.
    pub fn response_constraint(
        &self,
        schema: &serde_json::Value,
        tools: Option<&serde_json::Value>,
        single_tool_call: bool,
    ) -> Result<crate::grammar::Constraint> {
        let vocab = self.tokenizer.vocab_size();
        self.tools.response_constraint(
            &self.tokenizer,
            vocab,
            &self.eos_ids,
            schema,
            tools,
            single_tool_call,
        )
    }

    /// Build the [`crate::grammar::Constraint`] for a Responses API `custom` tool's grammar.
    ///
    /// # Errors
    ///
    /// The grammar is malformed or rejected by the grammar engine (blamed on `tools`), or the
    /// tokenizer environment cannot be built.
    pub fn custom_tool_constraint(
        &self,
        syntax: infr_chat::GrammarSyntax,
        definition: &str,
    ) -> Result<crate::grammar::Constraint> {
        let vocab = self.tokenizer.vocab_size();
        self.tools
            .custom_constraint(&self.tokenizer, vocab, &self.eos_ids, syntax, definition)
    }

    /// Validate that a Responses API `custom` tool's grammar compiles cleanly against this
    /// model's tokenizer.
    ///
    /// # Errors
    ///
    /// The grammar is malformed or rejected by the grammar engine (blamed on `tools`), or the
    /// tokenizer environment cannot be built.
    pub fn validate_custom_grammar(
        &self,
        syntax: infr_chat::GrammarSyntax,
        definition: &str,
    ) -> Result<()> {
        let vocab = self.tokenizer.vocab_size();
        self.tools.validate_custom_grammar(
            &self.tokenizer,
            vocab,
            &self.eos_ids,
            syntax,
            definition,
        )
    }

    /// How many tokens `prompt` is, tokenized exactly as the generation paths tokenize a rendered
    /// prompt (`SeamModel::encode`: special tokens parsed, nothing added).
    pub fn count_tokens(&self, prompt: &str) -> Result<usize> {
        Ok(self.encode_ids(prompt)?.len())
    }

    /// Tokenize `text` with special tokens parsed and nothing added, matching `SeamModel::encode`.
    ///
    /// # Errors
    ///
    /// The tokenizer fails to encode `text`.
    pub fn encode_ids(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?
            .into_iter()
            .map(tknz::TokenId::as_u32)
            .collect())
    }

    /// Detokenize ids (markers preserved) — the serve-side parse of a constrained tool-call body.
    pub fn decode_ids(&self, ids: &[u32]) -> Result<String> {
        let tids: Vec<tknz::TokenId> = ids.iter().copied().map(tknz::TokenId::new).collect();
        self.tokenizer
            .decode(&tids, false)
            .map_err(|e| anyhow::anyhow!("decode: {e}"))
    }

    /// One token's decoded text and exact bytes, for the `logprobs` reply fields. A byte-fallback
    /// token that only completes in context comes back as its raw byte with a replacement
    /// character in the text, rather than the replacement character's own three bytes.
    pub fn token_text(&self, id: u32) -> Option<(String, Vec<u8>)> {
        let bytes = token_bytes(&self.tokenizer, self.route, id)?;
        Some((String::from_utf8_lossy(&bytes).into_owned(), bytes))
    }

    /// Whether `id` is a special token that streamed text leaves out: the stream decodes with
    /// special tokens skipped, so such a token adds nothing to a reply. A token that decodes to
    /// nothing either way (a lone word-boundary marker) is not one.
    pub fn token_is_hidden(&self, id: u32) -> bool {
        let tid = tknz::TokenId::new(id);
        let text = |skip: bool| self.tokenizer.decode(&[tid], skip).ok();
        text(true).is_some_and(|t| t.is_empty()) && text(false).is_some_and(|t| !t.is_empty())
    }
}

/// `prompt`, rendered with reasoning off, with the `<think>` block a template left open closed
/// empty.
fn close_prefilled_think(mut prompt: String) -> String {
    if infr_chat::prompt_prefills_think(&prompt) {
        prompt.push_str("\n</think>\n\n");
    }
    prompt
}

/// A token's raw bytes, by the decoder's `route`: a `<0xXX>` token unpacked where the decoder has
/// the byte fallback (anywhere else it is six characters of text), the byte-level alphabet mapped
/// back where the decoder is byte-level, and everything else decoded through the decoder. A
/// SentencePiece piece such as `ón` is spelled with characters that also sit in the byte-level
/// alphabet, so the decoder, not the characters, picks the mapping.
fn token_bytes(tok: &tknz::Tokenizer, route: Route, id: u32) -> Option<Vec<u8>> {
    let tid = tknz::TokenId::new(id);
    if let Some(raw) = tok.id_to_token(tid) {
        let bytes = match route {
            Route::ByteFallback => hex_byte_token(raw).map(|byte| vec![byte]),
            Route::ByteLevel => byte_level_bytes(raw),
            Route::Text => None,
        };
        if bytes.is_some() {
            return bytes;
        }
    }
    tok.decode(&[tid], true).ok().map(String::into_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::loader::{MetaValue, Metadata};

    #[test]
    fn logprob_token_bytes_map_the_byte_level_alphabet() {
        assert_eq!(hex_byte_token("<0xE4>"), Some(0xE4));
        assert_eq!(hex_byte_token("<0x4>"), None);
        assert_eq!(hex_byte_token("<0xZZ>"), None);
        // GPT-2's `Ġ` is a space, and its private-use chars are the bytes with no printable form.
        assert_eq!(byte_level_bytes("Ġhello"), Some(b" hello".to_vec()));
        assert_eq!(byte_level_bytes("Ċ"), Some(vec![b'\n']));
        // SentencePiece's `▁` is not in the byte-level alphabet: the decoder handles it.
        assert_eq!(byte_level_bytes("▁hello"), None);
        assert_eq!(byte_level_bytes("日本語"), None);
    }

    fn synthetic_vocab(
        model: &str,
        tokens: &[&str],
        extra: Vec<(&str, MetaValue)>,
    ) -> tknz::Tokenizer {
        let mut md = Metadata::default();
        md.kv
            .insert("tokenizer.ggml.model".into(), MetaValue::Str(model.into()));
        md.kv.insert(
            "tokenizer.ggml.tokens".into(),
            MetaValue::Arr(
                tokens
                    .iter()
                    .map(|t| MetaValue::Str(t.to_string()))
                    .collect(),
            ),
        );
        for (k, v) in extra {
            md.kv.insert(k.into(), v);
        }
        crate::tokenizer::tokenizer_from_metadata(&md).expect("synthetic vocab")
    }

    /// A literal `<0x41>` piece is one byte only where the decoder has the byte fallback:
    /// elsewhere it is six characters of text.
    #[test]
    fn hex_byte_pieces_are_bytes_only_under_the_byte_fallback() {
        let spm = synthetic_vocab(
            "llama",
            &["<unk>", "<0x41>"],
            vec![(
                "tokenizer.ggml.scores",
                MetaValue::Arr([0.0, -1.0].map(MetaValue::F64).to_vec()),
            )],
        );
        assert_eq!(token_bytes(&spm, spm.route(), 1), Some(vec![0x41]));
        let plain = tknz::Tokenizer::builder(spm.model().clone())
            .normalizer(spm.normalizer().clone())
            .pre_tokenizer(spm.pre_tokenizer().cloned())
            .decoder(tknz::Decoder::Fuse)
            .build()
            .unwrap();
        assert_eq!(
            token_bytes(&plain, plain.route(), 1),
            Some(b"<0x41>".to_vec())
        );

        let bpe = synthetic_vocab(
            "gpt2",
            &["a", "<0x41>"],
            vec![("tokenizer.ggml.merges", MetaValue::Arr(Vec::new()))],
        );
        assert_eq!(token_bytes(&bpe, bpe.route(), 1), Some(b"<0x41>".to_vec()));
    }

    /// An SPM piece spelled only with characters of GPT-2's byte alphabet (`ó` is U+00F3, a byte
    /// there) is still its own UTF-8, while a byte-level token is mapped back through the
    /// alphabet, down to a lone byte that is no text of its own.
    #[test]
    fn logprob_bytes_follow_the_decoder_not_the_characters() {
        let spm = synthetic_vocab(
            "llama",
            &["<unk>", "\u{f3}n"],
            vec![(
                "tokenizer.ggml.scores",
                MetaValue::Arr([0.0, -1.0].map(MetaValue::F64).to_vec()),
            )],
        );
        assert_eq!(spm.route(), Route::ByteFallback);
        assert_eq!(
            token_bytes(&spm, spm.route(), 1),
            Some("\u{f3}n".as_bytes().to_vec())
        );

        let bpe = synthetic_vocab(
            "gpt2",
            &["a", "\u{0120}hello", "\u{c3}\u{b3}n", "\u{c3}"],
            vec![("tokenizer.ggml.merges", MetaValue::Arr(Vec::new()))],
        );
        assert_eq!(bpe.route(), Route::ByteLevel);
        assert_eq!(token_bytes(&bpe, bpe.route(), 1), Some(b" hello".to_vec()));
        assert_eq!(
            token_bytes(&bpe, bpe.route(), 2),
            Some("\u{f3}n".as_bytes().to_vec())
        );
        // A lone lead byte is no text of its own: only the alphabet gives it back as `0xC3`, where
        // the decoder would hand back a replacement character.
        assert_eq!(token_bytes(&bpe, bpe.route(), 3), Some(vec![0xC3]));
    }

    /// `OaiRenderer::open_with_tokenizer` refuses a mistyped `bos_token_id` or `eos_token_id`
    /// naming the key, while a valid GGUF opens cleanly and applies its BOS token.
    #[test]
    fn oai_renderer_refuses_mistyped_token_ids() {
        use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
        let ecfg = std::sync::Arc::new(crate::EngineConfig::default());
        let build = |bos: Meta, eos: Meta| SyntheticModel {
            meta: vec![
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Meta::StrArr(vec!["<bos>".into(), "<eos>".into(), "hello".into()]),
                ),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(true)),
                ("tokenizer.ggml.bos_token_id".into(), bos),
                ("tokenizer.ggml.eos_token_id".into(), eos),
            ],
            tensors: Vec::new(),
        };

        let ok_tmp = TempGguf::write("oai-tok-ok", &build(Meta::U32(0), Meta::U32(1)));
        let renderer = OaiRenderer::open_with_tokenizer(ok_tmp.path(), None, ecfg.clone())
            .expect("valid GGUF opens cleanly");
        assert_eq!(renderer.with_bos("hello"), "<bos>hello");

        let bad_bos = TempGguf::write(
            "oai-tok-bad-bos",
            &build(Meta::Str("0".into()), Meta::U32(1)),
        );
        let Err(err) = OaiRenderer::open_with_tokenizer(bad_bos.path(), None, ecfg.clone()) else {
            panic!("mistyped bos_token_id must be refused");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tokenizer.ggml.bos_token_id") && msg.contains("not a"),
            "unexpected error for mistyped bos_token_id: {msg}"
        );

        let bad_eos = TempGguf::write(
            "oai-tok-bad-eos",
            &build(Meta::U32(0), Meta::Str("1".into())),
        );
        let Err(err) = OaiRenderer::open_with_tokenizer(bad_eos.path(), None, ecfg.clone()) else {
            panic!("mistyped eos_token_id must be refused");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tokenizer.ggml.eos_token_id") && msg.contains("not a"),
            "unexpected error for mistyped eos_token_id: {msg}"
        );

        // Values above u32::MAX must be refused instead of silently wrapping.
        let over = u64::from(u32::MAX) + 1;
        let over_bos = TempGguf::write("oai-tok-over-bos", &build(Meta::U64(over), Meta::U32(1)));
        let Err(err) = OaiRenderer::open_with_tokenizer(over_bos.path(), None, ecfg.clone()) else {
            panic!("bos_token_id > u32::MAX must be refused");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tokenizer.ggml.bos_token_id")
                && msg.contains(&over.to_string())
                && msg.contains("u32::MAX"),
            "unexpected error for overflowing bos_token_id: {msg}"
        );

        let over_eos = TempGguf::write("oai-tok-over-eos", &build(Meta::U32(0), Meta::U64(over)));
        let Err(err) = OaiRenderer::open_with_tokenizer(over_eos.path(), None, ecfg) else {
            panic!("eos_token_id > u32::MAX must be refused");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tokenizer.ggml.eos_token_id")
                && msg.contains(&over.to_string())
                && msg.contains("u32::MAX"),
            "unexpected error for overflowing eos_token_id: {msg}"
        );
    }

    /// `OaiRenderer::open_with_tokenizer` refuses a mistyped `tokenizer.ggml.add_bos_token`
    /// naming the key, while an absent key keeps the `llama` => true / `gpt2` => false default.
    #[test]
    fn oai_renderer_refuses_mistyped_add_bos_token() {
        use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
        let ecfg = std::sync::Arc::new(crate::EngineConfig::default());
        let build = |model: &str, add_bos: Option<Meta>| {
            let mut meta = vec![
                ("tokenizer.ggml.model".into(), Meta::Str(model.into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Meta::StrArr(vec!["<bos>".into(), "<eos>".into(), "hello".into()]),
                ),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                ("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)),
                ("tokenizer.ggml.eos_token_id".into(), Meta::U32(1)),
            ];
            if let Some(v) = add_bos {
                meta.push(("tokenizer.ggml.add_bos_token".into(), v));
            }
            SyntheticModel {
                meta,
                tensors: Vec::new(),
            }
        };

        for (tag, bad) in [
            ("oai-addbos-u32", Meta::U32(1)),
            ("oai-addbos-str", Meta::Str("true".into())),
        ] {
            let tmp = TempGguf::write(tag, &build("gpt2", Some(bad)));
            let Err(err) = OaiRenderer::open_with_tokenizer(tmp.path(), None, ecfg.clone()) else {
                panic!("{tag}: mistyped add_bos_token must be refused");
            };
            let msg = format!("{err:#}");
            assert!(
                msg.contains("tokenizer.ggml.add_bos_token") && msg.contains("not a boolean"),
                "{tag}: unexpected error: {msg}"
            );
        }

        // Absent `add_bos_token` defaults to false for gpt2 and true for llama.
        let gpt2_default = TempGguf::write("oai-addbos-gpt2-def", &build("gpt2", None));
        let r = OaiRenderer::open_with_tokenizer(gpt2_default.path(), None, ecfg.clone())
            .expect("gpt2 without add_bos_token opens");
        assert_eq!(r.with_bos("hello"), "hello");

        let llama_default = TempGguf::write("oai-addbos-llama-def", &build("llama", None));
        let r = OaiRenderer::open_with_tokenizer(llama_default.path(), None, ecfg)
            .expect("llama without add_bos_token opens");
        assert_eq!(r.with_bos("hello"), "<bos>hello");
    }

    /// `OaiRenderer::tool_constraint` and `response_constraint` pass the full end-of-generation
    /// set (`eos` plus chat EOG tokens like `<|im_end|>` and `eot_token_id`) to `mskr` so
    /// chat stop tokens are allowed when the grammar accepts rather than masked to `-inf`.
    #[test]
    fn oai_renderer_constraints_allow_all_eog_tokens() {
        use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};

        let mut chars: Vec<char> = (0u8..=255).map(tknz::byte_to_char).collect();
        chars.sort_unstable();
        let mut tokens: Vec<String> = chars.into_iter().map(|c| c.to_string()).collect();
        let eos_id = tokens.len() as u32;
        tokens.push("<eos>".into());
        let im_end_id = tokens.len() as u32;
        tokens.push("<|im_end|>".into());
        let eot_id = tokens.len() as u32;
        tokens.push("<|custom_eot|>".into());
        let other_ctrl_id = tokens.len() as u32;
        tokens.push("<|non_eog|>".into());
        let vocab = tokens.len();

        let mut token_types = vec![1u32; vocab];
        token_types[eos_id as usize] = 3; // CONTROL
        token_types[im_end_id as usize] = 3; // CONTROL
        token_types[eot_id as usize] = 3; // CONTROL
        token_types[other_ctrl_id as usize] = 3; // CONTROL (not an EOG token)

        let model = SyntheticModel {
            meta: vec![
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                ("tokenizer.ggml.tokens".into(), Meta::StrArr(tokens)),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                (
                    "tokenizer.ggml.token_type".into(),
                    Meta::U32Arr(token_types),
                ),
                ("tokenizer.ggml.eos_token_id".into(), Meta::U32(eos_id)),
                ("tokenizer.ggml.eot_token_id".into(), Meta::U32(eot_id)),
            ],
            tensors: Vec::new(),
        };
        let tmp = TempGguf::write("oai-eog-constraints", &model);
        let ecfg = std::sync::Arc::new(crate::EngineConfig::default());
        let renderer = OaiRenderer::open_with_tokenizer(tmp.path(), None, ecfg.clone())
            .expect("synthetic GGUF opens");
        assert!(
            renderer.eos_ids.contains(&eos_id)
                && renderer.eos_ids.contains(&im_end_id)
                && renderer.eos_ids.contains(&eot_id),
            "expected all EOG ids in renderer.eos_ids: {:?}",
            renderer.eos_ids
        );
        assert!(
            !renderer.eos_ids.contains(&other_ctrl_id),
            "non-EOG control token must not be in renderer.eos_ids"
        );

        let feed_text = |r: &OaiRenderer, c: &mut crate::grammar::Constraint, text: &str| {
            let ids: Vec<u32> = r
                .tokenizer
                .encode(text, false)
                .expect("encode")
                .into_iter()
                .map(tknz::TokenId::as_u32)
                .collect();
            for id in ids {
                assert!(
                    c.try_accept(id).expect("try_accept"),
                    "failed to accept token {id} for {text:?}"
                );
            }
            assert!(
                c.accepting().expect("accepting"),
                "expected accepting state after {text:?}"
            );
        };

        // 1. response_constraint: open accepting integer ("1" can continue with more digits OR
        //    stop on any EOG token) -> all EOG tokens stay finite while non-EOG control is -inf.
        let schema = serde_json::json!({ "type": "integer" });
        let mut resp = renderer
            .response_constraint(&schema, None, false)
            .expect("response_constraint");
        for id in [eos_id, im_end_id, eot_id] {
            assert!(
                resp.eos_tokens().contains(&id),
                "response_constraint trie missing EOG id {id}: {:?}",
                resp.eos_tokens()
            );
        }
        feed_text(&renderer, &mut resp, "1");
        let mut logits = vec![0.0f32; vocab];
        resp.apply_mask(&mut logits).expect("apply_mask response");
        for (name, id) in [("eos", eos_id), ("<|im_end|>", im_end_id), ("eot", eot_id)] {
            assert!(
                logits[id as usize].is_finite(),
                "response_constraint masked {name} (id {id}) to -inf"
            );
        }
        assert!(
            !logits[other_ctrl_id as usize].is_finite(),
            "non-EOG control token must stay masked to -inf"
        );

        // 2. tool_constraint on a FRESH OaiRenderer (so tool_constraint builds ToolConstrainer's
        //    TokenTrie itself) -> its trie carries every EOG token.
        let renderer2 = OaiRenderer::open_with_tokenizer(tmp.path(), None, ecfg)
            .expect("second synthetic GGUF opens");
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            }
        }]);
        let tool = renderer2
            .tool_constraint(Some(&tools), Some(&infr_chat::ToolChoice::Required), false)
            .expect("tool_constraint")
            .expect("required forces a constraint");
        for id in [eos_id, im_end_id, eot_id] {
            assert!(
                tool.eos_tokens().contains(&id),
                "tool_constraint trie missing EOG id {id}: {:?}",
                tool.eos_tokens()
            );
        }
    }

    /// When a GGUF omits `tokenizer.ggml.eos_token_id`, `OaiRenderer::open_with_tokenizer` uses
    /// llama.cpp's per-tokenizer-model default instead of hardcoding id 2 (which is an ordinary
    /// token like `#` in byte-level BPE vocabularies).
    #[test]
    fn oai_renderer_missing_eos_follows_tokenizer_model() {
        use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
        let ecfg = std::sync::Arc::new(crate::EngineConfig::default());

        // `gpt2` without `eos_token_id`: defaults to id 11, not id 2 (`#`).
        let gpt2_tokens: Vec<String> = (0..13)
            .map(|i| match i {
                2 => "#".into(),
                11 => "<|custom_eos|>".into(),
                _ => format!("t{i}"),
            })
            .collect();
        let gpt2_model = SyntheticModel {
            meta: vec![
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                ("tokenizer.ggml.tokens".into(), Meta::StrArr(gpt2_tokens)),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                (
                    "tokenizer.chat_template".into(),
                    Meta::Str("eos={{ eos_token }}".into()),
                ),
            ],
            tensors: Vec::new(),
        };
        let gpt2_tmp = TempGguf::write("oai-eos-gpt2", &gpt2_model);
        let gpt2_r = OaiRenderer::open_with_tokenizer(gpt2_tmp.path(), None, ecfg.clone())
            .expect("gpt2 without eos_token_id opens");
        assert_eq!(gpt2_r.eos, Some(11));
        assert_eq!(gpt2_r.eos_ids, vec![11]);
        assert!(!gpt2_r.eos_ids.contains(&2));
        assert_eq!(gpt2_r.render(&[], None).unwrap(), "eos=<|custom_eos|>");

        // `gpt2` whose vocab is smaller than 11: default 11 is out of vocab, so `eos_ids` stays
        // empty and `eos_token` renders as empty rather than picking token 2.
        let short_gpt2 = SyntheticModel {
            meta: vec![
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Meta::StrArr(vec!["a".into(), "b".into(), "#".into()]),
                ),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                (
                    "tokenizer.chat_template".into(),
                    Meta::Str("eos={{ eos_token }}".into()),
                ),
            ],
            tensors: Vec::new(),
        };
        let short_tmp = TempGguf::write("oai-eos-gpt2-short", &short_gpt2);
        let short_r = OaiRenderer::open_with_tokenizer(short_tmp.path(), None, ecfg.clone())
            .expect("short gpt2 opens");
        assert_eq!(short_r.eos, Some(11));
        assert!(short_r.eos_ids.is_empty());
        assert_eq!(short_r.render(&[], None).unwrap(), "eos=");

        // `llama` (SentencePiece) without `eos_token_id`: defaults to id 2.
        let llama_model = SyntheticModel {
            meta: vec![
                ("tokenizer.ggml.model".into(), Meta::Str("llama".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Meta::StrArr(vec![
                        "<unk>".into(),
                        "<s>".into(),
                        "</s>".into(),
                        "hello".into(),
                    ]),
                ),
                (
                    "tokenizer.ggml.scores".into(),
                    Meta::F32Arr(vec![0.0, 0.0, 0.0, -1.0]),
                ),
                (
                    "tokenizer.chat_template".into(),
                    Meta::Str("eos={{ eos_token }}".into()),
                ),
            ],
            tensors: Vec::new(),
        };
        let llama_tmp = TempGguf::write("oai-eos-llama", &llama_model);
        let llama_r = OaiRenderer::open_with_tokenizer(llama_tmp.path(), None, ecfg)
            .expect("llama without eos_token_id opens");
        assert_eq!(llama_r.eos, Some(2));
        assert_eq!(llama_r.eos_ids, vec![2]);
        assert_eq!(llama_r.render(&[], None).unwrap(), "eos=</s>");
    }

    /// Off is told as the template takes it, and on carries the effort.
    #[test]
    fn a_request_s_thinking_reaches_the_template() {
        use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
        // Switches off by the effort only, and leaves a `<think>` open whatever it is told.
        let template = "{% if reasoning_effort is defined %}\
            {{ enable_thinking }} {{ reasoning_effort }} {% else %}unset {% endif %}\
            {% if reasoning_effort is defined and reasoning_effort == 'none' %}quiet{% endif %}\
            <think>";
        let gguf = TempGguf::write(
            "oai-thinking",
            &SyntheticModel {
                meta: vec![
                    ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                    (
                        "tokenizer.ggml.tokens".into(),
                        Meta::StrArr(vec!["<eos>".into()]),
                    ),
                    ("tokenizer.ggml.token_type".into(), Meta::I32Arr(vec![3])),
                    ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                    ("tokenizer.ggml.eos_token_id".into(), Meta::U32(0)),
                    ("tokenizer.chat_template".into(), Meta::Str(template.into())),
                ],
                tensors: Vec::new(),
            },
        );
        let r = OaiRenderer::open(gguf.path(), Default::default()).expect("open");
        let rendered = |thinking| r.render_as(&[], None, thinking).expect("render");
        assert_eq!(
            rendered(infr_chat::Thinking::Off),
            "False none quiet<think>\n</think>\n\n"
        );
        let high = infr_chat::Thinking::On {
            effort: Some(infr_chat::Effort::High),
        };
        assert_eq!(rendered(high), "True high <think>");
        assert_eq!(
            r.render_no_think(&[], None).expect("render"),
            "False none quiet<think>\n</think>\n\n"
        );
        assert_eq!(r.render(&[], None).expect("render"), "unset <think>");
    }

    #[test]
    fn chat_template_file_overrides_embedded_and_handles_missing_or_invalid_files() {
        use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
        use std::sync::atomic::{AtomicU64, Ordering};

        struct TempTemplate(std::path::PathBuf);
        impl Drop for TempTemplate {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let write_tpl = |tag: &str, body: &str| {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "infr-oai-tpl-{tag}-{}-{n}.jinja",
                std::process::id()
            ));
            std::fs::write(&path, body).expect("write template");
            TempTemplate(path)
        };

        let make_gguf = |tag: &str, embedded: Option<&str>| {
            let mut meta = vec![
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Meta::StrArr(vec!["<unk>".into(), "<eos>".into(), "hi".into()]),
                ),
                (
                    "tokenizer.ggml.token_type".into(),
                    Meta::I32Arr(vec![1, 3, 1]),
                ),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                ("tokenizer.ggml.eos_token_id".into(), Meta::U32(1)),
            ];
            if let Some(tpl) = embedded {
                meta.push(("tokenizer.chat_template".into(), Meta::Str(tpl.into())));
            }
            TempGguf::write(
                tag,
                &SyntheticModel {
                    meta,
                    tensors: Vec::new(),
                },
            )
        };

        let msg = [infr_chat::ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            ..Default::default()
        }];

        let custom = write_tpl("custom", "FILE:{{ messages[0].content }}");
        let mut cfg = crate::EngineConfig::default();
        cfg.chat.template_file = Some(custom.0.clone());
        let ecfg = std::sync::Arc::new(cfg);

        // 1. Overrides an existing embedded template.
        let with_embedded = make_gguf("oai-tpl-override", Some("GGUF:{{ messages[0].content }}"));
        let r = OaiRenderer::open(with_embedded.path(), ecfg.clone()).expect("open with override");
        assert_eq!(r.render(&msg, None).unwrap(), "FILE:hi");

        // 2. Supplies a template for a GGUF that has no embedded `tokenizer.chat_template`.
        let without_embedded = make_gguf("oai-tpl-none", None);
        let r = OaiRenderer::open(without_embedded.path(), ecfg).expect("open templateless");
        assert_eq!(r.render(&msg, None).unwrap(), "FILE:hi");

        // 3. Missing file fails at open naming the path.
        let missing =
            std::env::temp_dir().join(format!("infr-oai-tpl-missing-{}.jinja", std::process::id()));
        let mut bad_cfg = crate::EngineConfig::default();
        bad_cfg.chat.template_file = Some(missing.clone());
        let err = OaiRenderer::open(with_embedded.path(), std::sync::Arc::new(bad_cfg))
            .err()
            .expect("missing template file must fail")
            .to_string();
        assert!(err.contains(&missing.display().to_string()), "{err}");

        // 4. Invalid Jinja syntax fails at open naming the path.
        let broken = write_tpl("broken", "{% for m in messages %}unclosed");
        let mut syntax_cfg = crate::EngineConfig::default();
        syntax_cfg.chat.template_file = Some(broken.0.clone());
        let err = OaiRenderer::open(with_embedded.path(), std::sync::Arc::new(syntax_cfg))
            .err()
            .expect("broken template syntax must fail")
            .to_string();
        assert!(err.contains(&broken.0.display().to_string()), "{err}");
    }
}
