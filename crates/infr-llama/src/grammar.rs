//! Grammar-constrained decoding via [`mskr`] — the reliability tier of tool calling (llama.cpp
//! parity). A [`Constraint`] wraps an `mskr::Masker` over the model's tokenizer and, each decode
//! step, (a) drains any deterministically-forced fast-forward tokens, or (b) masks the logits to
//! the grammatically-allowed tokens and consumes the sampled token to advance the grammar. When
//! tools are in play the grammar forces syntactically-valid, schema-conforming tool calls, so even
//! tiny models can't emit malformed calls.
//!
//! The tokenizer bridge builds a [`TokenTrie`] directly from [`tknz::Tokenizer`] via
//! [`TokenTrie::from_tknz`] without serializing or round-tripping through JSON. The decode loop
//! validates each sampled token before committing ([`Constraint::try_accept`]). If the grammar
//! reaches a non-accepting state that allows no token (`StepEnd::Stuck`), generation ends with
//! [`crate::GenStats::grammar_stuck`] and the server fails the forced-tool or `response_format`
//! request rather than falling back to unconstrained generation. Backends without constraint
//! support fail with [`ConstraintUnsupported`], and grammars `mskr` cannot compile fail with
//! [`GrammarRejected`].

use anyhow::{Result, anyhow};
use mskr::{
    CompileOptions, CompiledGrammar, Grammar, JsonSchemaOptions, Masker, NumberBounds, TokenMask,
    TokenTrie,
};
use std::sync::Arc;
use tknz::Tokenizer;

mod harmony;
mod request;

pub use request::{
    ToolConstrainer, custom_tool_grammar, forced_tool_call_grammar, forces_tool_call,
};

/// The whitespace a JSON value under one of these grammars may put between two of its tokens: a
/// run of at most this many characters, as llama.cpp's JSON grammars bound it.
pub(crate) const JSON_WHITESPACE: &str = r"[\x20\x0A\x0D\x09]{1,20}";

/// Default digit bounds applied to unconstrained numbers in JSON Schemas (matching llama.cpp's
/// 16 integral + 16 fractional digits) so small models cannot emit digits until `max_tokens`.
/// Applied by `mskr` after all `allOf`, `$ref`, and sibling intersections complete without
/// contradicting explicit user bounds.
const DEFAULT_MAX_NUMBER_DIGITS: usize = 16;

/// Shared `mskr` compile options for `infr` grammars, sized for `vocab` so per-step trie walks
/// over 150k+ LLM vocabularies stay within `max_step_fuel`.
pub(crate) fn compile_options(vocab: usize) -> CompileOptions {
    let bounds = NumberBounds::new()
        .with_max_integer_digits(DEFAULT_MAX_NUMBER_DIGITS)
        .with_max_fraction_digits(DEFAULT_MAX_NUMBER_DIGITS);
    let step_fuel = vocab
        .saturating_mul(32)
        .max(mskr::Limits::DEFAULT_MAX_STEP_FUEL);
    let limits = mskr::Limits::new().with_max_step_fuel(step_fuel);
    CompileOptions::new().with_limits(limits).with_json_schema(
        JsonSchemaOptions::new()
            .with_whitespace_pattern(JSON_WHITESPACE)
            .with_coerce_one_of(true)
            .with_default_number_bounds(bounds),
    )
}

/// Build an `mskr` [`TokenTrie`] directly from infr's in-memory [`tknz::Tokenizer`].
/// `eos_ids` mark stop tokens; `vocab` is the model's logit width so the token trie matches the
/// logits exactly.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn build_tok_env(
    tokenizer: &Tokenizer,
    vocab: usize,
    eos_ids: &[u32],
) -> Result<Arc<TokenTrie>> {
    TokenTrie::from_tknz(tokenizer, vocab, eos_ids)
        .map(Arc::new)
        .map_err(|e| anyhow!("{e}"))
}

/// The per-MODEL half of a [`Constraint`]: the `mskr` token trie and shared compile options over
/// one tokenizer. Building the [`TokenTrie`] walks the whole vocabulary, so it is built once and
/// shared; only the compiled grammar and masker are per request ([`ConstraintEnv::constraint`]).
pub struct ConstraintEnv {
    trie: Arc<TokenTrie>,
    options: CompileOptions,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ConstraintEnv {
    /// Build the environment for `tokenizer` (see [`build_tok_env`] for `vocab` and `eos_ids`).
    pub fn new(tokenizer: &Tokenizer, vocab: usize, eos_ids: &[u32]) -> Result<Self> {
        Self::from_tok_env(&build_tok_env(tokenizer, vocab, eos_ids)?)
    }

    fn from_tok_env(trie: &Arc<TokenTrie>) -> Result<Self> {
        #[cfg(test)]
        tests::ENV_BUILDS.with(|n| n.set(n.get() + 1));
        let vocab = trie.vocab_size();
        Ok(Self {
            trie: Arc::clone(trie),
            options: compile_options(vocab),
        })
    }

    /// `text` spelled as a lark grammar element that matches what this model emits for it: the
    /// special token of that name where the tokenizer has one (Qwen's `<tool_call>` is a single
    /// special token, which no byte literal can match), else the literal bytes.
    fn marker(&self, text: &str) -> String {
        if self.trie.special_token_id(text).is_some() {
            text.to_string()
        } else {
            format!("{text:?}")
        }
    }

    /// A fresh constraint for `grammar`. A grammar `mskr` cannot compile — a JSON schema using a
    /// keyword it does not support, an invalid regex or Lark grammar, or a schema exceeding
    /// compile limits — fails with [`GrammarRejected`], so a caller can tell the request's fault
    /// from the environment's.
    pub fn constraint(&self, grammar: Grammar) -> Result<Constraint> {
        let compiled = CompiledGrammar::compile(&grammar, Arc::clone(&self.trie), &self.options)
            .map_err(|e| match e {
                mskr::Error::InvalidVocab { .. } => anyhow!("{e}"),
                other => GrammarRejected {
                    message: other.to_string(),
                    in_tools: false,
                }
                .into(),
            })?;
        let masker = compiled.masker().map_err(|e| GrammarRejected {
            message: e.to_string(),
            in_tools: false,
        })?;
        if masker.is_dead() {
            return Err(GrammarRejected {
                message: "grammar is unsatisfiable and accepts no valid output".into(),
                in_tools: false,
            }
            .into());
        }
        let vocab = self.trie.vocab_size();
        Ok(Constraint {
            masker,
            mask_buf: TokenMask::new(vocab),
        })
    }
}

/// `mskr` refused to compile a grammar: the grammar (a request's JSON schema, a tool's parameter
/// schema, or a custom tool grammar) is at fault, not the tokenizer environment it was compiled
/// against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrammarRejected {
    /// The grammar engine's explanation.
    pub message: String,
    /// Whether the request's `tools` are at fault — a malformed tool or a parameter schema the
    /// grammar engine refuses — rather than its `response_format` schema.
    pub in_tools: bool,
}

impl GrammarRejected {
    /// A rejection blamed on the request's `tools`.
    fn tools(message: impl Into<String>) -> anyhow::Error {
        Self {
            message: message.into(),
            in_tools: true,
        }
        .into()
    }

    /// A rejection the request's `tools` are not at fault for: a caller blames the field it
    /// asked with (its `response_format`, say).
    fn format(message: impl Into<String>) -> anyhow::Error {
        Self {
            message: message.into(),
            in_tools: false,
        }
        .into()
    }
}

impl std::fmt::Display for GrammarRejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for GrammarRejected {}

/// This backend cannot apply a grammar constraint — the default of
/// [`crate::chat::ChatModel::generate_constrained`]: the request needs something this model's
/// backend does not do, not a server fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstraintUnsupported;

impl std::fmt::Display for ConstraintUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("grammar-constrained generation is not supported by this backend")
    }
}

impl std::error::Error for ConstraintUnsupported {}

/// A live grammar constraint over a decode; one per request.
pub struct Constraint {
    masker: Masker,
    mask_buf: TokenMask,
}

#[cfg(test)]
impl Constraint {
    pub(crate) fn eos_tokens(&self) -> &[u32] {
        self.masker.trie().eos_ids()
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Constraint {
    /// Construct a constraint for `grammar` over `tok_env`.
    pub fn new(tok_env: Arc<TokenTrie>, grammar: Grammar) -> Result<Self> {
        ConstraintEnv::from_tok_env(&tok_env)?.constraint(grammar)
    }

    /// Mask `logits` in place to the grammar's allowed tokens (disallowed → -inf), including any
    /// padded tail slots beyond the token trie's vocabulary (fail-closed). Then the caller
    /// samples as usual and feeds the chosen token to [`try_accept`](Self::try_accept).
    pub fn apply_mask(&mut self, logits: &mut [f32]) -> Result<()> {
        self.masker.apply_mask(logits).map_err(|e| anyhow!("{e}"))
    }

    /// Greedily emit up to `max_tokens` deterministically-forced continuation tokens at the
    /// current state and advance the grammar through them. Stops cleanly before any accepting
    /// state (where EOS is also valid) or any branching point. Returns empty when the next token
    /// is a real choice.
    pub fn forced(&mut self, max_tokens: usize) -> Result<Vec<u32>> {
        self.masker
            .fast_forward_with_limit(max_tokens)
            .map_err(|e| anyhow!("{e}"))
    }

    /// Try to advance the grammar by one freely-sampled `token`, validating before committing.
    /// Returns `true` if accepted, `false` if the token isn't grammar-legal (no state change).
    pub fn try_accept(&mut self, token: u32) -> Result<bool> {
        self.masker.try_accept(token).map_err(|e| anyhow!("{e}"))
    }

    /// Whether the grammar is in an accepting state (a legal place to stop — EOS allowed here).
    pub fn accepting(&self) -> Result<bool> {
        Ok(self.masker.is_accepting())
    }

    /// Advance the grammar by a run of tokens.
    pub fn consume(&mut self, tokens: &[u32]) -> Result<()> {
        self.masker
            .consume_tokens(tokens)
            .map_err(|e| anyhow!("{e}"))
    }

    /// Whether the grammar has reached an accepting stop state with no further non-EOS tokens
    /// allowed (either EOS was accepted, or the grammar is accepting and only EOS is permitted).
    pub fn stopped(&mut self) -> bool {
        if self.masker.is_stopped() {
            return true;
        }
        if !self.masker.is_accepting() {
            return false;
        }
        if self.masker.compute_mask_into(&mut self.mask_buf).is_err() {
            return false;
        }
        let trie = self.masker.trie();
        !self.mask_buf.iter_allowed().any(|id| !trie.is_eos(id))
    }
}

/// How the constrained span stands after one [`constrained_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepEnd {
    /// The grammar allows more; step again.
    Open,
    /// The grammar is finished: its last token was emitted, or EOS was taken in an accepting
    /// state. A normal end of the reply.
    Complete,
    /// The grammar is not accepting and allows no token, EOS included. The reply is not a
    /// valid one, and no amount of budget would complete it.
    Stuck,
    /// The request's token budget is spent; the grammar has not moved.
    NoBudget,
}

impl StepEnd {
    /// `Complete` when `c` has finished after the tokens just consumed, else `Open`.
    fn after_tokens(c: &mut Constraint) -> Self {
        if c.stopped() {
            Self::Complete
        } else {
            Self::Open
        }
    }
}

/// Output of one [`constrained_step`].
pub(crate) struct ConstrainedStep {
    pub(crate) tokens: Vec<u32>,
    /// `true` when `tokens` came from the grammar's deterministic fast-forward (`c.forced()`)
    /// rather than sampling from the masked `logits` row.
    pub(crate) forced: bool,
    pub(crate) end: StepEnd,
}

/// One CONSTRAINED decode step over `logits`: drain `mskr`'s deterministically-forced tokens
/// first (no sampling); otherwise mask the logits and pick a grammar-legal token with
/// validate-before-commit. EOS terminates only in an accepting state.
///
/// The free token is drawn with the SAME [`crate::sampling::Sampler`]/`rng` the unconstrained
/// decode path uses, so a request that sets `temperature`/`top_p`/`seed` alongside `tool_choice`
/// is honoured instead of being silently forced to greedy. At `temp<=0` `sample_logits` collapses
/// to `argmax`, so the deterministic tool-call path is unchanged; a masked (-inf) token has
/// probability 0 in the softmax, so sampling can never leave the grammar.
///
/// `budget` is how many tokens the request may still emit. A forced run can be many tokens long,
/// so only its first `budget` are emitted and consumed — the grammar stays where those leave it —
/// and an exhausted budget emits nothing.
///
/// `penalties`, when a request sets any, are applied to `logits` before the mask, as they are on
/// an unconstrained step, and every token this step emits is recorded in them, forced ones
/// included: a forced tool call honours `frequency_penalty`/`presence_penalty`/`repeat_penalty`
/// like any other generation (llama.cpp applies penalties and the grammar together). The
/// request's `logit_bias` travels in the same state and is applied with them. A penalty or bias
/// keeps a finite logit finite (see [`crate::sampling::Penalties::apply`]), so it can reorder the
/// grammar-legal tokens but never mask one out, and "mask exhausted" still means the grammar
/// itself allows nothing.
///
/// Returns a [`ConstrainedStep`] with the emitted tokens, whether they were deterministically
/// forced (so callers report certainty instead of reading unmasked logits), and how the span
/// stands. Empty `tokens` means the constrained span is over, and [`StepEnd`] says why: a legal
/// end ([`StepEnd::Complete`]), a grammar that allows nothing more while not accepting
/// ([`StepEnd::Stuck`]), or no budget left ([`StepEnd::NoBudget`]). ONE implementation shared by
/// the seam decode paths.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn constrained_step(
    c: &mut Constraint,
    logits: &mut [f32],
    eos_ids: &[u32],
    sampler: crate::sampling::Sampler,
    rng: &mut u64,
    budget: usize,
    mut penalties: Option<&mut crate::sampling::Penalties>,
) -> Result<ConstrainedStep> {
    if budget == 0 {
        return Ok(ConstrainedStep {
            tokens: Vec::new(),
            forced: false,
            end: StepEnd::NoBudget,
        });
    }
    let forced = c.forced(budget)?;
    if !forced.is_empty() {
        if let Some(p) = penalties {
            for &t in &forced {
                p.observe(t);
            }
        }
        return Ok(ConstrainedStep {
            tokens: forced,
            forced: true,
            end: StepEnd::after_tokens(c),
        });
    }
    if let Some(p) = penalties.as_deref() {
        p.apply(logits);
    }
    c.apply_mask(logits)?;
    let accepting = c.accepting()?;
    if !accepting {
        for &id in eos_ids {
            if let Some(slot) = logits.get_mut(id as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
    }
    loop {
        let cand = crate::sampling::sample_logits(logits, sampler, rng);
        if !logits[cand as usize].is_finite() {
            // Mask exhausted: nothing grammar-legal is left, and EOS is not either, or the
            // accepting-EOS arm below would have been taken: the grammar is stuck.
            return Ok(ConstrainedStep {
                tokens: Vec::new(),
                forced: false,
                end: StepEnd::Stuck,
            });
        }
        if eos_ids.contains(&cand) {
            if accepting {
                let _ = c.try_accept(cand)?;
                return Ok(ConstrainedStep {
                    tokens: Vec::new(),
                    forced: false,
                    end: StepEnd::Complete,
                }); // legal end of the constrained span
            }
            #[cfg(test)]
            tests::CONSTRAINED_STEP_REJECTIONS.with(|n| n.set(n.get() + 1));
            logits[cand as usize] = f32::NEG_INFINITY; // EOS not allowed yet
            continue;
        }
        if c.try_accept(cand)? {
            if let Some(p) = penalties.as_deref_mut() {
                p.observe(cand);
            }
            return Ok(ConstrainedStep {
                tokens: vec![cand],
                forced: false,
                end: StepEnd::after_tokens(c),
            });
        }
        #[cfg(test)]
        tests::CONSTRAINED_STEP_REJECTIONS.with(|n| n.set(n.get() + 1));
        logits[cand as usize] = f32::NEG_INFINITY; // rejected candidate — drop + retry
    }
}

/// Fixtures the crate's tests share.
#[cfg(test)]
pub(crate) mod tests_support {
    use tknz::{BpeConfig, BpeModel, Decoder, PreTokenizer, TokenKind, Tokenizer, Vocab};

    /// A byte-level tokenizer of one token per byte: enough for `mskr` to build a trie and a
    /// JSON grammar over, with no model file.
    pub fn byte_tokenizer() -> Tokenizer {
        byte_tokenizer_with_specials(&[])
    }

    /// [`byte_tokenizer`] with extra `Control` special tokens appended.
    pub fn byte_tokenizer_with_specials(specials: &[&str]) -> Tokenizer {
        let mut chars: Vec<char> = (0u8..=255).map(tknz::byte_to_char).collect();
        chars.sort_unstable();
        let mut vb = Vocab::builder();
        for c in chars {
            vb.add_token(c.to_string(), TokenKind::Normal, None)
                .unwrap();
        }
        for &s in specials {
            vb.add_token(s, TokenKind::Control, None).unwrap();
        }
        let model = BpeModel::without_merges(vb.build().unwrap(), BpeConfig::default()).unwrap();
        // No prefix space: the tests' texts are tokenized as a model would emit them.
        Tokenizer::builder(model)
            .pre_tokenizer(Some(PreTokenizer::byte_level(false, true)))
            .decoder(Decoder::ByteLevel)
            .build()
            .unwrap()
    }
}

#[cfg(test)]
#[path = "grammar/grammar_tests.rs"]
mod tests;
