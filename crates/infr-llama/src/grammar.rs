//! Grammar-constrained decoding via [`llguidance`] — the reliability tier of tool calling (llama.cpp
//! parity). A [`Constraint`] wraps an llguidance `Matcher` over the model's tokenizer and, each decode
//! step, (a) masks the logits to the grammatically-allowed tokens and (b) consumes the sampled token
//! to advance the grammar (plus any deterministically-forced "fast-forward" tokens). When tools are in
//! play the grammar forces syntactically-valid, schema-conforming `<tool_call>` JSON, so even tiny
//! models can't emit malformed calls.
//!
//! The tokenizer bridge builds a [`TokTrie`] directly from [`tknz::Tokenizer::token_bytes`] and
//! wraps it in [`ApproximateTokEnv`] (`tokenize_is_canonical() == false`, disabling token-healing)
//! without serializing or round-tripping through JSON. The decode loop validates each sampled
//! token before committing ([`Constraint::try_accept`]), re-picking on a superset rejection. If
//! the grammar reaches a non-accepting state that allows no token (`StepEnd::Stuck`), generation
//! ends with [`crate::GenStats::grammar_stuck`] and the server fails the forced-tool or
//! `response_format` request rather than falling back to unconstrained generation. Backends
//! without constraint support fail with [`ConstraintUnsupported`], and grammars llguidance cannot
//! compile fail with [`GrammarRejected`].

use anyhow::{Result, anyhow};

mod caps;
mod harmony;
mod request;
mod shape;

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};
use llguidance::{Matcher, ParserFactory};
pub use request::{
    ToolConstrainer, custom_tool_grammar, forced_tool_call_grammar, forces_tool_call,
};
use std::sync::Arc;
use tknz::{TokenId, TokenKind, Tokenizer};

/// Build an llguidance [`TokEnv`] directly from infr's in-memory [`tknz::Tokenizer`].
/// `eos_ids` mark stop tokens; `vocab` is the model's logit width so the token trie matches the
/// logits exactly. Wrapped in [`ApproximateTokEnv`] (`tokenize_is_canonical() == false`) so
/// `compute_mask` and `consume_token` agree.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn build_tok_env(tokenizer: &Tokenizer, vocab: usize, eos_ids: &[u32]) -> Result<TokEnv> {
    let tok_vocab = tokenizer.vocab_size();
    if vocab < tok_vocab {
        anyhow::bail!("vocab size too small; {vocab} vs {tok_vocab}");
    }
    let mut token_bytes = Vec::with_capacity(vocab);
    for (id, piece) in tokenizer.iter_vocab() {
        let is_special = tokenizer.vocab().is_special(id)
            || (tokenizer.vocab().kind(id) == Some(TokenKind::UserDefined)
                && piece.starts_with('<')
                && piece.ends_with('>'));
        if is_special {
            let mut bytes = Vec::with_capacity(piece.len() + 1);
            bytes.push(TokTrie::SPECIAL_TOKEN_MARKER);
            bytes.extend_from_slice(piece.as_bytes());
            token_bytes.push(bytes);
        } else {
            let bytes = tokenizer
                .token_bytes(id)
                .map_err(|e| anyhow!("token_bytes({id}): {e}"))?;
            token_bytes.push(bytes);
        }
    }
    while token_bytes.len() < vocab {
        let mut name = format!(".<[{}]>", token_bytes.len()).into_bytes();
        name[0] = TokTrie::SPECIAL_TOKEN_MARKER;
        token_bytes.push(name);
    }

    let mut deduped = Vec::with_capacity(eos_ids.len());
    if !eos_ids.is_empty() {
        let limit = tok_vocab.min(vocab);
        for &tok in eos_ids {
            if (tok as usize) >= limit {
                anyhow::bail!("EOS token id {tok} is out of range for vocabulary size {limit}");
            }
            if !deduped.contains(&tok) {
                deduped.push(tok);
            }
        }
    }

    let vocab_u32 = u32::try_from(vocab).map_err(|_| anyhow!("vocab size {vocab} exceeds u32"))?;
    let primary_eos = deduped
        .first()
        .copied()
        .or_else(|| tokenizer.eos_id().map(TokenId::as_u32))
        .unwrap_or(0);
    let mut info = TokRxInfo::new(vocab_u32, primary_eos);
    info.tok_bos = tokenizer.bos_id().map(TokenId::as_u32);
    info.tok_pad = tokenizer.pad_id().map(TokenId::as_u32);
    info.tok_unk = tokenizer.unk_id().map(TokenId::as_u32);
    info.tok_end_of_turn = tokenizer.eot_id().map(TokenId::as_u32);

    let mut tok_trie = TokTrie::from(&info, &token_bytes);
    if deduped.len() > 1 {
        tok_trie = tok_trie.with_eos_tokens(&deduped);
    }
    Ok(Arc::new(ApproximateTokEnv::new(tok_trie)))
}

/// Force every id at or beyond `vocab` to -inf. Those ids sit past the token trie, so they can
/// never be grammar-legal, yet a padded-vocab model's logits row is wider than `vocab`. Split out
/// so the tail-masking is unit-testable without a live tokenizer/matcher.
fn mask_padding_tail(logits: &mut [f32], vocab: usize) {
    for l in logits.iter_mut().skip(vocab) {
        *l = f32::NEG_INFINITY;
    }
}

/// The per-MODEL half of a [`Constraint`]: the llguidance parser factory over one tokenizer, with
/// its token trie. Building the [`TokTrie`] and [`ParserFactory`] walks the whole vocabulary, so
/// it is built once and shared; only the parser is per request ([`ConstraintEnv::constraint`]).
pub struct ConstraintEnv {
    factory: ParserFactory,
    vocab: usize,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ConstraintEnv {
    /// Build the environment for `tokenizer` (see [`build_tok_env`] for `vocab` and `eos_ids`).
    pub fn new(tokenizer: &Tokenizer, vocab: usize, eos_ids: &[u32]) -> Result<Self> {
        Self::from_tok_env(&build_tok_env(tokenizer, vocab, eos_ids)?)
    }

    fn from_tok_env(tok_env: &TokEnv) -> Result<Self> {
        #[cfg(test)]
        tests::ENV_BUILDS.with(|n| n.set(n.get() + 1));
        let factory =
            ParserFactory::new_simple(tok_env).map_err(|e| anyhow!("parser factory: {e}"))?;
        Ok(Self {
            factory,
            vocab: tok_env.tok_trie().vocab_size(),
        })
    }

    /// `text` spelled as a lark grammar element that matches what this model emits for it: the
    /// special token of that name where the tokenizer has one (Qwen's `<tool_call>` is a single
    /// special token, which no byte literal can match), else the literal bytes.
    fn marker(&self, text: &str) -> String {
        if self
            .factory
            .tok_env()
            .tok_trie()
            .get_special_token(text)
            .is_some()
        {
            text.to_string()
        } else {
            format!("{text:?}")
        }
    }

    /// A fresh constraint for `grammar`. A grammar llguidance cannot compile — a JSON schema
    /// using a keyword it does not support, say — fails with [`GrammarRejected`], so a caller can
    /// tell the request's fault from the environment's.
    ///
    /// The compile runs on a thread of its own with a large stack (`COMPILE_STACK`): llguidance
    /// compiles a schema by recursion, one frame chain per level of nesting and per `$ref`
    /// followed, and a stack overflow aborts the whole process rather than failing the request.
    /// A caller's thread — a tokio blocking thread, 2 MiB — is far too small for that. This
    /// stack is the margin; the bound is the shape check this crate runs on the exact JSON it
    /// compiles (pinned dialects, plain local `#/…` references to walked subschemas only, two
    /// depth bounds, `$ref` and value counts), which keeps the compile inside it. Every
    /// `json_schema` entry in `grammar.grammars` passes that check here before llguidance sees it.
    pub fn constraint(&self, grammar: TopLevelGrammar) -> Result<Constraint> {
        for entry in &grammar.grammars {
            if let Some(schema) = &entry.json_schema {
                shape::check_shape(schema)?;
            }
        }
        self.compile(grammar)
    }

    /// Compile `grammar` on the compile thread without running [`shape::check_shape`]. Used only
    /// by tests that probe llguidance's raw keyword table or compile-stack margin directly.
    #[cfg(test)]
    fn constraint_unchecked(&self, grammar: TopLevelGrammar) -> Result<Constraint> {
        self.compile(grammar)
    }

    fn compile(&self, grammar: TopLevelGrammar) -> Result<Constraint> {
        let compiled = std::thread::scope(|scope| {
            std::thread::Builder::new()
                .name("grammar-compile".into())
                .stack_size(COMPILE_STACK)
                .spawn_scoped(scope, || self.factory.create_parser(grammar))
                .map(|t| t.join())
        });
        let parser = match compiled {
            Err(e) => return Err(anyhow!("start the grammar compile thread: {e}")),
            Ok(Err(_)) => return Err(anyhow!("the grammar compile thread panicked")),
            Ok(Ok(parsed)) => parsed.map_err(|e| GrammarRejected {
                message: e.to_string(),
                in_tools: false,
            })?,
        };
        Ok(Constraint {
            matcher: Matcher::new(Ok(parser)),
            vocab: self.vocab,
            #[cfg(test)]
            eos_tokens: self.factory.tok_env().tok_trie().eos_tokens().to_vec(),
        })
    }
}

/// The stack the grammar compile runs on (see [`ConstraintEnv::constraint`]). Every schema this
/// crate compiles passes the shape check first, whose level bound is derived from this stack:
/// its arithmetic sits with that bound, in the `shape` module. It is address space, committed
/// only as deep as a compile actually goes.
const COMPILE_STACK: usize = 64 << 20;

/// llguidance refused to compile a grammar: the grammar (a request's JSON schema, a tool's
/// parameter schema) is at fault, not the tokenizer environment it was compiled against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrammarRejected {
    /// llguidance's own explanation.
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

/// A live grammar constraint over a decode. Cheap-ish to construct (parser build); one per request.
pub struct Constraint {
    matcher: Matcher,
    vocab: usize,
    #[cfg(test)]
    eos_tokens: Vec<u32>,
}

#[cfg(test)]
impl Constraint {
    pub(crate) fn eos_tokens(&self) -> &[u32] {
        &self.eos_tokens
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Constraint {
    /// Construct a constraint for `grammar` over `tok_env`.
    pub fn new(tok_env: TokEnv, grammar: TopLevelGrammar) -> Result<Self> {
        ConstraintEnv::from_tok_env(&tok_env)?.constraint(grammar)
    }

    /// Mask `logits` in place to the grammar's allowed tokens (disallowed → -inf). Then the caller
    /// samples as usual and feeds the chosen token to [`try_accept`](Self::try_accept).
    pub fn apply_mask(&mut self, logits: &mut [f32]) -> Result<()> {
        let mask = self.matcher.compute_mask().map_err(|e| anyhow!("{e}"))?;
        let n = logits.len().min(self.vocab);
        for (id, l) in logits.iter_mut().enumerate().take(n) {
            if !mask.is_allowed(id as u32) {
                *l = f32::NEG_INFINITY;
            }
        }
        // Padded-vocab GGUFs give a logits row WIDER than the token trie (`logits.len() > vocab`).
        // Those tail ids have no trie entry, so the mask can never allow them — but the loop above
        // stops at `vocab`, leaving them finite. Force them to -inf so a downstream full-slice
        // argmax/sample can't emit an out-of-grammar, out-of-trie token (fail CLOSED, not open).
        mask_padding_tail(logits, self.vocab);
        Ok(())
    }

    /// The grammar's deterministically-FORCED continuation at the current state (e.g. the literal
    /// `{`/`"`/`:` bytes a JSON object must emit). These must be consumed WITHOUT sampling — the right
    /// llguidance flow is to drain forced tokens first each step, then mask+sample only a free token.
    /// Returns empty when the next token is a real choice.
    pub fn forced(&mut self) -> Vec<u32> {
        self.matcher.compute_ff_tokens()
    }

    /// Try to advance the grammar by one freely-sampled `token`, validating BEFORE committing. Returns
    /// `true` if accepted, `false` if the token isn't actually grammar-legal (no state change). This is
    /// the guard against llguidance's token-healing returning a SUPERSET mask: `compute_mask` can allow
    /// a token that the parser then rejects (the GGUF tokenizer bridge isn't truly canonical), so the
    /// decode loop re-picks instead of failing the whole request.
    pub fn try_accept(&mut self, token: u32) -> Result<bool> {
        Ok(self
            .matcher
            .try_consume_tokens(&[token])
            .map_err(|e| anyhow!("{e}"))?
            == 1)
    }

    /// Whether the grammar is in an accepting state (a legal place to stop — EOS allowed here).
    pub fn accepting(&mut self) -> Result<bool> {
        self.matcher.is_accepting().map_err(|e| anyhow!("{e}"))
    }

    /// Advance the grammar by a run of forced tokens.
    pub fn consume(&mut self, tokens: &[u32]) -> Result<()> {
        self.matcher
            .consume_tokens(tokens)
            .map_err(|e| anyhow!("{e}"))
    }

    /// Whether the grammar has reached an accepting stop state (no further tokens required).
    pub fn stopped(&mut self) -> bool {
        self.matcher.is_stopped()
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

/// One CONSTRAINED decode step over `logits`: drain llguidance's deterministically-forced tokens
/// first (no sampling — the intended flow, keeps compute_mask/consume consistent); otherwise mask
/// the logits and pick a grammar-legal token with validate-before-commit (the healed mask can be a
/// SUPERSET on the non-canonical GGUF tokenizer bridge — a rejected candidate is dropped and
/// re-picked, never failed). EOS terminates only in an accepting state.
///
/// The free token is drawn with the SAME [`crate::sampling::Sampler`]/`rng` the unconstrained decode path uses, so a
/// request that sets `temperature`/`top_p`/`seed` alongside `tool_choice` is honoured instead of
/// being silently forced to greedy. At `temp<=0` `sample_logits`
/// collapses to `argmax`, so the deterministic tool-call path is byte-for-byte unchanged; a masked
/// (-inf) token has probability 0 in the softmax, so sampling can never leave the grammar.
///
/// `budget` is how many tokens the request may still emit. A forced run can be many tokens long,
/// so only its first `budget` are consumed — the grammar stays where those leave it — and an
/// exhausted budget emits nothing.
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
    let mut forced = c.forced();
    if !forced.is_empty() {
        forced.truncate(budget);
        c.consume(&forced)?;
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
            if c.accepting()? {
                return Ok(ConstrainedStep {
                    tokens: Vec::new(),
                    forced: false,
                    end: StepEnd::Complete,
                }); // legal end of the constrained span
            }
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
        logits[cand as usize] = f32::NEG_INFINITY; // superset member — drop + retry
    }
}

/// Fixtures the crate's tests share.
#[cfg(test)]
pub(crate) mod tests_support {
    use tknz::{BpeConfig, BpeModel, Decoder, PreTokenizer, TokenKind, Tokenizer, Vocab};

    /// A byte-level tokenizer of one token per byte: enough for llguidance to build a trie and a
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
