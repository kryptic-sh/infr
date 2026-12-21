//! Grammar-constrained decoding via [`llguidance`] — the reliability tier of tool calling (llama.cpp
//! parity). A [`Constraint`] wraps an llguidance `Matcher` over the model's tokenizer and, each decode
//! step, (a) masks the logits to the grammatically-allowed tokens and (b) consumes the sampled token
//! to advance the grammar (plus any deterministically-forced "fast-forward" tokens). When tools are in
//! play the grammar forces syntactically-valid, schema-conforming `<tool_call>` JSON, so even tiny
//! models can't emit malformed calls.
//!
//! The tokenizer bridge uses [`ByteTokenizer::from_json_bytes`] (the tokenizer's serialized JSON)
//! rather than `from_tokenizer`, so it's immune to the `tokenizers` crate-version skew between infr
//! (0.20) and toktrie (0.21).
//!
//! The GGUF→`tokenizers`→serialized-JSON tokenizer bridge is not canonical in toktrie's sense, so
//! `NonCanonicalEnv` reports `tokenize_is_canonical() == false` (disabling token-healing) and the
//! decode loop validates each sampled token before committing ([`Constraint::try_accept`]),
//! re-picking on a superset rejection. If the grammar reaches a non-accepting state that allows no
//! token (`StepEnd::Stuck`), generation ends with [`crate::GenStats::grammar_stuck`] and the server
//! fails the forced-tool or `response_format` request rather than falling back to unconstrained
//! generation. Backends without constraint support fail with [`ConstraintUnsupported`], and
//! grammars llguidance cannot compile fail with [`GrammarRejected`].

use anyhow::{anyhow, Result};

mod caps;
mod shape;
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{TokEnv, TokTrie, TokenId, TokenizerEnv};
use llguidance::{Matcher, ParserFactory};
use serde_json::Value;
use std::sync::Arc;
use tokenizers::Tokenizer;
use toktrie_hf_tokenizers::{ByteTokenizer, ByteTokenizerEnv};

/// Wraps a [`ByteTokenizerEnv`] to report itself NON-canonical. `ByteTokenizerEnv` inherits the trait
/// default `tokenize_is_canonical() == true`, which makes llguidance enable token-healing: it computes
/// a byte-forced prefix and returns a HEALED mask that's only exact for a truly-canonical tokenizer.
/// The GGUF→`tokenizers`→serialized-JSON bridge is NOT canonical, so the healed mask is a SUPERSET that
/// `consume_token` then rejects (the live "forced bytes: got '{'; applying '!'" bug). Forcing the flag
/// to `false` makes llguidance use the conservative, non-canonical-safe masking path where
/// `compute_mask` and `consume_token` agree.
struct NonCanonicalEnv(ByteTokenizerEnv);

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl TokenizerEnv for NonCanonicalEnv {
    fn tok_trie(&self) -> &TokTrie {
        self.0.tok_trie()
    }
    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.0.tokenize_bytes(s)
    }
    fn tokenize_is_canonical(&self) -> bool {
        false
    }
}

/// Build an llguidance [`TokEnv`] from infr's in-memory tokenizer. Serializes the tokenizer to JSON
/// and reparses it on toktrie's side (decoupling the `tokenizers` versions); `eos_ids` mark stop
/// tokens; `vocab` is the model's logit width so the token trie matches the logits exactly. Wrapped in
/// `NonCanonicalEnv` so the mask is consistent with `consume` (see that type's docs).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn build_tok_env(tokenizer: &Tokenizer, vocab: usize, eos_ids: &[u32]) -> Result<TokEnv> {
    let json = tokenizer
        .to_string(false)
        .map_err(|e| anyhow!("serialize tokenizer: {e}"))?;
    let mut bt = ByteTokenizer::from_json_bytes(json.as_bytes())
        .map_err(|e| anyhow!("byte tokenizer: {e}"))?;
    if !eos_ids.is_empty() {
        let bt_vocab = usize::try_from(bt.tokrx_info().vocab_size).unwrap_or(usize::MAX);
        let limit = bt_vocab.min(vocab);
        let mut deduped = Vec::with_capacity(eos_ids.len());
        for &tok in eos_ids {
            if (tok as usize) >= limit {
                anyhow::bail!("EOS token id {tok} is out of range for vocabulary size {limit}");
            }
            if !deduped.contains(&tok) {
                deduped.push(tok);
            }
        }
        bt.set_eos_tokens(&deduped);
    }
    let env = ByteTokenizerEnv::new(bt, Some(vocab)).map_err(|e| anyhow!("tok env: {e}"))?;
    Ok(Arc::new(NonCanonicalEnv(env)))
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
/// its token trie. Building it serialises and re-parses the whole tokenizer, so it is built once
/// and shared; only the parser is per request ([`ConstraintEnv::constraint`]).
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
    /// depth bounds, `$ref` and value counts), which keeps the compile inside it. A grammar built
    /// outside this crate gets the stack, not that check.
    pub fn constraint(&self, grammar: TopLevelGrammar) -> Result<Constraint> {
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
        GrammarRejected {
            message: message.into(),
            in_tools: true,
        }
        .into()
    }
}

/// `e` blamed on the request's `tools` when it is a [`GrammarRejected`]; any other error as is.
fn blame_tools(e: anyhow::Error) -> anyhow::Error {
    match e.downcast::<GrammarRejected>() {
        Ok(r) => GrammarRejected::tools(r.message),
        Err(e) => e,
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

/// Builds the grammar [`Constraint`] that FORCES a valid, schema-conforming tool call, for
/// `tool_choice` values that require one (`"required"`, or a named function). Tokenizer-based (no
/// `Llama` needed) so the seam backends share it. Built once per model: the [`ConstraintEnv`] is
/// made on the first request that forces a call and reused after that.
#[derive(Default)]
pub struct ToolConstrainer {
    env: std::sync::OnceLock<std::result::Result<ConstraintEnv, String>>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ToolConstrainer {
    /// The forced tool-call constraint for one request, or `None` for `"auto"`/`"none"`/absent
    /// `tool_choice` — and when `tools` is absent, without reading `tool_choice` at all.
    /// `tokenizer`, `vocab` and `eos_ids` must be the same on every call: they only shape the
    /// environment the first forced request builds.
    pub fn constraint(
        &self,
        tokenizer: &Tokenizer,
        vocab: usize,
        eos_ids: &[u32],
        tools: Option<&Value>,
        tool_choice: Option<&str>,
    ) -> Result<Option<Constraint>> {
        let Some(grammar) = forced_tool_grammar(tools, tool_choice)? else {
            return Ok(None);
        };
        self.env(tokenizer, vocab, eos_ids)?
            .constraint(grammar)
            .map(Some)
            .map_err(blame_tools)
    }

    /// The constraint for a `response_format` reply: a JSON value matching `schema`, or — when
    /// `tools` are offered and callable — one or more Hermes `<tool_call>` blocks instead, each
    /// body constrained like a forced call's. The JSON is the whole reply, so the prompt must be
    /// rendered with thinking off. Shares the forced calls' environment, under the same
    /// once-per-model contract for `tokenizer`, `vocab` and `eos_ids`. A schema llguidance
    /// cannot compile fails with [`GrammarRejected`], blaming the tools when one of their schemas
    /// is the one at fault.
    pub fn response_constraint(
        &self,
        tokenizer: &Tokenizer,
        vocab: usize,
        eos_ids: &[u32],
        schema: &Value,
        tools: Option<&Value>,
    ) -> Result<Constraint> {
        let env = self.env(tokenizer, vocab, eos_ids)?;
        let reply = with_json_options(&caps::cap_numbers(schema)?);
        // The shape check again, on exactly what llguidance will compile.
        shape::check_shape(&reply)?;
        let Some(tools) = tools else {
            return env.constraint(TopLevelGrammar::from_json_schema(reply));
        };
        let call = call_schema(tools)?;
        let grammar = response_format_grammar(
            &reply,
            &call,
            &env.marker("<tool_call>"),
            &env.marker("</tool_call>"),
        )?;
        env.constraint(grammar).map_err(|e| {
            // The combined grammar does not say which half failed: the call schema compiled on
            // its own does, and it is only compiled again on this failure path.
            match env.constraint(TopLevelGrammar::from_json_schema(call)) {
                Err(tools_err) => blame_tools(tools_err),
                Ok(_) => e,
            }
        })
    }

    /// The shared environment, built by the first request that needs one.
    fn env(&self, tokenizer: &Tokenizer, vocab: usize, eos_ids: &[u32]) -> Result<&ConstraintEnv> {
        self.env
            .get_or_init(|| {
                ConstraintEnv::new(tokenizer, vocab, eos_ids).map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| anyhow!("{e}"))
    }
}

/// Whether a request's `tool_choice` forces a tool call over its `tools` — `"required"` or a
/// function name, with `tools` present — so its reply needs a grammar. The decision
/// [`ToolConstrainer::constraint`] makes, without building anything.
pub fn forces_tool_call(tools: Option<&Value>, tool_choice: Option<&str>) -> bool {
    tools.is_some() && !matches!(tool_choice, None | Some("auto") | Some("none"))
}

/// The grammar a `tool_choice` forces over `tools`: `"required"` (any tool) or a named function
/// (that one), `None` for `"auto"`/`"none"`/absent.
fn forced_tool_grammar(
    tools: Option<&Value>,
    tool_choice: Option<&str>,
) -> Result<Option<TopLevelGrammar>> {
    let Some(tools) = tools.filter(|_| forces_tool_call(tools, tool_choice)) else {
        return Ok(None);
    };
    let only = tool_choice
        .filter(|c| *c != "required")
        .map(|c| c.trim_matches('"'));
    let filtered;
    let tools = if let Some(name) = only {
        let arr = tools.as_array().cloned().unwrap_or_default();
        filtered = Value::Array(
            arr.into_iter()
                .filter(|t| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        == Some(name)
                })
                .collect(),
        );
        &filtered
    } else {
        tools
    };
    forced_tool_call_grammar(tools).map(Some)
}

/// Build a JSON-schema grammar constraining the tool-call BODY — a single JSON object
/// `{"name": <one-of-the-tool-names>, "arguments": <that tool's parameter schema>}` (the union over
/// the request's tools). The caller prefills the `<tool_call>` opener and constrains only this body,
/// so the grammar stays pure JSON over normal byte tokens (no special-token / byte-grammar mismatch).
/// Used for `tool_choice: "required"` / a named tool — the model MUST emit one valid, schema-conforming
/// call. `tools` is the OpenAI `tools` array.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn forced_tool_call_grammar(tools: &Value) -> Result<TopLevelGrammar> {
    Ok(TopLevelGrammar::from_json_schema(call_schema(tools)?))
}

/// The call-body schema over `tools` as llguidance compiles it — [`tool_call_schema`] with the
/// JSON options — after the shape check has passed on exactly that JSON (a refusal blames the
/// tools).
fn call_schema(tools: &Value) -> Result<Value> {
    let call = with_json_options(&tool_call_schema(tools)?);
    shape::check_shape(&call).map_err(|r| GrammarRejected::tools(r.message))?;
    Ok(call)
}

/// The JSON schema of one tool-call body over `tools`: `{"name": .., "arguments": ..}`, one
/// `anyOf` alternative per tool.
fn tool_call_schema(tools: &Value) -> Result<Value> {
    let arr = tools
        .as_array()
        .ok_or_else(|| GrammarRejected::tools("`tools` is not an array"))?;
    // One JSON-schema alternative per tool: { name: const, arguments: <params> }.
    let mut alts: Vec<Value> = Vec::new();
    for (i, t) in arr.iter().enumerate() {
        let f = t
            .get("function")
            .ok_or_else(|| GrammarRejected::tools("a tool has no `function`"))?;
        let name = f
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| GrammarRejected::tools("a tool has no string `function.name`"))?;
        let mut params = f
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({"type": "object"}));
        // Refused here, for the forced path as for `response_format`: a schema llguidance would
        // miscompile or not survive compiling (see `caps::check_schema`). Checked as the client
        // wrote it, its references relative to the parameters themselves…
        caps::check_schema(&params).map_err(|r| GrammarRejected::tools(r.message))?;
        // …which is how a tool's `#/$defs/…` means them, so they are moved to where the
        // parameters sit in this schema.
        shape::relocate_refs(&mut params, &format!("/anyOf/{i}/properties/arguments"));
        // A `$schema` there passed the check, so it names a dialect the shape check accepts, its
        // rules applied; below the root of this schema it would be refused. It is dropped, and
        // the tool compiled as 2020-12 means what it meant: see `shape::drop_dialect`.
        shape::drop_dialect(&mut params);
        alts.push(serde_json::json!({
            "type": "object",
            "properties": {
                "name": { "const": name },
                "arguments": params,
            },
            "required": ["name", "arguments"],
            "additionalProperties": false,
        }));
    }
    Ok(serde_json::json!({ "anyOf": alts }))
}

/// The whitespace a JSON value under one of these grammars may put between two of its tokens: a
/// run of at most this many characters, as llama.cpp's JSON grammars bound it. llguidance's default
/// allows any run, and a small model under the grammar will drift into one — tabs until the budget
/// runs out.
const JSON_WHITESPACE: &str = r"[\x20\x0A\x0D\x09]{1,20}";

/// `schema` with the llguidance JSON options every grammar here compiles with: whitespace bounded
/// to [`JSON_WHITESPACE`], and `oneOf` read as `anyOf`, as llama.cpp's `json-schema-to-grammar`
/// reads it — exclusivity is a property a generating grammar cannot check, and llguidance refuses
/// a `oneOf` whose branches it cannot prove disjoint. A schema that sets its own options
/// (`x-guidance`) keeps them.
fn with_json_options(schema: &Value) -> Value {
    let mut schema = schema.clone();
    if let Some(obj) = schema.as_object_mut() {
        obj.entry("x-guidance").or_insert_with(
            || serde_json::json!({ "whitespace_pattern": JSON_WHITESPACE, "coerce_one_of": true }),
        );
    }
    schema
}

/// The grammar for a `response_format` reply that may also be tool calls: one JSON value matching
/// `reply`, or — `tools` offered, and callable (`tool_choice` `"auto"` or absent), as OpenAI
/// allows — one or more Hermes `<tool_call>` blocks, the dialect the forced tool path primes, each
/// body matching `call`. The choice is the model's; the grammar only guarantees that whichever it
/// makes is well formed. `open` and `close` are the block markers already spelled for lark (see
/// [`ConstraintEnv::marker`]).
///
/// The JSON is the WHOLE reply — no reasoning block, no code fence — so the caller must render
/// the prompt with thinking off: a thinking model's `<think>` markers are its own special tokens,
/// and a grammar that let the model reason first would have to know each template's markers.
fn response_format_grammar(
    reply: &Value,
    call: &Value,
    open: &str,
    close: &str,
) -> Result<TopLevelGrammar> {
    // `%json` takes the schema as JSON text, so serialising it is the whole embedding. The
    // whitespace between call blocks, and after the last one, is bounded like the JSON's own.
    let lark = format!(
        "start: reply | calls\n\
         reply: %json {reply}\n\
         calls: call (WS? call)* WS?\n\
         call: {open} WS? %json {call} WS? {close}\n\
         WS: /{ws}/\n",
        ws = JSON_WHITESPACE,
        reply = serde_json::to_string(reply)?,
        call = serde_json::to_string(call)?,
    );
    Ok(TopLevelGrammar::from_lark(lark))
}

/// Fixtures the crate's tests share.
#[cfg(test)]
pub(crate) mod tests_support {
    use tokenizers::Tokenizer;

    /// A byte-level tokenizer of one token per byte: enough for llguidance to build a trie and a
    /// JSON grammar over, with no model file.
    pub(crate) fn byte_tokenizer() -> Tokenizer {
        use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
        use tokenizers::models::bpe::BPE;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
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
        // No prefix space: the tests' texts are tokenized as a model would emit them.
        tok.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
        tok.with_decoder(Some(ByteLevelDecoder::default()));
        tok
    }
}

#[cfg(test)]
#[path = "grammar/grammar_tests.rs"]
mod tests;
