//! The stub generator: it plays a fixed reply and records what the server handed it.

use super::*;
use std::sync::{
    Mutex,
    mpsc::{Receiver, Sender},
};

/// One thing a [`Script`] does while generating. `/v1/completions` sees only the text and the
/// log probabilities.
pub enum Step {
    Think(&'static str),
    Say(&'static str),
    /// A tool call: its name and its arguments.
    Call(&'static str, &'static str),
    /// A forced custom tool call: its name and its raw string input.
    CustomCall(&'static str, &'static str),
    /// The log probability of the token `hi`, with one alternative.
    Logprob,
}

/// The prompt length [`Script`] accepts.
const SCRIPT_CONTEXT: u32 = 4096;

/// The longest a [`Script`] waits for a test, so a broken server fails instead of hanging.
pub(super) const WAIT_MAX: Duration = Duration::from_secs(10);

/// What the server handed one call of the generator. A field the call does not receive is empty.
#[derive(Debug, Default, PartialEq)]
pub struct Seen {
    pub(super) call: &'static str,
    /// The messages in their `Debug` form, as [`ChatMessage`] has no equality.
    pub(super) messages: String,
    /// The `tools` array as text: the order of its keys changes the prompt, and `Value`'s
    /// equality ignores it. Empty for none.
    pub(super) tools: String,
    pub(super) tool_choice: Option<ToolChoice>,
    pub(super) prompt: String,
    pub(super) params: GenParams,
}

/// A generator that plays a fixed reply.
pub struct Script {
    pub(super) steps: &'static [Step],
    /// How the generation ends: a finish reason, or what makes its failure.
    pub(super) end: Result<Finish, fn() -> anyhow::Error>,
    /// The prompt length preparation reports; `None` prepares nothing.
    pub(super) prompt: Option<u32>,
    /// Preparation fails with this message.
    pub(super) unready: Option<&'static str>,
    /// Told when preparation starts, which then waits until the receiver receives.
    pub(super) hold_preparing: Option<(Sender<()>, Mutex<Receiver<()>>)>,
    /// Preparation panics with this message.
    pub(super) panics_preparing: Option<&'static str>,
    /// Preparation leaves out the field that asked for reasoning.
    pub(super) ignores_thinking: bool,
    /// Preparation refuses `response_format` with this message.
    pub(super) refuses: Option<&'static str>,
    /// Every call, in order.
    pub(super) seen: Arc<Mutex<Vec<Seen>>>,
    /// Generation stops after its first step until this receives.
    pub(super) hold: Option<Mutex<Receiver<()>>>,
    /// Told when generation reaches the pause of `hold`.
    pub(super) paused: Option<Sender<()>>,
    /// Generation goes on after its last step until the server cancels it.
    pub(super) until_cancelled: bool,
    /// What the model card reports.
    pub(super) context_length: Option<usize>,
    /// The `reasoning_tokens` of the outcome.
    pub(super) reasoning_tokens: u32,
    /// Generation says when its first token came, before its first step, and then takes this
    /// long.
    pub(super) first_token_then: Option<Duration>,
}

impl Default for Script {
    fn default() -> Self {
        Self {
            steps: &[Step::Say("Hello"), Step::Say(" world")],
            end: Ok(Finish::Stop),
            prompt: None,
            unready: None,
            hold_preparing: None,
            panics_preparing: None,
            ignores_thinking: false,
            refuses: None,
            seen: Arc::default(),
            hold: None,
            paused: None,
            until_cancelled: false,
            context_length: None,
            reasoning_tokens: 0,
            first_token_then: None,
        }
    }
}

impl Script {
    pub(super) fn playing(steps: &'static [Step]) -> Self {
        Self {
            steps,
            ..Self::default()
        }
    }

    /// A reply whose preparation counts a prompt of `tokens` tokens.
    pub fn counting(tokens: u32) -> Self {
        Self {
            prompt: Some(tokens),
            ..Self::default()
        }
    }

    fn record(&self, seen: Seen) {
        self.seen.lock().unwrap().push(seen);
    }

    fn pause_after(&self, step: usize) {
        if let (0, Some(paused)) = (step, &self.paused) {
            // Nobody listening is no reason to stop.
            let _ = paused.send(());
        }
        if let (0, Some(hold)) = (step, &self.hold) {
            // Released or timed out, the generation goes on either way.
            let _ = hold.lock().unwrap().recv_timeout(WAIT_MAX);
        }
    }

    /// The first token's signal, if the script gives one, and the time generation then takes.
    fn signal(&self) -> Option<Instant> {
        self.first_token_then.map(|rest| {
            let at = Instant::now();
            std::thread::sleep(rest);
            at
        })
    }

    fn end(
        &self,
        cancel: &AtomicBool,
        first_token: Option<Instant>,
    ) -> anyhow::Result<ChatOutcome> {
        if self.steps.is_empty() {
            // Nothing is sent: a test waits for this as for a first step.
            self.pause_after(0);
        }
        let started = Instant::now();
        while self.until_cancelled
            && !cancel.load(Ordering::Relaxed)
            && started.elapsed() < WAIT_MAX
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        if self.until_cancelled && !cancel.load(Ordering::Relaxed) {
            anyhow::bail!("never cancelled");
        }
        match self.end {
            Ok(finish) => Ok(ChatOutcome {
                finish,
                prompt_tokens: 7,
                completion_tokens: 5,
                cached_tokens: 2,
                reasoning_tokens: self.reasoning_tokens,
                first_token: first_token.map(FirstToken::Alone),
            }),
            Err(failure) => Err(failure()),
        }
    }

    fn prepared(&self) -> anyhow::Result<Option<u32>> {
        if let Some((preparing, hold)) = &self.hold_preparing {
            // Nobody listening is no reason to stop, and released or timed out it goes on.
            let _ = preparing.send(());
            let _ = hold.lock().unwrap().recv_timeout(WAIT_MAX);
        }
        if let Some(message) = self.panics_preparing {
            panic!("{message}");
        }
        if let Some(message) = self.unready {
            anyhow::bail!(message);
        }
        if let Some(message) = self.refuses {
            return Err(ParamError {
                param: "response_format",
                message: message.into(),
            }
            .into());
        }
        Ok(self.prompt)
    }
}

impl ChatGenerator for Script {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn supports_logprobs(&self) -> bool {
        true
    }

    fn context_length(&self) -> Option<usize> {
        self.context_length
    }

    fn prepare(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&ToolChoice>,
        params: &GenParams,
    ) -> anyhow::Result<Option<PreparedRequest>> {
        self.record(Seen {
            call: "prepare",
            messages: format!("{messages:?}"),
            tools: tools.map_or_else(String::new, ToString::to_string),
            tool_choice: tool_choice.cloned(),
            prompt: String::new(),
            params: params.clone(),
        });
        let ignored: Vec<&str> = params
            .thinking
            .filter(|_| self.ignores_thinking)
            .map(|ask| ask.field)
            .into_iter()
            .collect();
        Ok(self
            .prepared()?
            .map(|n| PreparedRequest::new(n, Some(SCRIPT_CONTEXT), ()).ignoring(ignored)))
    }

    fn prepare_completion(&self, prompt: &str) -> anyhow::Result<Option<PreparedRequest>> {
        self.record(Seen {
            call: "prepare_completion",
            prompt: prompt.into(),
            ..Seen::default()
        });
        Ok(self
            .prepared()?
            .map(|n| PreparedRequest::new(n, Some(SCRIPT_CONTEXT), ())))
    }

    fn chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&ToolChoice>,
        params: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        self.record(Seen {
            call: "chat",
            messages: format!("{messages:?}"),
            tools: tools.map_or_else(String::new, ToString::to_string),
            tool_choice: tool_choice.cloned(),
            prompt: String::new(),
            params: params.clone(),
        });
        let first_token = self.signal();
        for (i, step) in self.steps.iter().enumerate() {
            on_delta(match step {
                Step::Think(t) => Delta::Reasoning((*t).into()),
                Step::Say(t) => Delta::Content((*t).into()),
                Step::Call(name, arguments) => Delta::ToolCall {
                    name: (*name).into(),
                    arguments: (*arguments).into(),
                },
                Step::CustomCall(name, input) => Delta::CustomToolCall {
                    name: (*name).into(),
                    input: (*input).into(),
                },
                Step::Logprob => Delta::Logprob(hi_logprob(params.top_logprobs)),
            });
            self.pause_after(i);
        }
        self.end(cancel, first_token)
    }

    fn complete_with_logprobs(
        &self,
        prompt: &str,
        params: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_text: &mut dyn FnMut(&str),
        on_logprob: &mut dyn FnMut(infr_chat::TokenLogprob),
    ) -> anyhow::Result<ChatOutcome> {
        self.record(Seen {
            call: "complete",
            prompt: prompt.into(),
            params: params.clone(),
            ..Seen::default()
        });
        let first_token = self.signal();
        for (i, step) in self.steps.iter().enumerate() {
            match step {
                Step::Say(t) => on_text(t),
                Step::Logprob => on_logprob(hi_logprob(params.top_logprobs)),
                Step::Think(_) | Step::Call(..) | Step::CustomCall(..) => {}
            }
            self.pause_after(i);
        }
        self.end(cancel, first_token)
    }

    fn supports_embeddings(&self) -> bool {
        true
    }

    fn embedding_dim(&self) -> Option<usize> {
        Some(4)
    }

    fn prepare_embeddings(
        &self,
        inputs: &[EmbeddingInput],
        dimensions: Option<usize>,
    ) -> anyhow::Result<Option<PreparedRequest>> {
        self.record(Seen {
            call: "prepare_embeddings",
            prompt: format!("{inputs:?}"),
            ..Seen::default()
        });
        if let Some(d) = dimensions
            && (d == 0 || d > 4)
        {
            return Err(ParamError {
                param: "dimensions",
                message: format!("dimensions must be between 1 and 4, got {d}"),
            }
            .into());
        }
        Ok(self
            .prepared()?
            .map(|n| PreparedRequest::new(n, Some(SCRIPT_CONTEXT), ())))
    }

    fn embed(
        &self,
        inputs: &[EmbeddingInput],
        dimensions: Option<usize>,
        _params: &GenParams,
        cancel: &Arc<AtomicBool>,
    ) -> anyhow::Result<EmbeddingOutcome> {
        self.record(Seen {
            call: "embed",
            prompt: format!("{inputs:?}"),
            ..Seen::default()
        });
        if !self.steps.is_empty() {
            self.pause_after(0);
        }
        let _ = self.end(cancel, None)?;
        let dim = dimensions.unwrap_or(4);
        if dim == 0 || dim > 4 {
            return Err(ParamError {
                param: "dimensions",
                message: format!("dimensions must be between 1 and 4, got {dim}"),
            }
            .into());
        }
        let vectors = inputs
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let seed = match item {
                    EmbeddingInput::Text(s) => s.len() as f32 + 1.0,
                    EmbeddingInput::Tokens(ids) => ids.first().copied().unwrap_or(1) as f32 + 1.0,
                };
                let raw = [seed, 2.0, 3.0, 4.0];
                let mut v = raw[..dim].to_vec();
                let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
                if norm > 0.0 {
                    for x in &mut v {
                        *x /= norm;
                    }
                }
                EmbeddingVector { index, vector: v }
            })
            .collect();
        Ok(EmbeddingOutcome {
            vectors,
            prompt_tokens: 7,
            cached_tokens: 2,
        })
    }
}
