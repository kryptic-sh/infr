//! Whether a reply reasons and how hard, and what a chat template can be told about it.
//!
//! A template is told two variables, `enable_thinking` and `reasoning_effort`. What it does with
//! them is learnt by rendering it, never from the model's name: [`thinking_support`] renders a
//! short conversation of its own once per template and compares the prompts. It does not see a
//! conversation that overrides the switch itself, such as SmolLM3 with `/no_think` in its system
//! message, nor a level the template reads only with tools or on a later turn, and a template
//! that reads other variables is one with no switch. A template with its own word for off
//! (tencent-Hy3 takes `no_think`, which is also its default, and raises on `none`) cannot be
//! told it: where it raises on `none` and has no switch in the flag, whether it can be switched
//! off is not known.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::RenderError;
use crate::template::render_probe;

/// The most templates whose support is kept. A process hosts a few models, so a full cache is
/// emptied rather than ordered.
const THINKING_SUPPORT_CAPACITY: usize = 64;

/// How much of a message a template raised is kept and repeated, in characters.
pub const TEMPLATE_MESSAGE_CAPACITY: usize = 512;

/// `message` cut to [`TEMPLATE_MESSAGE_CAPACITY`], with `…` where something was cut off.
/// Cutting what was already cut changes nothing.
pub fn bounded_message(message: &str) -> String {
    let mut chars = message.chars();
    let mut kept: String = chars.by_ref().take(TEMPLATE_MESSAGE_CAPACITY).collect();
    if chars.next().is_some() {
        kept.push('…');
    }
    kept
}

/// How long all the renders of one probe may take together. A real template takes milliseconds
/// for each; this is far short of what one render of a long conversation may take.
const PROBE_TIME_MAX: Duration = Duration::from_secs(10);

/// How long after a probe that got no answer the next one is tried.
const PROBE_RETRY_DELAY: Duration = Duration::from_secs(60);

/// The effort that is no [`Effort`]: the one some templates switch reasoning off with.
const NO_EFFORT: &str = "none";

/// Efforts no template knows, which differ in their length and their first and last letters, so
/// that a template that writes any part of the level writes them apart.
const UNKNOWN_EFFORTS: [&str; 2] = ["infr-unknown-effort", "zz-not-a-level"];

/// How hard a request asks the model to reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl Effort {
    /// Every level, from the least to the most.
    pub const ALL: [Self; 6] = [
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Xhigh,
        Self::Max,
    ];

    /// The level as a template is told it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

/// What one request asks of the model's reasoning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thinking {
    Off,
    /// Reason, as hard as `effort` says where the template takes a level.
    On {
        effort: Option<Effort>,
    },
}

impl Thinking {
    /// The variables that ask a template for this. `support` is the template's, `None` where it
    /// is not known; only [`Thinking::Off`] depends on it.
    pub fn vars(self, support: Option<&ThinkingSupport>) -> ThinkingVars {
        match self {
            Self::Off => match support.map(|s| s.off) {
                Some(Switch::By(vars)) => vars,
                Some(Switch::Missing | Switch::Unknown) | None => ThinkingVars::flag(false),
            },
            Self::On { effort } => ThinkingVars {
                enable_thinking: true,
                reasoning_effort: effort.map(Effort::as_str),
            },
        }
    }
}

/// The thinking variables of one render.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThinkingVars {
    pub enable_thinking: bool,
    /// `None` leaves `reasoning_effort` undefined: a template may refuse a `none` value.
    pub reasoning_effort: Option<&'static str>,
}

impl ThinkingVars {
    /// `enable_thinking` alone.
    pub const fn flag(enable_thinking: bool) -> Self {
        Self {
            enable_thinking,
            reasoning_effort: None,
        }
    }
}

/// How a template is told not to reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Switch {
    By(ThinkingVars),
    /// Nothing the template is told does.
    Missing,
    /// The renders do not tell.
    Unknown,
}

/// What a chat template does with the thinking variables.
#[derive(Debug, PartialEq, Eq)]
pub struct ThinkingSupport {
    off: Switch,
    /// The levels it raises on, each with the start of the message it raised.
    refused: Vec<(Effort, String)>,
    reads_effort: bool,
}

impl ThinkingSupport {
    /// Whether the template can be told not to reason, `None` where its renders do not tell.
    pub fn can_switch_off(&self) -> Option<bool> {
        match self.off {
            Switch::By(_) => Some(true),
            Switch::Missing => Some(false),
            Switch::Unknown => None,
        }
    }

    /// Whether a level changes what the template renders, or is refused by it.
    pub fn reads_effort(&self) -> bool {
        self.reads_effort
    }

    /// The message the template raises on `effort`, `None` where it takes it. Taking a level is
    /// not applying it: a template may render a level it takes like any other.
    pub fn refusal(&self, effort: Effort) -> Option<&str> {
        self.refused
            .iter()
            .find(|(e, _)| *e == effort)
            .map(|(_, message)| message.as_str())
    }

    /// The levels the template takes, where it refuses some and takes others; `None` where the
    /// renders do not tell them apart.
    pub fn accepted_levels(&self) -> Option<Vec<Effort>> {
        if self.refused.is_empty() || self.refused.len() == Effort::ALL.len() {
            return None;
        }
        let takes = |e: &Effort| self.refusal(*e).is_none();
        Some(Effort::ALL.into_iter().filter(takes).collect())
    }
}

/// The markers that open reasoning in a template or a vocabulary.
pub const REASONING_OPENERS: [&str; 2] = ["<think>", "[THINK]"];

/// What a template of a model that reasons is likely to hold, in lower case: `<think>`,
/// `enable_thinking`, `<seed:think>`, `reasoning_effort`.
const REASONING_HINTS: [&str; 2] = ["think", "reason"];

/// Whether the model with `template` may reason: `false` only where nothing points to it.
/// `probed` says that the template's probe finished, and `vocabulary_opens` that the vocabulary
/// has one of [`REASONING_OPENERS`].
pub fn may_reason(template: Option<&str>, probed: bool, vocabulary_opens: bool) -> bool {
    vocabulary_opens
        || template.is_some_and(|t| {
            let lower = t.to_lowercase();
            !probed || REASONING_HINTS.iter().any(|h| lower.contains(h))
        })
}

/// What is kept of one template's probe.
#[derive(Clone)]
enum Probed {
    Known(Arc<ThinkingSupport>),
    /// The template's own error ends every probe of it.
    Unknowable,
    /// A probe got no answer; none is tried before this.
    NotBefore(Instant),
}

type Cache = Mutex<HashMap<String, Probed>>;

static CACHE: LazyLock<Cache> = LazyLock::new(Cache::default);

/// What `template` does with the thinking variables, probed once and kept.
///
/// `None` when the probe did not finish: the template does not render the probe's conversation,
/// or a render got no answer in time. That refuses nothing: the request is rendered with what it
/// asks for. A template's own error is kept; a probe with no answer is tried again after a while.
pub fn thinking_support(template: &str) -> Option<Arc<ThinkingSupport>> {
    support_in(&CACHE, template, Instant::now(), |vars, deadline| {
        render_probe(template, vars, deadline)
    })
}

fn lock(cache: &Cache) -> MutexGuard<'_, HashMap<String, Probed>> {
    cache
        .lock()
        .expect("nothing panics while this lock is held: it only reads and edits the map")
}

/// [`thinking_support`] over `cache` at the instant `now`, rendering with `render`, which is told
/// when the probe's time is up. No lock is held while it renders, so two requests may probe one
/// template at once.
fn support_in(
    cache: &Cache,
    template: &str,
    now: Instant,
    mut render: impl FnMut(ThinkingVars, Instant) -> Result<String, RenderError>,
) -> Option<Arc<ThinkingSupport>> {
    match lock(cache).get(template) {
        Some(Probed::Known(support)) => return Some(support.clone()),
        Some(Probed::Unknowable) => return None,
        Some(Probed::NotBefore(at)) if now < *at => return None,
        Some(Probed::NotBefore(_)) | None => {}
    }
    let deadline = now + PROBE_TIME_MAX;
    let probed = probe(|vars| {
        // A render is not stopped half way here, only the next one not started.
        if Instant::now() >= deadline || infr_core::shutdown::shutdown_requested() {
            return Err(ProbeError::NoAnswer);
        }
        render(vars, deadline).map_err(ProbeError::from)
    });
    let (kept, support) = match probed {
        Ok(support) => {
            let support = Arc::new(support);
            (Probed::Known(support.clone()), Some(support))
        }
        Err(ProbeError::NoAnswer) => (Probed::NotBefore(now + PROBE_RETRY_DELAY), None),
        Err(ProbeError::Raised(_) | ProbeError::Failed) => (Probed::Unknowable, None),
    };
    let mut cache = lock(cache);
    if cache.len() >= THINKING_SUPPORT_CAPACITY {
        cache.clear();
    }
    cache.insert(template.to_owned(), kept);
    support
}

/// Why a render of the probe gave no prompt.
enum ProbeError {
    /// The template's `raise_exception`, with its message.
    Raised(String),
    /// Another error of the template's own.
    Failed,
    NoAnswer,
}

impl From<RenderError> for ProbeError {
    fn from(e: RenderError) -> Self {
        match e.raised() {
            Some(message) => Self::Raised(message.to_owned()),
            None if e.transient => Self::NoAnswer,
            None => Self::Failed,
        }
    }
}

/// The prompt with reasoning off and `effort`, `None` where the template raises on it.
fn off_with(
    render: &mut impl FnMut(ThinkingVars) -> Result<String, ProbeError>,
    effort: &'static str,
) -> Result<Option<String>, ProbeError> {
    let vars = ThinkingVars {
        enable_thinking: false,
        reasoning_effort: Some(effort),
    };
    match render(vars) {
        Ok(prompt) => Ok(Some(prompt)),
        Err(ProbeError::Raised(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Render with each value of the variables. A render the template stops with `raise_exception`
/// is its refusal of a level; any other failure ends the probe.
fn probe(
    mut render: impl FnMut(ThinkingVars) -> Result<String, ProbeError>,
) -> Result<ThinkingSupport, ProbeError> {
    let on = render(ThinkingVars::flag(true))?;
    let off = render(ThinkingVars::flag(false))?;
    let mut refused = Vec::new();
    let mut reads_effort = false;
    for effort in Effort::ALL {
        let vars = ThinkingVars {
            enable_thinking: true,
            reasoning_effort: Some(effort.as_str()),
        };
        match render(vars) {
            Ok(prompt) => reads_effort |= prompt != on,
            Err(ProbeError::Raised(message)) => {
                refused.push((effort, bounded_message(&message)));
                reads_effort = true;
            }
            Err(e) => return Err(e),
        }
    }
    let off = if off != on {
        // The flag does it alone, and nothing else need be told.
        Switch::By(ThinkingVars::flag(false))
    } else {
        match switches_by_effort(&mut render, &on, &off)? {
            Some(true) => Switch::By(ThinkingVars {
                enable_thinking: false,
                reasoning_effort: Some(NO_EFFORT),
            }),
            Some(false) => Switch::Missing,
            None => Switch::Unknown,
        }
    };
    Ok(ThinkingSupport {
        off,
        refused,
        reads_effort,
    })
}

/// Whether `none` as an effort switches reasoning off. A template that raises on a level it
/// does not know and takes `none` knows `none`. One that takes any level has to render `none`
/// unlike reasoning, and not only because it writes the level it is told. `None` where the
/// renders do not tell: it raises on `none`, or writes a part of the level.
fn switches_by_effort(
    render: &mut impl FnMut(ThinkingVars) -> Result<String, ProbeError>,
    on: &str,
    off: &str,
) -> Result<Option<bool>, ProbeError> {
    let Some(none) = off_with(render, NO_EFFORT)? else {
        return Ok(None);
    };
    let [first, second] = UNKNOWN_EFFORTS;
    let Some(unknown) = off_with(render, first)? else {
        return Ok(Some(true));
    };
    if none == off || none == on {
        return Ok(Some(false));
    }
    let none_lower = none.to_lowercase();
    // What a template that writes the level, in any case, makes of `none`.
    let echoes = |prompt: &str, level: &str| prompt.to_lowercase().replace(level, NO_EFFORT);
    if unknown.to_lowercase().contains(first) {
        return Ok(Some(echoes(&unknown, first) != none_lower));
    }
    let same = off_with(render, second)?.as_ref() == Some(&unknown);
    Ok((same && unknown != none).then_some(true))
}

#[cfg(test)]
#[path = "thinking_tests.rs"]
mod tests;
