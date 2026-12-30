//! The control-token markers an output parser reads, kept through stream decoding.
//!
//! Streaming decodes with special tokens skipped, so a format that marks its calls and reasoning
//! with CONTROL tokens would lose them. Decoding each as its own spelling instead would make it
//! indistinguishable from the same characters written as text (a reply quoting what a user
//! typed). Each kept token is therefore decoded to one Unicode noncharacter, a code point no
//! text holds, and the decoder removes those from everything else it decodes (see
//! [`strip_markers`]): a marker in a decoded stream can only have come from its token.

use std::borrow::Cow;

use tknz::{TokenId, Tokenizer};

/// One control token an output parser reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Marker {
    /// `[TOOL_CALLS]`: a call follows.
    ToolCalls,
    /// `[ARGS]`: the call's arguments follow.
    Args,
    /// `[CALL_ID]`: the call's id follows.
    CallId,
    /// `[THINK]`: reasoning follows.
    Think,
    /// `[/THINK]`: the reasoning is over.
    ThinkEnd,
    /// Harmony's `<|start|>`: a message's header follows, its role first.
    Start,
    /// Harmony's `<|end|>`: a message is over, the reply is not.
    End,
    /// Harmony's `<|channel|>`: the message's channel follows.
    Channel,
    /// Harmony's `<|message|>`: the message's body follows.
    Message,
    /// Harmony's `<|constrain|>`: the body's content type follows.
    Constrain,
    /// Harmony's `<|return|>`: the reply is over.
    Return,
    /// Harmony's `<|call|>`: the reply is over, its last message a call to make.
    Call,
}

impl Marker {
    const ALL: [Self; 12] = [
        Self::ToolCalls,
        Self::Args,
        Self::CallId,
        Self::Think,
        Self::ThinkEnd,
        Self::Start,
        Self::End,
        Self::Channel,
        Self::Message,
        Self::Constrain,
        Self::Return,
        Self::Call,
    ];

    /// The token's spelling in the vocabulary.
    pub fn token_text(self) -> &'static str {
        match self {
            Self::ToolCalls => "[TOOL_CALLS]",
            Self::Args => "[ARGS]",
            Self::CallId => "[CALL_ID]",
            Self::Think => "[THINK]",
            Self::ThinkEnd => "[/THINK]",
            Self::Start => "<|start|>",
            Self::End => "<|end|>",
            Self::Channel => "<|channel|>",
            Self::Message => "<|message|>",
            Self::Constrain => "<|constrain|>",
            Self::Return => "<|return|>",
            Self::Call => "<|call|>",
        }
    }

    /// The noncharacter that stands for the token in decoded text, as a string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ToolCalls => "\u{FDD0}",
            Self::Args => "\u{FDD1}",
            Self::CallId => "\u{FDD2}",
            Self::Think => "\u{FDD3}",
            Self::ThinkEnd => "\u{FDD4}",
            Self::Start => "\u{FDD5}",
            Self::End => "\u{FDD6}",
            Self::Channel => "\u{FDD7}",
            Self::Message => "\u{FDD8}",
            Self::Constrain => "\u{FDD9}",
            Self::Return => "\u{FDDA}",
            Self::Call => "\u{FDDB}",
        }
    }

    /// [`Self::as_str`] as the one character it is.
    pub fn as_char(self) -> char {
        self.as_str()
            .chars()
            .next()
            .expect("each marker is one character")
    }

    /// The marker `c` stands for.
    pub fn from_char(c: char) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.as_char() == c)
    }
}

/// The ids of a vocabulary's markers.
#[derive(Debug)]
pub struct MarkerIds(Vec<(u32, Marker)>);

impl MarkerIds {
    /// The markers `tokenizer` has, or `None` for a vocabulary whose markers are not kept: it must
    /// have both `[TOOL_CALLS]` and `[ARGS]` as tokens, or all of harmony's `<|start|>`,
    /// `<|channel|>` and `<|message|>`.
    pub fn of(tokenizer: &Tokenizer) -> Option<Self> {
        let id = |m: Marker| tokenizer.token_to_id(m.token_text()).map(TokenId::as_u32);
        let has_all = |markers: &[Marker]| markers.iter().all(|&m| id(m).is_some());
        if !has_all(&[Marker::ToolCalls, Marker::Args])
            && !has_all(&[Marker::Start, Marker::Channel, Marker::Message])
        {
            return None;
        }
        Some(Self(
            Marker::ALL
                .into_iter()
                .filter_map(|m| Some((id(m)?, m)))
                .collect(),
        ))
    }

    /// The marker `id` is.
    pub fn get(&self, id: u32) -> Option<Marker> {
        self.0.iter().find(|(i, _)| *i == id).map(|&(_, m)| m)
    }

    /// The id of `marker`, when the vocabulary has it.
    pub fn id(&self, marker: Marker) -> Option<u32> {
        self.0.iter().find(|(_, m)| *m == marker).map(|&(i, _)| i)
    }
}

/// `text` without any marker characters.
pub fn strip_markers(text: &str) -> Cow<'_, str> {
    if text.contains(|c| Marker::from_char(c).is_some()) {
        Cow::Owned(
            text.chars()
                .filter(|&c| Marker::from_char(c).is_none())
                .collect(),
        )
    } else {
        Cow::Borrowed(text)
    }
}
