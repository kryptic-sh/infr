//! The fixed chat prompts a bench feeds a model as a user's turn.
//!
//! Where a model's work depends on what it is asked (DiffusionGemma's step count follows the
//! text it denoises), a figure only compares with another one measured on the same prompt. The
//! texts are therefore frozen: a new prompt is a new [`BenchPrompt`], never an edit of an old
//! one.

use std::borrow::Cow;

use crate::BENCH_TEXT_BUILTIN;

/// How far into [`BENCH_TEXT_BUILTIN`] the long prompt's document reaches at most, in bytes:
/// about 4k tokens by the Gemma 4 tokenizer. The document ends at the last line break before it.
const DOCUMENT_MAX_BYTES: usize = 15_000;

const QUESTION: &str = "Why does the sky look blue during the day and red at sunset?";

const CODING: &str = "Write a Python function that merges two sorted lists into one sorted list \
                      without calling sorted() or sort(). Give it a short docstring and two \
                      examples of its use.";

const DOCUMENT_QUESTION: &str = "Summarise the document above in a few bullet points: what the \
                                 project is, what it supports and how it is used.";

/// One of the bench's fixed prompts: the user's turn, before the model's chat template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchPrompt {
    /// A short question.
    Question,
    /// A small coding task.
    Coding,
    /// A long document (a prefix of [`BENCH_TEXT_BUILTIN`]) followed by a question about it.
    Document,
}

impl BenchPrompt {
    /// Every prompt, the one a bench reports as its main figure (the coding task) first.
    pub const ALL_MAIN_FIRST: [Self; 3] = [Self::Coding, Self::Question, Self::Document];

    /// The name a result line, `--json` and `--workload prompt:NAME` know this prompt by.
    pub fn name(self) -> &'static str {
        match self {
            Self::Question => "question",
            Self::Coding => "coding",
            Self::Document => "document",
        }
    }

    /// The prompt [`name`](Self::name)d `name`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL_MAIN_FIRST.into_iter().find(|p| p.name() == name)
    }

    /// The text of the user's turn.
    ///
    /// # Panics
    ///
    /// Never in a build whose [`BENCH_TEXT_BUILTIN`] is the committed fixture: the document is
    /// cut from its first lines.
    pub fn text(self) -> Cow<'static, str> {
        match self {
            Self::Question => Cow::Borrowed(QUESTION),
            Self::Coding => Cow::Borrowed(CODING),
            Self::Document => {
                // A line break is a character boundary, so the cut is UTF-8-safe.
                let end = BENCH_TEXT_BUILTIN.as_bytes()[..DOCUMENT_MAX_BYTES]
                    .iter()
                    .rposition(|&b| b == b'\n')
                    .expect("the built-in bench text has a line break in its first lines");
                Cow::Owned(format!(
                    "{}\n\n{DOCUMENT_QUESTION}",
                    &BENCH_TEXT_BUILTIN[..end]
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::BenchPrompt;

    /// The prompts are the ones the recorded figures were measured on.
    #[test]
    fn the_bench_prompts_are_frozen() {
        let pinned = [
            (
                BenchPrompt::Coding,
                "coding",
                "ee9efea5c1f452fe4b2392c1e4b27c2023055a93ff91e412d23173e3dd148d91",
            ),
            (
                BenchPrompt::Question,
                "question",
                "46044f23b83fd570042867f794b16f50fb2889c554d271a43e02ec153cb8f005",
            ),
            (
                BenchPrompt::Document,
                "document",
                "95ed7f96cae0f67eb3419c61d32047397d2919714ab63757dbf8fa6cc1e659b1",
            ),
        ];
        assert_eq!(pinned.map(|(p, ..)| p), BenchPrompt::ALL_MAIN_FIRST);
        for (prompt, name, sha) in pinned {
            assert_eq!(prompt.name(), name);
            assert_eq!(BenchPrompt::from_name(name), Some(prompt));
            let got = format!("{:x}", Sha256::digest(prompt.text().as_bytes()));
            assert_eq!(
                got, sha,
                "the `{name}` bench prompt changed: figures measured on the old text do not \
                 compare with new ones, so add a new prompt instead of editing this one"
            );
        }
        assert_eq!(BenchPrompt::from_name("essay"), None);
    }
}
