//! [`ReplyStream`]: the incremental detokenization of one reply, as every single-reply generation
//! of [`SeamModel`](super::SeamModel) streams it.

use crate::{StreamOffsets, finish_stream, stream_token, tail_flush};
use tokenizers::Tokenizer;

/// One reply's accumulator: [`push`](Self::push) each generated id, then
/// [`finish`](Self::finish) once the decode has succeeded.
pub(super) struct ReplyStream<'t, F> {
    tokenizer: &'t Tokenizer,
    acc: Vec<u32>,
    printed: StreamOffsets,
    on_piece: F,
}

impl<'t, F: FnMut(&str)> ReplyStream<'t, F> {
    pub(super) fn new(tokenizer: &'t Tokenizer, on_piece: F) -> Self {
        Self {
            tokenizer,
            acc: Vec::new(),
            printed: StreamOffsets::default(),
            on_piece,
        }
    }

    /// Stream `id` ([`stream_token`]).
    pub(super) fn push(&mut self, id: u32) {
        stream_token(
            self.tokenizer,
            &mut self.acc,
            &mut self.printed,
            id,
            &mut self.on_piece,
        );
    }

    /// End the stream ([`finish_stream`]), flushing the held tail as `req` asks ([`tail_flush`],
    /// read now, after the decode).
    pub(super) fn finish(mut self, req: Option<&crate::sampling::RequestCtx>) {
        finish_stream(
            self.tokenizer,
            &self.acc,
            &mut self.printed,
            tail_flush(req),
            &mut self.on_piece,
        );
    }
}
