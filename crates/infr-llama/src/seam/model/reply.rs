//! [`ReplyStream`]: the incremental detokenization of one reply, as every single-reply generation
//! of [`SeamModel`](super::SeamModel) streams it.

use crate::sampling::RequestCtx;
use crate::{StreamOffsets, finish_stream, stream_reply, tail_flush};
use tokenizers::Tokenizer;

/// One reply's stream: [`push`](Self::push) each generated id, then
/// [`finish`](Self::finish) once the decode has succeeded.
pub(super) struct ReplyStream<'t, F> {
    tokenizer: &'t Tokenizer,
    printed: StreamOffsets,
    req: Option<&'t RequestCtx>,
    on_piece: F,
}

impl<'t, F: FnMut(&str)> ReplyStream<'t, F> {
    pub(super) fn new(tokenizer: &'t Tokenizer, req: Option<&'t RequestCtx>, on_piece: F) -> Self {
        Self {
            tokenizer,
            printed: StreamOffsets::default(),
            req,
            on_piece,
        }
    }

    /// Stream `id` ([`stream_reply`]).
    pub(super) fn push(&mut self, id: u32) {
        stream_reply(
            self.tokenizer,
            &mut self.printed,
            &[id],
            self.req,
            &mut self.on_piece,
        );
    }

    /// End the stream ([`finish_stream`]), flushing the held tail as `req` asks ([`tail_flush`],
    /// read now, after the decode).
    pub(super) fn finish(mut self) {
        finish_stream(&mut self.printed, tail_flush(self.req), &mut self.on_piece);
    }
}
