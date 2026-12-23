//! Incremental detokenization of a streamed reply.
use tokenizers::Tokenizer;

/// Where a streaming decode stands in its accumulator: the HF `TextStreamer` / vLLM
/// `prefix_offset` / `read_offset` pair. `acc[read..]` has not been emitted yet; `acc[prefix..read]`
/// is the last emitted stretch, decoded again as left context so that a decoder whose output
/// depends on the tokens before it (a Metaspace leading space, a byte-fallback sequence) produces
/// the same text for the new tokens that decoding the whole sequence would.
#[derive(Debug, Default)]
pub(crate) struct StreamOffsets {
    prefix: usize,
    read: usize,
}

/// The one decoder call streaming makes, behind a trait so a test can count the ids it is handed —
/// the work this module exists to keep linear.
pub(crate) trait StreamDecode {
    /// `ids` decoded with special tokens skipped, or `None` when the decoder fails.
    fn decode_ids(&self, ids: &[u32]) -> Option<String>;
}

impl StreamDecode for Tokenizer {
    fn decode_ids(&self, ids: &[u32]) -> Option<String> {
        self.decode(ids, true).ok()
    }
}

/// UTF-8-safe incremental detokenizer for streaming: appends `id` to `acc` and emits the text it
/// completes — holding back a trailing `�` (a multi-byte char split across tokens) until it
/// completes. Mirrors the GPU path's streamer.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn stream_token(
    tokenizer: &impl StreamDecode,
    acc: &mut Vec<u32>,
    at: &mut StreamOffsets,
    id: u32,
    on_piece: &mut impl FnMut(&str),
) {
    acc.push(id);
    emit_decoded_suffix(tokenizer, acc, at, true, on_piece);
}

/// Like [`stream_token`], but commits a whole SPAN of ids at once. Callers that already hold every
/// id of a chunk (diffusion's per-block `on_block` — the whole block's tokens are decided together)
/// use this so the new ids are decoded ONCE per span instead of once per id. Same UTF-8 holdback
/// semantics and same emitted bytes as feeding the ids through [`stream_token`] one at a time —
/// only the number of `decode` calls (and `on_piece` chunk boundaries) differs.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn stream_tokens(
    tokenizer: &impl StreamDecode,
    acc: &mut Vec<u32>,
    at: &mut StreamOffsets,
    ids: &[u32],
    on_piece: &mut impl FnMut(&str),
) {
    if ids.is_empty() {
        return;
    }
    acc.extend_from_slice(ids);
    emit_decoded_suffix(tokenizer, acc, at, true, on_piece);
}

/// Ends a stream: with `flush`, emits what [`emit_decoded_suffix`] is still holding back (an
/// incomplete UTF-8 tail, as the decoder's U+FFFD replacement), so a reply that ends inside a
/// character keeps those bytes, as llama.cpp's non-streamed reply does. Without it nothing is
/// emitted, which is what a streamed reply does (llama.cpp's final chunk is empty).
///
/// Every holder of a [`StreamOffsets`] calls this after its decode; `flush` comes from
/// [`tail_flush`] where a request is in hand.
pub(crate) fn finish_stream(
    tokenizer: &impl StreamDecode,
    acc: &[u32],
    at: &mut StreamOffsets,
    flush: bool,
    on_piece: &mut impl FnMut(&str),
) {
    if flush {
        emit_decoded_suffix(tokenizer, acc, at, false, on_piece);
    }
}

/// Whether the decode of `req` should flush its held tail: the request asked for it
/// ([`RequestCtx::with_tail_flush`](crate::sampling::RequestCtx::with_tail_flush)) and was not
/// stopped. Evaluated after the decode on every path, so a stop-sequence hit or a cancel skips
/// the flush.
pub(crate) fn tail_flush(req: Option<&crate::sampling::RequestCtx>) -> bool {
    req.is_some_and(|r| r.flushes_tail() && !r.aborted())
}

/// Shared tail of [`stream_token`]/[`stream_tokens`]: decode the unemitted tokens together with the
/// last emitted stretch, emit what they add to it, and, when `hold_incomplete`, hold back a trailing
/// `�` (a multi-byte char split across the token boundary) until it completes. [`finish_stream`]
/// passes false to emit it.
///
/// Only `acc[at.prefix..]` is decoded, never the whole accumulator. Re-decoding everything per
/// token made a reply's detokenization quadratic in its length, paid while the GPU waits.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn emit_decoded_suffix(
    tokenizer: &impl StreamDecode,
    acc: &[u32],
    at: &mut StreamOffsets,
    hold_incomplete: bool,
    on_piece: &mut impl FnMut(&str),
) {
    let Some(text) = tokenizer.decode_ids(&acc[at.prefix..]) else {
        return;
    };
    if hold_incomplete && text.ends_with('\u{FFFD}') {
        return;
    }
    let seen = if at.read > at.prefix {
        match tokenizer.decode_ids(&acc[at.prefix..at.read]) {
            Some(s) => s.len(),
            None => return,
        }
    } else {
        0
    };
    if text.len() > seen && text.is_char_boundary(seen) {
        on_piece(&text[seen..]);
        at.prefix = at.read;
        at.read = acc.len();
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use std::cell::Cell;
    use tokenizers::decoders::byte_fallback::ByteFallback;
    use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
    use tokenizers::decoders::fuse::Fuse;
    use tokenizers::decoders::sequence::Sequence as DecoderSequence;
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::DecoderWrapper;

    /// A byte-level BPE with one token per byte and no merges, so every multi-byte character is
    /// split across tokens.
    fn byte_level() -> Tokenizer {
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
        tok.with_pre_tokenizer(Some(ByteLevel::default()));
        tok.with_decoder(Some(ByteLevelDecoder::default()));
        tok
    }

    /// A SentencePiece vocabulary as a GGUF describes it: `▁`-prefixed pieces, `<0xXX>` byte
    /// pieces (so a multi-byte character can span several tokens) and a CONTROL `<s>` that decoding
    /// skips.
    fn spm_metadata(add_space_prefix: bool) -> infr_core::Metadata {
        use infr_core::MetaValue;
        let mut pieces: Vec<String> = ["<unk>", "<s>", "▁", "▁Hello", "▁world", "!", "a"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        pieces.extend((0..=255u8).map(|b| format!("<0x{b:02X}>")));
        let types = pieces
            .iter()
            .map(|p| {
                MetaValue::U64(match p.as_str() {
                    "<s>" => 3,
                    p if p.starts_with("<0x") => 6,
                    _ => 1,
                })
            })
            .collect();
        let mut md = infr_core::Metadata::default();
        for (k, v) in [
            ("tokenizer.ggml.model", MetaValue::Str("llama".into())),
            ("tokenizer.ggml.token_type", MetaValue::Arr(types)),
            (
                "tokenizer.ggml.scores",
                MetaValue::Arr(pieces.iter().map(|_| MetaValue::F64(0.0)).collect()),
            ),
            (
                "tokenizer.ggml.tokens",
                MetaValue::Arr(pieces.into_iter().map(MetaValue::Str).collect()),
            ),
            (
                "tokenizer.ggml.add_space_prefix",
                MetaValue::Bool(add_space_prefix),
            ),
        ] {
            md.kv.insert(k.into(), v);
        }
        md
    }

    /// That vocabulary built by the loader itself, so the decoder chain is the one an SPM GGUF
    /// really gets.
    fn spm_gguf(add_space_prefix: bool) -> Tokenizer {
        crate::tokenizer::tokenizer_from_metadata(&spm_metadata(add_space_prefix)).unwrap()
    }

    /// The same vocabulary with the decoder an HF Llama-2 `tokenizer.json` ships: `▁` → space,
    /// byte fallback, fuse, then strip ONE leading space. The strip runs on the fused text, so the
    /// first token's space is dropped and every later one is kept — a decoder whose output depends
    /// on where the decode starts, which is what a windowed decode has to get right.
    fn spm_sidecar() -> Tokenizer {
        use tokenizers::decoders::strip::Strip;
        use tokenizers::normalizers::replace::Replace;
        let mut tok = spm_gguf(false);
        tok.with_decoder(Some(DecoderSequence::new(vec![
            DecoderWrapper::Replace(Replace::new("▁", " ").unwrap()),
            DecoderWrapper::ByteFallback(ByteFallback::default()),
            DecoderWrapper::Fuse(Fuse::default()),
            DecoderWrapper::Strip(Strip::new(' ', 1, 0)),
        ])));
        tok
    }

    /// The previous algorithm, kept as the oracle: decode the whole accumulator on every token and
    /// emit what lies past the last emitted byte.
    fn full_decode_stream(tok: &Tokenizer, ids: &[u32]) -> Vec<String> {
        let mut chunks = Vec::new();
        let mut printed = 0usize;
        for n in 1..=ids.len() {
            let full = tok.decode(&ids[..n], true).unwrap();
            if !full.ends_with('\u{FFFD}') && full.len() > printed && full.is_char_boundary(printed)
            {
                chunks.push(full[printed..].to_string());
                printed = full.len();
            }
        }
        chunks
    }

    fn incremental_stream(tok: &impl StreamDecode, ids: &[u32]) -> Vec<String> {
        let mut chunks = Vec::new();
        let (mut acc, mut at) = (Vec::new(), StreamOffsets::default());
        for &id in ids {
            stream_token(tok, &mut acc, &mut at, id, &mut |p: &str| {
                chunks.push(p.to_string())
            });
        }
        chunks
    }

    /// Deterministic ids in `0..n` (xorshift), so a failure reproduces.
    fn random_ids(n: u32, len: usize, seed: u64) -> Vec<u32> {
        let mut rng = rngr::XorShift64::new(seed);
        (0..len)
            .map(|_| (rng.next_u64() % n as u64) as u32)
            .collect()
    }

    /// The incremental decode emits exactly what decoding the whole accumulator on every token
    /// did — the same chunks, so the same bytes — on the cases where it could differ: multi-byte
    /// characters split across tokens (held back until whole), the decoders SPM GGUFs get with and
    /// without `add_space_prefix`, a decoder whose output depends on where the decode starts (the
    /// Llama-2 `tokenizer.json` chain, see [`spm_sidecar`]), skipped special tokens, invalid byte
    /// runs, and long random streams.
    #[test]
    fn incremental_stream_matches_full_decode() {
        let bl = byte_level();
        let spms = [spm_gguf(false), spm_gguf(true), spm_sidecar()];
        let text = "héllo 😁 世界, naïve café — ok";
        let mut cases: Vec<(&Tokenizer, Vec<u32>)> =
            vec![(&bl, bl.encode(text, false).unwrap().get_ids().to_vec())];
        for spm in &spms {
            cases.push((spm, spm.encode(text, false).unwrap().get_ids().to_vec()));
            cases.push((spm, vec![2, 3, 1, 4, 1, 1, 5, 3]));
        }
        for seed in 1..=6u64 {
            cases.push((&bl, random_ids(bl.get_vocab_size(true) as u32, 600, seed)));
            for spm in &spms {
                cases.push((spm, random_ids(spm.get_vocab_size(true) as u32, 600, seed)));
            }
        }
        for (i, (tok, ids)) in cases.iter().enumerate() {
            let want = full_decode_stream(tok, ids);
            assert!(!want.is_empty(), "case {i} emitted nothing to compare");
            assert_eq!(incremental_stream(*tok, ids), want, "case {i}");
        }
    }

    /// Counts the ids handed to the decoder.
    struct Counting<'a>(&'a Tokenizer, Cell<usize>);

    impl StreamDecode for Counting<'_> {
        fn decode_ids(&self, ids: &[u32]) -> Option<String> {
            self.1.set(self.1.get() + ids.len());
            self.0.decode_ids(ids)
        }
    }

    /// Streaming a reply decodes a bounded number of ids per token, not the whole reply so far.
    /// At this length the whole-accumulator decode handed the decoder n(n+1)/2 ids — about two
    /// thousand per token on average.
    #[test]
    fn streaming_decode_work_is_linear() {
        let tok = byte_level();
        let n = 4000;
        let text = "fn main() { println!(\"héllo, 世界\"); } ".repeat(n / 30 + 1);
        let enc = tok.encode(text.as_str(), false).unwrap();
        let ids = &enc.get_ids()[..n];
        let counting = Counting(&tok, Cell::new(0));
        let out: String = incremental_stream(&counting, ids).concat();
        assert_eq!(
            out,
            tok.decode(ids, true).unwrap().trim_end_matches('\u{FFFD}')
        );
        let decoded = counting.1.get();
        assert!(
            decoded <= 8 * n,
            "{decoded} ids decoded to stream {n} tokens"
        );
    }

    /// `ids` streamed through [`stream_token`], then ended with [`finish_stream`] under `flush`:
    /// everything emitted, in order.
    fn stream_and_finish(tok: &impl StreamDecode, ids: &[u32], flush: bool) -> Vec<String> {
        let mut chunks = Vec::new();
        let (mut acc, mut at) = (Vec::new(), StreamOffsets::default());
        for &id in ids {
            stream_token(tok, &mut acc, &mut at, id, &mut |p: &str| {
                chunks.push(p.to_string())
            });
        }
        finish_stream(tok, &acc, &mut at, flush, &mut |p: &str| {
            chunks.push(p.to_string())
        });
        chunks
    }

    /// A reply that ends inside a multi-byte character keeps its bytes as the decoder's U+FFFD
    /// when the stream is told to flush, and emits nothing more when it is not.
    #[test]
    fn a_byte_level_stream_ending_mid_character_flushes_one_replacement() {
        let tok = byte_level();
        let ids = tok.encode("a世", false).unwrap().get_ids().to_vec();
        // The pre-tokenizer's prefix space, "a", then the three bytes of 世, a token each.
        assert_eq!(ids.len(), 5);
        let cut = &ids[..4]; // the first two bytes of 世
        assert_eq!(stream_and_finish(&tok, cut, true), [" ", "a", "\u{FFFD}"]);
        assert_eq!(stream_and_finish(&tok, cut, false), [" ", "a"]);
    }

    /// ByteFallback decodes each byte of an incomplete sequence to its own U+FFFD, so the flush
    /// emits one per held byte.
    #[test]
    fn an_spm_stream_ending_mid_character_flushes_one_replacement_per_byte() {
        let tok = spm_gguf(false);
        let byte = |b: u32| 7 + b; // `<0x00>` is id 7, after the seven pieces before the bytes
        let ids = [6, byte(0xE4), byte(0xB8)]; // "a", then the first two bytes of 世
        assert_eq!(
            stream_and_finish(&tok, &ids, true),
            ["a", "\u{FFFD}\u{FFFD}"]
        );
        assert_eq!(stream_and_finish(&tok, &ids, false), ["a"]);
    }

    /// A stream that ends on a whole character has nothing held, so flushing adds nothing.
    #[test]
    fn flushing_a_complete_stream_emits_nothing_more() {
        let byte_level = byte_level();
        let spm = spm_gguf(false);
        let whole = byte_level.encode("a世", false).unwrap().get_ids().to_vec();
        let spm_whole = [6, 7 + 0xE4, 7 + 0xB8, 7 + 0x96];
        for (tok, ids) in [(&byte_level, &whole[..]), (&spm, &spm_whole[..])] {
            let without = stream_and_finish(tok, ids, false);
            let want = tok.decode_ids(ids).unwrap();
            assert!(want.ends_with("a世"), "{want:?}");
            assert_eq!(without.concat(), want);
            assert_eq!(stream_and_finish(tok, ids, true), without);
        }
    }
}
