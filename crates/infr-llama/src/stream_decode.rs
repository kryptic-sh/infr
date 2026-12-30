//! Incremental detokenization of a streamed reply.
//!
//! A token that stands for bytes is decoded here, one UTF-8 sequence at a time, so what waits for
//! more bytes is the incomplete character alone, wherever the tokens' boundaries fall. Any other
//! token is read by the tokenizer's decoder next to the token before it, never the whole reply. A
//! marker token ([`infr_chat::Marker`]) is its noncharacter, which nothing else may put in the
//! text.
use infr_chat::{Marker, MarkerIds};
use std::borrow::Cow;
use tknz::{Decoder, DecoderRoute, TokenId, Tokenizer};

/// Where a streaming decode stands. Its size does not grow with the reply.
#[derive(Debug, Default)]
pub struct StreamOffsets {
    /// The last token decoded that was not skipped: the left context of a text token.
    last: Option<u32>,
    /// The bytes of a character still incomplete.
    pending: Vec<u8>,
    /// Whether an invalid sequence is replaced byte by byte, as `ByteFallback` does, rather than
    /// by one U+FFFD, as the byte-level decoder does.
    per_byte: bool,
    /// The tokenizer's route, asked for once: a stream is read by one tokenizer.
    route: Option<Route>,
}

/// What one token is to the decoder.
#[derive(Debug, PartialEq)]
pub enum Piece {
    /// A special token or an id that names no token: it never reaches the decoder.
    Skipped,
    /// A control token an output parser reads, kept though it is special.
    Marker(Marker),
    /// Bytes of a byte-level vocabulary.
    ByteLevel(Vec<u8>),
    /// A SentencePiece byte-fallback token.
    ByteFallback(u8),
    /// Whole characters, for the decoder to read.
    Text,
}

/// The decoder calls streaming makes, behind a trait so a test can count them: the work this
/// module exists to keep linear.
pub trait StreamDecode {
    /// `ids` decoded with special tokens skipped, or `None` when the decoder fails.
    fn decode_ids(&self, ids: &[u32]) -> Option<String>;

    /// How this decoder's tokens are streamed.
    fn route(&self) -> Route;

    /// What `id` is to the decoder, which streams by `route`.
    fn piece(&self, id: u32, route: Route) -> Piece;
}

/// The token `id` stands for, or `None` for a special token or an id that names no token, which
/// [`StreamDecode::decode_ids`] leaves out too. Change the two together, so that they agree on
/// which tokens produce text. A byte token's text comes from its [`Piece`], not from `decode_ids`.
fn decoded_token(tokenizer: &Tokenizer, id: u32) -> Option<&str> {
    let tid = TokenId::new(id);
    if tokenizer.vocab().is_special(tid) {
        return None;
    }
    tokenizer.id_to_token(tid)
}

impl StreamDecode for Tokenizer {
    fn decode_ids(&self, ids: &[u32]) -> Option<String> {
        let tids: Vec<TokenId> = ids.iter().copied().map(TokenId::new).collect();
        self.decode(&tids, true).ok()
    }

    fn route(&self) -> Route {
        // `load_tokenizer` refuses a decoder without a route.
        decoder_route(self.decoder()).unwrap_or(Route::Text)
    }

    fn piece(&self, id: u32, route: Route) -> Piece {
        // Before the skip rule: a marker is a special token.
        if let Some(marker) = MarkerIds::of(self).and_then(|markers| markers.get(id)) {
            return Piece::Marker(marker);
        }
        let Some(token) = decoded_token(self, id) else {
            return Piece::Skipped;
        };
        match route {
            Route::ByteLevel => Piece::ByteLevel(
                byte_level_bytes(token).unwrap_or_else(|| token.as_bytes().to_vec()),
            ),
            Route::ByteFallback => hex_byte_token(token).map_or(Piece::Text, Piece::ByteFallback),
            Route::Text => Piece::Text,
        }
    }
}

/// How a decoder's tokens are streamed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Route {
    /// Every token goes through the decoder.
    Text,
    /// Every token is bytes of the byte-level alphabet.
    ByteLevel,
    /// `<0xXX>` tokens are bytes, the rest go through the decoder.
    ByteFallback,
}

/// The route of `decoder`, or `None` when it has a byte decoder among steps that reading its
/// byte tokens here would leave out: see [`check_decoder`] for the shapes that have one.
pub fn decoder_route(decoder: &Decoder) -> Option<Route> {
    match decoder.stream_route().ok()? {
        DecoderRoute::Text => Some(Route::Text),
        DecoderRoute::ByteLevel => Some(Route::ByteLevel),
        DecoderRoute::ByteFallback => Some(Route::ByteFallback),
    }
}

/// Refuse a tokenizer whose decoder cannot be streamed as it reads.
pub fn check_decoder(tokenizer: &Tokenizer) -> anyhow::Result<()> {
    if decoder_route(tokenizer.decoder()).is_some() {
        return Ok(());
    }
    anyhow::bail!(
        "unsupported decoder {:?}: a ByteLevel decoder may only be followed by Fuse; ByteFallback \
         may only follow a Replace of \"\u{2581}\" by \" \", and may only be followed by Fuse and then \
         a Strip of one leading space",
        tokenizer.decoder()
    )
}

/// A GGUF byte-fallback token (`<0xE4>`), as the single byte it stands for.
pub fn hex_byte_token(raw: &str) -> Option<u8> {
    let hex = raw.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// GPT-2's byte-to-unicode alphabet, inverted: a byte-level BPE token's chars back to its bytes.
/// `None` when any char is outside the alphabet (an SPM token, a literal Unicode piece), so the
/// caller falls back to the decoder.
pub fn byte_level_bytes(raw: &str) -> Option<Vec<u8>> {
    raw.chars().map(tknz::char_to_byte).collect()
}

/// UTF-8-safe incremental detokenizer for streaming: emits the text `ids` complete, in one
/// `on_piece` call at most, holding back the bytes of a character split across tokens until it
/// completes. A caller that already holds every id of a chunk (diffusion's per-block `on_block`)
/// commits it whole, and gets the same bytes as one id at a time. Mirrors the GPU path's streamer.
///
/// `req` is told of each token, with the bytes it completed, before the text goes out
/// ([`RequestCtx::token_generated`](crate::sampling::RequestCtx::token_generated)).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn stream_reply(
    tokenizer: &impl StreamDecode,
    at: &mut StreamOffsets,
    ids: &[u32],
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: &mut impl FnMut(&str),
) {
    let mut text = String::new();
    for &id in ids {
        let before = text.len();
        decode_next(tokenizer, at, id, &mut text);
        if let Some(req) = req {
            req.token_generated(text.len() - before);
        }
    }
    if !text.is_empty() {
        on_piece(&text);
    }
}

/// [`stream_reply`] of a block of tokens that were generated together (diffusion): `req` is
/// also told that no token of it was timed on its own
/// ([`RequestCtx::in_blocks`](crate::sampling::RequestCtx::in_blocks)).
pub fn stream_block(
    tokenizer: &impl StreamDecode,
    at: &mut StreamOffsets,
    block: &[u32],
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: &mut impl FnMut(&str),
) {
    if let Some(req) = req {
        req.hands_over_blocks();
    }
    stream_reply(tokenizer, at, block, req, on_piece);
}

/// [`stream_reply`] of one token no request generated.
#[cfg(test)]
pub fn stream_token(
    tokenizer: &impl StreamDecode,
    at: &mut StreamOffsets,
    id: u32,
    on_piece: &mut impl FnMut(&str),
) {
    stream_reply(tokenizer, at, &[id], None, on_piece);
}

/// [`stream_reply`] of a span no request generated.
#[cfg(test)]
pub fn stream_tokens(
    tokenizer: &impl StreamDecode,
    at: &mut StreamOffsets,
    ids: &[u32],
    on_piece: &mut impl FnMut(&str),
) {
    stream_reply(tokenizer, at, ids, None, on_piece);
}

/// Ends a stream: with `flush`, emits an incomplete character still held, as the decoder's U+FFFD
/// replacement, so a reply that ends inside a character keeps those bytes, as llama.cpp's
/// non-streamed reply does. Without it nothing is emitted, which is what a streamed reply does
/// (llama.cpp's final chunk is empty).
///
/// Every holder of a [`StreamOffsets`] calls this after its decode; `flush` comes from
/// [`tail_flush`] where a request is in hand.
pub fn finish_stream(at: &mut StreamOffsets, flush: bool, on_piece: &mut impl FnMut(&str)) {
    if !flush {
        return;
    }
    let mut text = String::new();
    give_up(at, &mut text);
    if !text.is_empty() {
        on_piece(&text);
    }
}

/// Whether the decode of `req` should flush its held tail: the request asked for it
/// ([`RequestCtx::with_tail_flush`](crate::sampling::RequestCtx::with_tail_flush)) and was not
/// stopped. Evaluated after the decode on every path, so a stop-sequence hit or a cancel skips
/// the flush.
pub fn tail_flush(req: Option<&crate::sampling::RequestCtx>) -> bool {
    req.is_some_and(|r| r.flushes_tail() && !r.aborted())
}

/// Append to `out` what `id` completes, decoding a bounded number of tokens.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn decode_next(tokenizer: &impl StreamDecode, at: &mut StreamOffsets, id: u32, out: &mut String) {
    let route = *at.route.get_or_insert_with(|| tokenizer.route());
    let from = out.len();
    match tokenizer.piece(id, route) {
        Piece::Skipped => return,
        // Not left context: it says nothing about the text around it.
        Piece::Marker(marker) => {
            give_up(at, out);
            out.push(marker.as_char());
            return;
        }
        Piece::ByteLevel(bytes) => {
            at.per_byte = false;
            push_bytes(at, &bytes, out);
        }
        Piece::ByteFallback(byte) => {
            at.per_byte = true;
            // A sidecar's decoder may strip the space a reply starts with.
            let stripped =
                at.last.is_none() && tokenizer.decode_ids(&[id]).is_some_and(|t| t.is_empty());
            if !stripped {
                push_bytes(at, &[byte], out);
            }
        }
        Piece::Text => {
            give_up(at, out);
            push_text(tokenizer, at.last, id, out);
        }
    }
    // Only a marker's own token may put its character in the stream. Stripped from the assembled
    // text, since byte tokens can spell one and never reach the decoder.
    if let Cow::Owned(kept) = infr_chat::strip_markers(&out[from..]) {
        out.truncate(from);
        out.push_str(&kept);
    }
    at.last = Some(id);
}

/// Append the characters `bytes` complete and a U+FFFD for what can no longer be one, keeping the
/// start of an incomplete character.
fn push_bytes(at: &mut StreamOffsets, bytes: &[u8], out: &mut String) {
    at.pending.extend_from_slice(bytes);
    let (mut end, mut kept) = (0, 0);
    for chunk in at.pending.utf8_chunks() {
        out.push_str(chunk.valid());
        let bad = chunk.invalid();
        end += chunk.valid().len() + bad.len();
        if bad.is_empty() {
            continue;
        }
        let incomplete = std::str::from_utf8(bad).is_err_and(|e| e.error_len().is_none());
        if incomplete && end == at.pending.len() {
            kept = bad.len();
        } else {
            replace(at.per_byte, bad.len(), out);
        }
    }
    at.pending.drain(..at.pending.len() - kept);
}

/// Replace the incomplete character held, which nothing can complete any more.
fn give_up(at: &mut StreamOffsets, out: &mut String) {
    if !at.pending.is_empty() {
        replace(at.per_byte, at.pending.len(), out);
        at.pending.clear();
    }
}

fn replace(per_byte: bool, bytes: usize, out: &mut String) {
    let n = if per_byte { bytes } else { 1 };
    out.extend(std::iter::repeat_n(char::REPLACEMENT_CHARACTER, n));
}

/// Append what the text token `id` adds after `last`, which a decoder whose output depends on the
/// tokens before it (a stripped leading space) needs to see.
fn push_text(tokenizer: &impl StreamDecode, last: Option<u32>, id: u32, out: &mut String) {
    let after = last.and_then(|last| {
        let context = tokenizer.decode_ids(&[last])?;
        let both = tokenizer.decode_ids(&[last, id])?;
        Some(both.strip_prefix(&context)?.to_string())
    });
    // With nothing before it, or a decoder that rewrote what is already out, `id` reads alone.
    if let Some(new) = after.or_else(|| tokenizer.decode_ids(&[id])) {
        out.push_str(&new);
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use std::cell::Cell;
    use tknz::{BpeConfig, BpeModel, Decoder, PreTokenizer, TokenId, TokenKind, Tokenizer, Vocab};

    fn encode_u32(tok: &Tokenizer, text: &str) -> Vec<u32> {
        tok.encode(text, false)
            .unwrap()
            .into_iter()
            .map(TokenId::as_u32)
            .collect()
    }

    fn decode_u32(tok: &Tokenizer, ids: &[u32]) -> String {
        let tids: Vec<TokenId> = ids.iter().copied().map(TokenId::new).collect();
        tok.decode(&tids, true).unwrap()
    }

    /// A byte-level BPE with one token per byte and no merges, so every multi-byte character is
    /// split across tokens.
    fn byte_level() -> Tokenizer {
        byte_level_with_specials(&[])
    }

    fn byte_level_with_specials(specials: &[&str]) -> Tokenizer {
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
        Tokenizer::builder(model)
            .pre_tokenizer(Some(PreTokenizer::byte_level(true, true)))
            .decoder(Decoder::ByteLevel)
            .build()
            .unwrap()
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
        spm_sidecar_with_extra(&[])
    }

    fn spm_sidecar_with_extra(extra_specials: &[&str]) -> Tokenizer {
        let mut md = spm_metadata(false);
        if !extra_specials.is_empty() {
            use infr_core::MetaValue;
            if let Some(MetaValue::Arr(toks)) = md.kv.get_mut("tokenizer.ggml.tokens") {
                toks.extend(extra_specials.iter().map(|s| MetaValue::Str((*s).into())));
            }
            if let Some(MetaValue::Arr(types)) = md.kv.get_mut("tokenizer.ggml.token_type") {
                types.extend(extra_specials.iter().map(|_| MetaValue::U64(3)));
            }
            if let Some(MetaValue::Arr(scores)) = md.kv.get_mut("tokenizer.ggml.scores") {
                scores.extend(extra_specials.iter().map(|_| MetaValue::F64(0.0)));
            }
        }
        let base = crate::tokenizer::tokenizer_from_metadata(&md).unwrap();
        Tokenizer::builder(base.model().clone())
            .normalizer(base.normalizer().clone())
            .pre_tokenizer(base.pre_tokenizer().cloned())
            .decoder(Decoder::sequence(vec![
                Decoder::replace_literal("▁", " "),
                Decoder::ByteFallback,
                Decoder::Fuse,
                Decoder::strip(' ', 1, 0),
            ]))
            .build()
            .unwrap()
    }

    /// The previous algorithm, kept as the oracle: decode the whole accumulator on every token and
    /// emit what lies past the last emitted byte.
    fn full_decode_stream(tok: &Tokenizer, ids: &[u32]) -> Vec<String> {
        let mut chunks = Vec::new();
        let mut printed = 0usize;
        for n in 1..=ids.len() {
            let full = decode_u32(tok, &ids[..n]);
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
        let mut at = StreamOffsets::default();
        for &id in ids {
            stream_token(tok, &mut at, id, &mut |p: &str| chunks.push(p.to_string()));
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

    fn stream_spans(tok: &impl StreamDecode, spans: &[&[u32]]) -> Vec<String> {
        let mut chunks = Vec::new();
        let mut at = StreamOffsets::default();
        for span in spans {
            let before = chunks.len();
            stream_tokens(tok, &mut at, span, &mut |p: &str| {
                chunks.push(p.to_string())
            });
            assert!(chunks.len() <= before + 1, "a span is one piece at most");
        }
        finish_stream(&mut at, true, &mut |p: &str| chunks.push(p.to_string()));
        chunks
    }

    /// `text` as the SentencePiece fixture's byte tokens.
    fn spelled(text: &str) -> Vec<u32> {
        text.bytes().map(byte_id).collect()
    }

    /// The fixture's `<0xXX>` token: `<0x00>` follows the seven pieces before the bytes.
    fn byte_id(b: u8) -> u32 {
        7 + u32::from(b)
    }

    /// The bytes `text` stands for when each U+FFFD replaced one.
    fn bytes_of(text: &str) -> usize {
        text.chars()
            .map(|c| match c {
                char::REPLACEMENT_CHARACTER => 1,
                c => c.len_utf8(),
            })
            .sum()
    }

    /// The incremental decode emits what decoding the whole accumulator on every token did, chunk
    /// for chunk, on the cases where it could differ: multi-byte characters split across tokens
    /// (held back until whole), the decoders SPM GGUFs get with and without `add_space_prefix`, a
    /// decoder whose output depends on where the decode starts (the Llama-2 `tokenizer.json`
    /// chain, see [`spm_sidecar`]) and skipped special tokens. Random ids are full of bytes that
    /// are no character: a byte-level vocabulary still reads as its whole decode does, and a
    /// SentencePiece one loses no token's bytes.
    #[test]
    fn incremental_stream_matches_full_decode() {
        let bl = byte_level();
        let spms = [spm_gguf(false), spm_gguf(true), spm_sidecar()];
        let text = "h\u{e9}llo \u{1F601} \u{4E16}\u{754C}, na\u{ef}ve caf\u{e9} \u{2014} ok";
        let mut cases: Vec<(&Tokenizer, Vec<u32>)> = vec![(&bl, encode_u32(&bl, text))];
        for spm in &spms {
            cases.push((spm, encode_u32(spm, text)));
            cases.push((spm, vec![2, 3, 1, 4, 1, 1, 5, 3]));
            cases.push((spm, vec![byte_id(b' '), 1, byte_id(b' '), 6, 2, 4]));
            cases.push((spm, vec![2, 4, byte_id(b' '), 3]));
        }
        for (i, (tok, ids)) in cases.iter().enumerate() {
            let want = full_decode_stream(tok, ids);
            assert!(!want.is_empty(), "case {i} emitted nothing to compare");
            assert_eq!(incremental_stream(*tok, ids), want, "case {i}");
        }
        let unstripped = spm_gguf(false);
        for seed in 1..=6u64 {
            let ids = random_ids(bl.vocab_size() as u32, 600, seed);
            let got = stream_and_finish(&bl, &ids, true).concat();
            assert_eq!(got, decode_u32(&bl, &ids), "seed {seed}");
            for (i, spm) in spms.iter().enumerate() {
                let ids = random_ids(spm.vocab_size() as u32, 600, seed);
                let got = stream_and_finish(spm, &ids, true).concat();
                let sent: Vec<usize> = ids
                    .iter()
                    .map(|&id| match spm.piece(id, spm.route()) {
                        Piece::ByteFallback(_) => 1,
                        _ => decode_u32(&unstripped, &[id]).len(),
                    })
                    .collect();
                // `spm_gguf(true)` and `spm_sidecar` both strip the space a reply starts with.
                let first = ids.iter().find(|&&id| id != 1).unwrap();
                let stripped = i >= 1 && decode_u32(&unstripped, &[*first]).starts_with(' ');
                let sent: usize = sent.iter().sum();
                assert_eq!(bytes_of(&got) + usize::from(stripped), sent, "seed {seed}");
            }
        }
    }

    /// Spans, however they cut a reply, emit what one token at a time does, including spans that
    /// end inside a run of byte tokens or inside a character.
    #[test]
    fn spans_emit_what_single_tokens_do() {
        let bl = byte_level();
        let spm = spm_gguf(false);
        let text = "\u{65E5}\u{672C}\u{8A9E}\u{3002}\u{13000}\u{716}\u{13000}J\u{1F4FA}";
        let mut cases: Vec<(&Tokenizer, Vec<u32>)> = vec![
            (&bl, encode_u32(&bl, text)),
            (&spm, spelled(text)),
            (&spm, encode_u32(&spm, text)),
            (&bl, random_ids(256, 200, 7)),
            (&spm, random_ids(spm.vocab_size() as u32, 200, 7)),
        ];
        cases.push((&spm, spelled("\u{FFFD}\u{13000}")));
        for (i, (tok, ids)) in cases.iter().enumerate() {
            let want = stream_and_finish(*tok, ids, true).concat();
            if i != 3 && i != 4 {
                assert_eq!(want, decode_u32(tok, ids), "case {i}");
            }
            for cut in 0..=ids.len() {
                let (a, b) = ids.split_at(cut);
                let (b, c) = b.split_at(b.len() / 2);
                let got = stream_spans(*tok, &[a, b, c]).concat();
                assert_eq!(got, want, "case {i} cut at {cut}");
            }
        }
    }

    /// A U+FFFD the reply spells itself is not mistaken for a character still incomplete.
    #[test]
    fn a_replacement_character_in_the_reply_is_text() {
        let spm = spm_gguf(false);
        let text = "\u{FFFD}\u{13000}\u{FFFD}";
        let got = stream_and_finish(&spm, &spelled(text), false);
        assert_eq!(got, ["\u{FFFD}", "\u{13000}", "\u{FFFD}"]);
    }

    /// Special tokens between the parts of a character neither add to it nor break it.
    #[test]
    fn a_special_token_inside_a_character_is_skipped() {
        let bl = byte_level_with_specials(&["<s>"]);
        let special = bl.token_to_id("<s>").unwrap().as_u32();
        let spm = spm_gguf(false);
        for (tok, special, ids) in [
            (&bl, special, encode_u32(&bl, "\u{4E16}")),
            (&spm, 1, spelled("\u{4E16}")),
        ] {
            let ids: Vec<u32> = ids.iter().flat_map(|&id| [id, special]).collect();
            let got = stream_and_finish(tok, &ids, true).concat();
            assert_eq!(got, decode_u32(tok, &ids), "{ids:?}");
            assert!(got.ends_with('\u{4E16}'), "{got:?}");
        }
    }

    /// A marker says nothing about the text around it: the token after it reads after the text
    /// before it, so a decoder that strips a reply's first space keeps this one.
    #[test]
    fn a_marker_is_not_left_context() {
        let spm = spm_sidecar_with_extra(&["[TOOL_CALLS]", "[ARGS]"]);
        let args = spm.token_to_id("[ARGS]").unwrap().as_u32();
        let got = stream_and_finish(&spm, &[3, args, 4], false).concat();
        assert_eq!(got, "Hello\u{FDD1} world");
    }

    /// A text token ends the character before it, which is replaced where it stands.
    #[test]
    fn a_text_token_ends_an_incomplete_character() {
        let spm = spm_gguf(false);
        let ids = [byte_id(0xE4), byte_id(0xB8), 6, byte_id(0x96)];
        let got = stream_and_finish(&spm, &ids, false);
        assert_eq!(got, ["\u{FFFD}\u{FFFD}a", "\u{FFFD}"]);
        assert_eq!(got.concat(), decode_u32(&spm, &ids));
    }

    /// A byte-level vocabulary of single bytes and of tokens that end one character and start the
    /// next. `\u{4E16}` is `\u{E4} \u{B8} \u{138}` in its alphabet.
    fn straddling(decoder: Decoder) -> Tokenizer {
        let mut vb = Vocab::builder();
        for t in ["\u{E4}\u{B8}", "\u{138}\u{E4}\u{B8}", "\u{138}"] {
            vb.add_token(t, TokenKind::Normal, None).unwrap();
        }
        let model = BpeModel::without_merges(vb.build().unwrap(), BpeConfig::default()).unwrap();
        Tokenizer::builder(model).decoder(decoder).build().unwrap()
    }

    /// A character goes out with the token that completes it, though that token starts the next,
    /// also through a byte-level decoder nested in a sequence.
    #[test]
    fn a_character_goes_out_although_its_last_token_starts_another() {
        let nested = straddling(Decoder::sequence(vec![Decoder::ByteLevel, Decoder::Fuse]));
        for tok in [straddling(Decoder::ByteLevel), nested] {
            let got = stream_and_finish(&tok, &[0, 1, 1, 1, 2], false);
            assert_eq!(got, ["\u{4E16}"; 4]);
        }
    }

    /// A decoder that rewrites text already sent does not swallow the token that made it do so.
    #[test]
    fn a_decoder_that_rewrites_sent_text_sends_the_new_token_alone() {
        let tok = with_steps(vec![Decoder::Fuse, Decoder::replace_literal("a!", "?")]);
        assert_eq!(stream_and_finish(&tok, &[6, 5], false), ["a", "!"]);
    }

    /// `spm_gguf` with `steps` as its decoder.
    fn with_steps(mut steps: Vec<Decoder>) -> Tokenizer {
        let base = spm_gguf(false);
        let decoder = match steps.len() {
            0 => Decoder::Sequence(Vec::new()),
            1 => steps.pop().unwrap(),
            _ => Decoder::sequence(steps),
        };
        Tokenizer::builder(base.model().clone())
            .normalizer(base.normalizer().clone())
            .pre_tokenizer(base.pre_tokenizer().cloned())
            .decoder(decoder)
            .build()
            .unwrap()
    }

    fn replace(from: &str, to: &str) -> Decoder {
        Decoder::replace_literal(from, to)
    }

    fn strip(content: char, start: usize, stop: usize) -> Decoder {
        Decoder::strip(content, start, stop)
    }

    #[test]
    fn a_decoder_whose_every_step_is_kept_has_its_route() {
        let level = || Decoder::ByteLevel;
        let fallback = || Decoder::ByteFallback;
        let fuse = || Decoder::Fuse;
        let word = || replace("\u{2581}", " ");
        let nested = Decoder::sequence(vec![fallback(), fuse()]);
        let wrong: Vec<usize> = [
            (vec![], Route::Text),
            (vec![fuse(), replace("a", "b")], Route::Text),
            (vec![level()], Route::ByteLevel),
            (vec![level(), fuse()], Route::ByteLevel),
            (vec![fallback()], Route::ByteFallback),
            (vec![word(), fallback()], Route::ByteFallback),
            (vec![word(), fallback(), fuse()], Route::ByteFallback),
            (
                vec![word(), fallback(), fuse(), strip(' ', 1, 0)],
                Route::ByteFallback,
            ),
            (vec![word(), nested], Route::ByteFallback),
        ]
        .into_iter()
        .enumerate()
        .filter_map(|(i, (steps, route))| {
            let tok = with_steps(steps);
            let routed = decoder_route(tok.decoder()) == Some(route);
            (!routed || check_decoder(&tok).is_err()).then_some(i)
        })
        .collect();
        assert!(wrong.is_empty(), "shapes not accepted as listed: {wrong:?}");
    }

    #[test]
    fn a_decoder_with_a_step_that_would_be_left_out_is_refused() {
        let level = || Decoder::ByteLevel;
        let fallback = || Decoder::ByteFallback;
        let fuse = || Decoder::Fuse;
        let word = || replace("\u{2581}", " ");
        let nested = Decoder::sequence(vec![level(), word()]);
        let wrong: Vec<usize> = [
            vec![level(), strip(' ', 1, 0)],
            vec![level(), word()],
            vec![word(), level()],
            vec![fuse(), level()],
            vec![level(), fallback()],
            vec![nested, fuse()],
            vec![fallback(), word()],
            vec![word(), fallback(), fuse(), word()],
            vec![replace("0x", "1x"), fallback()],
            vec![replace("\u{2581}", "_"), fallback()],
            vec![fuse(), fallback()],
            vec![fallback(), strip(' ', 1, 0)],
            vec![fallback(), fuse(), strip(' ', 2, 0)],
            vec![fallback(), fuse(), strip(' ', 1, 1)],
            vec![fallback(), fuse(), strip('a', 1, 0)],
            vec![fallback(), fuse(), strip(' ', 1, 0), fuse()],
            vec![fallback(), fallback()],
        ]
        .into_iter()
        .enumerate()
        .filter_map(|(i, steps)| {
            let refusal = check_decoder(&with_steps(steps)).map_err(|e| e.to_string());
            let named = refusal
                .is_err_and(|e| e.starts_with("unsupported decoder ") && e.contains("may only"));
            (!named).then_some(i)
        })
        .collect();
        assert!(wrong.is_empty(), "shapes not refused: {wrong:?}");
    }

    /// Counts the ids handed to the decoder.
    struct Counting<'a>(&'a Tokenizer, Cell<usize>);

    impl StreamDecode for Counting<'_> {
        fn decode_ids(&self, ids: &[u32]) -> Option<String> {
            self.1.set(self.1.get() + ids.len());
            self.0.decode_ids(ids)
        }

        fn route(&self) -> Route {
            self.0.route()
        }

        fn piece(&self, id: u32, route: Route) -> Piece {
            self.1.set(self.1.get() + 1);
            self.0.piece(id, route)
        }
    }

    /// The decode work is linear in the reply's length, whatever its tokens add to the text:
    /// nothing (skipped), bytes of a character that never completes, byte tokens that never stop
    /// being one run, tokens that straddle two characters, and mixtures of them.
    #[test]
    fn the_decode_work_per_token_is_bounded() {
        let bl = byte_level();
        let spm = spm_gguf(false);
        let straddling = straddling(Decoder::ByteLevel);
        let bl_id = |c: &str| bl.token_to_id(c).unwrap().as_u32();
        let cases: Vec<(&Tokenizer, Vec<u32>)> = vec![
            (&spm, vec![1]),
            // Whole characters: a decoder that holds its tail is bounded here too.
            (&spm, spelled("\u{4E16}")),
            (&spm, spelled("\u{FFFD}")),
            (&spm, vec![byte_id(0xE4)]),
            (&spm, vec![byte_id(0x80)]),
            // A text token ends each cycle, so this is bounded however a tail is held.
            (
                &spm,
                vec![byte_id(0xE4), 1, byte_id(0xB8), 2, byte_id(0x96), 6],
            ),
            (&bl, vec![bl_id("\u{E4}")]),
            (&bl, vec![bl_id("\u{138}")]),
            (&straddling, vec![1]),
        ];
        for (i, (tok, cycle)) in cases.iter().enumerate() {
            let n = 4000;
            let ids: Vec<u32> = cycle.iter().copied().cycle().take(n).collect();
            let counting = Counting(tok, Cell::new(0));
            let got = stream_and_finish(&counting, &ids, true).concat();
            // A SentencePiece decoder replaces a whole byte run that does not end well, so only
            // its bytes can be counted against the reply's.
            if std::ptr::eq(*tok, &spm) {
                assert!(!got.is_empty() || *cycle == [1], "case {i}");
            } else {
                assert_eq!(got, decode_u32(tok, &ids), "case {i}");
            }
            let decoded = counting.1.get();
            assert!(decoded <= 5 * n, "case {i}: {decoded} ids decoded");
        }
    }

    /// Bytes that can no longer make a character go out while the reply still runs.
    #[test]
    fn bytes_that_cannot_complete_go_out_at_once() {
        let spm = spm_gguf(false);
        let lead = [byte_id(0xE4); 3];
        assert_eq!(
            stream_and_finish(&spm, &lead, false),
            ["\u{FFFD}", "\u{FFFD}"]
        );
        let bl = byte_level();
        let lead = [bl.token_to_id("\u{E4}").unwrap().as_u32(); 3];
        assert_eq!(
            stream_and_finish(&bl, &lead, false),
            ["\u{FFFD}", "\u{FFFD}"]
        );
    }

    /// `ids` streamed through [`stream_token`], then ended with [`finish_stream`] under `flush`:
    /// everything emitted, in order.
    fn stream_and_finish(tok: &impl StreamDecode, ids: &[u32], flush: bool) -> Vec<String> {
        let mut chunks = Vec::new();
        let mut at = StreamOffsets::default();
        for &id in ids {
            stream_token(tok, &mut at, id, &mut |p: &str| chunks.push(p.to_string()));
        }
        finish_stream(&mut at, flush, &mut |p: &str| chunks.push(p.to_string()));
        chunks
    }

    /// A reply that ends inside a multi-byte character keeps its bytes as the decoder's U+FFFD
    /// when the stream is told to flush, and emits nothing more when it is not.
    #[test]
    fn a_byte_level_stream_ending_mid_character_flushes_one_replacement() {
        let tok = byte_level();
        let ids = encode_u32(&tok, "a世");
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
        let whole = encode_u32(&byte_level, "a世");
        let spm_whole = [6, 7 + 0xE4, 7 + 0xB8, 7 + 0x96];
        for (tok, ids) in [(&byte_level, &whole[..]), (&spm, &spm_whole[..])] {
            let without = stream_and_finish(tok, ids, false);
            let want = tok.decode_ids(ids).unwrap();
            assert!(want.ends_with("a世"), "{want:?}");
            assert_eq!(without.concat(), want);
            assert_eq!(stream_and_finish(tok, ids, true), without);
        }
    }

    /// A span committed whole tells the request of each of its tokens, a character split across
    /// two counting for the one that completes it, and only the first is timed.
    #[test]
    fn a_span_tells_the_request_of_each_token() {
        use crate::sampling::{RequestCtx, RequestSampling};
        let tok = byte_level();
        let ids = encode_u32(&tok, "a\u{e9}b");
        let req = RequestCtx::new(RequestSampling::default()).with_reply_tokens();
        let mut pieces = Vec::new();
        let mut at = StreamOffsets::default();
        assert!(!req.in_blocks());
        stream_block(&tok, &mut at, &ids, Some(&req), &mut |p: &str| {
            assert!(req.first_token().is_some(), "told before the text goes out");
            pieces.push(p.to_owned());
        });
        assert_eq!(pieces, [" a\u{e9}b"]);
        // The pre-tokenizer puts a space first.
        assert_eq!(req.take_reply_tokens(), [1, 1, 0, 2, 1]);
        assert_eq!(req.take_reply_tokens(), [] as [usize; 0]);
        assert!(req.in_blocks());
        // A token at a time is not a block.
        let req = RequestCtx::new(RequestSampling::default());
        stream_reply(&tok, &mut at, &ids[..1], Some(&req), &mut |_| {});
        assert!(!req.in_blocks());
    }
}
