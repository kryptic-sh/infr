//! Encoding and decoding of `reasoning.encrypted_content` for Codex replay.
//!
//! Codex drops plain reasoning text on replay and returns only `encrypted_content`. This server
//! stores the reasoning text encoded (not secret, bounded in size) and treats replayed values
//! strictly as untrusted client text.

/// Prefix identifying reasoning payloads encoded by this server.
const PREFIX: &str = "infr:r1:";

/// Maximum size in bytes of an `encrypted_content` string accepted on replay or emitted in a
/// reply, bounding per-request memory use.
pub(super) const ENCRYPTED_CONTENT_MAX_BYTES: usize = 1024 * 1024;

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encode assistant reasoning text into a bounded `encrypted_content` token.
pub(super) fn encode(text: &str) -> String {
    let max_raw = ((ENCRYPTED_CONTENT_MAX_BYTES - PREFIX.len()) / 4) * 3;
    let bounded = truncate_utf8(text, max_raw);
    let mut out = String::with_capacity(PREFIX.len() + bounded.len().div_ceil(3) * 4);
    out.push_str(PREFIX);
    encode_base64_into(bounded.as_bytes(), &mut out);
    out
}

/// Decode a replayed `encrypted_content` string.
///
/// Returns `Ok(None)` when the string was not produced by this server (for instance, an opaque
/// payload from another provider) or fails UTF-8/base64 decoding, and `Err` when it exceeds
/// [`ENCRYPTED_CONTENT_MAX_BYTES`].
pub(super) fn decode(encoded: &str) -> Result<Option<String>, String> {
    if encoded.len() > ENCRYPTED_CONTENT_MAX_BYTES {
        return Err(format!(
            "encrypted_content exceeds maximum size of {ENCRYPTED_CONTENT_MAX_BYTES} bytes"
        ));
    }
    let Some(b64) = encoded.strip_prefix(PREFIX) else {
        return Ok(None);
    };
    let Some(bytes) = decode_base64(b64) else {
        return Ok(None);
    };
    Ok(String::from_utf8(bytes).ok())
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

pub fn encode_base64_into(bytes: &[u8], out: &mut String) {
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map_or(0, u32::from);
        let b2 = chunk.get(2).copied().map_or(0, u32::from);
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_ALPHABET[((n >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_ALPHABET[(n & 0x3f) as usize] as char
        } else {
            '='
        });
    }
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Some(Vec::new());
    }
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    let (chunks, _) = bytes.as_chunks::<4>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let last = idx + 1 == chunks.len();
        let a = b64_val(chunk[0])?;
        let b = b64_val(chunk[1])?;
        let pad_c = chunk[2] == b'=';
        let pad_d = chunk[3] == b'=';
        if (pad_c && !pad_d) || ((pad_c || pad_d) && !last) {
            return None;
        }
        let c = if pad_c { 0 } else { b64_val(chunk[2])? };
        let d = if pad_d { 0 } else { b64_val(chunk[3])? };
        let n = (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
        out.push((n >> 16) as u8);
        if !pad_c {
            out.push(((n >> 8) & 0xff) as u8);
        }
        if !pad_d {
            out.push((n & 0xff) as u8);
        }
    }
    Some(out)
}

const fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_round_trips_through_encrypted_content() {
        for text in ["", "a", "ab", "abc", "Let me think… 🤔\nStep 2."] {
            let enc = encode(text);
            assert!(enc.len() <= ENCRYPTED_CONTENT_MAX_BYTES);
            assert_eq!(decode(&enc), Ok(Some(text.to_owned())), "{text:?}");
        }
    }

    #[test]
    fn foreign_or_malformed_encrypted_content_is_ignored() {
        assert_eq!(decode("gAAAAABforeign_opaque_blob"), Ok(None));
        assert_eq!(decode("infr:r1:not-valid!"), Ok(None));
        assert_eq!(decode("infr:r1:YQ=="), Ok(Some("a".into())));
        // Invalid UTF-8 bytes (0xff).
        assert_eq!(decode("infr:r1:/w=="), Ok(None));
    }

    #[test]
    fn oversized_encrypted_content_is_refused_and_encoded_output_is_bounded() {
        let huge = "é".repeat(ENCRYPTED_CONTENT_MAX_BYTES);
        let enc = encode(&huge);
        assert!(enc.len() <= ENCRYPTED_CONTENT_MAX_BYTES);
        let decoded = decode(&enc).unwrap().unwrap();
        assert!(huge.starts_with(&decoded));

        let too_big = format!("{PREFIX}{}", "A".repeat(ENCRYPTED_CONTENT_MAX_BYTES));
        assert!(decode(&too_big).is_err());
    }
}
