//! Tokenizer decoder bytes.

use super::*;

/// `logprobs`' `bytes` follow the tokenizer's decoder, not the token's characters: Gemma 3's SPM
/// piece `ón` is made only of characters in GPT-2's byte alphabet, and still is its own UTF-8,
/// while a byte-level BPE token (Qwen3) is mapped back through that alphabet.
#[test]
fn logprob_bytes_of_spm_and_byte_level_tokens_are_their_utf8() {
    let open = |path: &std::path::Path| {
        infr_llama::chat::OaiRenderer::open(path, std::sync::Arc::new(env_cfg())).expect("open")
    };
    let gemma = open(&need_model!(gemma3_1b(), "gemma-3-1b"));
    // Gemma 3's id 1284 is `ón`.
    assert_eq!(
        gemma.token_text(1284),
        Some(("ón".to_string(), vec![0xC3, 0xB3, 0x6E]))
    );
    let qwen = open(&need_model!(qwen3_06b(), "Qwen3-0.6B"));
    // Qwen3's id 3165 is `Ã³n` and 23811 is `Ġhello`.
    assert_eq!(
        qwen.token_text(3165),
        Some(("ón".to_string(), vec![0xC3, 0xB3, 0x6E]))
    );
    assert_eq!(
        qwen.token_text(23811),
        Some((" hello".to_string(), b" hello".to_vec()))
    );
    // Id 127 is `Ã`, the byte-level spelling of the lone lead byte 0xC3, which no decoder output
    // could carry as text.
    assert_eq!(
        qwen.token_text(127),
        Some(("\u{FFFD}".to_string(), vec![0xC3]))
    );
}
