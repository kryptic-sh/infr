//! What the tests that score a synthetic model against a llama.cpp fixture share: the token text of
//! a vocabulary id, the largest logit distance, and the fixture reader.

/// Token `id`'s text: the printable ASCII characters from `!` on, each its own GPT-2 byte-level
/// symbol, so with no merges llama.cpp's tokenizer reads a string of them back as exactly these
/// ids.
#[allow(
    dead_code,
    reason = "not every program that includes this file uses it"
)]
pub fn token_text(id: u32) -> char {
    char::from(b'!' + u8::try_from(id).expect("a vocab id"))
}

/// The largest `|a - b|` over two logit vectors of one length; NaN if either holds one.
#[allow(
    dead_code,
    reason = "not every program that includes this file uses it"
)]
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "logit vector lengths");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, infr_testkit::nan_max)
}

/// The token ids and logits of the fixture at `fixture` (relative to the crate): `# tokens:` names
/// the ids, every other non-`#` line is one logit.
#[allow(
    dead_code,
    reason = "not every program that includes this file uses it"
)]
pub fn read_oracle_fixture(fixture: &str) -> (Vec<u32>, Vec<f32>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut tokens = None;
    let mut logits = Vec::new();
    for line in text.lines() {
        if let Some(ids) = line.strip_prefix("# tokens:") {
            tokens = Some(
                ids.split_whitespace()
                    .map(|t| t.parse().expect("a token id"))
                    .collect(),
            );
        } else if !line.starts_with('#') && !line.trim().is_empty() {
            logits.push(line.trim().parse().expect("a logit"));
        }
    }
    (tokens.expect("the fixture names its token ids"), logits)
}
