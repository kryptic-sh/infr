//! The deterministic digests and header that record what a report was measured from.
use super::{
    budget, normalize_zero, DataTypeProfile, ModelInput, OffsetPhase, ProfileInput, ReportInputs,
    SCHEMA_VERSION,
};
use crate::tolerance::gate::{DEEP_DEPTH, DEEP_TAIL, DEEP_TEXT_SHA256, N_DECODE, PROMPTS};
use crate::tolerance::table::FIRST_ROWS;
use sha2::{Digest, Sha256};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hash_field(h: &mut Sha256, tag: &str, bytes: &[u8]) {
    for part in [tag.as_bytes(), bytes] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part);
    }
}

/// Deterministic SHA-256 hex digest of the live prompt constants (`PROMPTS`, `DEEP_TEXT_SHA256`,
/// `FIRST_ROWS`, `N_DECODE`, `DEEP_DEPTH`, `DEEP_TAIL`) and per-profile near-tie exemptions.
///
/// Any edit to a prompt, the deep context fixture, the row/step counts, or a near-tie margin
/// changes this digest and trips
/// [`OffsetReport::verify_inputs`](super::OffsetReport::verify_inputs).
pub fn prompts_digest() -> String {
    let mut h = Sha256::new();
    hash_field(&mut h, "schema_version", &SCHEMA_VERSION.to_le_bytes());
    hash_field(&mut h, "first_rows", &(FIRST_ROWS as u64).to_le_bytes());
    hash_field(&mut h, "n_decode", &(N_DECODE as u64).to_le_bytes());
    hash_field(&mut h, "deep_depth", &(DEEP_DEPTH as u64).to_le_bytes());
    hash_field(&mut h, "deep_tail", &(DEEP_TAIL as u64).to_le_bytes());
    hash_field(&mut h, "deep_text_sha256", DEEP_TEXT_SHA256.as_bytes());
    hash_field(
        &mut h,
        "prompt_count",
        &(PROMPTS.len() as u64).to_le_bytes(),
    );
    for (i, p) in PROMPTS.iter().enumerate() {
        hash_field(&mut h, &format!("prompt_{i}"), p.as_bytes());
    }
    for profile in DataTypeProfile::ALL {
        for phase in OffsetPhase::ALL {
            let row = budget(profile, phase);
            hash_field(
                &mut h,
                &format!("near_tie/{}/{}", profile.name(), phase.name()),
                &normalize_zero(row.near_tie).to_bits().to_le_bytes(),
            );
            hash_field(
                &mut h,
                &format!("route_share/{}/{}", profile.name(), phase.name()),
                &normalize_zero(row.route_near_tie_share)
                    .to_bits()
                    .to_le_bytes(),
            );
        }
    }
    hex(&h.finalize())
}

/// Deterministic SHA-256 hex digest of `profile`'s canonical emulation and KV specification.
pub fn profile_fingerprint(profile: DataTypeProfile) -> String {
    let mut h = Sha256::new();
    hash_field(&mut h, "profile_name", profile.name().as_bytes());
    hash_field(
        &mut h,
        "profile_spec",
        profile.spec_fingerprint().as_bytes(),
    );
    hex(&h.finalize())
}

/// Live [`ProfileInput`] table for every profile in [`DataTypeProfile::ALL`].
pub fn live_profile_inputs() -> Vec<ProfileInput> {
    DataTypeProfile::ALL
        .into_iter()
        .map(|p| ProfileInput {
            name: p.name().to_string(),
            fingerprint: profile_fingerprint(p),
            spec: p.spec_lines(),
        })
        .collect()
}

/// Build the live [`ReportInputs`] header for `models` (sorted by model name).
pub fn live_inputs(mut models: Vec<ModelInput>) -> ReportInputs {
    models.sort_by(|a, b| a.name.cmp(&b.name));
    ReportInputs {
        schema_version: SCHEMA_VERSION,
        first_rows: FIRST_ROWS,
        n_decode: N_DECODE,
        deep_depth: DEEP_DEPTH,
        deep_tail: DEEP_TAIL,
        prompts_digest: prompts_digest(),
        profiles: live_profile_inputs(),
        models,
    }
}
