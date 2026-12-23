//! Bearer authentication, and the tenant a presented key stands for.

use axum::{
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    middleware::Next,
    response::Response,
};
use infr_core::config::Config;
use subtle::ConstantTimeEq;

use crate::{invalid_request, AppState};

/// [`auth_gate`] as a layer, for the route that takes a body. A handler's extractors all run
/// before its first statement, so a check inside the handler comes AFTER the JSON body has been
/// buffered and parsed; an unauthenticated client could make the server do that work up to the
/// body limit, or hold the request open by never finishing its body. As a layer it runs on the
/// headers alone.
pub async fn require_auth(State(state): State<AppState>, req: Request, next: Next) -> Response {
    if let Some(denied) = auth_gate(&state.cfg, req.headers()) {
        return denied;
    }
    next.run(req).await
}

/// Optional bearer-token gate. `keys` is the configured API keys (`INFR_API_KEYS`), empty when auth
/// is DISABLED — in which case every request is allowed (default; preserves existing localhost
/// usage). When keys ARE configured, the request must carry `Authorization: Bearer <key>` with a
/// token that matches one of them; the answer is the matching key's position in
/// `keys`, which is what names the key's tenant, or `None` for a refusal.
///
/// The token comparison is CONSTANT TIME ([`subtle::ConstantTimeEq`]), not `==`. `str`/`[u8]`
/// equality bails out at the first differing byte, so the time to answer a request grows with how
/// many leading bytes of the key the attacker guessed right. Against a server reachable over a
/// network that is a byte-at-a-time oracle: guess byte 0 (256 tries), keep the value that answers
/// measurably slower, move to byte 1 — the key falls in time linear in its length instead of
/// exponential. `ct_eq` folds `|=` over the XOR of every byte pair and only then collapses the
/// accumulator to a `Choice`, so the answer costs the same whether the token differs in the first
/// byte or the last. It is used rather than a hand-rolled loop because "no early exit" also has to
/// survive the optimizer, which is exactly what `subtle` is written (and volatile-fenced) to do.
/// Every key is compared, and the first match kept, so which key matched does not change how many
/// comparisons ran.
///
/// LENGTH IS STILL LEAKED — `ct_eq` short-circuits when the slices differ in length, so a wrong
/// token of the wrong length is rejected faster than a wrong token of the right one. That is an
/// ACCEPTED trade, not an oversight: an attacker learns only how many bytes to send, which does
/// not narrow the search of the CONTENT in any useful way (a 32-byte random key still has 32 bytes
/// of entropy to guess), and the alternatives — hashing both sides first, or padding to a fixed
/// buffer — buy nothing an operator can spend. What must not leak is a per-byte signal, and that
/// is what the fold removes.
pub fn matching_key(keys: &[&str], auth_header: Option<&str>) -> Option<usize> {
    let tok = auth_header
        .and_then(|h| h.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, rest)| rest.trim())?;
    keys.iter().enumerate().fold(None, |found, (i, key)| {
        let hit = bool::from(tok.as_bytes().ct_eq(key.as_bytes()));
        found.or_else(|| hit.then_some(i))
    })
}

/// The `Authorization` header's value, when it is text.
pub fn authorization(headers: &HeaderMap) -> Option<&str> {
    headers.get("authorization").and_then(|v| v.to_str().ok())
}

/// The optional bearer gate every PROTECTED route runs first: `Some(401)` when the request must be
/// refused, `None` when it may proceed.
///
/// Enforced ONLY when `serve.api_keys` (`INFR_API_KEYS`) configures a key; with none this returns
/// `None` for everything, so the default localhost server stays open exactly as it was.
///
/// It exists as ONE function because the gate is a policy, not a line of handler code: when
/// `/v1/models` was left ungated, an unauthenticated caller could still enumerate every hosted
/// model id off a server whose operator had set a key. A second handler spelling the check inline
/// is how that happens again, and a third would drift on the message or the status. The 401 body is
/// the shared [`error_body`](crate::error::error_body) envelope, so it deserializes the same as every other failure this
/// server reports.
///
/// `/health` deliberately does NOT call this — see [`health_handler`](crate::health_handler).
pub fn auth_gate(cfg: &Config, headers: &HeaderMap) -> Option<Response> {
    let keys = configured_api_keys(cfg);
    if keys.is_empty() {
        return None;
    }
    // OpenAI's own 401: the request is at fault (`invalid_request_error`), not the server.
    matching_key(&keys, authorization(headers))
        .is_none()
        .then(|| {
            invalid_request(
                StatusCode::UNAUTHORIZED,
                None,
                Some("invalid_api_key"),
                "missing or invalid Authorization bearer token".into(),
            )
        })
}

/// The tenant a request that passed [`auth_gate`] belongs to: the position of its key among the
/// configured ones when `serve.prefix_cache_per_key` is on, otherwise `None` — the one prefix
/// cache every request shares. `None` as well when no key is configured, which
/// [`check_prefix_cache_partition`] refuses at startup with the setting on.
pub fn request_tenant(cfg: &Config, headers: &HeaderMap) -> Option<u32> {
    if !cfg.serve.prefix_cache_per_key {
        return None;
    }
    matching_key(&configured_api_keys(cfg), authorization(headers))
        .and_then(|i| u32::try_from(i).ok())
}

/// Refuse to start with `serve.prefix_cache_per_key` on and no API key: the cache is partitioned
/// per key, and with none every request would share one partition — the setting would look on and
/// do nothing.
pub fn check_prefix_cache_partition(cfg: &Config) -> anyhow::Result<()> {
    if cfg.serve.prefix_cache_per_key && configured_api_keys(cfg).is_empty() {
        anyhow::bail!(
            "serve.prefix_cache_per_key (INFR_SERVE_PREFIX_CACHE_PER_KEY) needs at least one key \
             in serve.api_keys (INFR_API_KEYS): the prefix cache is partitioned per API key, and \
             with no key there is nothing to partition by"
        );
    }
    Ok(())
}

/// The configured API keys, empty when `serve.api_keys` is unset, empty or holds only empty
/// entries — auth disabled.
///
/// Dropping the empty entries is load-bearing: `INFR_API_KEYS=` means "no auth", not "auth with the
/// empty key". The env layer already maps an empty value to `Some(None)`; the filter is kept here
/// as well so a config FILE saying `api_keys = [""]` means the same thing, and so an empty entry
/// among real keys never matches an empty bearer token.
pub fn configured_api_keys(cfg: &Config) -> Vec<&str> {
    cfg.serve
        .api_keys
        .iter()
        .flatten()
        .map(String::as_str)
        .filter(|k| !k.is_empty())
        .collect()
}
