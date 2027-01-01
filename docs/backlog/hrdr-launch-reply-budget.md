# `infr launch hrdr` leaves hrdr's replies capped at the server's 2048-token default

2027-01-02.

**Tag:** cli · serve · hrdr

`infr launch hrdr <model>` writes hrdr's temporary `config.toml` overlay with
`[providers.local]` (base URL, model, `context_window`) and nothing for the
reply budget. hrdr's `max_tokens` is `None` by default and its OpenAI path sends
`max_tokens` only when set (`crates/hrdr-agent/src/config/mod.rs`), so the
request arrives without one, `infr serve` applies `sampling.max_new`
(`crates/infr-core/src/config/sampling.rs`, default 2048) through
`GenBackend::max_new_default` in `crates/infr-cli/src/cmd/serve/reply.rs`, and a
reasoning reply longer than that ends with `finish_reason: "length"`. hrdr then
prints "response truncated at the output limit — it may be incomplete" (#240,
context gauge at 52.3k of 131.1k — the cap is the per-reply budget, not the
context).

`infr launch` already derives an output reservation for `opencode`
(`limit.output`, `opencode_env`) and `crush` (`default_max_tokens`,
`crush_config_json`) through
`clamped_output_tokens(cap, ctx_per_slot, max_reply_tokens)` in
`crates/infr-cli/src/cmd/launch/harnesses.rs`; hrdr is the one of the three
whose replies get cut.

Fix: write hrdr's top-level `max_tokens` in the overlay from the same clamped
reservation — an `HRDR_MAX_TOKENS` constant beside the other two, with
`cfg.serve.max_reply_tokens` threaded into `prepare_hrdr_launch` the way
`prepare_crush_launch` already takes it — leaving a `max_tokens` the user's own
config sets alone. Cover it in `launch_tests` and mention the cap in
`docs/server.md`, "Using hrdr".
