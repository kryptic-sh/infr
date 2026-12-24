# `infr serve`: what a read of the server left open

2026-12-21.

**Tag:** serve · hardening · **Blocked on:** nothing

A review of `crates/infr-server` (2026-12-21, read only, nothing run). Auth
(constant-time over every key, every route but `/health`), the per-key prefix
cache isolation, slot accounting and SSE framing held up. Not repeated here:
[`pr-audit-findings`](pr-audit-findings.md),
[`client-hangup-accounting`](client-hangup-accounting.md),
[`serve-prefix-cache-partition`](serve-prefix-cache-partition.md) and the
rate-limiting decision in `docs/server.md`.

1. **A `developer` message is dropped silently.** `dto_to_engine` passes the
   role through and nothing maps `"developer"`; Qwen3's template renders only
   user, system, assistant and tool, so the instruction vanishes and the request
   answers 200. llama.cpp maps it to `system`
   (`workaround::map_developer_role_to_system`), except for templates with
   `<|channel|>`. Fix: the same mapping, or refuse a role the template does not
   render. Other templates not checked.
2. **Whole-number floats refused for `max_tokens`, `max_completion_tokens`,
   `seed` and `top_k`** with a body-parse `400` naming no parameter; `n`,
   `top_logprobs` and `repeat_last_n` already accept them through
   `whole_number`.
3. **Fields ignored though `ChatRequest`'s doc says unsupported ones are
   refused:** `functions` / `function_call`, `parallel_tool_calls: false`,
   `stream_options` without `stream` (OpenAI answers 400), and `stop` under a
   forced `tool_choice` (`Plan::ForcedTool` in `run_prepared`, undocumented in
   `docs/server.md`).
4. **A forced tool named `auto`, `none` or `required` reads as the policy**
   (`tool_choice_str`, then `validate_tool_choice`). Fix: keep a named choice
   distinct from the policies.
5. **A reply finished at the deadline can be labelled `length`:** `run_unary`'s
   `timeout_at` can fire after the job ends, and `StreamJob::finish` reads
   `deadline_hit` after `generate` returned.

Not read: the crate's tests past the auth, tenant, hang-up and body-limit ones,
`ChatStream` and `ConstrainedReply` internals, `ParallelSeam::checkout`, the
Metal and diffusion generators.
