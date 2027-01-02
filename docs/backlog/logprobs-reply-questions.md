# `logprobs`: the legacy shape to build, and three open questions

2026-11-26, updated 2027-01-02. What the server does today is in
`docs/server.md`, "Logprobs".

**Decided by the owner (2027-01-02), to build:** `/v1/completions` answers with
OpenAI's legacy shape (`tokens`, `token_logprobs`, `top_logprobs`,
`text_offset`) instead of the chat shape, which an evaluation harness that sends
`"logprobs": 5` cannot read. It is a `Breaking` changelog entry.

**Waiting on the owner:**

1. **What a logprob includes.** Now: the logits after `logit_bias` and the
   penalties, before temperature and truncation. llama.cpp's server reports the
   raw logits. Options: (a) keep; (b) raw, a small change at the `token_logprob`
   callers in `seam/runner/decode/step.rs`. The two differ only on a request
   that carries a bias or a penalty.
2. **The chat route's default when `top_logprobs` is absent:** 20 alternatives,
   as llama.cpp, or none, as OpenAI.
3. **A stray `</think>` with thinking on.** While streaming (`ChatStream`) the
   text before it is content; in a complete reply (`split_think`) it is
   reasoning. Options: (a) accept the difference; (b) hold back every reply's
   content until it ends, which costs streaming.
