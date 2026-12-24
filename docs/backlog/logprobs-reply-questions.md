# Three questions about `logprobs` and reasoning in the server's replies

2026-11-26.

**Waiting on the owner.** What the server does today is in `docs/server.md`,
"Logprobs". No recommendation is on record for any of them.

1. **What a logprob includes.** Now: the logits after `logit_bias` and the
   penalties, before temperature and truncation. llama.cpp's server reports the
   raw logits. Options: (a) keep; (b) raw, a small change at the `token_logprob`
   callers in `seam/runner/decode/step.rs`. The two differ only on a request
   that carries a bias or a penalty.
2. **The shape on `/v1/completions`.** Now: the chat shape. OpenAI's legacy
   route returns `tokens` and `token_logprobs` arrays, so an evaluation harness
   that sends `"logprobs": 5` cannot read the reply. Options: (a) keep; (b) the
   legacy arrays on that route; (c) the legacy arrays only when `logprobs` is an
   integer. And the default when `top_logprobs` is absent: 20 alternatives, as
   llama.cpp, or none, as OpenAI's chat route.
3. **A stray `</think>` with thinking on.** While streaming (`ChatStream`) the
   text before it is content; in a complete reply (`split_think`) it is
   reasoning. Options: (a) accept the difference; (b) hold back every reply's
   content until it ends, which costs streaming.
