# `logprobs`: three changes to build, and one open question

2026-11-26, updated 2027-01-02. What the server does today is in
`docs/server.md`, "Logprobs".

**Decided by the owner (2027-01-02), to build.** Each changes a reply, so each
is a `Breaking` changelog entry:

1. **`/v1/completions` answers with OpenAI's legacy shape** (`tokens`,
   `token_logprobs`, `top_logprobs`, `text_offset`) instead of the chat shape,
   which an evaluation harness that sends `"logprobs": 5` cannot read.
2. **A logprob comes from the raw logits,** as in llama.cpp's server, and no
   longer from those after `logit_bias` and the penalties: the `token_logprob`
   callers in `seam/runner/decode/step.rs`. The two differ only on a request
   that carries a bias or a penalty.
3. **The chat route sends no alternatives when `top_logprobs` is absent,** as
   OpenAI does, instead of 20.

**Waiting on the owner: a stray `</think>` with thinking on.** While streaming
(`ChatStream`) the text before it is content; in a complete reply
(`split_think`) it is reasoning. Options: (a) accept the difference; (b) hold
back every reply's content until it ends, which costs streaming.
