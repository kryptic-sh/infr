# The HTTP server

Reference for `infr serve`, the OpenAI-compatible HTTP API: routes, request
fields, `logprobs`, authentication and the status endpoints. The flags and the
`[serve]` configuration keys are in [config.md](config.md).

## Quick start

An `infr serve` and `curl` example is in the README's
[Serving](../README.md#serving) section.

## Clients and tool calling

Works as a drop-in backend for OpenAI-API clients (hrdr, opencode, etc.). Tool
calling renders the model's own `tokenizer.chat_template` (Qwen, Llama-3.x,
Gemma tool dialects supported). A reply is parsed for tool calls against the
tools the request declares: a markerless JSON object (Llama-3.x) is a call only
when its `name` is a declared tool, and a Qwen3.5/3.6 XML parameter the tool's
schema declares a `string` stays the literal text instead of being read as JSON.

## Metrics and status

`GET /metrics` serves Prometheus counters and gauges (`infr_requests_total`,
`infr_generation_tokens_total`, `infr_decode_seconds_total`,
`infr_requests_running`, `infr_slots_busy`,
`infr_device_memory_available_bytes`, …). `GET /status` returns the same picture
as JSON — each model's backend, device, context per slot, slots and device
memory (`total_bytes` and `available_bytes` for the budget in force, plus
`device_total_bytes` and `limit_bytes` for `INFR_VRAM_LIMIT`, `null` when
unset). Both sit behind the API key when one is set.

## Sampling

`--temp` / `--top-k` / `--top-p` set the SERVER defaults (`--temp 0` = greedy);
a per-request OpenAI `temperature`/`top_p` still overrides them. See
[Configuration](config.md).

### Request fields

Per-request sampling fields: `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
`presence_penalty`, `frequency_penalty`, `repeat_penalty`, `repeat_last_n`,
`logit_bias`, `stop` and `max_tokens` / `max_completion_tokens`. Penalties split
by the API that defines each: `repeat_penalty` follows llama.cpp (seeded from
the prompt and windowed to the last `repeat_last_n` tokens, default `64`, `0` to
disable), while `presence_penalty` and `frequency_penalty` follow OpenAI
(counting generated tokens only, unwindowed). `n` above 1 is not supported and
answers `400`. So does a conversation the model's chat template refuses with
`raise_exception` (roles that do not alternate, a system message it forbids): it
answers `400` naming `messages`, with the template's message. A message
`content` is a string, an array of `text` parts (an assistant turn's `refusal`
part too) or `null`; an `image_url`, `input_audio` or `file` part, any other
part type, and a `content` that is a number, a boolean or an object answer `400`
naming `messages` and saying the input is not supported yet.

## Control-token text in messages

A message that contains the text of a control token (`<|im_start|>`,
`<|eot_id|>`, …) is tokenized as that token, not as plain text: the rendered
chat prompt is encoded with special-token parsing on, as llama.cpp's server
does, so a user can write a turn boundary into their own message. A client that
passes untrusted text on to the model should escape or strip control-token text
before sending it.

## Tool calls and constrained replies

A forced `tool_choice` (`"required"` or a named function) that runs out of
`max_tokens` or context mid-call answers `200` with `finish_reason: "length"`
and no `tool_calls`, so read `finish_reason` before trusting that a call came
back.

A constrained reply whose grammar gets stuck, allowing no token while not
accepting, is not a normal stop: a forced tool call and a `response_format`
reply both answer `500`. A schema that accepts nothing is refused when it
compiles (`400`), and a reply cut by its budget is `finish_reason: "length"`.
These status codes are provisional.

## Truncated multi-byte replies

A reply that ends inside a multi-byte character, cut off by `max_tokens` after
the first bytes of one, returns those bytes as U+FFFD when it is not streamed,
as llama.cpp's server does, and drops them when it is streamed. With `logprobs`,
the tokens that made them are in the non-streamed reply's entries.

## Logprobs

`logprobs` and `top_logprobs` work on both `/v1/chat/completions` and
`/v1/completions`. `logprobs: true` returns each returned token's log
probability and, up to `top_logprobs` (20 when absent, none at `0`), its most
likely alternatives, in the chat shape (`choices[].logprobs.content[]` with
`token`, `bytes`, `logprob`, `top_logprobs` and an `id`) on both routes: on
`/v1/completions` as well, rather than the legacy `tokens`/`token_logprobs`
arrays. `/v1/completions` also accepts that route's original spelling, an
integer `"logprobs": 5`, as the count; `"logprobs": 0` returns the entries with
no alternatives. The numbers are the log-softmax of the model's logits row after
`logit_bias` and the penalties, before temperature and the truncating samplers
(`top_k`, `top_p`, `min_p`), so they do not move with `temperature`. llama.cpp's
server reports from the raw logits instead, without bias or penalties, so the
two differ on a request that carries either. A value with no finite logarithm is
reported as the lowest finite float, as llama.cpp does, not as `null`.

### What the entries cover

The entries cover exactly the returned text. On the chat route that is
`content`: reasoning, the `<think>` markers and a parsed tool call get no
entries, while prose before, between and after calls keeps its tokens' entries.
A stop sequence's tokens get none, while a token a stop sequence cut in the
middle keeps its entry, which names the whole sampled token. A special token the
reply leaves out gets none. With `echo`, the echoed prompt has no entries: they
start at the generated text (OpenAI's legacy API also scores the prompt's
tokens; this server does not). Streamed, each chunk carries the entries of the
tokens whose text it carries.

### Cost and limits

A request that asks for them reads the full logits row back on the host every
token, which turns off GPU sampling and the MTP draft loop for that request. It
is slower; greedy output is the same, and a sampled request draws from the same
distribution, but on a backend that samples on the GPU or runs MTP it may not
reproduce the tokens a seed gives without `logprobs`. A backend that cannot
report them (the Metal backends served on macOS, and diffusion models) answers
`400` naming `logprobs`, and so does a grammar-constrained request
(`tool_choice` or `response_format`), whose constrained decode has no tap.

## `/v1/completions`

`POST /v1/completions` serves the same models through the legacy text-completion
shape: a raw prompt continued as text, with no chat template, which is what FIM
(`<|fim_prefix|>…`) and autocompletion clients speak. It takes `prompt` as a
string or a one-element array, plus `stream`, `stop`, `echo`,
`stream_options.include_usage` and the sampling fields above, `logit_bias`
included; `-1` for `max_tokens` or `seed` means unset, as on the chat route, and
`user` is accepted and ignored. A prompt that comes to no tokens at all (empty
text on a model that adds no BOS), or one longer than the model's context,
answers `400` naming `prompt`. `suffix`, token-array prompts, `n` above 1 and
`best_of` above 1 answer `400`; `logprobs` is served as described above. The
route is always registered: no configuration key turns it off, and it sits
behind the same API key, `Host` check and body limit as the chat route.

## Authentication, `/health` and the prefix cache

Set `serve.api_keys` (`INFR_API_KEYS`, comma-separated) to require
`Authorization: Bearer <key>` with any one of the listed keys on every route but
`/health`; unset or empty means no auth. `/health` has an empty body and needs
no key: it answers `200`, or `503` once a Vulkan backend has been poisoned (a
GPU wait timed out or the device was lost), which leaves every request on it
failing until the process restarts. One poisoned model fails the probe for the
whole process, since a restart is the only remedy. By default every request
shares one KV prefix cache, so a client can tell from
`usage.prompt_tokens_details.cached_tokens` or a fast first token that someone
else's prompt starts with a prefix it guessed. With mutually distrustful
clients, give each its own key and set `serve.prefix_cache_per_key`
(`INFR_SERVE_PREFIX_CACHE_PER_KEY=1`): a request then reuses only what its own
key cached, at the price of no reuse across keys. The server refuses to start
with it on and no key. See [Configuration](config.md).
