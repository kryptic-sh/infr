# The HTTP server

Reference for `infr serve`, its OpenAI-compatible HTTP API and the Anthropic
Messages API beside it: routes, request fields, `logprobs`, authentication and
the status endpoints. The flags and the `[serve]` configuration keys are in
[config.md](config.md).

## Which endpoint?

- **[`/v1/messages`](#messages-the-anthropic-api):** Claude Code, and apps built
  on Anthropic's SDKs.
- **[`/v1/responses`](#responses-the-openai-responses-api):** Codex, and new
  OpenAI apps with tools or reasoning.
- **`/v1/chat/completions`:** most other tools (hrdr, opencode, frameworks), and
  infr's extra [sampling fields](#request-fields).
- **[`/v1/completions`](#v1completions):** raw text and fill-in-the-middle.
- **[`/v1/embeddings`](#v1embeddings):** dense text and token sequence
  embeddings.

## Quick start

An `infr serve` and `curl` example is in the README's
[Serving](../README.md#serving) section.

On Linux, systemd can pass in the listening socket (a TCP port or a filesystem
Unix socket) instead of `--addr`. See [systemd.md](systemd.md). To have infr
open a Unix socket itself, see [Unix socket](#unix-socket). Set
`serve.idle_exit_secs` (`INFR_SERVE_IDLE_EXIT_SECS`) to exit after that many
seconds with nothing in flight. Under socket activation the next connection then
starts the process again; without it the server stays down. The default, `0`,
never exits for idle. Every request counts as activity, `/health`, `/metrics`
and `/status` included, so a probe that comes more often than the interval keeps
the server up. A model load counts as activity too. Once the server has decided
to stop, a new request that still reaches it is answered `503`. `infr launch`
ignores the key: its server runs for as long as the harness does.

### Multi-model serving (`infr serve A B` and `[serve.models.<id>]`)

Passing a single model (`infr serve model.gguf`) keeps the single-model path:
pinned, eagerly loaded at startup, and unchanged. Passing multiple positional
models (`infr serve model-a.gguf model-b.gguf`) or declaring
`[serve.models.<id>]` tables in `infr.toml` runs under the model manager:

- Pinned models (`pin = true`, or the sole model of a one-model config) load
  eagerly at startup and are never parked.
- Unpinned models start in `declared` state (resolved/pulled at startup, loaded
  on demand when the first request arrives) and park automatically after
  `idle_secs` unused.
- Each hosted model resolves its own recommended sampling defaults over the
  shared base config, with explicit user overrides still winning.
- Positional specs may carry an optional `@VulkanN` device suffix
  (`infr serve a.gguf@Vulkan0 b.gguf@Vulkan1`).
- Declared models under `[serve.models.*]` cannot be combined with `[multi]`
  pipeline/TP/EP splits; serve a multi-GPU split on its own with single-model
  `infr serve <MODEL>`.

See [config.md](config.md) for all `[serve]` and `[serve.models.<id>]` keys.

## Clients and tool calling

Works as a drop-in backend for OpenAI-API clients (hrdr, opencode, etc.). Tool
calling renders the model's own `tokenizer.chat_template` (Qwen, Llama-3.x and
Gemma tool dialects, besides the marked formats below:
[Mistral's](#mistrals-format), [harmony's](#harmony-format) and
[Cohere2MoE's](#cohere2moe-format)). A reply is parsed for tool calls against
the tools the request declares: a markerless JSON object (Llama-3.x) is a call
only when its `name` is a declared tool, and a Qwen3.5/3.6 XML parameter the
tool's schema declares a `string` stays the literal text instead of being read
as JSON.

### Mistral's format

A model is read as Mistral's when its chat template writes `[TOOL_CALLS]` and
`[ARGS]` and its vocabulary has both (`OutputFormat::detect`): Ministral 3, and
templates with `[CALL_ID]` such as Mistral Small 3.2's. Every other model is
read as before, whatever tokens its vocabulary has, a template that writes
`[TOOL_CALLS]` followed by a JSON array included: a forced call is primed with
`<tool_call>` there.

The markers are control tokens. Where a vocabulary has `[TOOL_CALLS]` and
`[ARGS]`, streaming decodes `[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`, `[THINK]` and
`[/THINK]` each to a Unicode noncharacter (U+FDD0 to U+FDD4 for these, U+FDD5 to
U+FDDB for harmony's and U+FDDC to U+FDE1 for Cohere2MoE's,
`infr_chat::Marker`), which no other token can put in the stream, so a marker's
spelling written as text is never read as a marker.

What is removed from output:

- U+FDD0 to U+FDE1 written as text are removed from every streamed reply, of any
  model, and from client `stop` sequences.
- The marker characters themselves are left out of replies, of `/v1/completions`
  and of piped `infr run` output. Every other control token stays out of the
  reply as before.

For a Mistral-format model, `ChatStream` reads from the first marker on by the
markers alone; the text before it is read as any model's. A call is whole when
its arguments' JSON object closes; one that never completes, or is not one, is
content.

A forced call is primed with `[TOOL_CALLS]` and constrained to a declared name,
`[ARGS]` and an object (with `[CALL_ID]` and nine characters before `[ARGS]`
where the template writes one). A tool with an empty name or one holding a
reserved noncharacter (U+FDD0 to U+FDE1), or parameters that admit no object,
answers `400` naming `tools`. `tool_choice: "auto"` without `response_format`
builds no grammar, so it refuses nothing for `parameters`. A `response_format`
reply that calls tools opens each call with `[TOOL_CALLS]`. Replayed tool-call
IDs that are not nine ASCII alphanumerics are normalized deterministically
1-to-1 to nine ASCII alphanumerics when rendering a Mistral template that
requires them, leaving valid IDs and non-Mistral templates unchanged. The
history's `reasoning_content` becomes a `thinking` content block for a template
that renders those.

### Harmony format

A model is read as harmony's (gpt-oss) when its chat template writes
`<|start|>`, `<|channel|>` and `<|message|>` and its vocabulary has them
(`OutputFormat::Harmony`). A reply is messages of a header and a body,
`<|start|>ROLE<|channel|>CHANNEL<|message|>BODY<|end|>`; it ends at `<|return|>`
or `<|call|>`, never at `<|end|>`.

| Message                                                     | Goes out as         |
| ----------------------------------------------------------- | ------------------- |
| channel `analysis`                                          | `reasoning_content` |
| `final`, a `commentary` with no recipient, another, or none | content             |
| `to=functions.NAME`, in the role or the channel header      | a tool call         |
| a call that cannot be made (below), a role not `assistant`  | `reasoning_content` |
| no marker in the whole reply                                | content             |
| text ahead of the first marker that is no role or recipient | content             |
| a header its message marker never closes                    | nothing (below)     |

A header that never closes is dropped. One that runs past 256 bytes and the
longest declared tool name together is content from there. A call with an empty
body has the arguments `{}`, except where the reply was cut off (by
`max_tokens`, a stop sequence, the context, the deadline or a hang-up) before
any came.

A call cannot be made when the request offers no tools (or `tool_choice` is
`"none"`), the recipient is neither a function nor a declared tool (a built-in
such as `python`), or the arguments are not one whole JSON object, as in a reply
cut by `max_tokens`. No header or marker is part of anything sent: the markers
are control tokens, decoded to U+FDD5 to U+FDDB as [Mistral's](#mistrals-format)
are, and stop sequences read the messages' bodies only (the reasoning too on the
chat route, not on `/v1/messages`), and not the text ahead of the first marker.
`/v1/completions` is raw text with the markers left out, headers' words
included. Piped `infr run` prints the reasoning, a blank line and the answer.

The prompt is the template's, as llama.cpp renders it: an assistant message's
`reasoning_content` is its `thinking` (and `content` is dropped from one that
made calls), `reasoning_effort` defaults to `medium`, and a tool with no
`description` gets an empty one. `low`, `medium` and `high` are the template's
levels; `minimal`, `xhigh` and `max` are written into the prompt as sent.
Reasoning cannot be switched off (`none` is a `400`). One difference from
llama.cpp: gpt-oss's template renders a message's first call alone (a probe
render tells), so a history message with several `tool_calls` becomes one
message per call, each with its result. The template also leaves out a `system`
message after the first, so both chat APIs fold it into the turn beside it
([System messages inside a conversation](#system-messages-inside-a-conversation)).
LLM-jp 4.1's dialect of harmony is not read as harmony.

The model makes one call per reply (`<|call|>` ends it), so
`parallel_tool_calls` changes nothing. A forced `tool_choice` primes
`<|channel|>commentary to=functions.` and constrains the name, `json` and the
arguments; a `response_format` primes `<|channel|>final<|message|>`, or with
callable tools constrains a `final` message or one call. Both skip the
`analysis` channel, as other formats skip reasoning there. A tool name that is
empty or holds whitespace answers `400` naming `tools` where a grammar is built.

### Cohere2MoE format

A model is read as Cohere2MoE's (North Code) when its chat template writes
`<|START_TEXT|>` and `<|START_ACTION|>` and its vocabulary has
`<|START_THINKING|>`, `<|END_THINKING|>`, `<|START_TEXT|>`, `<|END_TEXT|>`,
`<|START_ACTION|>` and `<|END_ACTION|>` (`OutputFormat::Cohere2Moe`). A reply is
reasoning in `<|START_THINKING|>`…`<|END_THINKING|>`, then either text in
`<|START_TEXT|>`…`<|END_TEXT|>` or calls in
`<|START_ACTION|>[{"tool_call_id": …, "tool_name": NAME, "parameters": {…}}, …]<|END_ACTION|>`:

- `<|START_THINKING|>`…`<|END_THINKING|>` is `reasoning_content`. Its end marker
  is optional: `<|START_TEXT|>` and `<|START_ACTION|>` end the reasoning too.
- `<|START_TEXT|>`…`<|END_TEXT|>`, and text ahead of the first marker, is
  content.
- An object of the `<|START_ACTION|>` array is a tool call: `tool_name` is a
  string, naming a tool the request declared as written, or one it did not
  declare when the name could be one (at most 256 bytes, with no whitespace or
  `{}[]"`); `parameters` is an object, and an absent or `null` one is `{}`. A
  `tool_call_id` the model wrote is dropped: a reply's call has no id until the
  server assigns one.
- An action block that is not a JSON array of such objects — malformed, an item
  without a string `tool_name`, a `parameters` that is not an object — goes out
  as content exactly as written between the markers. So does a block the reply
  ends inside, unless the reply was cut before anything was written into it, and
  one left open past 4 MiB while the reply still runs (`ACTION_BLOCK_MAX_BYTES`,
  as Mistral's arguments are).
- With no tools offered (or `tool_choice: "none"`) no call is read: an action
  block's text goes out as content.
- A reply with a text block and an action block both is read leniently: the
  calls fire and the text is content, though the template writes one or the
  other.
- The markers are control tokens, decoded to U+FDDC to U+FDE1 as
  [Mistral's](#mistrals-format) are, and no marker is part of anything sent.
  Piped `infr run` prints the reply's text, the markers left out.

A forced `tool_choice` primes `<|START_ACTION|>` and constrains what follows it:
a JSON array of `{"tool_call_id": …, "tool_name": NAME, "parameters": {…}}`
objects and `<|END_ACTION|>`, one alternative per declared tool, its keys in
that order (`tool_call_id` optional, a string or a number, `parameters` the
tool's own schema) — the shape llama.cpp's `standard_json_tools` builds for the
format. A forced `tool_choice`, `"required"` or a named function, writes one
call, or several when `parallel_tool_calls` allows them, since the format's
calls are one array in one block; the `response_format` calls branch is limited
the same way. `response_format` primes `<|START_TEXT|>` and holds the reply to
the answer's schema alone when no tool may be called; with callable tools the
grammar writes the markers itself and admits either
`<|START_TEXT|>{json}<|END_TEXT|>` or the action block, the model's choice. A
tool name that is empty or holds a reserved noncharacter, and a `parameters`
that admits no object, answer `400` naming `tools` where a grammar is built.

Each of those grammars ends where the model has written the last token of its
block (`<|END_TEXT|>`, `<|END_ACTION|>`, or the closing brace of the answer) and
nothing more is allowed: generation stops there on the vocabulary's
end-of-generation token, as it does at the end of every other format's grammar.
Neither `<|END_TEXT|>` nor `<|END_OF_TURN_TOKEN|>` is in `EOG_TOKEN_TEXTS`
(`infr-llama/src/eog.rs`), and neither was added there (decided 2027-01-01):
`<|END_TEXT|>` is a terminal the grammar names by token id, never an EOG — a
constrained reply ends there and accepts nothing after it, while a free reply is
read leniently, its text block possibly followed by an action block, so stopping
on `<|END_TEXT|>` would truncate one — and `<|END_OF_TURN_TOKEN|>` is never
written under a constraint. A free reply ends on the GGUF's own `eos_token_id`,
as llama.cpp's does.

## Chat templates

Recorded 2026-11-13 (the llama.cpp survey re-run 2026-11-14), when infr's
template renders were checked against Python's Jinja2:

**The rule (decided 2026-11-13):** infr renders chat templates as Python's
Jinja2 does in the environment Hugging Face transformers builds for
`apply_chat_template` (`_cached_compile_jinja_template` in
`transformers/utils/chat_template_utils.py`: `ImmutableSandboxedEnvironment`,
`trim_blocks`, `lstrip_blocks`, `loopcontrols`, its own `tojson`), since that is
what a model was trained on. Where llama.cpp's engine departs from Python, infr
follows Python. The oracle is `crates/infr-chat/tests/fixtures/jinja2_text.py`
(Jinja2 3.1.6 on Python 3.15.2 here); its table of how each construct turns each
kind of value into text is checked row by row by `tests/jinja2_text.rs`, whose
`KNOWN_GAPS` holds every row infr does not match, each pinned to today's output.

**Size.** A template over 256 KiB is refused with an error. A template is
compiled once, and compiles and renders on a thread with its own stack, sized
for a compile to the template's length.

**Override file.** Pass `--chat-template-file <PATH>` (or set
`chat.template_file` / `INFR_CHAT_TEMPLATE_FILE`, see [config.md](config.md)) to
replace the model's embedded `tokenizer.chat_template` or supply one for a model
that ships none. The file is read and syntax-checked once at startup, failing
with an error naming the path if it cannot be read, is not valid UTF-8, exceeds
256 KiB, or fails to parse.

**A process of its own.** Templates compile and render in a worker process: the
`infr` program itself, kept for the next render (one per render running at the
same time). `infr serve` and `infr multi` start one with themselves, and log an
error where the system does not let them; every other command starts one at its
first render. A render that needs more stack or memory than a worker may take
ends the worker, not `infr`: that request gets an error like that of any other
template that fails, and the next render starts a new worker. `infr serve` logs
such an error and answers a `500`; only a `raise_exception` is the request's own
`400`, with the template's message. An error the template did not raise itself
counts only from a new worker: a used one, which an earlier render may have left
short of memory, is replaced and the render repeated. A worker that holds more
than 64 MiB after a render (`WORKER_IDLE_MEMORY_MAX_BYTES` in `worker.rs`) is
not kept. A worker may take 2 GiB (`worker::WORKER_MEMORY_MAX_BYTES`), and a
prompt over 256 MiB (`worker::ANSWER_MAX_BYTES`) is refused. A render may take
60 seconds (`worker::RENDER_TIME_MAX`), the start of its worker and a repeat in
a new one included; then it is ended with an error and not tried again. A worker
gets none of `infr`'s environment but the library paths and the time zone, and
ends with `infr`, however that ends. Another program built on `infr-chat` gets
the same by calling `infr_chat::worker::init` first in its `main`.

**After an upgrade, restart a running server.** On Linux it goes on starting
workers from the program it runs, even when the file has been replaced. On macOS
and Windows a new worker comes from the file: once a server needs one after an
upgrade, its chat requests fail, and the log asks for the restart.

Checked 2026-12-24: 96 distinct templates (the cached GGUFs', this repository's
fixtures and llama.cpp's `models/templates` at `89a6a4704`), eight conversations
each with thinking on and off, 1536 renders, all byte-identical to rendering in
`infr` itself, error texts included. What the worker adds to a render, over the
16 distinct templates of the cached GGUFs, as medians of each build run twice in
the order old, new, new, old, on a Ryzen 9 9950X3D under load (load average 19
to 25, so the figures are rough): 0.01 to 0.04 ms for one short message, 0.13 to
0.25 ms with 40 tools, 1.2 to 2.4 ms on a 2,000-message chat for the 13
templates that render it in under 7 ms, and 5 to 17% on the other three, which
take about 0.24 s. Starting a worker takes 0.7 ms. These times were taken on an
earlier build of this change and not again on the final one.

**llama.cpp departs from Python here, and infr follows Python** (from the same
table, llama.cpp at `5676dfbe0`): bare `{{ none }}` and a list or dict printed
bare come out empty or as concatenated items; `join` refuses non-strings;
printf-style `| format` substitutes nothing (`'%s %s' | format(true, none)`
prints `%s %s`); `none | default('d')` gives `d`; a float literal in exponent
form (`1e16`) is refused; a small float prints as `0.0` in bare `{{ }}`, `join`
and `str.format`; `1e16` prints `10000000000000000.0` bare; a string holding
both quote kinds is repr'd in double quotes (Python: single quotes and `\'`),
which shows in SmolLM3's `tool | string` for such a description.

**`tojson` divergences kept on purpose.** Integers outside the signed 64-bit
range: llama.cpp wraps them (`[18446744073709551615, 9223372036854775808]`
prints `[-1, -9223372036854775808]`), infr prints the true values. The indent
bound: `tojson(indent=2000)` renders in llama.cpp and is refused by infr
(`TEMPLATE_WIDTH_MAX`, the guard against a template-sized allocation).

**Deliberate limits against Python.** `infr-chat` renders through `jnjr`
(`Environment::chat_template`), which enforces resource limits directly: a value
nested deeper than `jnjr::limits::DEFAULT_MAX_NESTING_DEPTH` (128) is refused
where Python prints or serializes it, and string or sequence repetition past
100,000,000 bytes (`jnjr::limits::DEFAULT_MAX_REPEATED_BYTES`) is refused. The
worker process above bounds total memory and wall-clock time across all
allocations in a render.

**Variables.** infr always passes `tools` (null without tools) and
`add_generation_prompt`; llama.cpp leaves `tools` out when there are none and
`add_generation_prompt` out when false. Only Llama 3.2's template asks
`tools is defined`, and it then sets `tools = none`, so it renders the same;
rechecked by rendering a tool-less conversation with `tools` left out on the
reference side through every cached template: all match.

**Tools and replayed calls, as llama-server hands them over** (`common/chat.cpp`
of llama.cpp). The template gets each tool rebuilt as
`{type, function: {name, description, parameters}}`: an absent `description` is
empty, absent `parameters` are `{}`, and every other key is dropped but a true
`defer_loading`. A `null` `description` counts as absent, which llama-server
refuses. A tool without `type: "function"`, with a `description` that is neither
a string nor `null`, or with a `defer_loading` that is not a boolean, answers
`400` naming `tools`. An empty `arguments` string is read as `{}`. A replayed
tool call whose `arguments` are not JSON answers `400` naming `messages` where
the template takes them as an object (learnt by rendering it once), and reaches
the template as text where it does not.

**Known limits against Python.** `KNOWN_GAPS` in
`crates/infr-chat/tests/jinja2_text.rs` lists every row of the 600+-case Python
Jinja2 parity fixture where `infr` differs from Python, and fails when any row
changes. After moving from `minijinja` to `jnjr`, all Python text, operator,
tuple/range, formatting, and `{% generation %}` gaps are closed; only the two
deliberate resource limits above (nesting depth > 128 and string repetition >
100,000,000 bytes) remain in `KNOWN_GAPS`.

## Models

`GET /v1/models` lists the hosted models, and `GET /v1/models/{id}` returns one
card by its exact id, which takes the rest of the path, so an `org/repo:quant`
id needs no escaping. An unknown id answers `404` with `code: "model_not_found"`
and `param: "model"`.

A card holds `id`, `object`, `owned_by`, and:

- `created`: Unix seconds at which the server started with the model. It holds
  for the life of the process; the file carries no publish date of the model.
- `context_length`: the tokens one request may use, prompt and reply together.
  It is one slot's context after every clamp (`--ctx`, the VRAM fit, the split
  across `--parallel` slots), less the row the engine keeps in reserve, so it is
  one less than `/status`'s `ctx_per_slot` and equals the length an over-long
  prompt's error quotes. In that split a `--ctx` token count is per slot, while
  by default each slot gets what fits in VRAM divided by the slot count, at most
  the trained context, and a percentage is a share of that fit, divided the same
  way. For a diffusion model it is the longest prompt. Left out where the server
  does not know it.

## Metrics and status

A request a generation route refuses (a bad or unsupported field, a body that
does not parse, an over-long prompt) counts as a failed request and leaves one
`request refused before generation` warning. For a field at fault the line names
it and never quotes the request. A request the key or `Host` check turns away is
not counted.

A generation request counts once in `infr_requests_total`, as `result="ok"`,
`"error"` or `"cancelled"`. It is cancelled when its client leaves before the
reply is finished, streamed or not, whether it was still waiting, prefilling or
generating. It leaves one `request cancelled` line, which carries the error
where the generation failed after its client left (a non-streaming request logs
that in a line of its own). It adds nothing to the token counters or the latency
histograms, though the pieces already generated stay in the periodic stats
line's `gen_tokens`; that line counts it in `completed` and in `cancelled`. A
failed request's tokens are left out of the counters too: they take only the
final counts a finished reply brings, so that a counter never has to step back.

The time to first token runs from the start of generation, once a slot is held,
to the first generated token, on both generation routes and whether or not the
reply is streamed, whatever the token is part of: reasoning, text or a tool
call, forced or not. So a reply of tool calls only, which the client gets as
generation ends, does not count that time as its wait for a first token, and its
completion line reports a decode speed (diffusion aside, below). An
end-of-sequence token that is the whole reply is not timed, and the whole
duration stands for it. Diffusion models generate a block at a time, so their
first token is timed when the first block is done, and their completion line
reports no decode speed (`decode_tps=0.0`).

`GET /metrics` serves Prometheus counters, histograms and gauges
(`infr_requests_total`, `infr_prompt_tokens_total`,
`infr_prompt_tokens_cached_total`, `infr_generation_tokens_total`,
`infr_prefill_seconds_total`, `infr_decode_seconds_total`,
`infr_time_to_first_token_seconds`, `infr_request_duration_seconds`,
`infr_requests_running`, `infr_slots_busy`,
`infr_device_memory_available_bytes`, …). Under `infr multi`, `/metrics` also
exposes per-model counters, histograms and gauges labelled by `model`
(`infr_model_requests_total`, `infr_model_prompt_tokens_total`,
`infr_model_prompt_tokens_cached_total`, `infr_model_generation_tokens_total`,
`infr_model_prefill_seconds_total`, `infr_model_decode_seconds_total`,
`infr_model_time_to_first_token_seconds`, `infr_model_request_duration_seconds`,
`infr_model_requests_running`, `infr_model_requests_waiting`); a request whose
body fails to parse before a model is routed counts only in the server-wide
totals. `GET /status` returns the same picture as JSON — a `devices` map keyed
by device (`suspect`, `budget_bytes`, `charged_bytes`, `leaked_bytes` from the
model manager's per-device ledger), and each model's residency state, backend,
device, context per slot, slots and device memory (`total_bytes` and
`available_bytes` for the budget in force, plus `device_total_bytes` and
`limit_bytes` for `INFR_MAX_VRAM`, `null` when unset), plus per-model `stats`
(`requests`, `tokens`, `prefill_seconds`, `decode_seconds`) under `infr multi`.
Both sit behind the API key when one is set.

Neither waits for a generation, and a value the server does not know is `null`
in `/status` and has no sample in `/metrics`. On the CPU backend the memory is
the host's. On Metal, `total_bytes` is the device's recommended working set and
`available_bytes` is that less what this process has allocated, which leaves out
other processes' use; `device_total_bytes` is the host's memory where the device
shares it, and the working set otherwise. For a diffusion model on Vulkan,
`available_bytes` leaves out the empty blocks the backend holds
([Configuration](config.md)), so it is that much lower. The CPU, Metal and
diffusion models are served one request at a time, and their device and context
are read between generations:

- A diffusion model's context is its open session's, which a longer turn reopens
  larger. Until that turn ends, `ctx_per_slot` is the old figure.
- With MTP on Metal, `device` and `ctx_per_slot` stay `null` until a request
  takes the ordinary decode, which opens the session.

A request is waiting (`infr_requests_waiting`, `/status`'s `requests.waiting`
and the periodic stats line's `queued`) while it is queued to be prepared, which
a `count_tokens` request can be too, or for a slot. It is not counted while it
is being prepared, so it can leave the count and enter it again. The warnings
and errors about the deadline, refusal or failure of a request that a generation
or `count_tokens` route has taken carry its id as `req`.

## Sampling

`--temp` / `--top-k` / `--top-p` set the SERVER defaults (`--temp 0` = greedy);
a per-request OpenAI `temperature`/`top_p` still overrides them. See
[Configuration](config.md).

### Request fields

Per-request sampling fields: `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
`presence_penalty`, `frequency_penalty`, `repeat_penalty`, `repeat_last_n`,
`logit_bias`, `stop` and `max_tokens` / `max_completion_tokens`. `stop` takes at
most four sequences of at most 4096 bytes each; more answers `400`. `stop` is
ignored under a forced `tool_choice` (`"required"` or a named function), where
the call body is grammar-constrained. `stream_options` is only valid when
`stream` is `true`; sending it without `stream: true` answers `400` naming
`stream_options` on both `/v1/chat/completions` and `/v1/completions`. Every
integer field accepts a whole-number float (`5.0` is `5`). Penalties split by
the API that defines each: `repeat_penalty` follows llama.cpp (seeded from the
prompt and windowed to the last `repeat_last_n` tokens, default `64`, `0` to
disable), while `presence_penalty` and `frequency_penalty` follow OpenAI
(counting generated tokens only, unwindowed). Metal speculative decoding and
DiffusionGemma apply none of `logit_bias`, `min_p`, `logprobs` and the
penalties, so a request with one active answers `400` naming it. `n` above 1 is
not supported and answers `400`. So does a conversation the model's chat
template refuses with `raise_exception` (roles that do not alternate, a leading
system message it forbids): it answers `400` naming `messages`, with the start
of the template's message ([reasoning per request](#reasoning-per-request) says
what of it is repeated). A message with `role: "developer"` is mapped to
`"system"` before rendering unless the model's chat template uses `<|channel|>`
markers, so templates that only render `system`, `user`, `assistant` and `tool`
do not silently drop developer instructions. A `system` or `developer` message
after the conversation's start is described under
[System messages inside a conversation](#system-messages-inside-a-conversation).
A message `content` is a string, an array of `text` parts (an assistant turn's
`refusal` part too) or `null`; an `image_url`, `input_audio` or `file` part, any
other part type, and a `content` that is a number, a boolean or an object answer
`400` naming `messages` and saying the input is not supported yet.

`model` picks a hosted model by its exact id; absent, `null` or unknown, it is
the default (first) model, and the reply's `model` names the one that answered.
An optional field may be `null`, which means the same as leaving it out.

A message's `role` is `system`, `developer`, `user`, `assistant` or `tool`; any
other answers `400` naming `messages[i].role`.

These ask for a reply the server cannot give, and answer `400` with that field
as `param` and a message holding `unsupported parameter` and its name:

| Field                       | Refused when                              |
| --------------------------- | ----------------------------------------- |
| `functions`                 | it asks for something                     |
| `function_call`             | it asks for something other than `"none"` |
| `modalities`                | it contains `"audio"`                     |
| `audio`                     | it asks for something                     |
| `web_search_options`        | it asks for something                     |
| `moderation`                | it asks for something                     |
| `messages[i].role`          | it is `"function"`                        |
| `messages[i].function_call` | it asks for something                     |

A field "asks for something" unless it is absent, `null`, `false`, `""` or `[]`;
an empty object does ask.

Other fields the server does not read are ignored, and the reply is generated as
if they were absent. Among them are OpenAI's hints, which do not change what a
correct reply is: `store` (nothing is stored), `prediction`, `verbosity`,
`service_tier`, `prompt_cache_options`, `prompt_cache_retention`, `metadata`,
`user`, `safety_identifier` and `stream_options.include_obfuscation`;
`prompt_cache_key` (and `x-session-id` / `session_id` HTTP headers) acts as a
soft [session-affinity](#authentication-health-and-the-prefix-cache) hint for KV
slot selection; `reasoning_content` is read on messages, and `cache_control` on
messages and content parts is ignored. llama.cpp's `grammar` is not supported
either.

`parallel_tool_calls: false` limits a reply to one tool call; the Messages
route's `disable_parallel_tool_use` is the same limit. Absent, `null` or `true`
a reply may carry several, and a value that is not a bool answers `400`.

Generation stops once the first call is written whole, so `usage` counts only
what was generated, and the reply ends where the generation did. That is when a
`<tool_call>` or `<|tool_call>` block closes and parses as a call, when a call
marked with Mistral's control tokens, a harmony call or a
[Cohere2MoE](#cohere2moe-format) action block ends, or when a `response_format`
reply finishes its one allowed call. Some replies are generated to their own
end: a bare-JSON call, which is one only if no text follows it (where thinking
is on, a `<think>` after it settles the call, and generation stops there); and a
call written after an opener that never closes, or after a block whose end
cannot be told. A reply of `<tool_call>` or `<|tool_call>` blocks is looked at
once, at the first block that holds a call: it runs on where that call is none
in place, or where a `<tool_call>` up to there, one written in the call's own
arguments included, has no `</tool_call>` after it.

More can still be generated past the first complete call, in those replies or in
the step that ended it. "First" is the first in the order written (see
[Streamed tool calls](#streamed-tool-calls)). Later calls are dropped, while
text the model wrote between or after them stays in `content`, as does a later
block that closes but does not parse as a call, with its markup. A call started
after the first and not finished ends the reply where it starts: nothing from
there on is sent, what reads as reasoning included. So does a `{` left open at
the start of the text after `</think>`, once a call was made. A Mistral reply
marked with control tokens differs: a marker that interrupts a later call drops
that call and the reply is read on from a marker that starts something
(`[THINK]`, `[TOOL_CALLS]`). Prose that quotes a bare `<tool_call>` or
`<|tool_call>` after the first call reads as such a call. The calls replayed in
`messages` are not limited.

On `/v1/completions` the chat-only fields above are not part of the request and
are ignored.

`max_tokens: -1` means the server's default budget on both routes
(`sampling.max_new`), not llama.cpp's "until the context is full": an unbounded
reply is what the default budget exists to prevent (see the `max_tokens` field's
doc comment in `crates/infr-server/src/request.rs`).

### System messages inside a conversation

On `/v1/chat/completions` and on [`/v1/messages`](#messages-the-anthropic-api) a
system message stays where it is, wherever that is, on a model whose chat
template renders one there. A `developer` message of the chat route counts as a
system message here.

Some templates take a system message only at the start (Qwen3.5 raises on a
later one). Which a template does is learnt once, by rendering it, never from
the model's name; one that raises on a later one, drops it or moves it, at any
of the places probed, does not take it. There each later system message is
folded into the turn beside it, as `<system>`, a new line, its text, a new line
and `</system>`, a blank line parting it from the turn's own text:

- after a user turn, it is appended to it, and after tool results to the last of
  them. A user turn that only system messages part from a user turn joins it,
  and so do the user turns that directly follow a joined one. One they part from
  a tool result stays a turn of its own on the chat route, so that the user's
  words are not read as the tool's output, and on `/v1/messages` is appended to
  the result, as that API makes the two one turn, which also keeps the prompt
  cache on Qwen's templates;
- after an assistant turn, it goes in front of the user turn or tool result that
  follows, in the order written; where no user turn or tool result follows
  before the next assistant turn or the end, it is a user turn of its own.

One without text puts nothing in the prompt there. The `<system>` tags are plain
text and nothing is escaped, so a message or a tool result can hold the same
tags. A folded message is never moved to the front, where a change would cost
the whole prompt cache. System messages that open the conversation are joined
into one with a blank line, which keeps the first one's role. A probe that gets
no answer leaves the messages as sent.

The probe asks about `system` only. A template with `<|channel|>` markers gets
`developer` as it is, so one that takes a later `system` message and drops a
later `developer` one is taken to take both.

### Reasoning per request

A chat request can say whether the model reasons, and how hard, whatever
`sampling.think` says; `/v1/completions` ignores both fields. What a model
cannot follow is refused on the chat route, as below; the
[Messages API](#messages-the-anthropic-api) leaves it out.

| Field                                  | Values                                                                     |
| -------------------------------------- | -------------------------------------------------------------------------- |
| `reasoning_effort`                     | `null`, `"none"` (off), `minimal`, `low`, `medium`, `high`, `xhigh`, `max` |
| `chat_template_kwargs.enable_thinking` | `null`, `true`, `false`                                                    |

Any other key of `chat_template_kwargs` that asks for something is refused by
name, as an unsupported parameter.

The request's values reach the chat template as `enable_thinking` and
`reasoning_effort`. What a template does with them is learnt once, by rendering
it with each value, never from the model's name. A level the template takes is
accepted, which does not mean that it changes the reply: a template may ignore
it.

A model **does not reason** where nothing points to it: its vocabulary has no
`<think>` or `[THINK]`, and it has no template, or one that was probed and
mentions neither thinking nor reasoning.

`"none"` or `enable_thinking: false` on a free reply:

- the template shows how it is switched off (by the flag, or by `none` as the
  effort): it is told so;
- the template reads the level and shows no way to be told (gpt-oss): `400`;
- otherwise it is accepted, since clients send `none` by default. A prompt that
  ends inside a reasoning block has that block closed, empty, which stops the
  reasoning of such a template. Where the template reads neither variable
  (granite-3.3, Kimi-K2-Thinking), or how it is switched off is not known (it
  raises on `none`, or writes only part of the level), it **may have no
  effect**: a reasoning block that opens the reply is still returned as
  `reasoning_content`, counted in `reasoning_tokens`, so read the reply.

**A `</think>` that no `<think>` opened, with thinking on,** reads differently
in the two kinds of reply. In a complete reply the text before it is
`reasoning_content`. In a stream that text has already gone out as `content` by
the time the marker comes, and holding every reply back until it ends would cost
streaming, so the difference stays. A template that opens the block in the
prompt is not affected.

A level (`minimal` to `max`) on a model that does not reason answers `400` with
a message holding `unsupported parameter: reasoning_effort` (`"none"` and `null`
are accepted). `enable_thinking: true` there is accepted and changes nothing:
the prompt is as `sampling.think` has it.

A bad value answers `400` with `param`, and its body never holds "unsupported
parameter" or a phrase like it, so that a client which drops a refused field
does not drop this one: an unknown string or type, the two fields contradicting
each other, and a level the template raises on. The last names the levels the
template takes, or repeats the start of the template's own message where they
are not told apart. A level the probe did not see refused (below) is refused the
same way when the template raises on the request's own messages and renders them
without it.

A template that raises on the messages whatever level it is told answers `400`
with `param` `messages`. Every message of a template's own is sent as one line
of up to 512 characters, a cut one ending in `…`, and left out where it holds
one of those phrases.

With a forced `tool_choice` or a `response_format` the fields are checked the
same way, except that no switch is needed: such a reply is rendered with
thinking off.

The probe's conversation is a single user message. It does not see a
conversation that overrides the switch itself (SmolLM3 with `/no_think` in its
system message), or a level a template reads only with tools or on a later turn.
A template with its own word for off (tencent-Hy3's `no_think`, which is also
its default) cannot be told that word.

## How a reply ended

`finish_reason` is `stop`, `length` or `tool_calls`. A `length` reply used up
its budget (`max_tokens`, or the request deadline), filled the context, or was
cut by a [stop of the server](#stopping-the-server). When the context was full
before the budget was used, the choice also carries `"context_full": true`, on a
whole reply and on the finishing chunk of a stream, on both generation routes:

```json
{
  "index": 0,
  "message": { "role": "assistant", "content": "…" },
  "finish_reason": "length",
  "context_full": true
}
```

It is left off otherwise, so a budget that ends exactly on the last token the
context holds is a plain `length`. A reply with tool calls finishes as
`tool_calls` and never carries it.

On `/v1/chat/completions`, `usage`, whole or streamed, counts the tokens that
were inside the reply's reasoning, the markers that open and close it left out:

```json
{
  "prompt_tokens": 7,
  "completion_tokens": 5,
  "total_tokens": 12,
  "prompt_tokens_details": { "cached_tokens": 2 },
  "completion_tokens_details": { "reasoning_tokens": 3 }
}
```

`completion_tokens_details` is left off a reply without reasoning, and off every
`/v1/completions` reply, which is raw text. The count covers reasoning marked by
`<think>` (a block the template opened included, and one the limit cut off), by
Mistral's `[THINK]` tokens, by Gemma 4's channel markers, by harmony's
`analysis` channel and by [Cohere2MoE's](#cohere2moe-format)
`<|START_THINKING|>` block (one the prompt opened included). A stop sequence
that fires inside the reasoning is cut off the reply, and its tokens count; so
do those of one that is itself the closing marker (`</think>`).

## Control-token text in messages

A message that contains the text of a control token (`<|im_start|>`,
`<|eot_id|>`, …) is tokenized as that token, not as plain text: the rendered
chat prompt is encoded with special-token parsing on, as llama.cpp's server
does, so a user can write a turn boundary into their own message. A client that
passes untrusted text on to the model should escape or strip control-token text
before sending it.

## Tokenization

Recorded 2026-11-12, when tokenization was aligned with `llama-vocab.cpp`; the
GPT-4o case classes 2026-12-07.

The slice made runs of spaces, the Llama-3 and Qwen3.5 pre-tokenizers (and the
aliases that share a regex infr has) and the end-of-generation set follow
`llama-vocab.cpp`, checked against the vocab fixtures in the llama.cpp checkout
(`models/ggml-vocab-*.gguf.inp/.out`): gemma-4 46/46 rows, llama-bpe 47/47,
qwen35 51/51.

- **SPM decode.** `add_space_prefix` defaults as the reference does, the prefix
  is added before every fragment that starts the text or follows a special
  token, and Phi-3 / jina / modern-bert whitespace stripping around special
  tokens is ported (`SpecialStrip`). The decoder never strips: every infr caller
  decodes generated ids, and llama.cpp's server keeps the space on a reply.
- **UNKNOWN-typed tokens are special**, as in `cache_special_tokens`, so a
  literal `<unk>` in text becomes that token, and a generated one is dropped by
  the reply paths that decode with `skip_special = true` (streaming and the
  `generate_*` helpers); llama.cpp's server does the same unless run with
  `--special`.
- **End of generation is narrower than llama.cpp's on purpose.** llama.cpp
  matches its list by text and then forces the token to CONTROL, so it stops on
  Qwen's `</s>` (a NORMAL token in the qwen2 / qwen35 vocabs). `eog_ids` counts
  a text match only when `tokenizer.ggml.token_type` says CONTROL or
  USER_DEFINED, so a literal `</s>` in a reply still prints; ids the GGUF
  declares as eos / eot / eom always count, and Gemma 4's `<eos>` (typed NORMAL
  in `gemma-4-E2B-it` and `gemma-4-12b-it` GGUFs while `<turn|>` is
  `eos_token_id`) is promoted to special/EOG as in `llama.cpp`. With no
  token-type array the set is `UNTYPED_EOG_TOKEN_TEXTS` (`<|im_end|>`,
  `<|endoftext|>`, `<|eot_id|>`). llama.cpp's FIM pad / rep / sep ids are not in
  infr's set. For the same reason infr does not strip whitespace around Phi-3's
  `</s>`, which llama.cpp does because it forces that token to CONTROL.
- **The GPT-4o regex family keeps HF's exact case classes** (decided 2026-12-07:
  HF's tokenizer is what these models were trained with): llama.cpp's ASCII
  approximation does not split a lowercase letter followed by a non-ASCII
  uppercase one (`"getÄnderung"`), HF and infr do.
- **A pre-type with no regex of its own gets the GPT-2 regex, with a warning**,
  where llama.cpp throws on an unknown one: erroring would refuse files that
  load today.

Recorded 2026-11-13, when ERNIE 4.5's BOS was checked against llama.cpp on the
chat route:

**What the reference wants for ERNIE 4.5:** Baidu's `tokenizer_config.json` for
ERNIE-4.5-0.3B-PT has `add_bos_token: false`, and the model card tokenizes the
chat render with `add_special_tokens=False`, so the reference input starts with
the template's own `<|begin_of_sentence|>` and no `<s>`. The unsloth 0.3B GGUF
sets `add_bos_token = true` (the 21B-A3B GGUF sets it `false`), so llama.cpp
prepends `<s>` on the 0.3B file: `llama-completion -sp` prints
`<s><|begin_of_sentence|> User: …`.

**It changes the output.** Measured 2026-11-13 on the CPU unless noted,
`--temp 0`, on the chat-rendered "What is the capital of France? Answer in one
paragraph.":

- llama.cpp F16 with its `<s>`: "The capital of France is Paris."
- llama.cpp F16 with `add_bos_token` overridden to false: "The capital of France
  is Paris. It is located in the heart of the country and is known for its rich
  history, cultural attractions, and international influence." infr F16 on the
  CPU and on Vulkan0 prints exactly this.
- llama.cpp Q4_K_M with its `<s>`: "France is the capital of France."
- llama.cpp Q4_K_M without it: "France is known for its rich history, culture,
  and political power. The capital of France is Paris. …"; infr Q4_K_M on the
  CPU and Vulkan0 starts the same and continues "… is Paris, which is located
  …".

So on this file infr follows the reference and llama.cpp does not.

Also seen, not a bug: `<|end_of_sentence|>`, which the template writes after
each assistant turn, is in neither engine's end-of-generation list. The 0.3B
model ends its turns with `</s>`, the declared EOS.

- **Decoding a whole sequence from its start keeps one leading space** that
  llama.cpp's `detokenize` drops, when the sequence has no BOS. No path in infr
  does that. The SPM fixture round-trips match apart from that space.
- **`prepend_scheme = "always"` on `gemma4`** splits words at every ▁ in
  llama.cpp. That is not ported, and infr warns.

## Tool calls and constrained replies

A forced `tool_choice` (`"required"` or a named function) that runs out of
`max_tokens` or context mid-call answers `200` with `finish_reason: "length"`
and no `tool_calls`, so read `finish_reason` before trusting that a call came
back.

A forced `tool_choice` is rendered with thinking off, whatever `sampling.think`,
`--think` or the [request's fields](#reasoning-per-request) say, so no reasoning
comes back with the call. A `response_format` reply is rendered the same way,
because its grammar constrains the whole reply and does not model the reasoning
markers. A forced prompt ends in the format's call opener (`<tool_call>`,
[Mistral's](#mistrals-format) `[TOOL_CALLS]`, [harmony's](#harmony-format) call
header, or [Cohere2MoE's](#cohere2moe-format) `<|START_ACTION|>`), which on a
template that prefills `<think>` would sit inside an unclosed reasoning block.
Declined: letting the model reason first and constraining only what follows, as
llama.cpp's server does, because that needs a per-template reasoning parser this
crate does not have.

A constrained reply whose grammar gets stuck, allowing no token while not
accepting, is not a normal stop: a forced tool call and a `response_format`
reply both answer `500`. A schema that accepts nothing is refused when it
compiles (`400`), and a reply cut by its budget is `finish_reason: "length"`.

A `%json` schema fixes the order of an object's keys: `mskr` lowers an object's
properties in schema declaration order (`ObjectSchema::property_order`), so the
order a JSON schema declares is the order the model must write — which is how a
format whose template fixes a call's key order (Cohere2MoE's `tool_call_id`,
`tool_name`, `parameters`) constrains it.

Recorded 2026-11-21, when `response_format` JSON mode shipped:

- **JSON mode narrows numbers.** Unconstrained numbers are bounded via
  `mskr::NumberBounds` (`DEFAULT_MAX_NUMBER_DIGITS = 16` integral and 16
  fractional digits in `infr-llama/src/grammar.rs`, matching llama.cpp) applied
  after all `allOf`, `$ref`, and sibling intersections complete without
  contradicting explicit user bounds. Exponent form is not produced for
  default-bounded numbers. Strings, array lengths and nesting are not bounded,
  as in llama.cpp, so a reply can still run to `max_tokens` inside a string.
- **The schema validator enforces iterative budgets** (`mskr::Limits`). Refused
  with `400`: any `$ref` that is not a plain local pointer; `$id`, `$anchor` and
  the dynamic/recursive keywords; a draft-04 `$schema`; unsupported keywords
  (`not`, `if`/`then`/`else`, `uniqueItems`, etc.); schemas exceeding
  `max_schema_depth`, `max_json_values`, `max_refs`, or `max_compile_fuel`; and
  `multipleOf` divisors (or combined LCMs) exceeding `max_multiple_of_divisor`.

## Streamed tool calls

Recorded 2026-11-12, when the chat stream was reworked:

`ChatStream` streams a plain JSON answer as soon as its first object closes
(with tools on, a reply starting with `{` used to be held to the end), streams
content that precedes a late `<think>`, and settles every stretch it held at a
tool-call opener: calls fire, reasoning inside the stretch goes out as reasoning
where it sits, and the rest is content, in the order it was written. A lead-in
held at an opener before `<think>` is settled when the `<think>` arrives (its
end is known then), ahead of the reasoning; a stretch in the main content region
is settled at `finish`. Decided on the way, and worth knowing:

- **A tool-call block that does not parse is shown as content**, alone or beside
  a valid call, in both the Hermes and the pipe dialect (an XML block with an
  unclosed `<parameter=…>`, a compact value holding a `<parameter=` opener, or
  stray text around the parameters is one; a newline-framed value may contain
  these tags). A block cut off by `max_tokens` appears in the reply, except
  after the one call that [`parallel_tool_calls: false`](#request-fields)
  allows. A reply with no parsed call is emitted byte for byte
  (`a_reply_with_no_parsed_call_is_byte_identical`).
- **Whitespace changes only at a removed call.** Where a removed call had
  whitespace on both sides, one gap survives: the side holding a line break (the
  longer if both do), else one space — so a call on its own line does not join
  the paragraphs or list items around it, and `A <call> B` reads `A B`. This is
  in `tools::remove_spans`, so the non-streaming parsers' `clean` text follows
  it too. In the stream, a call that opens a text span is judged against the
  content actually shown so far, and only the stretch's last text span loses a
  trailing gap, at the end of the reply.
- **`<tool_call>` and `<|tool_call>` blocks are read front to back**, and calls
  fire in the order written; every call in a stretch fires after the stretch's
  text. The opener that comes first owns its block, and no other is looked for
  inside it. An opener that prose only names owns nothing: a `<|tool_call>` owns
  a block where `call:`, `{` or `NAME{` follows it or a `<|"|>` comes ahead of
  the next marker, and a `<tool_call>` where it has a `{` or `<function=` ahead
  of the next marker, or opens with another tag or a name alone on its line. A
  body in another syntax ends only where it is a name alone or a single tag. A
  block that makes no call is text too, and where its own end cannot be told,
  nothing after it is read for calls. A quote left open where a value starts, a
  `'` quoting a key or a value of an object, or a `<|"|>` string that is never
  closed, leaves the end of its block or object untold, so no call after it is
  read, and a reply that opens with such an object is shown only when it ends.
  The objects a reply opens with are not looked into.
- **The cut detection is textual** (`cut_edges` compares the span with the
  parser's output from both ends). A removed call whose neighbouring text
  happens to repeat the characters it shares with the output can be misjudged;
  only whitespace is affected. Not seen in a test.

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
answers `400` naming `prompt`, as does an empty array. `suffix`, token-array
prompts, `n` above 1 and `best_of` above 1 answer `400`; `n`, `best_of` and a
numeric `logprobs` take a whole number, so `1.0` reads as `1`; `logprobs` is
served as described above. The route is always registered: no configuration key
turns it off, and it sits behind the same API key, `Host` check and body limit
as the chat route.

`POST /v1/chat/completions/input_tokens` accepts a `/v1/chat/completions`
request body and counts the rendered prompt's tokens without generating,
returning `{"object": "response.input_tokens", "input_tokens": N}`. Prompts
longer than the model's context are counted as well, and a count records one
`result="ok"` request with no tokens or times.

## `/v1/embeddings`

`POST /v1/embeddings` computes L2-normalized embedding vectors through the same
route guards as `/v1/chat/completions` (API key, `Host` check and body limit).
`model` resolves the same way too: omitted or unknown names fall back to the
default served model.

Request fields:

- `input` (required): a non-empty string, an array of non-empty strings, a
  non-empty array of token IDs, or an array of non-empty token-ID arrays. Empty
  strings, empty arrays, mixed element types, negative IDs and out-of-vocabulary
  token IDs answer `400` naming `input`.
- `encoding_format` (optional): `"float"` (default, or `null`) returns JSON
  arrays of `f32`; `"base64"` returns packed little-endian IEEE 754 `f32` bytes.
  Other values answer `400` naming `encoding_format`.
- `dimensions` (optional): positive whole integer in `1..=n_embd` for Matryoshka
  truncation and L2 re-normalization; `0`, negative, non-integer or values past
  `n_embd` answer `400` naming `dimensions`.
- `user` (optional): accepted and ignored.

String inputs tokenize without a chat template, honoring the GGUF's
`tokenizer.ggml.add_bos_token` and `tokenizer.ggml.add_eos_token` flags. The
forward pass stops after `output_norm` without evaluating the LM head, pools the
hidden states per `<arch>.pooling_type` (`mean`, `cls`, or `last`; causal
decoders that omit the key default to `last`), and L2-normalizes each vector.
The response has the OpenAI shape
`{"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": ...}], "model": "...", "usage": {"prompt_tokens": N, "total_tokens": N}}`.
Models with `pooling_type` `none` or `rank` and non-embedding backends (such as
diffusion-gemma or speculative paths) answer `400` naming `model`, and an input
longer than the slot's context answers `400` `context_length_exceeded`.

An embedding-only model (one without an LM head, such as `gemma-embedding2` or
`nomic-bert`) generates no text: chat, completion, Responses and Messages
requests to it answer `400` naming `model`, and `infr run` refuses it. With
`pooling_type` `none` or `rank`, such a model does not start on Vulkan or Metal.

## Responses (the OpenAI Responses API)

`POST /v1/responses` serves plain and streamed OpenAI Responses requests, and
`POST /v1/responses/input_tokens` returns
`{"object": "response.input_tokens", "input_tokens": N}` for the same request
shape without generating. `model` is read as on `/v1/chat/completions`: absent,
`null`, or unknown falls back to the default model. With `stream: true` the
reply is [streamed](#streamed-responses).

- **Stateless:** `previous_response_id`, `conversation`, and `item_reference`
  input items are refused (`400`, naming the field). `store` is accepted and
  always answered with `false`.
- **Inputs:** `instructions` becomes a leading `system` turn; `input` may be a
  string or an array of `message` (`system`, `developer`, `user`, `assistant`
  roles with string or `input_text`, `output_text`, `text`, and assistant
  `refusal` parts), `function_call`, `function_call_output`, `custom_tool_call`,
  `custom_tool_call_output`, and `reasoning` items. Image and file parts keep
  `400` naming `input`.
- **Reasoning replay:** assistant reasoning is returned in `reasoning` output
  items with `encrypted_content` (encoded, not secret, bounded in size) and
  decoded back into the assistant turn's reasoning when replayed. Foreign
  `encrypted_content` payloads are ignored; payloads over the size bound are
  refused.
- **Tools and options:** `tools` accepts `"function"` tools and `"custom"` tools
  (`format: {"type": "text"}` or
  `{"type": "grammar", "syntax": "lark" | "regex", "definition": "..."}`), and
  drops hosted tools (such as `web_search`) with a warning unless `tool_choice`
  forces one (`400` naming `tool_choice`). Invalid `custom` tool formats or
  malformed Lark/regex grammars are refused (`400` naming `tools`).
  `tool_choice` supports `"auto"`, `"none"`, `"required"`,
  `{"type": "function", "name": "..."}`, and
  `{"type": "custom", "name": "..."}`. Forcing a custom grammar tool
  (`{"type": "custom", "name": "..."}`, or `"required"` when it is the sole
  tool) constrains raw `input` directly with the Lark or regex grammar; `"auto"`
  leaves generation free while still validating grammars up front, and
  `"required"` across multiple tools that include a custom grammar tool is
  refused (`400` naming `tool_choice`). `parallel_tool_calls`,
  `max_output_tokens`, `temperature`, `top_p`, `reasoning.effort`, `text.format`
  (`text`, `json_object`, `json_schema`), and `stream` map to the same
  generation controls as `/v1/chat/completions`, and `prompt_cache_key` (or
  `x-session-id` / `session_id` headers) acts as a soft
  [session-affinity](#authentication-health-and-the-prefix-cache) hint for slot
  selection.
- **Reply shape:** returns `object: "response"` with `status` (`"completed"`, or
  `"incomplete"` with `incomplete_details: {"reason": "max_output_tokens"}` when
  truncated by budget, deadline, or context), `output` items, and `usage`
  (`input_tokens`, `input_tokens_details.cached_tokens`, `output_tokens`,
  `output_tokens_details.reasoning_tokens`, `total_tokens`). Errors use the
  standard OpenAI error envelope.

### Streamed responses

With `stream: true` the reply is OpenAI Responses SSE events, each with a
strictly monotonic `sequence_number` (`0`, `1`, `2`, …) and no trailing
`[DONE]`:

- `response.created` and `response.in_progress` open the stream immediately
  after admission, before a slot is held. While queued or quiet during a long
  prefill, `response.in_progress` repeats every `serve.sse_keepalive_secs` (set
  to `0` to disable), so clients such as Codex see parsed keep-alive traffic.
- Reasoning items emit `response.output_item.added`,
  `response.reasoning_text.delta`, `response.reasoning_text.done`, and
  `response.output_item.done` (with `encrypted_content` populated).
- Assistant text items emit `response.output_item.added`,
  `response.content_part.added`, `response.output_text.delta`,
  `response.output_text.done`, `response.content_part.done`, and
  `response.output_item.done`.
- Function calls emit `response.output_item.added`,
  `response.function_call_arguments.delta`,
  `response.function_call_arguments.done`, and `response.output_item.done`.
- Custom tool calls emit `response.output_item.added`
  (`type: "custom_tool_call"`), `response.custom_tool_call_input.delta`,
  `response.custom_tool_call_input.done`, and `response.output_item.done`.
- The stream ends with `response.completed` or `response.incomplete` carrying
  the complete `response` object (`output`, `usage`, `status`,
  `incomplete_details`, `store: false`), or `response.failed` when a slot wait
  or runtime generation fails after the stream has opened. Pre-stream admission
  refusals return standard HTTP JSON error responses.

## Messages (the Anthropic API)

`POST /v1/messages` takes a request in the shape of Anthropic's Messages API and
answers with a `message`, and `POST /v1/messages/count_tokens` answers
`{"input_tokens": N}` for the same request without generating. The models are
the ones the server hosts, and `model` is read as on the chat route: unknown, it
is the default model. With `stream: true` the reply is
[streamed](#streamed-messages).

```bash
curl -s localhost:8080/v1/messages -H 'content-type: application/json' \
  -d '{"model":"qwen3","max_tokens":64,"messages":[{"role":"user","content":"Hi"}]}'
```

The count is what the reply's `usage.input_tokens`, `cache_read_input_tokens`
and `cache_creation_input_tokens` add up to. A prompt over the context is
counted too, so that a client can shorten it. In the metrics a count is one
`result="ok"` request with no tokens or times.

### Request

| Field                      | What the server does with it                                                     |
| -------------------------- | -------------------------------------------------------------------------------- |
| `model`                    | picks a hosted model; unknown, `null` or absent is the default                   |
| `messages`                 | rendered through the model's chat template (below)                               |
| `system`                   | a string or `text` blocks, joined into one system message (below)                |
| `max_tokens`               | required on `/v1/messages`, `0` or more; the count does not read it              |
| `stop_sequences`           | as `stop`, but matched only outside reasoning (below)                            |
| `temperature`              | `0` to `2`, as on the chat route                                                 |
| `top_p`, `top_k`           | as on the chat route                                                             |
| `tools`                    | client tools: `name`, `input_schema`, `description`, `defer_loading` (below)     |
| `tool_choice`              | `auto`, `any`, `tool` or `none`, with `disable_parallel_tool_use`                |
| `thinking`                 | `enabled` and `adaptive` switch reasoning on, `disabled` and `between_tools` off |
| `output_config.effort`     | `low` to `max`, unless `thinking` switches reasoning off; see below              |
| `output_config.format`     | `json_schema`, as the chat route's `response_format`                             |
| `container`, `mcp_servers` | refused when they ask for something                                              |
| `stream`                   | `true` streams the reply ([below](#streamed-messages))                           |

`metadata.user_id` (and the `x-session-id` / `session_id` HTTP headers) acts as
a soft [session-affinity](#authentication-health-and-the-prefix-cache) hint for
KV slot selection; every other field is ignored, other `metadata` keys,
`cache_control`, `service_tier`, `context_management`, `thinking.budget_tokens`,
`thinking.display` and a tool's `strict` and `eager_input_streaming` among them,
as are the `anthropic-version` and `anthropic-beta` headers. A thinking budget
is a target and not a limit: `max_tokens` is the limit. A tool with a `type`
other than `custom` is one Anthropic defines or runs, and is refused.

A tool with `defer_loading: true` is left out of the tools the prompt declares,
so that declaring one, or finding it later, leaves the prompt's start and the
prefix cache of it as they were. It is loaded by a `tool_reference` naming it in
a `tool_result`, as a tool search of the client's answers. The first reference
to a tool is read where it stands as its definition from `tools`, those that
follow one another sharing one block:

```
<functions>
<function>{"description":"…","name":"…","parameters":{…}}</function>
</functions>
```

`</` in the JSON is written `<\/`, so that no string of a tool's closes these
tags. A later reference to the same tool is read as a note that it is defined
above. Notes follow the block of the references they stand with, never inside
it.

From then on the reply may call the tool: it counts for `auto` and `any`, a
`tool` choice may name it, and its arguments are typed by its schema. Before
that none of these offer it, and a `tool` choice naming it answers `400`. A
reference to a tool that `tools` does not declare is read as a note that the
tool is not available, where Anthropic answers `400`: a client resends the
reference in every later turn, also after it has dropped the tool. At least one
tool has to stay without `defer_loading`. The definition is text in a tool
result, so a template shows it as it shows any result, not in its own form for
tools. Anthropic's server-side tool search is not offered.

Reasoning follows [reasoning per request](#reasoning-per-request), except that
nothing the model cannot follow is refused: a client such as Claude Code sends
the same `thinking` and `output_config.effort` whatever the model. Left out
instead are:

- on a model that does not reason, an effort, and a `thinking` that asks for
  reasoning;
- a level the chat template refuses when probed: the reasoning stays on, without
  a level;
- what a free reply's prompt fails to render with, where the template raises or
  fails on the request's own messages and renders them without it: the level
  alone where that is enough, else all that was asked, and the prompt is as
  `sampling.think` has it;
- `disabled` or `between_tools` where the template reads the level and cannot be
  switched off: the prompt is as `sampling.think` has it.

The server logs a warning naming the model and the field the first time it
leaves a request's value out, and not again for that model and field. A value
that is no `thinking` type or effort level still answers `400`. The chat route
keeps its refusals.

A `text` block of a `system` array that is nothing but Claude Code's attribution
line (it starts with `x-anthropic-billing-header:`) is left out of the prompt
and the count: it differs between conversations and would stand first, so no
conversation could reuse another's cache. A `system` string is taken as written.

`stop_sequences` take at most four of at most 4096 bytes each, empty ones
dropped. One the model writes while it reasons, in the markers around the
reasoning included, does not end the reply, and nor does one in the whitespace
at the reply's start before its reasoning, or between its reasoning and its
answer, so that a blank line as a stop sequence ends the answer at its own first
blank line. Either stretch of whitespace is passed by only up to
`REASONING_WS_MAX_BYTES` (`infr-chat`). A longer one at the start is all taken
for the answer, where a stop sequence ends the reply even if reasoning was to
follow; after the reasoning, what is past that length is the answer's.

Content blocks:

- `text` in any turn; `thinking` in an assistant turn, which the template gets
  as its earlier reasoning (the `signature` is not read, and `redacted_thinking`
  is dropped).
- `tool_use` in an assistant turn and `tool_result` in a user turn. A result
  takes a string or `text`, `image`, `document`, `search_result` and
  `tool_reference` blocks. One with `is_error: true` or `status: "failed"` is
  prefixed with `Error: `; `status: "completed"` changes nothing, `running` and
  any other value answer `400`, and so does a `status` sent together with
  `is_error`. Results come first in their turn, and text after them is appended
  to the last one.
- An `image` in a user turn or a tool result becomes a note that the model
  cannot see it, so that a conversation holding one can go on.
- A `document` or `search_result` in a user turn or a tool result is read as
  text, between `<document>` or `<search_result>` tags. A document gives its
  `title` and `context`, where it has them, and the text of a `text` or
  `content` source, an image in the latter becoming the note above. One with any
  other source (a PDF, a URL, a file) keeps its `title` and `context`, and a
  note that this model cannot read it stands in place of its text. A search
  result gives its `title`, its `source` and the text of its `content`.
  `citations` are not read, and a reply cites nothing.
- A `tool_reference` in a tool result is read as the definition of the tool it
  names, or as a note (above). It needs a non-empty `tool_name`.
- Any other block answers `400` naming where it is.

Consecutive messages of one role are one turn, a new line between the text of
one and the next. The last message, system ones aside, has to be the user's:
this server does not continue a partial reply of the assistant's, and refuses a
conversation of system messages alone.

A message with `role: "system"` stays where it is or is folded into the turn
beside it, as
[System messages inside a conversation](#system-messages-inside-a-conversation)
says; one without text puts nothing in the prompt, and the request's `system` is
the first of the opening ones.

A system message takes two fields of its own, which answer `400` on any other
message:

- `clear_at`: with `next_user_message`, the message is in the prompt only while
  no user message follows it, one holding only tool results included. `never`
  and `null` keep it, and any other value answers `400`.
- `output_config.effort`: the effort from there on, over the request's own. It
  starts at a user turn with new input (more than tool results): the one right
  before the message, else the next one. It holds until a later one starts, and
  like the request's own does nothing where `thinking` switches reasoning off.
  Nothing else of `output_config` is taken there, and a turn-scoped message
  takes none.

### Reply

`content` holds `thinking`, `text` and `tool_use` blocks in the order the model
wrote them; reasoning comes back whether or not the request asked for it, so the
first block need not be `text`. A `thinking` block's `signature` is empty. A
tool call's `id` has nine letters and digits, with no `toolu_` prefix, since
Mistral's template takes no other shape.

`stop_reason` is `end_turn`, `max_tokens` (the budget, the request deadline, or
a [stop of the server](#stopping-the-server)), `stop_sequence` (with the matched
one in `stop_sequence`), `tool_use` or `model_context_window_exceeded`.

`usage.input_tokens` counts the prompt's tokens that were not read from the
cache, `cache_read_input_tokens` those that were, and
`cache_creation_input_tokens` is always `0`.
`output_tokens_details.thinking_tokens` is there when the reply has reasoning.

### Streamed messages

With `stream: true` the reply is Anthropic's events, each an SSE `event:` named
as the `type` in its data: `message_start`; then for each content block
`content_block_start`, `content_block_delta` (`text_delta`, `thinking_delta` or
`input_json_delta`) and `content_block_stop`; then `message_delta` and
`message_stop`. No `[DONE]` follows. A `thinking` block ends with a
`signature_delta`, empty like the signature, and a tool call's input arrives
whole in one `input_json_delta`. Joined, the events are the message the request
would get without `stream`.

`usage.input_tokens` in `message_start` is the whole prompt's count, what the
cache will turn out to hold of it included, or `0` from a backend that cannot
count before it generates; its other counts are `0`. `message_delta` carries
every count of the whole reply, and each replaces the one from the start.

The stream opens as soon as the request is admitted, before it has a slot, so
that a client does not give up on a queued request. A `ping` event is sent for
every `serve.sse_keepalive_secs` of quiet: in the queue, during a long prefill,
or in a pause of the reply. Set to `0`, none is sent. Pings keep a stream alive
only up to the client's own limit: Claude Code ends a stream that brings nothing
but pings after some minutes
([Streaming idle watchdogs](https://code.claude.com/docs/en/network-config#streaming-idle-watchdogs)),
and its `CLAUDE_STREAM_IDLE_TIMEOUT_MS` sets that timeout.

What refuses a request before that is an HTTP error, as without `stream`: a bad
field, a prompt that does not fit, the key, `Host` and body-limit checks, a
preparation that fails, and a deadline passing while the request waits to be
prepared. After it, a fault is an `error` event with the body below, which ends
the stream: a deadline that passed during the preparation or passes while the
request waits for a slot, a failure of the engine, an overflow of the context
found only while generating, or a [stop of the server](#stopping-the-server)
before the first token. A deadline passing during the generation, and any other
stop, is no fault: the reply ends with `max_tokens`.

### Errors

Every failure on these two paths, the key, `Host` and body-limit ones included,
has Anthropic's shape, without a `request_id`:

```json
{
  "type": "error",
  "error": { "type": "invalid_request_error", "message": "…" }
}
```

| Status       | `error.type`            |
| ------------ | ----------------------- |
| `400`, `415` | `invalid_request_error` |
| `401`        | `authentication_error`  |
| `403`        | `permission_error`      |
| `413`        | `request_too_large`     |
| `500`        | `api_error`             |
| `503`        | `overloaded_error`      |
| `504`        | `timeout_error`         |

A prompt that does not fit answers `400` with a message starting
`prompt is too long:` and the two token counts. A wrong method is a bare `405`,
as on every route.

## Launching a coding harness

`infr launch <harness> <model>` starts the server on a free loopback port and
opens a coding harness already pointed at it (`claude`, `codex`, `hrdr`,
`opencode`, `aider`, `goose`, `qwen`, `openhands`, `hermes`, `pi`, `omp`,
`crush`, `vibe`, or `exec`):

```bash
infr launch claude <model> --ctx 32768
infr launch codex <model> --ctx 32768
infr launch hrdr <model> --ctx 32768
infr launch opencode <model> --ctx 32768
infr launch aider <model> --ctx 32768
infr launch goose <model> --ctx 32768
infr launch qwen <model> --ctx 32768
infr launch openhands <model> --ctx 32768
infr launch hermes <model> --ctx 32768
infr launch pi <model> --ctx 32768
infr launch omp <model> --ctx 32768
infr launch crush <model> --ctx 32768
infr launch vibe <model> --ctx 32768
infr launch exec <model> --ctx 32768 -- my-agent --flag
```

- It takes `infr serve`'s flags (`--ctx`, `--dev`, `--temp`, …) and passes
  anything after `--` to the harness; `--bin <PATH>` (or `INFR_LAUNCH_BIN`)
  picks the executable (defaulting to the selected harness on `PATH`, or the
  first argument after `--` for `exec`).
- The port is ephemeral unless `--port` names one.
- While the harness owns the terminal, the server's logs and progress bars are
  not drawn on it; a model that loads on the first request loads silently.
- It serves two slots by default (`--slots N`; `--parallel`, `--np` and `-n` are
  the same flag), so a side request or delegated subagent does not evict the
  conversation's cache. `--slots 1` is honoured and warns.
- When the child process exits the server stops, draining any request first, and
  the command exits with the child's status.
- An embedding-only model is refused before the port is bound, since a harness
  could get no reply from it. `exec` takes one, for a client of
  [`/v1/embeddings`](#v1embeddings).

### Using Claude Code

[Claude Code](https://code.claude.com) can work on a model `infr serve` hosts,
through the [Messages API](#messages-the-anthropic-api). Anthropic does not
support running it on other models.

`infr launch claude <model>` sets `ANTHROPIC_BASE_URL` to the bound address,
`ANTHROPIC_API_KEY` to the first `serve.api_keys` entry (or a placeholder the
server ignores when none is set), `ANTHROPIC_MODEL` and
`ANTHROPIC_DEFAULT_HAIKU_MODEL` to the served model,
`CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the context of one slot,
`CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096` and
`CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`.

To run the server yourself instead, start `infr serve <model> --ctx 32768` and,
in the shell that starts Claude Code, set the same variables:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=unused            # the server's key, where it has one
export ANTHROPIC_MODEL=<model>             # the served model
export ANTHROPIC_DEFAULT_HAIKU_MODEL=<model>
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 # the context of one slot
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096   # the room kept for a reply (below)
claude
```

- The model's name must not start with `claude-`.
- Claude Code assumes 1M tokens of context for a model it does not know, so tell
  it what a slot has.
- Its first request is about 13,000 tokens of system prompt and tools, more with
  MCP servers or a `CLAUDE.md`.
- Claude Code summarises the conversation once a prompt reaches the context
  minus its output limit (counted as 20,000 at most) minus about 3,000 tokens.
  The default limit counts as the full 20,000, which at 32,768 leaves less than
  the first request needs; 4,096 leaves about 12,000 tokens of work between
  summaries.
- The output limit is also the hard end of a reply, reasoning and a long file
  write included, so 4,096 can cut one short. Where the model and the memory
  allow it, raise `--ctx` and `CLAUDE_CODE_MAX_CONTEXT_TOKENS` together, to
  65,536 or more: that leaves room to raise the output limit for cut replies,
  and is the better answer to "Autocompact is thrashing" than lowering it.
- A token count for `--ctx` is per slot; only the default and a percentage are
  divided between the `-n` slots. `-n 2` helps, at twice the cache memory (the
  slots share the weights): with one slot, a side request takes it and the
  conversation's cache is lost.
- On a GPU, later turns mostly read only what is new, from the prefix cache. A
  new question can make the chat template drop earlier reasoning, which is then
  read again from there, and another request can take the slot.
- Use a GPU. On the CPU later turns also read only what is new, but the first
  request, and any turn that cannot reuse its slot, took minutes with a 0.6B
  model. Claude Code ends a stream that brings only pings after some minutes;
  `CLAUDE_STREAM_IDLE_TIMEOUT_MS` raises that.
- The model has to be able to do the job. Qwen3-8B at `Q4_K_M`, on an RX 9060
  XT, read, found and fixed a small bug; Qwen3.5-0.8B is answered but is too
  small for it.
- Tool search works: a deferred tool stays out of the prompt until Claude Code's
  search finds it, and finding it does not change what stood before.

`python3 -I scripts/claude-code-check.py <model>` repeats the check on Linux,
macOS or Windows: the installed `claude`, with none of your login or settings,
fixes a planted bug through `infr serve` (`--help` lists the options, and
`INFR_DEV` picks the device). It exits with 0 when it passed, 1 when it failed,
saying whether the server, the client or the model did, and 77 when `claude` is
not installed. CI does not run it.

- Pull the model first: the limit on the server's start includes a download.
- An organisation's managed Claude Code settings still apply.
- A small model fails now and then: run it again before blaming anything.
- A machine without a GPU can run into the client's time limit.

### Using hrdr

`infr launch hrdr <model>` points `hrdr` at `http://127.0.0.1:<port>/v1` through
a temporary `XDG_CONFIG_HOME` overlay carrying `[providers.local]` (preserving
your existing `config.toml` settings and sibling files such as `auth.json` and
themes, because `hrdr` resolves endpoints strictly from `[providers.<name>]`).
The overlay also sets `hrdr`'s top-level `max_tokens` from the launch
reservation, capped by the slot context and `serve.max_reply_tokens`, unless
your own `config.toml` already sets one, so a long reasoning reply is not cut at
the server's default reply budget. It sets `HRDR_MODEL=local://<model>`, passes
`--model local://<model>` unless your trailing arguments after `--` already pass
`--model`, and sets `HRDR_API_KEY` when `serve.api_keys` is configured.

### Using opencode

`infr launch opencode <model>` sets `OPENCODE_CONFIG_CONTENT` with an `infr`
`@ai-sdk/openai-compatible` provider pointed at `http://127.0.0.1:<port>/v1`,
carries `limit.context` from the slot context (with a matching `limit.output`),
and passes `-m infr/<model>` unless your trailing arguments after `--` already
pass `-m` or `--model`.

### Using Codex

[Codex](https://github.com/openai/codex) speaks the
[Responses API](#responses-the-openai-responses-api) (`wire_api = "responses"`).

`infr launch codex <model>` passes `-c` overrides to Codex without mutating
`~/.codex/config.toml`: it defines the `infr` provider pointed at
`http://127.0.0.1:<port>/v1` (`wire_api = "responses"`,
`env_key = "OPENAI_API_KEY"`), sets `model` to the served model (unless your
trailing arguments after `--` already pass `-m` or `--model`), sets
`model_context_window` to the slot context, and exports `OPENAI_API_KEY` from
the first `serve.api_keys` entry (or `"unused"` when unset).

To run the server yourself instead, start `infr serve <model> --ctx 32768` (pass
`-n 2` or more when running background tasks alongside the main session so they
do not evict the slot's prefix cache), and configure a local provider in
`~/.codex/config.toml`:

```toml
model_provider = "infr"
model = "<model>"

[model_providers.infr]
name = "infr"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
```

- When `serve.api_keys` is set, add `env_key = "OPENAI_API_KEY"` under
  `[model_providers.infr]` and export the key in your shell.
- `infr` encodes assistant reasoning into `encrypted_content` on `reasoning`
  output items so Codex's stateless `store = false` replay preserves thinking
  across tool-call turns.
- Hosted tools Codex may include (such as `web_search`) are dropped with a
  warning unless forced by `tool_choice`; custom tools (`type: "custom"`),
  including freeform `apply_patch` with `lark` or `regex` grammars, are
  supported on `/v1/responses`.
- On slow CPUs or long prefills, raise `stream_idle_timeout_ms` on the provider
  if `serve.sse_keepalive_secs` is disabled (`0`).

### Other harnesses (`aider`, `goose`, `qwen`, `openhands`, `hermes`, `pi`, `omp`, `crush`, `vibe`)

All remaining presets point the harness at the embedded OpenAI-compatible
`/v1/chat/completions` endpoint, exporting the first configured `serve.api_keys`
entry (or `"unused"` when unset):

| Harness     | Configuration & arguments                                                                                                                                                                                                                                           |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `aider`     | Exports `OPENAI_API_BASE`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`; passes `--model openai/<model>` unless `--model` is already in trailing args                                                                                                                        |
| `goose`     | Exports `GOOSE_PROVIDER=openai`, `OPENAI_HOST=http://127.0.0.1:<port>`, `OPENAI_BASE_PATH=v1/chat/completions`, `OPENAI_API_KEY`, `GOOSE_MODEL=<model>`                                                                                                             |
| `qwen`      | Exports `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL=<model>`, `QWEN_MODEL=<model>`                                                                                                                                                                           |
| `openhands` | Exports `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL=openai/<model>`; passes `--override-with-envs`                                                                                                                                                                    |
| `hermes`    | Writes `config.yaml` (`model.provider: custom`, `default`, `base_url`) under a temporary `HERMES_HOME`, exports `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, and passes `--model <model>`                                                                   |
| `pi`        | Writes `models.json` under a temporary `PI_CODING_AGENT_DIR` with provider `infr` (`api: "openai-completions"`, `input: ["text"]`, slot `contextWindow`), exports `INFR_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and passes `--provider infr --model <model>` |
| `omp`       | Writes `agent/models.yml` under a temporary `PI_CONFIG_DIR` (`PI_CODING_AGENT_DIR=<temp>/agent`), exports `INFR_API_KEY`, `OPENAI_*`, `CUSTOM_OPENAI_*`, and passes `--model infr/<model>`                                                                          |
| `crush`     | Writes `crush/crush.json` under a temporary `XDG_CONFIG_HOME` with `options.disable_provider_auto_update` / `disable_metrics` and `providers.infr` (`type: "openai-compat"`, slot `context_window` and `default_max_tokens`), exports `INFR_API_KEY` and `OPENAI_*` |
| `vibe`      | Writes `config.toml` under a temporary `VIBE_HOME` with `active_model`, `[[providers]]` (`name = "infr"`, `api_style = "openai"`, `backend = "GENERIC"`), and `[[models]]`, exports `INFR_API_KEY` and `OPENAI_*`                                                   |

All temporary config directories are removed automatically when the child exits.

### Generic command (`exec`)

`infr launch exec <model> -- <cmd> [args...]` (or
`infr launch exec <model> --bin <cmd> -- [args...]`) runs any custom binary or
script against the embedded server without writing temporary config files. It
fails before loading the model if neither `--bin` nor a command after `--` is
given, and exports:

- OpenAI: `OPENAI_BASE_URL`, `OPENAI_API_BASE`, `OPENAI_API_KEY`, `OPENAI_MODEL`
- Anthropic: `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_API_KEY`,
  `ANTHROPIC_MODEL`
- `infr`: `INFR_BASE_URL` (`http://127.0.0.1:<port>`), `INFR_MODEL`

## Unix socket

On Linux and macOS, `--addr unix:/absolute/path` makes `infr serve` and
`infr multi` listen on a Unix-domain socket in place of a TCP port:

```bash
infr serve YOUR_MODEL_ID --addr "unix:$XDG_RUNTIME_DIR/infr.sock"
curl --unix-socket "$XDG_RUNTIME_DIR/infr.sock" http://localhost/v1/models
```

The socket is made after the models are loaded, mode `0600`, so only your user
can connect; nobody can before the mode is set. Its directory must exist, and on
macOS one that others can write to needs the sticky bit, as `/tmp` has. A socket
left by a crash is replaced. The start fails, before any model is loaded, where
its directory cannot be written, where a server answers on the path, where the
path is anything but a socket, or a socket of another user's, and on a path
longer than a socket address takes (about 100 bytes). The file is removed when
the server stops, by a signal or at its idle time, unless another file has taken
its place. An empty `<path>.lock` beside it, which keeps two servers from
starting over each other, stays. Put the socket in a directory of your own.
Keyless, it follows the loopback `Host` policy
([systemd.md](systemd.md#listen-on-a-unix-socket)). Windows has no `unix:`
address.

## Authentication, `/health` and the prefix cache

`infr serve` and `infr multi` listen on `127.0.0.1:8080` unless `--addr` says
otherwise. On a non-loopback address (`0.0.0.0`, `[::]`, a LAN address) they
start only with an API key or a `serve.allowed_hosts` list, and refuse before
loading a model when neither is set. The list holds the names and addresses
clients put in `Host`, an IPv6 address in brackets (`[fd00::10]`), and `["*"]`
accepts every one (see [Configuration](config.md)). The list checks the name a
client sends; only an API key limits who may use the server.

Set `serve.api_keys` (`INFR_API_KEYS`, comma-separated) to require any one of
the listed keys on every route but `/health`, sent as
`Authorization: Bearer <key>` or as `x-api-key: <key>`; where a request carries
both, either one signs in. Every route takes both, since Anthropic's clients
list models too. Unset or empty means no auth. `/health` has an empty body and
needs no key: it answers `200`, or `503` once a Vulkan backend has been poisoned
(a GPU wait timed out or the device was lost), which leaves every request on it
failing until the process restarts. One poisoned model fails the probe for the
whole process, since a restart is the only remedy.

With more than one key configured the KV prefix cache is kept apart per key: a
request reuses only what its own key cached, so
`usage.prompt_tokens_details.cached_tokens` and the time to the first token say
nothing about another client's prompts. Diffusion-gemma and Metal speculative
decoding keep one cache and clear it when the key changes. With one key or none
every request shares one cache. `serve.prefix_cache_per_key`
(`INFR_SERVE_PREFIX_CACHE_PER_KEY`) (no CLI flag, as for every `serve.*` key;
`--set` works) overrides this either way: `false` shares across keys, for keys
that trust each other, and `true` with no key is refused at startup. See
[Configuration](config.md).

With `--parallel` slots, requests can also carry a soft session-affinity hint
via `prompt_cache_key` (on `/v1/chat/completions` and `/v1/responses`),
`metadata.user_id` (on `/v1/messages`), or the `x-session-id` / `session_id`
HTTP headers (body fields take precedence over headers; empty strings are
ignored). Unlike per-key tenant isolation, session affinity does not isolate
prefix caches or reset KV state between sessions: every slot in the same tenant
still shares prefix matching and cross-slot KV seeding. Instead, slot selection
breaks longest-prefix ties in favor of a slot already carrying the same session,
and when recycling a slot without a matching prefix prefers empty slots, then
slots from the same session, then unowned slots, and finally the oldest owned
slot, so unkeyed or side requests do not evict an active session's warm prefix
slot when another slot is free.

## Stopping the server

After SIGINT or SIGTERM, `infr serve` and `infr multi` accept no new connection.
A reply being generated stops at its next token, or on Vulkan inside the forward
that was computing it, and is sent with what it has, with
`finish_reason: "length"` (`stop_reason: "max_tokens"` on the
[Messages route](#messages-the-anthropic-api)).

A request that has no token yet is answered `503` `server_error`
(`overloaded_error` on the Messages route) with `server shutting down`, as an
error frame where its stream has started. That includes one waiting for a slot,
which is not refused at once: it gets a slot as they free up and ends by the
same rule. diffusion-gemma's tokens come a block at a time.

A device or backend that fails while the server stops is still a
[server error](#server-errors).

Once no request is being prepared or generated, each connection that is left has
a limit, counted from the later of that moment and the last byte it accepted:

- 3 seconds for one with nothing left to write, such as an idle connection or a
  request still arriving. A request that arrives within them is answered;
- 30 seconds for one whose reply its client is behind on. The reply is cut off
  if no byte of it is accepted for that long. A full send buffer accepts nothing
  until the client has read a good part of it, so a slow enough client can be
  cut off while still reading. On Windows a reply that isn't streamed is handed
  to the system at once, so this limit doesn't apply to it there: the server
  doesn't wait for the client, and the system still delivers the reply after the
  server has closed the connection.

The connections are closed, and the process ends, once every one of them has
reached its limit. A second signal ends the process at once.

## Server errors

A failure of the server's own is a `500` `server_error` (`api_error` on the
[Messages routes](#messages-the-anthropic-api)) whose message is fixed and ends
in a request id:
`internal server error; the server log has the detail under request id 17`. A
stream that has started sends the same body as its error frame. The id is the
`req` field of the request's log lines, which hold what went wrong. A request's
own mistake is answered with a `4xx` that explains it.

## Cancellation, errors and slot reuse

Recorded 2026-12-07, by a read-only review of the server's request handling:

**What held up (traced by reading):** on an error, a cancel or a panic, the
server's slot permit and the engine's KV slot (`SlotGuard::drop` in
`infr-llama`'s `parallel.rs`) both come back. A cancelled, failed or panicked
turn cannot leak KV into the next request: `generate_dense_backend_bound` cuts
the slot's token record back to the reused prefix before any GPU work, recurrent
state that cannot be rewound is restored from the delta snapshot or zeroed, and
the SWA ring is checked through `written_end`. Sampler, stop matcher,
`ChatStream`, grammar `Constraint` and the abort latch are per-call locals. A
schema `mskr` cannot compile comes back as `GrammarRejected`, a `400`, and
compiles iteratively under bounded limits, so it is refused cleanly rather than
crashing the process.

## Rate limiting

Decided 2026-08-01, when the per-request deadline landed:

The per-request wall-clock deadline landed (`serve.request_timeout_secs`), which
bounds how long one request can hold a `--parallel` slot. Rate limiting —
bounding how many requests one client may make — deliberately did not.

**Reasoning:** every operator exposing this to a network already has a reverse
proxy, and that is where connection limits, per-IP quotas and burst control
belong. Reimplementing them in a single-binary inference server means owning a
worse version of solved infrastructure.

**Revisit if:** someone wants to expose `infr serve` directly to untrusted
traffic with no proxy in front. That is a different product decision, not a
missing feature.
