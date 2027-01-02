# Configuring infr

infr has one configuration value, resolved once at startup from four layers and
then passed explicitly to the backends and sessions. Every knob is a typed field
on `infr_core::config::Config`; nothing reads the environment behind your back.

A commented starting point lives at [`infr.example.toml`](../infr.example.toml).

## Precedence

Four layers. **Later wins**, and a layer only overrides a field it actually
specifies — leaving `temp` out of your config file does not reset it to the
default, it just leaves the question to the layers below.

| Layer                  | Source                                 | Notes                                                |
| ---------------------- | -------------------------------------- | ---------------------------------------------------- |
| 1. Defaults (lowest)   | `impl Default for Config`              | The shipped behaviour.                               |
| 2. Config file         | TOML (see below)                       | Absent file = no-op. Malformed file = error.         |
| 3. Environment         | `INFR_*`                               | An unknown name is warned about.                     |
| 4. CLI flags (highest) | `--dev`, `--ctx`, `--temp`, …, `--set` | A dedicated flag beats a `--set` for the same field. |

One consequence worth knowing:

- **A flag beats an inherited environment variable**, because the CLI layer sits
  above the env layer. `INFR_CTX=32k infr run … --ctx 8192` runs at 8192.

## The config file

### Lookup

The **first existing** file wins. There is no merging across files.

1. `--config <PATH>` — and it is an **error** if that path does not exist.
2. `./infr.toml`
3. `$XDG_CONFIG_HOME/infr/config.toml`, else `~/.config/infr/config.toml`

Finding no file at all is a no-op, never an error.

### Format

TOML. The section path is the struct path, so a key's full name is exactly what
`--set` takes: `[kernels.vulkan] mmv = false` is
`--set kernels.vulkan.mmv=false`.

The file speaks the **positive** field names. A feature that is on by default is
turned off with `false` here, and with `0` in its variable:

```toml
[device]
dev = "Vulkan1"      # same grammar as --dev / INFR_DEV
ctx = "32k"          # the shared size grammar: 8192 / 256k / 50%

[kv]
type_k = "q8_0"
type_v = "q8_0"

[paging]
cache = "8g"         # force the paged expert cache with an 8 GiB budget

[kernels.vulkan]
mmv = false    # as INFR_MMV=0 does

[multi]
pipeline = [0, 1]    # or ["Vulkan0", "Vulkan1"]

[serve]
max_reply_tokens = 8192
stats_interval_secs = 10  # throughput line every 10 s; 0 turns it off
```

Value grammars: booleans accept `true`/`false` (and `1`/`0`, `yes`/`no`,
`on`/`off` from `--set`); sizes take the shared `8192` / `256k` / `50%` grammar;
device lists take an array of indices or `VulkanN` strings; an `Option` field is
cleared with `""` or `"none"`.

A list in the file is best written as an array, whose elements are each read as
written: trimmed, empty ones dropped, a comma part of its element and `"none"` a
value like any other. A bare string in the file, the environment and `--set`
have one string for the whole list, so there the comma separates the items. This
concerns `serve.api_keys`, `serve.allowed_hosts`,
`kernels.vulkan.tuning.disable`, `kernels.vulkan.tune` (where a key inside it
takes one value) and the `multi` device lists.

### Unknown keys warn; wrong types fail

An unrecognized key — or a whole unrecognized section — is **warned about on
stderr and ignored**, with a did-you-mean:

```
[infr] config: unknown key `bogus` (ignored)
[infr] config: unknown key `kernels.vulkan.fues_add` (ignored) — did you mean `kernels.vulkan.fuse_add`?
```

That is deliberate: a config file written for a newer infr must not hard-fail on
an older binary, and removing a knob must not break everyone who has it in their
file. Typo protection comes from the warning line.

A **known** key given a value that does not parse into its type is a hard error:

```
Error: config `device.ctx`: expected a size/count like 8192, 256k or 50% (got "banana")
```

So is a section written as anything but a table (`serve = 5`, `[[serve]]`).

The environment is as strict: an `INFR_*` number, size or MiB count that does
not parse is a hard error at startup, on every subcommand, naming the variable
and the value (`INFR_CTX=banana`, or `INFR_REQUEST_TIMEOUT_SECS=30s` where a
plain number is expected). It never falls back to the default, so a typo in a
limit cannot leave the server without one. Where `0` means nothing, it is
refused too: `INFR_UBATCH_PARALLEL`, `INFR_KV_SLOTS`,
`INFR_SERVE_MAX_REPLY_TOKENS`, `INFR_SERVE_MAX_BODY_BYTES`, and a
`INFR_BDA_CHUNK_*` below 2. `INFR_UBATCH=0` stays accepted as "pinned, no usable
height", as `--ubatch 0` is. The device lists, `INFR_GPU_WAIT_TIMEOUT_MS`,
`INFR_MAX_VRAM`, `INFR_CPU_MAX_TIER` and `INFR_TUNE` (see
[Vulkan kernel tuning](kernel-tuning.md)) are strict the same way. A
free-string, path or KV dtype value is read as given.

A set `INFR_*` variable that infr does not know, a misspelt or removed one, is
named in a warning at startup and otherwise ignored.

### Boolean variables

Every boolean variable reads one grammar, ASCII case ignored. Unset leaves the
setting to the config file or its default. An empty value, `0`, `false`, `off`
or `no` turns it off; `1`, `true`, `on` or `yes` turns it on; any other value is
refused, naming the variable.

### Diagnostics announce themselves

If the **file** moves a `prof.*` or `debug.*` knob off its default, infr prints
one line at startup naming the file, the fields and their values:

```
[infr] config: /home/you/.config/infr/config.toml changed diagnostics: prof.ops = true
```

So "why is my server printing timings" is answerable from the command line, even
when the cause is a global config file you forgot about.

## `--set`

Most knobs have no dedicated flag. `--set <config.path>=<value>` reaches all of
them, using the same path grammar as the TOML file:

```bash
infr bench "$M" -p 512 -n 0 --set kernels.vulkan.tune.attn_flash.splits=2
infr run "$M" "hi" --set kv.type_k=q8_0 --set kv.type_v=q8_0
```

- The path is the **config path**, never the `INFR_*` name. They are not 1:1:
  `INFR_SERVE_STATS_SECS` is `serve.stats_interval_secs`.
- An **unknown** path is a hard error with a did-you-mean (unlike the file layer
  — you typed it for this run, so silently ignoring it would give you a wrong
  answer with no second chance to notice):
  ```
  Error: unknown config path `kernels.vulkan.fues_add` — did you mean `kernels.vulkan.fuse_add`?
  ```
- The **same path twice** is an error, not a silent last-wins:
  ```
  Error: `--set kv.slots=` given more than once
  ```
- `--set` is **additive** to the dedicated flags, and loses to them. Passing
  both prints a warning naming the field:
  ```
  $ infr run "$M" "hi" --ctx 4096 --set device.ctx=8192
  [infr] config: `--set device.ctx=8192` ignored — the dedicated flag for `device.ctx` wins
  ```

### The dedicated flags

`--config` and `--set` are global. The rest are on `run` / `serve` / `launch`
(device and rope flags also on `bench`); `infr <cmd> --help` is the authority.

| Flag                     | Config path          | Env                       |
| ------------------------ | -------------------- | ------------------------- |
| `--dev`                  | `device.dev`         | `INFR_DEV`                |
| `--ctx`                  | `device.ctx`         | `INFR_CTX`                |
| `-u` / `--ubatch`        | `device.ubatch`      | `INFR_UBATCH`             |
| `-t` / `--threads`       | `device.threads`     | —                         |
| `--temp`                 | `sampling.temp`      | `INFR_TEMP`               |
| `--top-k`                | `sampling.top_k`     | `INFR_TOP_K`              |
| `--top-p`                | `sampling.top_p`     | `INFR_TOP_P`              |
| `--min-p`                | `sampling.min_p`     | `INFR_MIN_P`              |
| `--seed`                 | `sampling.seed`      | `INFR_SEED`               |
| `--max-new`              | `sampling.max_new`   | `INFR_MAX_NEW`            |
| `--no-think` / `--think` | `sampling.think`     | `INFR_THINK`              |
| `--chat-template-file`   | `chat.template_file` | `INFR_CHAT_TEMPLATE_FILE` |
| `--draft`                | `spec.draft`         | `INFR_SPEC_DRAFT`         |
| `--spec-k`               | `spec.k`             | `INFR_SPEC_K`             |
| `--spec-ngram`           | `spec.ngram`         | `INFR_SPEC_NGRAM`         |
| `--rope-scaling`         | `rope.scaling`       | `INFR_ROPE_SCALING`       |
| `--rope-scale`           | `rope.scale`         | `INFR_ROPE_SCALE`         |
| `--yarn-orig-ctx`        | `rope.yarn_orig_ctx` | `INFR_ROPE_YARN_ORIG_CTX` |

`device.threads` has no `INFR_*` twin — `infr-cli` configures rayon's global
thread pool directly (leaving an inherited `RAYON_NUM_THREADS` alone when
`device.threads` is unset).

## What is tunable

The authority is
[`crates/infr-core/src/config/manifest.rs`](../crates/infr-core/src/config/manifest.rs):
every `INFR_*` key, the config path it lands on, and its value grammar, in one
table that the tests check against the tree. `Config::all_paths()` is the full
path list. What follows is the shape plus the knobs people actually reach for.

**`[device]`** — which GPU (`dev`), how much context (`ctx`), the prefill
micro-batch (`ubatch`, `ubatch_parallel`), CPU `threads`, and
`gpu_wait_timeout_ms` (below). The subgroup width is the `device.sg_pref` tuning
parameter, `gemv_sg.width` for the dense subgroup GEMV, and the submit
splitter's starting cap and kill switch live under `submit.initial_dispatches`
(see [Vulkan kernel tuning](kernel-tuning.md)).

`device.ubatch` is the ceiling, not always the height: a MoE model whose routed
experts no batched expert GEMM serves — the packed int8 arm off or unavailable
and the batched fp32 K-quant arm not covering its banks either — runs its
prefill chunks on the small-m expert path, and the seam holds that model's chunk
at the height that path was measured at regardless of the requested value. A
device whose experts take the batched fp32 K-quant arm keeps the chunk it asked
for, with or without an accelerated int8 dot (see
[MoE kernels](kernel-tuning/moe.md#expert-routing-path-and-small-batch-threshold)).

**`device.gpu_wait_timeout_ms`** (`INFR_GPU_WAIT_TIMEOUT_MS`, default 120000) is
the longest the Vulkan backend waits for one piece of submitted GPU work. A wait
that runs past it, or meets a lost device, is an error naming the submit it
waited on (its dispatch count and first and last kernel), how long it waited,
the fence's state and, on a lost device that offers `VK_EXT_device_fault`, the
driver's fault report. The backend is then unusable: every later call returns
the same error without touching the device, and teardown leaks rather than frees
what the GPU may still be using. `infr run` prints it and exits non-zero;
`infr serve` answers that request and every later one on that model with a `500`
and logs the same error for each, so restart the server. `0` waits forever (for
debugging). Any other value below 5000 is refused when the backend is created:
that floor is a guard against a typo (a value meant in seconds), NOT a safe
setting, since legitimate waits far longer than 5 s have been measured. One wait
can cover several pipelined forward segments, so heavy chunks on a slow device
make long waits. Measured with a temporary log (not in the tree) of every
successful wait:

| Device               | Workload                                                               | Longest wait         |
| -------------------- | ---------------------------------------------------------------------- | -------------------- |
| Ryzen integrated GPU | `infr bench` SmolLM3-3B Q4_K_M `-p 2048 -u 2048`, 2 runs               | 12.6 s (next 10.5 s) |
| Ryzen integrated GPU | the full GPU gate (light workloads), 1 run                             | 2.75 s               |
| RX 7900 XTX          | `infr bench` SmolLM3-3B Q4_K_M `-p 2048 -u 2048`, 2 runs               | 0.35 s               |
| RX 7900 XTX          | the gate's paged tests (`test(paged)`, 44 tests, paged MoE among them) | under 0.2 s          |
| RX 7900 XTX          | the full GPU gate, 1 run                                               | under 0.1 s          |

The integrated GPU's 12.6 s (2026-11-19) leaves the 120 s default about 9.5
times headroom; a larger model or chunk on that GPU waits longer in proportion,
so raise the bound for such runs rather than lower it (a bound too low fails
work that would complete; one too high only delays the error of a rare hang).
The gate figures are from 2026-11-18. Before this bound a submit whose work the
GPU dropped hung the process forever with one core spinning
(`docs/internals/dispatch.md`, section 0c). What the backend can and cannot
detect about dropped work is in
[`bounded-gpu-waits-unverified`](backlog/bounded-gpu-waits-unverified.md).

**`[sampling]`** — `temp` (0 = greedy), `top_k`, `top_p`, `min_p` (`INFR_MIN_P`,
default `0.0`), `repeat_penalty` (`INFR_REPEAT_PENALTY`, default `1.0`),
`repeat_last_n` (`INFR_REPEAT_LAST_N`, default `64`, `0` disables
`repeat_penalty`), `frequency_penalty` (`INFR_FREQUENCY_PENALTY`, default
`0.0`), `presence_penalty` (`INFR_PRESENCE_PENALTY`, default `0.0`), `seed`,
`max_new`, `ignore_eos`, `think` (whether the model reasons; a chat request can
[say otherwise](server.md#reasoning-per-request)). **Provenance matters here**:
`infr run` / `infr serve` fill `temp` / `top_k` / `top_p` / `min_p` /
`repeat_penalty` / `repeat_last_n` / `max_new` from the model's own recommended
sampling (an arch-family table, then any `generation_config.json` beside the
model, then the GGUF's own `general.sampling.*` keys — `temp`, `top_k`, `top_p`,
`min_p`, `penalty_repeat`, `penalty_last_n` — the last one winning) only for
knobs that **no layer specified**. Putting `temp` in your config file pins it
and suppresses that fallback. The `Config` defaults, which library callers get,
are greedy: `temp = 0.0`, `top_k = 20`, `top_p = 0.95`, `min_p = 0.0`,
`repeat_penalty = 1.0`, `repeat_last_n = 64`, `frequency_penalty = 0.0`,
`presence_penalty = 0.0`, `max_new = 2048`. On `serve` these are the server
defaults — a per-request OpenAI `temperature`/`top_p`/`min_p`/penalty field
still overrides them. Accepted ranges, checked after all layers are merged
(file, `INFR_*`, flags and `--set`) and the same as the server's request check:
`temp` 0 to 2, `top_p` 0 to 1, `min_p` 0 to 1, `frequency_penalty` and
`presence_penalty` -2 to 2, `repeat_penalty` finite and > 0 with finite
reciprocal, `repeat_last_n` 0 to `2147483647`. A `NaN`, an infinity or a value
outside the range is a startup error naming the key:
``config `sampling.temp`: must be between 0 and 2, got NaN``. Where no layer
names `max_new`, `infr run` allows a reply 1024 tokens on diffusion-gemma and
256 on the other text-diffusion models. `infr run` reports on stderr a reply the
model had not ended when it reached the limit, naming `--max-new`, and one the
context cut.

**`[kv]`** — cache element format (`type_k` / `type_v`), prefix-cache `slots`,
the sliding-window `ring`, and the host-overflow trio (`overflow`,
`overflow_vram_mib`, `overflow_reserve_mib`) that spills KV to system RAM when
VRAM runs out. `overflow` is on by default (`INFR_KV_OVERFLOW`: unset is on, `0`
or an empty value is off). The KV precision is never lowered on its own, so a
window the cache format does not fit beside the weights is spilled or refused,
and a q8_0 cache is only what `type_k` / `type_v` name. Under `overflow` an
explicit context the cache does not fit keeps its window with the part of the
cache that does not fit in system RAM (decode reads that part over PCIe, which
is slower; the startup warning says so), and an auto-sized one is clamped first
and spills only at the 1024-token minimum, and when that spill fails its room or
host check the context is refitted with the experts paged or the layers
streamed; a window that fits is sized exactly as without the flag. Turn it off
(`overflow = false`, `INFR_KV_OVERFLOW=0`) to have such a context refused
instead, the refusal naming a smaller `--ctx`, an explicit q8_0 cache and
`INFR_DEV=cpu`. A spilled cache leaves free the device memory the rest of the
run is priced to need, plus one more cache buffer (the placement's granularity)
and `overflow_reserve_mib` (unset: nothing extra), and runs at the shortest
prefill chunk unless `INFR_UBATCH` pins one. `overflow_vram_mib` caps the
cache's device memory, to force a spill on a model that fits. `overflow` does
nothing, so its default changes nothing, on a unified-memory GPU, which counts
system RAM in the same budget, nor on a driver without `VK_EXT_memory_budget`,
where the free memory measured after the load does not see what infr has
allocated (on a discrete GPU without `VK_EXT_memory_budget`, startup logs a
one-line warning that the flag has no effect and why, when `kv.overflow` was set
in the file, `INFR_KV_OVERFLOW` or `--set`; the default says nothing).

**`[paging]`** — the MoE expert cache and dense layer streaming: `cache` sizes
the paged VRAM budget (and forces paging even when the weights would have fit),
`ring` overrides the upload staging ring, `dram` (`INFR_DRAM_CACHE`) sizes the
host weight tier beneath it (unset: automatic, from what the host can spare
after a KV cache `kv.overflow` spilled to system RAM; `0`: off; a size: kept as
given, and a spilled cache that does not fit beside it is refused at load),
`stats` prints per-pool hit/miss/eviction counts, and `trace`
(`INFR_PAGER_TRACE`, a file path) records every pool's pager calls to that file,
one file for the whole run, in the format `infr_core::pager::trace` documents. A
trace replays to exactly the counts `stats` prints; `infr-core`'s `pager_bench`
test replays it, times it and compares today's eviction policy with Belady's (a
lower bound for that request sequence when the trace has no probes). Unset,
tracing costs nothing measurable.

The other paging keys:

| key                       | env                | default      | what it does                                                                                                                                                                                                                       |
| ------------------------- | ------------------ | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dram_bypass`             | `INFR_DRAM_BYPASS` | off          | read paged blocks straight from disk into GPU memory with no host cache (default off). A unified-memory device takes that shape by itself; the flag forces it anywhere, and outranks every `dram` value                            |
| `layer_major`             | `INFR_LAYER_MAJOR` | unset (auto) | Off forces chunk-major prefill, on forces layer-major. Unset: layer-major whenever the weights stream, chunk-major when they are resident. An empty `INFR_LAYER_MAJOR` is off; an empty `--set paging.layer_major=` unsets the key |
| `layer_major_rows`        | none               | unset (auto) | the most prompt rows one layer-major prefill segment carries between layers (below)                                                                                                                                                |
| `early_submit_dispatches` | none               | `8`          | dispatches after which a paged Vulkan forward closes its open segment and submits it; `0` is off (below)                                                                                                                           |
| `release_uploaded`        | none               | on           | give a resident weight's mapped pages back to the OS file cache once it is in a discrete GPU's memory; `false` is the A/B switch (below)                                                                                           |

Layer-major prefill runs the chunk loop inside the layer loop, so a prompt
sweeps the weights once instead of once per `device.ubatch` chunk. With
`layer_major_rows` set, or on DeepSeek V4 where it is automatic (as many rows as
one GiB of carried activations holds), a longer prompt runs as consecutive
segments of whole chunks, each layer-major, so the residual streams it holds
stay bounded and the weights are swept once per segment. Every other family
carries the whole prompt.

`early_submit_dispatches`: a paged forward is re-recorded every token, so the
GPU would idle until the host had recorded all of it. Submitting the open
segment once it holds this many dispatches lets the GPU run those while the host
records the rest. The count doubles after every cut and starts over when the
forward drains the queue or rotates its staging ring. A segment is also closed
by `submit.initial_dispatches`, so this never lengthens a submit the splitter
would have cut.

A resident forward has a count of its own, the tuning parameter
`submit.early_dispatches` (default 64, `0` = off): its open segment is submitted
once, when it holds that many dispatches. A profiled forward (`prof.stages`,
`prof.ops`) is not submitted early. An explicit `submit.initial_dispatches = 0`
turns off neither count: see [Vulkan kernel tuning](kernel-tuning.md).

`release_uploaded`: without it every page the upload read stays in the process's
resident set for as long as the model is loaded, and on Windows those pages
count as in use, not as standby cache, so the host keeps about the model's size
of memory unavailable beside the copy in VRAM. The mapping stays valid either
way; a later host read of a released weight faults its pages back in once. It is
never applied on a unified-memory device, on the CPU backend, or to paged and
streamed weights.

`paging.cache` (`INFR_CACHE`) and `device.ctx` (`INFR_CTX`, `--ctx`) share one
value grammar (`infr_core::parse_size`): a plain number is the base unit (bytes
for `INFR_CACHE`, tokens for `INFR_CTX`), `k`/`m`/`g`/`t` suffixes scale by 1024
(`INFR_CACHE=19g`, `INFR_CTX=256k`), and `%` resolves against the
device-appropriate base: allocatable VRAM (what the allocation guard would
admit) for the expert cache, the free-VRAM KV capacity for the Vulkan context
(`INFR_CACHE=80%`, `INFR_CTX=50%`; on the CPU and Metal chat paths a context `%`
resolves against the model's trained context). A model that fits VRAM stays
resident; `INFR_CACHE=<size>` forces every MoE layer (except one with an `I2S`
expert bank, which stays resident), or the streamed dense projection weights,
through the pager with that budget whatever the fit. How MoE expert paging and
dense layer streaming work, and what streaming costs, is in
[`internals/disk-streaming.md`](internals/disk-streaming.md#13-the-vram-tier-moe-expert-paging-dense-layer-streaming-and-the-resident-bda-arena).

**`[kernels]`** — two backend-independent graph-shape gates (`qkv_fuse`,
`gated_rmsnorm`) plus one sub-section per backend. Everything under them is a
kernel **tier** override: the engine picks the best tier the device supports,
and these exist to force one off when bisecting a correctness or perf problem.

- **`[kernels.vulkan]`** (the biggest section): capability masks (`coopmat`,
  `f16`, `i8_dot`), the `force_wave64` testing knob (runs the wave64 path that
  AMD GCN takes on a device that can pin 32) and `subgroup_width`
  (`INFR_SUBGROUP_WIDTH`: optional subgroup width override — `4`, `8`, `16`,
  `32`, or `64` — required to opt in on 4-wide-only devices or to force a
  supported narrower width / native 64 on a wider device), GEMV tiers (`mmv`,
  `mrow`), and the plumbing switches (`push_desc`, `pipeline_cache_disk`,
  `replay`, `vram_guard`, the BDA chunk caps). Note `f16 = false` also disables
  coopmat regardless of `coopmat`, matching `INFR_F16=0`'s effect today. The
  hardware-shaped numbers (split counts, thresholds, rows per workgroup,
  subgroup pins) are per-device tuning parameters, set under
  `[kernels.vulkan.tune]`; see the next section.
- **`[kernels.metal]`** — the Apple backend's native/CMM/RT kernel families per
  dtype, plus `deltanet`, `moe` and `pipeline_cache` (persist the compiled
  `MTLComputePipelineState`s as an `MTLBinaryArchive` under `~/.cache/infr`, so
  a launch does not re-run the driver's AIR → GPU-ISA back end for every kernel;
  the MSL → AIR front end is not cacheable and still runs every launch). Like
  `kernels.cpu.reference` it has no `INFR_*` twin.
- **`[kernels.cpu]`** — `max_spins` (spin-pool idle ceiling), `spinpool`, `fuse`
  (`INFR_CPU_FUSE`: enable strictly bit-identical CPU op fusion — per-tensor
  `Q8`/`Q8x32` activation caching, fused `RmsNorm`/`GatedAct`/`GatedActFused`
  quantization, decode and prefill `Linear + Add`, `Add + RmsNorm`,
  `RmsNorm + Add`, and `MoeFfn + Add`; default `true`), `repack_mib`,
  `reference` (the bit-reference kernel path, which has no `INFR_*` twin and
  never had one), and `core_spread` (keep the spin pool's threads, and the
  thread running the graph, on one logical processor per allowed core so no two
  share a core's SMT siblings; only when the threads fit one per allowed core;
  Windows only, no `INFR_*` twin), and `max_tier` (`INFR_CPU_MAX_TIER`: the
  widest SIMD tier the CPU backend's kernels and `infr_core::math`'s slice
  functions may run, `scalar`; `avx2`, `avx512` or `avx512vnni` on x86-64;
  `dotprod` on aarch64, instead of the widest the CPU has; every tier gives the
  same bits, except F16 and BF16 dots outside reference mode from `avx512` up,
  which sum 16 lanes wide in another order. On a build without FMA (the released
  binaries), `avx2` and up also let the f32 dots run their FMA code where the
  CPU has FMA and F16C; `scalar` runs them through the C runtime's `fmaf`. A
  ceiling, not a demand: one above what the CPU has runs the CPU's widest, and
  so does another architecture's tier (every name loads on every architecture,
  so one file serves both; the backend logs a warning). It is a process-wide
  debug switch: every CPU backend applies it when built, unset meaning no
  ceiling, so the last backend built decides for the whole process. A misspelt
  name is a config error at load; see [`internals/math.md`](internals/math.md)).
  And the prefill cache blocking of `Op::Linear` and of the `Op::MoeFfn` expert
  GEMMs: `prefill_rows` (`INFR_CPU_PREFILL_ROWS`: weight rows one task holds
  while its token blocks pass over them, rounded down to the route's eight-row
  group where it has one), `prefill_tokens` (`INFR_CPU_PREFILL_TOKENS`: tokens a
  task runs over those rows at a time) and `prefill_span_tokens`
  (`INFR_CPU_PREFILL_SPAN_TOKENS`: tokens one pass over the whole weight takes).
  Each unset is sized from the caches one compute thread gets, read from the OS
  (`infr_plat::cache`: L1d, L2 and L3 with how many logical processors share
  each, divided among the workers on it), so the defaults follow the CPU; set,
  it is taken as given, at least one. Unset, the packed AVX-512 VNNI GEMM (Q4_K,
  Q5_K, Q6_K) is blocked at every level; the decode-once per-row kernels (x86-64
  at AVX2 and up: Q6_K, Q5_0, and Q8_0 and Q4_K below AVX-512) keep eight rows a
  task and take the automatic token blocks and spans; every other per-row kernel
  keeps eight rows a task and every token in one call, since it decodes a row
  again per call. With `moe_blocking` (no env twin; off by default) the MoE
  expert GEMMs take the same sizes on the same kinds of route (the packed GEMM,
  the cached Q4_K pack, the decode-once kernels), per bucket of the tokens
  routed to one expert; a bucket no larger than one token block runs unblocked,
  and there is no span level. It is off because on a Ryzen 9 9950X3D it gained
  on `infr bench`'s old prompt, which sent nearly every token to one expert (up
  to +3.5% with AVX2 forced), but not on real text, where the experts' buckets
  are smaller. On a Ryzen 5 7600 it lost at the default tier on
  ERNIE-4.5-21B-A3B and was level on Qwen3-30B-A3B, but with AVX2 forced it
  gained 0.9 and 2.4% on real text, so a CPU limited to AVX2 may want it on.
  `moe_largest_first` (no env twin; off by default) has those GEMMs claim their
  tasks largest bucket first instead of in expert order; it lost about 3% on
  real text there, against at most +1.2% on the old bench prompt. Both are kept
  for other CPUs to try. `packed_tile` (no env twin; `4`, `6` or `8`, any other
  value a config error) forces the token tile of the packed AVX-512 VNNI GEMM,
  dense and MoE alike: how many tokens one pass over a packed 8-row weight group
  feeds. Unset, it is eight tokens; the automatic token blocks are whole numbers
  of the tile, and a call's last few tokens run as one narrower pass. On a Ryzen
  9 9950X3D eight tokens ran 2.3 to 7.6% faster at pp512, 2.5 to 4.8% at pp2048
  and 0.2 to 2.8% on real text than the four-token tile the GEMM used before,
  and six tokens about as fast. On a Ryzen 5 7600 six is level with eight on
  pp512 and pp2048 and ahead on real text, by 3.5% on a Q6_K model and 2.3% on
  Q4_K_M, so `6` is the faster setting there (`perf/cpu.md`, "Packed GEMM token
  tiles"). Every blocking, order and tile gives the same bits; they change only
  speed. `RUST_LOG=infr_cpu=debug` logs each route's chosen sizes and tile once
  per route, format and weight shape (`cpu prefill blocks: …`). See
  [`perf/cpu.md`](perf/cpu.md).

The `[kernels.vulkan]` tier keys beyond the ones named above. Their variables
read the words of every [boolean variable](#boolean-variables):

| key               | env                    | default | what it does                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ----------------- | ---------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `delta_strided`   | `INFR_DELTA_STRIDED`   | off     | experimental: emit the strided `Op::DeltaNet` for decode and prefill, only on a backend that reads the strided q/k/v                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `moe_sm_pool`     | `INFR_MOE_SM_POOL`     | on      | take the small-batch MoE path's router, top-k, gate/up, activation and output scratch buffers from a pool; off, each MoE layer gets fresh zero-filled ones (an A/B correctness oracle)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `gpu_pos`         | `INFR_GPU_POS`         | on      | advance the decode position on the device, so a replay needs no host position read or params upload; off keeps those per replay                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `fuse_add`        | `INFR_FUSE_ADD`        | on      | fold the add after a `Linear` into it (the `linear_add` fusion)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `fuse_softcap`    | `INFR_FUSE_SOFTCAP`    | on      | fold the in-place softcap after a `Linear` into the warp-tile epilogue (`cap · tanh(y / cap)`, the `softcap` fusion)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `f8_prepack`      | `INFR_F8_PREPACK`      | off     | experiment: repack the Q8_0 weight to E4M3 on every call for the fp8 cooperative-matrix GEMM, to isolate the in-shader dequantize cost; needs the `gemm_f8cm.enabled` tuning opt-in too. For profiling, not a deployment shape                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `i8_row_scale`    | `INFR_I8_ROW_SCALE`    | off     | experiment: a whole-row activation scale in place of the per-32-block scale in the int8 cooperative-matrix Q8_0 GEMM; needs the `gemm.i8_coopmat_q8` tuning opt-in too                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `bda_chunk_elems` | `INFR_BDA_CHUNK_ELEMS` | `2^32`  | the most elements one device-address unit may cover before a weight is split: in the dense GEMV a weight that reaches the cap is split into output-row chunks (folding any nonzero slice offset such as fused-QKV or quantized DSV4 `wo_a` into each chunk's 64-bit base address), and the embedding gather folds rows into the 64-bit base. At the default caps only the LM head and embedding tables reach them; a lowered cap reaches every dense weight, and the tiled prefill GEMMs then reroute it to the per-row GEMV or refuse it. A smaller cap forces the split, mainly for the parity test. `0` and `1` are refused at config load from every source (environment, file and `--set`), and once a model's shapes are known at load time a cap too small to split any breaching dense weight into 64-row chunks is refused cleanly with an error naming the key and minimum |
| `bda_chunk_bytes` | `INFR_BDA_CHUNK_BYTES` | `2^32`  | the same cap in bytes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |

`[kernels.metal]` keys. Every key is on by default except `lmhead_mrv`, and
their variables read the words of every [boolean variable](#boolean-variables).
The terms: **native** means the weight is read in its own dtype; with it off the
weight is dequantized to a cached f32 buffer and run through `linear_f32`.
**CMM** is the cooperative `simdgroup_matrix` GEMM, in llama.cpp's `mul_mm`
shape: a 64-output by 32-token tile per 128-thread threadgroup, f16 operands,
f32 accumulation, skipped where the pipeline cannot run 128 threads. **RT** is
the row-tiled kernel: one simdgroup per 8-row tile and output, reusing the
weight across the rows, exact f32. The Apple backend cannot be run on Linux, so
these are validated by macOS CI.

| key             | env                        | what it does                                                                                                                                                                                                                                                                   |
| --------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `f16_native`    | `INFR_METAL_F16_NATIVE`    | read F16 weights in F16; `f16_cmm` and `f16_rt` need it                                                                                                                                                                                                                        |
| `f32_native`    | `INFR_METAL_F32_NATIVE`    | read F32 weights in F32; `f32_cmm` and `f32_rt` need it                                                                                                                                                                                                                        |
| `bf16_native`   | `INFR_METAL_BF16_NATIVE`   | read BF16 weights in BF16; `bf16_cmm` and `bf16_rt` need it                                                                                                                                                                                                                    |
| `f16_cmm`       | `INFR_METAL_F16_CMM`       | the F16 CMM GEMM, for 8 or more rows and widths that are multiples of 32 (input) and 64 (output)                                                                                                                                                                               |
| `f32_cmm`       | `INFR_METAL_F32_CMM`       | the F32 CMM GEMM, same shape rule as `f16_cmm`                                                                                                                                                                                                                                 |
| `bf16_cmm`      | `INFR_METAL_BF16_CMM`      | the BF16 CMM GEMM, for 6 or more rows and widths that are multiples of 32 (input) and 64 (output)                                                                                                                                                                              |
| `f16_rt`        | `INFR_METAL_F16_RT`        | the F16 RT kernel, for 2 to 15 rows and an input width that is a multiple of 16                                                                                                                                                                                                |
| `f32_rt`        | `INFR_METAL_F32_RT`        | the F32 RT kernel, for 2 to 15 rows and an input width that is a multiple of 16                                                                                                                                                                                                |
| `bf16_rt`       | `INFR_METAL_BF16_RT`       | the BF16 RT kernel, for 2 or more rows with no upper bound, and an input width that is a multiple of 16                                                                                                                                                                        |
| `q5k_rt`        | `INFR_METAL_Q5K_RT`        | send a Q5_K `Linear` of exactly 4 rows to RT (respected by both `smm` and CMM); off, it takes `smm` when enabled and `in_f` is a multiple of 64, else CMM. Applies only while `kquant_native` is on: with that off a Q5_K weight takes the quik kernels and this never matches |
| `smm`           | `INFR_METAL_SMM`           | register-tiled `simdgroup_float8x8` quantized `Linear` (`*_smm_rt1` for 4 to 8 rows, `*_smm_rt2` for 9 to 16 rows) when `in_f` is a multiple of 64 and `out_f <= 65535`; pure f32, no `f16` operand cast; respects the `IQ4_NL` and `q5k_rt` 4-row RT exceptions               |
| `kquant_native` | `INFR_METAL_KQUANT_NATIVE` | read Q5_K, Q2_K and Q3_K blocks raw (Q4_K and Q6_K always do); off, those three go through the factored quik repack for every shape                                                                                                                                            |
| `rmsnorm_vec4`  | `INFR_METAL_RMSNORM_VEC4`  | the vec4 RMSNorm, for up to 4 rows with a dimension of at least 2048 that is a multiple of 4                                                                                                                                                                                   |
| `conv1d_par`    | `INFR_METAL_CONV1D_PAR`    | the parallel conv1d, for at least `max(kernel - 1, 2)` rows; it is part of the `deltanet` arm and needs it on                                                                                                                                                                  |
| `dn_gate_prep`  | `INFR_METAL_DN_GATE_PREP`  | the DeltaNet gate-prep kernel, for 8 or more rows                                                                                                                                                                                                                              |
| `dn_norm_prep`  | `INFR_METAL_DN_NORM_PREP`  | the DeltaNet norm-prep kernel, for 8 or more rows; it also needs `dn_gate_prep`                                                                                                                                                                                                |
| `lmhead_mrv`    | `INFR_METAL_LMHEAD_MRV`    | off by default; on, it lifts the 65535 output-width ceiling of the 2 to 8 row Q4_K and Q6_K `_mrv` GEMV (with `smm` on, `smm` stops at 65535 and `_mrv` covers 2 to 3 rows when `in_f` is a multiple of 64)                                                                    |
| `deltanet`      | `INFR_METAL_DELTANET`      | the on-device `Conv1dSilu`, `ShortConv` and `DeltaNet` arms; `0` turns it off, and a graph with those ops then leaves the decode replay                                                                                                                                        |
| `moe`           | `INFR_METAL_MOE`           | the `MoeFfn` kernel; `0` turns it off, and the graph then leaves the decode replay too                                                                                                                                                                                         |

**`kernels.vulkan.max_vram`** (`INFR_MAX_VRAM`, the size grammar: `4g`, `1536m`,
or a percentage of the device's own figure) makes a Vulkan device report no more
memory than the limit: its total becomes the limit, and its free memory the
limit less what the device already reports as not free. On a device with a live
budget (`VK_EXT_memory_budget`) that is this process's memory, other processes',
and whatever part of the heap the driver keeps out of the budget it hands out;
without one it is nothing, and the free figure is the whole limit. The context
fit, the KV format rungs, the placement budgets and the allocation guard all
read those figures, so a run budgets and is refused as it would be on a device
that small, while still running on the real GPU. It exists to test memory
pressure on a device with room to spare. It only lowers: a limit at or above the
device's memory does nothing. Zero is refused (a limit of nothing is never
meant; unset it for no limit), as is a value that is not a size. It applies to
each device a run opens, to the figure the guard counts there (the device-local
heaps on a discrete GPU, every heap on an integrated one). `infr devices` prints
the limit under each device it lowers, a run's startup log says what it budgets
against beside the device's own figure, and the guard's refusal, the `ctx clamp`
warning and the "no usable KV cache fits" refusal label their figures as
limited. `infr serve`'s `/status` keeps `total_bytes` and `available_bytes` as
the budget in force and adds `device_total_bytes` (the device's real total) and
`limit_bytes` (the configured limit in bytes, or `null` when unset);
`infr tune show` prints a `memory:` line (and a `"memory"` object under
`--json`) with the same figures.

A model larger than the limit is not refused at its default context: it is paged
(an MoE, on the fit's refuse rung) or streamed (a dense model) instead, as it
would be on a device that small (`docs/internals/disk-streaming.md`, "3.8
Placement").

On a device with `VK_EXT_memory_budget`, the pool's empty device-local blocks
(`memory.retain_mib`, and each type's last block) count as reclaimable room:
readings of the device's free memory (`VulkanBackend::vram`, so `infr serve`'s
`/status` and `infr tune show`'s `memory:` line) add them and report them as
`VramInfo::held` (all but `/status` for a diffusion model, which is read without
the backend and leaves them out), while `VramInfo::alloc_room` leaves them out
so a plan never budgets memory the guard refuses, and a reading trims nothing.
An allocation the guard or the driver refuses destroys them before it is tried
again. The block sizes and retention budget are the `memory.block_min_mib`,
`memory.block_max_mib` and `memory.retain_mib` tuning parameters, described in
[kernel-tuning/device-memory-submit.md](kernel-tuning/device-memory-submit.md).

### Vulkan kernel tuning

The Vulkan kernel tuning parameters (`[kernels.vulkan.tune]`, `INFR_TUNE`,
`INFR_TUNE_FILE`, `--set kernels.vulkan.tune.<family.param>=V`), the order of
the levels their values come from, ladder values, `queue.family` and the tuning
file are documented in [kernel-tuning.md](kernel-tuning.md). `infr tune list`
names every parameter and `infr tune show` prints the values in force on your
device. Three keys steer how the table resolves:

| key                             | env                 | default | what it does                                                                                                                                                           |
| ------------------------------- | ------------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `kernels.vulkan.tuning.file`    | `INFR_TUNE_FILE`    | unset   | a tuning file of rows in the built-in table's schema, applied above the built-in rows and below every config, environment and command-line setting                     |
| `kernels.vulkan.tuning.rows`    | `INFR_TUNE_ROWS`    | on      | the built-in table's device-class and device rows; `INFR_TUNE_ROWS=0` turns them off, so every parameter resolves from its generic default and your own settings alone |
| `kernels.vulkan.tuning.disable` | `INFR_TUNE_DISABLE` | empty   | ids of table rows to ignore (built-in or tuning-file rows), so one suspect row can be switched off without losing the rest                                             |

**`[spec]`** — speculative decoding and MTP across CPU, Vulkan, and Metal
([`docs/models/mtp.md`](models/mtp.md)): `mtp` (`INFR_MTP`), `k` (`--spec-k`),
`decode_chain`, `draft` (`--draft`, standard or
`eagle3`/`dflash`/`gemma4-assistant` GGUF path), `ngram` (`--spec-ngram`,
refused with `--draft`), `ngram_min` / `ngram_max` (`INFR_SPEC_NGRAM_MIN` /
`INFR_SPEC_NGRAM_MAX`, defaults `2` / `4`), and the GPU-side sampling steps
(`gpu_argmax`, `gpu_sample`, `gpu_embed`, …).

| key               | env                    | default | what it does                                                                                                                                                                                                             |
| ----------------- | ---------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `mtp_ckpt`        | `INFR_MTP_CKPT`        | on      | checkpoint the recurrent (DeltaNet) state at each clean committed boundary and roll back to it after a partial accept; off, a cycle whose committed stream does not extend the cached tokens re-prefills from position 0 |
| `mtp_reprime`     | `INFR_MTP_REPRIME`     | on      | bound the suffix the next verify re-prefills by running it as its own pass once the verify would be too many rows; needs `mtp_ckpt`                                                                                      |
| `mtp_draft_chain` | `INFR_MTP_DRAFT_CHAIN` | on      | draft the MTP head's steps in one fused graph and submission instead of one round trip per step                                                                                                                          |
| `debug`           | `INFR_SPEC_DEBUG`      | off     | log each speculative cycle's draft and verify times and candidate count                                                                                                                                                  |
| `gpu_draft_prob`  | `INFR_GPU_DRAFT_PROB`  | on      | compute the draft's top-1 id and probability on the device (`Op::ArgmaxProb`); off, the host does it, for a byte-identity A/B                                                                                            |
| `gpu_mtp_accept`  | `INFR_GPU_MTP_ACCEPT`  | on      | verify reads back one argmax id per row instead of the full logits; needs `gpu_argmax`. A grammar constraint or a backend without the multi-row kernel reads the logits whatever this says                               |

**`[multi]`** — multi-GPU splits: `pipeline`, `tensor_parallel` (both need ≥ 2
devices) and `expert_parallel` (≥ 1); too few devices is a hard error.
`expert_parallel_split` (`INFR_MULTI_EP_SPLIT`, default `"equal"`) controls how
routed experts are distributed across `expert_parallel` ranks:

- `"equal"` (default) assigns equal `E / W` bands across all devices (requires
  `n_expert` to be divisible by the world size, and keeps symmetric mode).
- Explicit counts, written `[24, 8]` in TOML or `"24,8"` in TOML,
  `INFR_MULTI_EP_SPLIT`, or `--set multi.expert_parallel_split=24,8`, assign
  explicit per-rank expert counts (every rank must get `>= 1` expert, the list
  length must match the device count, and the counts must sum to `n_expert`;
  keeps symmetric mode).
- `"auto"` fills discrete GPU(s) first up to their usable free VRAM after
  reserving dense weights, KV cache, and activation headroom. When the discrete
  ranks' combined headroom covers every expert, `"auto"` divides all `n_expert`
  experts across the discrete ranks proportionally to usable free VRAM and gives
  each integrated rank 0 experts, dropping it from the EP world entirely so the
  expert all-reduce never crosses drivers to a slow UMA device. Otherwise the
  remaining overflow experts spill to the secondary/UMA ranks (guaranteeing at
  least 1 expert per rank). When rank 0 is discrete, ranks `1..` are integrated
  (iGPU), and some experts spill to them, `"auto"` also enables
  **primary-offload mode**: dense layers, attention, KV cache, and the LM head
  execute solely on rank 0 while offload ranks hold zero KV and execute only
  their overflow MoE expert bands (emitting a startup warning if an offload iGPU
  reports `<= 4` compute units, where CPU AVX-512/VNNI paged offload may be
  faster on DDR5). When all GPUs share a class (all discrete or all integrated),
  `"auto"` splits experts proportionally to usable free VRAM in symmetric mode.

The three `*_p2p` flags choose GPU-to-GPU transport (`true`, the default) over
staging through host RAM; they are `pipeline_p2p` (`INFR_PIPELINE_P2P`),
`tp_p2p` (`INFR_TP_P2P`) and `ep_p2p` (`INFR_EP_P2P`); `0` turns one off. Two
GPUs on different Vulkan drivers always stage through host RAM: sharing memory
across drivers is refused. `allreduce_dtype` (`INFR_MULTI_ALLREDUCE_DTYPE`,
default `f32`) chooses the wire dtype for TP and EP all-reduce transport: `f32`
keeps the zero-cast full-precision path, while `f16` and `bf16` halve PCIe and
host-bounce traffic and accumulate in `f32`.

**`[prof]`** — every key is `INFR_PROF_*`, and every one is settable three ways
(env, `--set prof.<name>=…`, or a `[prof]` section in the file):

| knob                | what it does                                                                                                            |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `ops`               | per-op device profiling on EVERY backend — vulkan, metal, cpu                                                           |
| `op_shapes`         | itemize per-op labels by shape rather than folding a kind into one row (vulkan)                                         |
| `stages`            | host-side stage timing: throughput, decode setup-vs-execute, prefill build/compile/execute, MTP verify, diffusion steps |
| `vram`              | log live VRAM in use after the session init, and Vulkan memory checkpoints (below)                                      |
| `out`               | ALSO write the exit report as JSON to this path                                                                         |
| `diffusion_trace`   | per-step schedule/entropy trace for diffusion models                                                                    |
| `metal_device_time` | `off` / `flush` / `counters` — how Metal obtains device time: `flush` per op, `counters` per kernel dispatch            |
| `metal_debug`       | extra Metal profiler output                                                                                             |

`vram` on Vulkan also logs one `vram checkpoint '…' on <device>` line at backend
open, after the weight load and context fit (logged by the session's cold init
before it allocates its KV cache; the weight-upload staging is freed before the
fit, and the fit allocates nothing, so this is also the device right after the
weights), after the session init (the KV cache and step buffers allocated),
after the first forward and at the end of the run. Each line gives the heaps the
VRAM guard counts (device-local on a discrete card, every heap on unified
memory), the driver's `VK_EXT_memory_budget` budget and usage over them (or says
the extension is absent), the backend's own `device_used` tally,
`usage - device_used`, the open pool blocks and how much of them is
sub-allocated, the live and peak activation bytes, and the live `VkDeviceMemory`
object count (`live memory objects N`: the pool's heap blocks, which include the
backend's mapped placements (the unified-memory spill, `kv.overflow` host KV
buffers and a system-placed upload staging ring), plus the P2P imports and
exports and the UMA probe's imported memory, which the backend allocates outside
the heap). `device_used` charges a device-only buffer by its own size, never its
pool block whole, so `usage - device_used` is the driver's own memory plus
everything on those heaps the tally leaves out: the free space of the open
blocks, non-device-only allocations (upload staging, readback), unified-memory
spill buffers, `kv.overflow` host KV buffers on unified memory and P2P
allocations.

Each checkpoint then breaks the backend's live memory down by Vulkan memory
type, in further lines with the same prefix: one per memory type holding any,
with its property flags (`DEVICE_LOCAL`, `HOST_VISIBLE`, `HOST_COHERENT`,
`HOST_CACHED`), its heap (and whether the guard counts it), and its bytes. Those
are its open shared blocks whole, with what they hold by memory location
(`GpuOnly`, `CpuToGpu`, `GpuToCpu`), plus every allocation with memory of its
own: blocks of their own by location, the backend's own mapped allocations
(`mapped by the backend`: a system-placed upload staging ring on unified memory,
charged like any device allocation), the unified-memory spill and `kv.overflow`
host KV (`mapped spill (uncharged)`), and a system-placed upload staging ring on
a discrete card (`mapped host staging (uncharged)`). The mapped allocations are
dedicated blocks of the pool's heap, so they are in both the tally and the
heap's own count below. A last line sums the types on the counted heaps beside
the driver's usage of them; `usage - by type` is the driver's own memory and
anything allocated outside the backend's allocators. That line also holds the
pool's blocks by memory type and the tally against the heap's own count of its
blocks, and says whether they agree. P2P allocations (exported or imported) and
the UMA probe test's imported host memory are not in the breakdown. With `vram`
on, the backend keeps every live allocation's type and kind for this; with it
off, nothing is kept.

Every forward is also sampled once its `execute` returns, which is after its
last submit has completed: the reading holds everything still allocated then
(the session's buffers, the pipelines and descriptor pools built so far), and
misses memory allocated and freed again within the forward. Each sample is a
`VK_EXT_memory_budget` query and a mutex, and each forward also takes the pool's
lock to sum its block counters twice (the object counts below), so do not time
runs with `vram` on. The end-of-run line gives the highest driver usage,
`device_used` and `usage - device_used` that any checkpoint or forward saw, each
with the checkpoint or forward number where it was reached.

Each forward also logs one line to stderr,
`vram forward N on <device>: live memory objects BEFORE -> AFTER, opened K, empty kept X MiB`:
the live `VkDeviceMemory` count read at the start and at the end of the
backend's `execute` call (or of a decode chain that ran), numbered like the
samples, so two builds' per-forward sequences can be diffed. Only that call is
bracketed: the logits readback staging, a tensor-parallel backend's prepare and
boundary buffers and a declined chain's recording can allocate outside it, and
show up as a gap between one forward's AFTER and the next one's BEFORE. AFTER
minus BEFORE is the net change, not the number of opens: a forward that opens a
block and frees it again shows 0. `opened K` is the number of opens: the blocks
the pool made during the call (shared, personal and dedicated, counted once per
allocation that landed), so K - (AFTER - BEFORE) is the blocks destroyed in it,
when nothing outside the pool (a P2P export or import, a UMA-probe import)
changed during the call. `empty kept X MiB` is the bytes of the empty shared
blocks of the device-local memory types the pool holds after the call: each
type's last block, and the blocks `memory.retain_mib` keeps
(`docs/kernel-tuning/device-memory-submit.md`). Like the peaks, `N` counts calls
on one device, so on a multi-device backend it counts segments, not forwards,
and the line names the device, not the rank. The lines are meant for
single-sequence runs (`run`, `bench`), not `serve` with several slots.

On a tensor-, expert- or pipeline-parallel run each device logs its own lines,
with two limits: the context-fit line is not logged (the session's buffers wrap
one buffer per device, which the line does not unwrap), and a device's forward
number counts the segments of each forward it ran, not forwards.

`ops` prints its process-exit aggregate under `== per-op device report: …`, and
the per-backend `[prof:<backend>]` table once at exit beside it: every submit
folds into that one table, so an expert-parallel run prints one table for all
its segments (the per-segment timestamp readback is still paid — each segment's
query pool dies with its recorder). Vulkan decode replays a recording that
carries no timestamps, so a decode run needs `kernels.vulkan.replay` off
(`INFR_SEAM_REPLAY=0`) to be timed. A decode the replay could serve then lowers
as the replay does, so it times the replay's kernels, less the replay's own
position advance. With `replay` on, the run logs one line saying so and the
report says how many replayed forwards (decode steps and MTP draft-head
forwards) it is missing. With `ops` on, a command that runs a model (`run`,
`serve`, `multi`, `bench`, `tune check`, and `compare` for a diffusion-gemma
model, the one it measures in its own process) always prints a device section,
and says why when it is empty (Metal times the device only with
`metal_device_time`).

Metal's two device-time modes name their rows differently. With `flush` a row is
an op (`Linear`, `MoeFfn`) holding its flushed GPU wall. With `counters` a row
is a kernel (`row_scale_f16`, `linear_q4k_cmm`, `cmm_ks_reduce`): every dispatch
gets its own stage-boundary timestamp pair inside the shared command buffer, so
a row's calls are its dispatches and its time is what that kernel ran. The
host-encode table names ops in both modes.

Two consolidations are worth knowing if you have old scripts. Per-op profiling
answered to a different knob on each backend (`INFR_PROF2` on vulkan,
`INFR_PROF_OPS` on cpu, `INFR_METAL_PROFILE` on metal) — it is all `ops` now.
And host-side stage timing was five knobs, one per pipeline (`INFR_PROF`,
`INFR_PROF_DEC`, `INFR_PROF_PF`, `INFR_MTP_TIME`, `INFR_DIFFUSION_TIME`) — it is
all `stages`. Old spellings were dropped cleanly and are simply no longer read.

**`[serve]`** — `api_keys` (`INFR_API_KEYS`; the keys the API accepts, as
`Authorization: Bearer` or `x-api-key`, one per client — a comma-separated list
in the environment and `--set`, a list in the file; unset, **empty** or only
empty entries means no auth. Entries are trimmed and empty ones dropped, in the
file, the environment and `--set` alike. It gates `/v1/chat/completions`,
`/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`,
`/v1/models/{id}`, `/metrics` and `/status`, never `/health`),
`prefix_cache_per_key` (below), `max_reply_tokens`, `request_timeout_secs`
(per-request wall-clock deadline in seconds; `0`, the default, means no deadline
— a deadline truncates a legitimate slow reply, so it is opt-in),
`idle_exit_secs` (`INFR_SERVE_IDLE_EXIT_SECS` — exit after this many seconds
with no request in flight and no generation still running; `0`, the default,
never exits for idle. A model load counts as activity, and `infr launch` ignores
the key. Requests to `/health`, `/metrics` and `/status` count too, so a probe
that comes more often than that keeps the server up; once the server has decided
to stop, a new request that still reaches it is answered `503`), and
`stats_interval_secs` (`INFR_SERVE_STATS_SECS` — how often the server logs its
throughput line, default `5`; `0` switches the line off). Per-request sampling
is not here — it stays on the request. Four more keys shape the HTTP surface:

| key                    | env                               | what it does                                                                                                                                    |
| ---------------------- | --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `prefix_cache_per_key` | `INFR_SERVE_PREFIX_CACHE_PER_KEY` | partition the KV prefix cache per API key (unset: on with more than one key, else off); `true` needs `api_keys`, or the server refuses to start |
| `allowed_hosts`        | `INFR_SERVE_ALLOWED_HOSTS`        | host names a request's `Host` header may carry (comma-separated in the environment, a list in the file); `*` turns the check off                |
| `sse_keepalive_secs`   | `INFR_SERVE_SSE_KEEPALIVE_SECS`   | how long a streamed reply may stay silent before the server sends an SSE comment line (on `/v1/messages`, a `ping` event); `0` sends none       |
| `max_body_bytes`       | `INFR_SERVE_MAX_BODY_BYTES`       | the largest request body accepted; a larger one is a `413`                                                                                      |
| `max_resident`         | —                                 | maximum simultaneously resident models per device (unset: no limit on the count; `0` is refused)                                                |
| `min_resident_secs`    | —                                 | minimum residency duration in seconds before a loaded model may be parked (`0` = no hold); read but not applied yet                             |
| `switch_hold_secs`     | —                                 | batching hold in seconds before switching to another waiting model (`0` = no hold); read but not applied yet                                    |
| `queue_timeout_secs`   | —                                 | optional tighter deadline in seconds for waiting on a model load or generation slot (`0` = falls back to `request_timeout_secs`)                |

**`[serve.models.<id>]`** declares models for multi-model `infr serve` (config
file and `--set serve.models.<id>.<field>=<value>` only; no `INFR_*` environment
twin). Each table is keyed by wire model id (`<id>`), and cannot be combined
with `[multi]` pipeline/TP/EP splits:

| key         | default                                   | what it does                                                                               |
| ----------- | ----------------------------------------- | ------------------------------------------------------------------------------------------ |
| `path`      | required                                  | model path or Hugging Face `org/repo[:quant]`                                              |
| `dev`       | automatic                                 | target device in `device.dev`'s grammar (`Vulkan0`, `cpu`, `metal`)                        |
| `ctx`       | `device.ctx`                              | context per slot (shared size grammar)                                                     |
| `parallel`  | `--parallel` (or `1`)                     | concurrent generation slots (`0` is refused)                                               |
| `vram`      | unset (whole device, never co-resident)   | device memory share, in bytes; a percentage is not resolved yet and counts as unset        |
| `min_vram`  | unset (park rather than demote)           | smallest share the model may be demoted to (shared size grammar); read but not applied yet |
| `pin`       | `false`; `true` for a single-model server | load eagerly at startup and never demote or park                                           |
| `priority`  | `0`                                       | eviction priority (higher is demoted or parked later); read but not applied yet            |
| `idle_secs` | `0` (never parked for idleness)           | park after this many seconds unused (ignored when `pin = true`)                            |

The shares of co-resident models are not added up against the device yet, so set
`serve.max_resident`, or shares whose models fit together. What is left is in
[serve-model-manager](plan/serve-model-manager.md).

**`prefix_cache_per_key` keeps one client from probing another's prompts.** With
the cache shared, a request whose prompt starts with something an earlier
request cached is answered faster and reports the reuse in
`usage.prompt_tokens_details.cached_tokens`, so a client can test whether
someone else's conversation starts with a prefix it guessed. Unset, the setting
is therefore on when more than one key is configured and off with one key or
none; `false` shares the cache between keys that trust each other, and `true`
partitions with a single key too. An empty `INFR_SERVE_PREFIX_CACHE_PER_KEY` is
`false`, as for every switch. Partitioned, each key is its own tenant, a request
reuses only what its own key cached, and a slot another key filled is cleared
before it is handed out. The costs are no reuse across keys (a system prompt
several keys send is prefilled once per key) and slots that are still shared, so
one key's traffic can evict another's cached prefix. The tenant is the key's
position in `api_keys`; the key itself is never logged or reported. With the
setting `true` and no key configured the server refuses to start, since there is
nothing to partition by. It covers the Vulkan engine's slots and the Vulkan,
Metal and CPU conversation slots. Diffusion-gemma (CPU, Vulkan and Metal) and
Metal speculative decoding keep one cache for all keys and, partitioned, clear
it when the key changes, so keys that take turns there lose the reuse. The CPU
backend's conversation slots are up to `kv.slots`, as a GPU's, but each KV cache
holds only what its conversation has needed, rounded up to a power of two where
memory allows, and grows with it. A further slot is opened only while the host
can spare its cache, leaving half of the free memory (at least 1 GiB) and
counting what the other caches and the paged weight arena have allocated and not
yet written as already used; otherwise the least recently used conversation
gives way. A slot that must grow drops the others, oldest first, until the
larger cache fits; where it never does, the slot is dropped too and allocated
anew, and the whole prompt is read again. The first slot is always allocated, as
a one-shot's cache would be. Where the platform cannot say how much memory is
free, there is one slot, which grows to exactly what each request needs. CPU
self-speculative MTP keeps no KV cache between requests (unlike `SpecChat`,
which holds persistent target/draft sessions).

**The `Host` check is DNS-rebinding protection.** A web page whose hostname
re-resolves to `127.0.0.1` is same-origin with a local server and could drive
it, but its requests still carry the page's own hostname. With `allowed_hosts`
unset, the check guards only a server with no API key bound to a loopback
address, or a keyless filesystem Unix socket (a local listener, the same
policy): it accepts `localhost`, `127.0.0.1`, `[::1]` and, for TCP, the bind
host, on any port (so an SSH or container port forward works), and a request
with no `Host` at all, which no browser sends. Anything else is a `403` whose
body names this key; a name under `localhost`, such as `app.localhost`, is one
of those unless it is listed. A server with an API key is not checked unless
`allowed_hosts` is set; once set, the listed names are allowed in addition to
the loopback ones and the check always applies, which is the reverse-proxy and
custom-hostname case. A server on a non-loopback TCP address (`0.0.0.0`, `[::]`,
a LAN address) refuses to start without an API key or this list; list the names
and addresses clients use, for example
`["llm.example.com", "192.168.1.10", "[fd00::10]"]` (an IPv6 address in
brackets), or `["*"]` to accept every one. The list checks the name a client
sends; only an API key limits who may use the server. An entry that could never
match (a URL, a path, a `*.x` pattern, two names in one element) stops the
server at startup. `/health` is never checked.

**`response_format`** is enforced, not ignored: `json_object` constrains the
reply to a JSON object and `json_schema` to the given schema, streamed or not,
on every path that can force a tool call (Vulkan at any `--parallel`, CPU, a
Metal session). A path that cannot constrain (DiffusionGemma, `SpecChat`
speculative decoding) answers `400`, as does a schema the grammar engine
rejects. Thinking is switched off for such a request. Numbers the schema leaves
unbounded are limited in length so a reply cannot run digits to `max_tokens`,
and exponent form is not produced; strings and nesting are not bounded.

The throughput line is **activity-only**: an interval in which nothing happened
emits nothing, so an idle server leaves a clean log and there is no heartbeat to
mistake for load. Its `prefill_tps`/`decode_tps` are the whole server's tokens
divided by the WALL time of that one interval — not cumulative, and not the same
number as the per-request `prefill_tps`/`decode_tps` on the `request done` line,
which are that one request's own speeds (`prompt_tokens / TTFT` and
`gen_tokens / (total - TTFT)`; a diffusion model's line has `decode_tps=0.0`).
Request logging carries **counts only, never prompt text**.

**`[hub]`** — model acquisition (`infr pull`, and the auto-pull `infr run` /
`infr serve` do when a model is missing). One knob: `pull_jobs`
(`INFR_PULL_JOBS`, default `8`) — how many CONNECTIONS one model's download may
use at once. It is the CONNECTION that is slow, not the link: measured against
the same CDN objects, one connection sustained 8.8 MB/s and five sustained 78.7
MB/s — 15.7 MB/s each, so the per-connection rate rose rather than fell.

What the connections are spent on depends on the model, and the setting does not
have to say: a split model is `-NNNNN-of-MMMMM` shards fetched one file per
connection, while a model shipped as one file is split into byte ranges instead
and reassembled (on `unsloth/DeepSeek-V3.2-GGUF`'s single 161 GB `UD-TQ1_0`,
same 60-second window: 11.4 MB/s at `1`, 80.5 MB/s at the default `8`; the whole
161 GB pull ran at 80.0 MB/s end to end). One number covers both because a bound
per axis would multiply — 8 files x 8 ranges is 64 sockets on a repo whose file
count is the publisher's choice (`DeepSeek-V3.2-REAP` ships 236).

Files that start together split the spare connections between them, and a
connection a finished file gives back goes to the files still downloading, so
the last file of a shard set ends up on every connection, as long as it still
has that many 64 MiB ranges left to fetch. That is why every file larger than
one 64 MiB range is fetched as ranges, even one that starts while every
connection is busy: it then runs on one connection as a single request for the
whole file, and takes more as other files finish.

Ranges need the server to support them; one that does not (no `Accept-Ranges`,
or a `200` where a `206` was asked for) falls back to a single stream, and a
file of 64 MiB or less is never split at all. `0` and `1` both mean strictly one
connection, one file at a time: a fresh download is one request per file with no
probe — the setting for a metered link, or for a proxy that objects to several
connections from one client. A ranged partial already on disk (left by an
interrupted run at a higher setting) is finished as ranges on that one
connection: one request per run of missing ranges, plus the probe `HEAD`.

Real pull (2026-11-25), `Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M` (two shards,
3.993 + 0.690 GB), anonymous, cold cache, A = `f3cfa973`, B = `42178c70`,
alternated, load average under 4.2 throughout:

- `hub.pull_jobs = 8`: A 58.3 / 59.3 s, B 59.0 / 64.4 s. Starting fan-outs: A
  seven connections for the small shard and one for the big, B four each. A tie:
  the link is the cap (about 80 MB/s, as the 78.7, 80.5 and 80.0 MB/s figures
  above found).
- `hub.pull_jobs = 2`: A 62.3 / 91.2 s, B 64.5 / 62.7 / 64.2 s (the third B run
  only verified the two-connection bound). A's big shard finishes on its one
  stream; B's takes the small shard's connection when it finishes (socket
  sampling: one receiving socket for most of A's run, two for B's tail; never
  more than two sockets receiving at body rate, 114 of 125 samples at two).

**`[rope]`** — run-time rope scaling for a model whose file declares none:
llama.cpp's `--rope-scaling yarn --rope-scale N --yarn-orig-ctx M`, for the
extended context Qwen2.5, Qwen3 and SmolLM3 document. Three keys, and the
default changes nothing:

| Key                  | Env                       | Default | Meaning                                                                                                                                                                                               |
| -------------------- | ------------------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rope.scaling`       | `INFR_ROPE_SCALING`       | `file`  | `file` runs the rope the model file declares, as before this key existed; `yarn` applies YaRN from the two keys below. Disabling a file's own scaling is not offered.                                 |
| `rope.scale`         | `INFR_ROPE_SCALE`         | unset   | The YaRN factor N: a finite number above 1. Required with `yarn`.                                                                                                                                     |
| `rope.yarn_orig_ctx` | `INFR_ROPE_YARN_ORIG_CTX` | unset   | The context the model was trained for, which the ramp is computed against. Unset is the file's `rope.scaling.original_context_length` when it has one, else its `context_length` (`n_ctx_orig_yarn`). |

```sh
infr run model.gguf "hi" --rope-scaling yarn --rope-scale 4 \
  --yarn-orig-ctx 32768 --ctx 131072
```

It runs through the one YaRN path a file declaring YaRN takes (the per-pair
divisors bound as the rope's `freq_factors`, and the rope magnitude folded into
the attention score), with `ext_factor` 1 and the corners 32 and 1 unless the
file's `rope.scaling.yarn_ext_factor` and `yarn_beta_fast` / `yarn_beta_slow`
say otherwise, as llama.cpp reads them (`rope.scaling.attn_factor` cannot reach
it: a file that sets it without declaring YaRN is refused when it loads). So a
qwen3 file with no scaling and `rope.scale = 4`, `rope.yarn_orig_ctx = M` gives
the same logits, bit for bit on the CPU, as that file declaring `yarn` with
factor 4 and original context `M`.

Every KV type and compute path is allowed under YaRN, as in llama.cpp (owner,
2026-12-08). YaRN folds an attention gain into the score (mscale², about 1.14×
at scale 2 and 1.30× at scale 4, with mscale = 0.1·ln(scale) + 1), which
amplifies arithmetic error: infr's quantized paths, a quantized KV cache
(`kv.type_k` / `kv.type_v` = `q8_0`) and int8 activations, carry more error
under YaRN than without it, while its float path stays tight. With a q8_0 KV
cache the two engines are of the same order of magnitude, with or without YaRN
(llama.cpp's own prefill error grows under YaRN and its decode error does not),
and infr's float path is far tighter than llama.cpp's default on both sides.
Measured on Qwen3-0.6B Q4_K_M, RX 9060 XT (`Vulkan0`, AMD driver 26.11.2),
llama.cpp `b3dceab`, the tolerance gate's three prompts with 32 forced decode
steps, worst KL against infr's CPU f32 reference, YaRN scale 4 with original
context 1024 (the llama.cpp row with f16, coopmat and int-dot off and an f32 KV
cache gives 2.7e-5 under YaRN and 7.5e-6 without, so both engines compute the
same model and every other gap is precision):

| KV cache | Run                     | YaRN, prefill / decode | No YaRN, prefill / decode |
| -------- | ----------------------- | ---------------------- | ------------------------- |
| q8_0     | llama.cpp, default      | 6.0e-2 / 2.5e-2        | 2.4e-2 / 5.1e-2           |
| q8_0     | infr, `gpu-kv-q8-float` | 1.7e-2 / 4.1e-2        | 1.5e-2 / 1.4e-2           |
| f16      | llama.cpp, default      | 6.7e-3 / 1.1e-2        | 5.6e-3 / 4.5e-3           |
| f16      | infr, `gpu-float`       | 3.2e-5 / 6.2e-5        | 3.9e-5 / 9.4e-6           |

The tolerance harness gates YaRN's float runs against the emulated reference and
skips the quantized ones (`docs/testing/gpu-tolerance/yarn-and-depth.md`, "Under
YaRN").

Refused when the model loads, each error naming the key:

- `rope.scale` or `rope.yarn_orig_ctx` set while `rope.scaling` is `file` (so a
  typo cannot silently do nothing); `yarn` without a `rope.scale`; a
  `rope.scale` that is not above 1; a `rope.yarn_orig_ctx` of 0. A bad value in
  the environment is an error too.
- Any arch other than qwen2, qwen3, qwen3moe and smollm3.
- A file that already scales its rope: one declaring `yarn` (or `linear` with a
  factor other than 1, which these archs refuse on their own), or carrying a
  `rope_freqs.weight` tensor. Two scalings would compound where llama.cpp
  applies one, so there is no silent override; set `rope.scaling = file`.
- A file whose `rope.scaling.yarn_ext_factor` is 0, which llama.cpp then runs as
  plain `linear` scaling, not YaRN.
- A rope narrower than the head, as for a file declaring YaRN: the magnitude
  reaches the attention score, which is exact only when the rope covers the
  head.

The configuration is shared with the speculative draft model (`spec.draft`,
`INFR_SPEC_DRAFT`), which loads under the same `rope.*` keys, so the opt-in
applies to the draft too: a draft of an arch that does not take it, or one that
already scales its rope, is refused.

smollm3 rotates three layers in four; every fourth is NoPE, which llama.cpp
ropes with `n_rot = 0`, so YaRN's magnitude never reaches it. infr gives that
layer the plain score scale and no divisors, and the rope layers the YaRN ones.

**Rope scaling a model file declares.** llama.cpp applies it in one generic path
for every arch (`llama_model::load_hparams` to `cparams` to `ggml_rope_ext`):
`yarn` stretches the low-frequency pairs by the factor and scales q·k by
`1 + 0.1·ln(factor)`; `linear` divides every angle by the factor. Both apply at
every position, short prompts included. Per layer,
`llama_model::get_rope_freq_scale` uses `rope_freq_scale_train_swa` (default 1)
on sliding-window layers, so gemma3's local layers stay unscaled. A file that
declares a rope format infr does not apply is refused at load, never run on
plain RoPE. What the real models of each arch declare, surveyed 2026-12-06
(official `config.json` files, gated ones through the unsloth mirrors,
llama.cpp's converter and loaders, cached and range-read GGUF headers; not every
size of every family):

| Arch                                                       | Declares                                                  | infr          |
| ---------------------------------------------------------- | --------------------------------------------------------- | ------------- |
| qwen2, qwen3, qwen3moe (Prism Bonsai)                      | `yarn` factor 4, original ctx 8192 / 16384                | applied       |
| gemma3 4B / 12B / 27B                                      | `linear` factor 8 (global layers)                         | applied       |
| llama, llama4                                              | `llama3` scaling, converted to `rope_freqs.weight`        | applied       |
| gemma4, lfm3                                               | partial rope as `rope_freqs.weight`, sliding-window theta | applied       |
| qwen35 / qwen35moe                                         | interleaved sections, no scaling                          | text correct  |
| gpt-oss                                                    | `yarn` factor 32, original ctx 4096                       | applied       |
| deepseek2 / 32 / 4, mistral4                               | `yarn` (V4 on compressed layers only)                     | applied       |
| mistral3 (Ministral 3 3B)                                  | `yarn` factor 16, original ctx 16384, log multiplier 1    | applied       |
| smollm3, ernie4_5, qwen2, official qwen3, bitnet, deepseek | none (bitnet: `linear` factor 1)                          | nothing to do |

Refused at load (`refuse_unapplied_rope` in
`crates/infr-llama/src/config/refusals.rs`, with a test per rule), each error
naming the arch and the key, type or factor:

- a declared scaling that changes an angle on an arch that does not apply it: an
  absent `rope.scaling.type` reads as `linear`, as in llama.cpp, and `none` or
  an absent, zero or unit factor (`rope.scaling.factor`, else
  `rope.scale_linear`) scales nothing, so bitnet's `linear` 1 loads. `yarn` is
  applied on qwen2 / qwen3 / qwen3moe / gpt-oss / mistral3
  (`yarn::Yarn::declared`) and refused on every other arch but deepseek2 /
  mistral4 / deepseek32 / deepseek4, and on the archs of `Yarn::declared` but
  mistral3 so is a `yarn` whose `rope.scaling.yarn_ext_factor` is 0 (plain
  `linear` to llama.cpp), and on all of them one whose rope is narrower than the
  head (the magnitude reaches the attention score, exact only when the rope
  covers the head). deepseek2 / mistral4 / deepseek32 apply `yarn` only, so a
  `linear` factor there is refused too; it would need the angle divisor and
  `deepseek2.cpp`'s score scale: `attn_factor_org = attn_factor·(1 + 0.1·ln f)`,
  `mscale = attn_factor_org·(1 + 0.1·log_mul·ln f)` and
  `kq_scale = mscale² / √d`, where infr's non-YaRN `mla_scale` is
  `rope_attn_factor² / √d`. deepseek4 keeps its own check (none, linear and yarn
  on its compressed tiers);
- on deepseek2 / mistral4 / deepseek32, unless the type is `none`, a factor that
  is not a finite positive number with a finite reciprocal; and, with or without
  YaRN, a rope magnitude or MLA score scale that overflows f32 (from
  `rope.scaling.attn_factor` alone, say);
- `linear` scaling with a `rope.scaling.yarn_ext_factor` above 0 (llama.cpp then
  ramps the angles and scales their magnitude as YaRN does), or with a
  `rope.scaling.yarn_attn_factor` other than 1 (llama.cpp scales every rope's
  cos and sin by it even without a ramp): infr applies both only to a `yarn`
  file;
- `longrope`, a type llama.cpp does not know, and the `rope_factors_long` /
  `rope_factors_short` tensors, on any arch;
- `rope.scaling.attn_factor` other than 1 outside deepseek2 / 32 / 4, mistral4
  and the YaRN archs above (llama.cpp multiplies every rope's cos and sin by
  it);
- `rope.dimension_count_swa` other than the rope dimension outside gemma4 (the
  only arch infr reads it for; `get_rope_params` ropes sliding-window layers
  over it).
- on gpt-oss, a `rope.freq_base_swa` other than `rope.freq_base` under YaRN,
  which infr applies at one base;
- `rope.freq_base_swa` other than `rope.freq_base` where llama.cpp reads it and
  infr does not: llama4's chunked layers, and gemma files without a sliding
  window (infr reads it for gemma's sliding-window files and lfm3);
- qwen35 / qwen35moe `rope.dimension_sections` that is missing, holds a
  non-integer or a length other than four (llama.cpp's required
  `get_key_or_arr`), or leaves a rotary pair to the fourth interleaved M-RoPE
  stream, which llama.cpp never rotates for text (`imrope_unrotated_pair`; the
  real `[11, 11, 10, 0]` over 32 pairs loads);
- a `rope.scaling.type` that is not a string (llama.cpp's typed read throws).

deepseek2 / deepseek32 / glm-dsa / mistral4 / mistral-large4 take their factor
where llama.cpp does (`rope.scaling.factor`, else `rope.scale_linear`, zero as
none), so the refusal and the parse read the same value, and read
`rope.scaling.yarn_beta_fast` / `yarn_beta_slow`, `yarn_ext_factor` and
`yarn_attn_factor` as llama.cpp does (`llama_model_base::load_hparams` and
`llama-context.cpp`): the last applies only when the extrapolation factor is 0.

A `mistral3` file's `yarn` takes every key above and
`rope.scaling.yarn_log_multiplier` as `mistral3.cpp` and llama.cpp's generic
loader read them: a multiplier other than 0 divides the magnitude, and an
extrapolation factor of 0 makes the scaling linear with `yarn_attn_factor` as
the rope's factor. `rope_freqs.weight` is applied too, but not beside YaRN, and
`yarn_ext_factor` above 0 or a `yarn_attn_factor` other than 1 without a `yarn`
type is refused, as are a negative or NaN `yarn_beta_fast` / `yarn_beta_slow`
and `attention.causal = false` (the Nemotron embedding models).

The owner's rule (2026-12-06): refuse flat out any rope format infr does not
apply, and support every format real models of the listed architectures use.

**`[chat]`** — chat prompt rendering (`infr run`, `infr serve`). One knob:
`template_file` (`INFR_CHAT_TEMPLATE_FILE`, `--chat-template-file <PATH>`,
default unset) — path to a Jinja2 chat-template file that replaces the model's
embedded `tokenizer.chat_template` and lets a model without one run. A relative
path inside a config file resolves against that config file's directory;
`INFR_CHAT_TEMPLATE_FILE`, `--chat-template-file` and `--set` stay relative to
the working directory. Read and syntax-checked once at startup (held to the 256
KiB template limit, UTF-8 required), failing with an error naming the file if it
cannot be read or parsed.

**`[debug]`** — poison/barrier/dump switches: `coopmat` (print the enumerated
and chosen coopmat shapes — useful on Intel Arc), `bda_chunk`, `wide_dispatch`,
`chat`, `moe_counts`, `moe_counts_dump`, `poison_uninit`, `barrier`,
`full_barrier`, `cpu_op_hash` (`INFR_CPU_OP_HASH=<path>`: the CPU interpreter
appends a hash of every tensor each op reads and writes, for diffing two runs to
the first op that differs).

## The `INFR_*` keys that are deliberately NOT config

Some `INFR_*` keys keep reading the environment directly, because a runtime
`Config` has nothing to carry them: test and development fixtures and
measurement probes. The authority is `manifest::NOT_MIGRATED` in
`crates/infr-core/src/config/manifest.rs`, which gives each key's reason and the
file that reads it; the drift test `manifest_matches_the_tree` fails when a key
appears in the tree without an entry in `KEYS`, `NOT_MIGRATED` or `NOT_KNOBS`,
and when a `NOT_MIGRATED` or `NOT_KNOBS` entry is one that nothing in the crates
spells, the lists themselves aside. The table below gives examples of the
groups, not every key; `NOT_MIGRATED` is the authority:

| Group                                 | Keys (see `NOT_MIGRATED` for the full list)                                                                                                 |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| llama.cpp fixtures                    | `INFR_LLAMA_DIFFUSION_CLI`, `INFR_LLAMA_FIXTURE_OUT`, `INFR_LLAMA_DEBUG`                                                                    |
| EXL3 oracle fixtures                  | `INFR_EXL3_DUMP`, `INFR_EXL3_DUMP_MODEL`, `INFR_EXL3_TENSOR_DUMP`                                                                           |
| UMA placement probe                   | `INFR_UMA_PROBE_MIB`, `INFR_UMA_PROBE_ROUNDS`, `INFR_UMA_PROBE_DIR`                                                                         |
| WDDM budget probe                     | `INFR_WDDM_PROBE_MIB`, `INFR_WDDM_PROBE_STEP_MIB`, `INFR_WDDM_PROBE_HOLD_SECS`, `INFR_WDDM_PROBE_WAIT_SECS`, `INFR_WDDM_PROBE_RESERVE_FILL` |
| CPU math benchmark                    | `INFR_MATH_BENCH_CPU_ELEMENTS`, `INFR_MATH_BENCH_CPU_REPS`                                                                                  |
| int8 and activation-quant accuracy    | `INFR_ACC_*`, `INFR_AQ_*`                                                                                                                   |
| Golden blessing, model-specific tests | `INFR_BLESS`, `INFR_OP_HASH_BLESS`, `INFR_DSV4_*`, `INFR_L4_*`                                                                              |
| Metal probes                          | `INFR_METAL_MOE_ROWS`, `INFR_METAL_MOE_REPS`                                                                                                |
| Tolerance, precision and probe runs   | `INFR_TOL_*`, `INFR_PRECISION_MODELS`, `INFR_PROBE_*`, `INFR_REFCACHE_*`                                                                    |

`INFR_TEST_GGUF` (points `infr-gguf`'s tests at a `.gguf` on disk) and
`INFR_TEST_MODEL` (overrides the HF-cache lookup for the model-backed tests) are
fixtures of the same kind, read straight from the environment and allowed by the
env-read guard's `FIXTURE_KEYS` in `config/tests.rs` rather than listed in
`NOT_MIGRATED`.

Two related notes. `INFR_DIFFUSION_VISUAL` is also not a `Config` field — since
it only steers CLI presentation it became the plain flag
`infr run --diffusion-visual`, whose clap `env =` fallback keeps the old
spelling working: it takes `1` or `force`, not the boolean words, and refuses
any other value. `INFR_LAUNCH_BIN` is likewise CLI-only: the `env =` fallback of
`infr launch --bin`, the harness binary the launcher runs. And `INFR_CPU` /
`INFR_METAL` are **dead**: they were removed as backend selectors with no
aliases. Use `--dev cpu` / `--dev metal`, or `INFR_DEV=cpu` / `INFR_DEV=metal`.

## Library callers

`Config` is a value, not a global. Build one and hand it out:

```rust
use infr_core::config::{Config, ConfigOverrides};
use std::sync::Arc;

// The full four-layer resolve (file + env + the CLI overrides you pass).
let cfg = Arc::new(Config::load(&ConfigOverrides::default())?);

// Or construct exactly what you want — no environment, no file, no ordering hazard.
let cfg = Arc::new(Config { kv: infr_core::config::KvCfg { slots: 8, ..Default::default() },
                            ..Default::default() });
```

Backends take it at construction (`VulkanBackend::new_with(cfg)`,
`Backend::new_with(device_id, cfg)`, `CpuBackend::new_with(cfg)`), and
`Config::load_from_env()` is the defaults-plus-environment fold for a caller
that wants the environment honoured but no config file. It returns a `Result`: a
malformed `INFR_*` value is an error, not a default.
