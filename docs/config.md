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
| 3. Environment         | `INFR_*`                               | Same names as always — nothing was renamed.          |
| 4. CLI flags (highest) | `--dev`, `--ctx`, `--temp`, …, `--set` | A dedicated flag beats a `--set` for the same field. |

Two consequences worth knowing:

- **Every documented `INFR_*` variable still works.** The campaign that
  introduced `Config` changed _where the value goes_, not what you type. Your
  existing `INFR_PROF_OPS=1 infr bench …` scripts are unaffected.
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
`--set` takes: `[kernels.vulkan] gemm_warp = false` is
`--set kernels.vulkan.gemm_warp=false`.

The file speaks the **positive** field names. Where the environment has an
`INFR_NO_*` disable-switch, the config has the thing being enabled, defaulting
to `true`:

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
gemm_warp = false    # NOT `no_gemm_warp` — INFR_NO_GEMM_WARP's field, inverted

[multi]
pipeline = [0, 1]    # or ["Vulkan0", "Vulkan1"]

[serve]
max_tokens_cap = 8192
stats_interval_secs = 10  # throughput line every 10 s; 0 turns it off
```

Value grammars: booleans accept `true`/`false` (and `1`/`0`, `yes`/`no`,
`on`/`off` from `--set`); sizes take the shared `8192` / `256k` / `50%` grammar;
device lists take an array of indices or `VulkanN` strings; an `Option` field is
cleared with `""` or `"none"`.

### Unknown keys warn; wrong types fail

An unrecognized key — or a whole unrecognized section — is **warned about on
stderr and ignored**, with a did-you-mean:

```
[infr] config: unknown key `bogus` (ignored)
[infr] config: unknown key `kernels.vulkan.gemm_wrap` (ignored) — did you mean `kernels.vulkan.gemm_warp`?
```

That is deliberate: a config file written for a newer infr must not hard-fail on
an older binary, and removing a knob must not break everyone who has it in their
file. Typo protection comes from the warning line.

A **known** key given a value that does not parse into its type is a hard error:

```
Error: config `device.ctx`: expected a size/count like 8192, 256k or 50% (got "banana")
```

The environment is as strict: an `INFR_*` number, size or MiB count that does
not parse is a hard error at startup, on every subcommand, naming the variable
and the value (`INFR_CTX=banana`, or `INFR_REQUEST_TIMEOUT_SECS=30s` where a
plain number is expected). It never falls back to the default, so a typo in a
limit cannot leave the server without one. Where `0` means nothing, it is
refused too: `INFR_UBATCH_PARALLEL`, `INFR_KV_SLOTS`, `INFR_MAX_TOKENS_CAP`,
`INFR_SERVE_MAX_BODY_BYTES`, and a `INFR_BDA_CHUNK_*` below 2. `INFR_UBATCH=0`
stays accepted as "pinned, no usable height", as `--ubatch 0` is. The device
lists, `INFR_SUBMIT_DISPATCHES`, `INFR_GPU_WAIT_TIMEOUT_MS`, `INFR_VRAM_LIMIT`,
`INFR_CPU_MAX_TIER` and `INFR_TUNE` (see
[Vulkan kernel tuning](#vulkan-kernel-tuning)) are strict the same way. Presence
and flag keys accept any value, and a free-string, path or KV dtype value is
read as given.

### Diagnostics announce themselves

If the **file** turns on a `prof.*` or `debug.*` knob, infr prints one line at
startup naming the file and the fields:

```
[infr] config: /home/you/.config/infr/config.toml enabled diagnostics: prof.ops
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
  `INFR_NO_GEMM_WARP` is `kernels.vulkan.gemm_warp=false`.
- An **unknown** path is a hard error with a did-you-mean (unlike the file layer
  — you typed it for this run, so silently ignoring it would give you a wrong
  answer with no second chance to notice):
  ```
  Error: unknown config path `kernels.vulkan.gemm_wrap` — did you mean `kernels.vulkan.gemm_warp`?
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

`--config` and `--set` are global. The rest are on `run` / `serve` (device flags
also on `bench`); `infr <cmd> --help` is the authority.

| Flag                     | Config path         | Env             |
| ------------------------ | ------------------- | --------------- |
| `--dev`                  | `device.dev`        | `INFR_DEV`      |
| `--ctx`                  | `device.ctx`        | `INFR_CTX`      |
| `-u` / `--ubatch`        | `device.ubatch`     | `INFR_UBATCH`   |
| `-t` / `--threads`       | `device.threads`    | —               |
| `--temp`                 | `sampling.temp`     | `INFR_TEMP`     |
| `--top-k`                | `sampling.top_k`    | `INFR_TOP_K`    |
| `--top-p`                | `sampling.top_p`    | `INFR_TOP_P`    |
| `--seed`                 | `sampling.seed`     | `INFR_SEED`     |
| `--max-new`              | `sampling.max_new`  | `INFR_MAX_NEW`  |
| `--no-think` / `--think` | `sampling.no_think` | `INFR_NO_THINK` |

`device.threads` has no `INFR_*` twin — it is published as `RAYON_NUM_THREADS`,
because rayon's global pool has no other input.

## What is tunable

The authority is
[`crates/infr-core/src/config/manifest.rs`](../crates/infr-core/src/config/manifest.rs):
every `INFR_*` key, the config path it lands on, and its value grammar, in one
table that the tests check against the tree. `Config::all_paths()` is the full
path list. What follows is the shape plus the knobs people actually reach for.

**`[device]`** — which GPU (`dev`), how much context (`ctx`), the prefill
micro-batch (`ubatch`, `ubatch_parallel`), CPU `threads`, and two low-level
device knobs (`submit_dispatches`, the submit splitter's starting cap and kill
switch, see [Vulkan kernel tuning](#vulkan-kernel-tuning), and
`gpu_wait_timeout_ms`, below). The subgroup width is the `device.sg_pref` tuning
parameter.

**`device.gpu_wait_timeout_ms`** (`INFR_GPU_WAIT_TIMEOUT_MS`, default 120000) is
the longest the Vulkan backend waits for one piece of submitted GPU work. A wait
that runs past it, or meets a lost device, is an error naming the submit it
waited on (its dispatch count and first and last kernel), how long it waited,
the fence's state and, on a lost device that offers `VK_EXT_device_fault`, the
driver's fault report. The backend is then unusable: every later call returns
the same error without touching the device, and teardown leaks rather than frees
what the GPU may still be using. `infr run` prints it and exits non-zero;
`infr serve` fails that request and every later one on that model with the same
error, so restart the server. `0` waits forever (for debugging). Any other value
below 5000 is refused when the backend is created: that floor is a guard against
a typo (a value meant in seconds), NOT a safe setting, since legitimate waits
far longer than 5 s have been measured. One wait can cover several pipelined
forward segments, so heavy chunks on a slow device make long waits. Measured
with a temporary log (not in the tree) of every successful wait:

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
(`docs/plan/12-low-capability-vulkan.md`). What the backend can and cannot
detect about dropped work is in `docs/backlog.md` B222.

**`[sampling]`** — `temp` (0 = greedy), `top_k`, `top_p`, `seed`, `max_new`,
`ignore_eos`, `no_think`. **Provenance matters here**: `infr run` / `infr serve`
fill `temp` / `top_k` / `top_p` / `max_new` from the model's own recommended
sampling (an arch-family table, then any `generation_config.json` beside the
model, then the GGUF's own `general.sampling.*` keys, the last one winning) only
for knobs that **no layer specified**. Putting `temp` in your config file pins
it and suppresses that fallback. The `Config` defaults, which library callers
get, are greedy: `temp = 0.0`, `top_k = 20`, `top_p = 0.95`, `max_new = 2048`.
On `serve` these are the server defaults — a per-request OpenAI
`temperature`/`top_p` still overrides them. Accepted ranges, checked after all
layers are merged (file, `INFR_*`, flags and `--set`) and the same as the
server's request check: `temp` 0 to 2, `top_p` 0 to 1, both ends included. A
`NaN`, an infinity or a value outside the range is a startup error naming the
key: ``config `sampling.temp`: must be between 0 and 2, got NaN``.

**`[kv]`** — cache element format (`type_k` / `type_v`), prefix-cache `slots`,
the sliding-window `ring`, and the host-overflow trio (`overflow`,
`overflow_vram_mb`, `overflow_reserve_mb`) that spills KV to system RAM when
VRAM runs out. Under `overflow` an explicit context that no cache format fits
beside the weights keeps its window with the part of the cache that does not fit
in system RAM, and an auto-sized one is clamped first and spills only at the
1024-token minimum; a window that fits is sized exactly as without the flag. A
spilled cache leaves free the device memory the rest of the run is priced to
need, plus `overflow_reserve_mb` (unset: nothing extra), and runs at the
shortest prefill chunk unless `INFR_UBATCH` pins one. `overflow_vram_mb` caps
the cache's device memory, to force a spill on a model that fits. `overflow`
does nothing on a unified-memory GPU, which counts system RAM in the same
budget, nor on a driver without `VK_EXT_memory_budget`, where the free memory
measured after the load does not see what infr has allocated.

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

**`[kernels]`** — two backend-independent graph-shape gates (`qkv_fuse`,
`gated_rmsnorm`) plus one sub-section per backend. Everything under them is a
kernel **tier** override: the engine picks the best tier the device supports,
and these exist to force one off when bisecting a correctness or perf problem.

- **`[kernels.vulkan]`** (the biggest section): capability masks (`coopmat`,
  `f16`, `i8_dot`), the `force_wave64` testing knob (runs the wave64 path that
  AMD GCN takes on a device that can pin 32), GEMM/GEMV tiers (`gemm_warp`,
  `mmq`, `mmv`, `mrow`), and the plumbing switches (`push_desc`,
  `pipeline_cache_disk`, `no_replay`, `no_vram_guard`, `act_recycle_mb`, the BDA
  chunk caps). Note `f16 = false` also disables coopmat regardless of `coopmat`,
  matching `INFR_NO_F16`'s effect today. The hardware-shaped numbers (split
  counts, thresholds, rows per workgroup, subgroup pins) are per-device tuning
  parameters, set under `[kernels.vulkan.tune]`; see the next section.
- **`[kernels.metal]`** — the Apple backend's native/CMM/RT kernel families per
  dtype, plus `deltanet`, `moe` and `pipeline_cache` (persist the compiled
  `MTLComputePipelineState`s as an `MTLBinaryArchive` under `~/.cache/infr`, so
  a launch does not re-run the driver's AIR → GPU-ISA back end for every kernel;
  the MSL → AIR front end is not cacheable and still runs every launch). Like
  `kernels.cpu.reference` it has no `INFR_*` twin.
- **`[kernels.cpu]`** — `spin` (spin-pool idle ceiling), `spinpool`,
  `repack_mb`, `reference` (the bit-reference kernel path, which has no `INFR_*`
  twin and never had one), and `core_spread` (keep the spin pool's threads, and
  the thread running the graph, on one logical processor per allowed core so no
  two share a core's SMT siblings; only when the threads fit one per allowed
  core; Windows only, no `INFR_*` twin), and `max_tier` (`INFR_CPU_MAX_TIER`:
  the widest SIMD tier the CPU backend's kernels and `infr_core::math`'s slice
  functions may run, `scalar`; `avx2`, `avx512` or `avx512vnni` on x86-64;
  `dotprod` on aarch64, instead of the widest the CPU has; every tier gives the
  same bits, so it changes only speed. On a build without FMA (the released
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
  task runs over those rows at a time) and `prefill_span`
  (`INFR_CPU_PREFILL_SPAN`: tokens one pass over the whole weight takes). Each
  unset is sized from the caches one compute thread gets, read from the OS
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

**`kernels.vulkan.vram_limit`** (`INFR_VRAM_LIMIT`, the size grammar: `4g`,
`1536m`, or a percentage of the device's own figure) makes a Vulkan device
report no more memory than the limit: its total becomes the limit, and its free
memory the limit less what the device already reports as not free. On a device
with a live budget (`VK_EXT_memory_budget`) that is this process's memory, other
processes', and whatever part of the heap the driver keeps out of the budget it
hands out; without one it is nothing, and the free figure is the whole limit.
The context fit, the KV format rungs, the placement budgets and the allocation
guard all read those figures, so a run budgets and is refused as it would be on
a device that small, while still running on the real GPU. It exists to test
memory pressure on a device with room to spare. It only lowers: a limit at or
above the device's memory does nothing. Zero is refused (a limit of nothing is
never meant; unset it for no limit), as is a value that is not a size. It
applies to each device a run opens, to the figure the guard counts there (the
device-local heaps on a discrete GPU, every heap on an integrated one).
`infr devices` prints the limit under each device it lowers, a run's startup log
says what it budgets against beside the device's own figure, and the guard's
refusal, the `ctx clamp` warning and the "no usable KV cache fits" refusal label
their figures as limited. `infr serve`'s `/status` reports the limited figures
without saying so.

**`kernels.vulkan.act_recycle_mb`** (`INFR_ACT_RECYCLE_MB`, a MiB count, default
64; `0` turns it off) is how much device memory the Vulkan backend keeps back,
allocated, for the per-forward activation buffers. A forward allocates the same
transient buffers and frees them all, and gpu-allocator destroys a shared block
the moment its last buffer goes (except the last open block of a memory type),
so a forward that fills several blocks opened and destroyed them every time.
With the cache on, a dropped activation buffer in a shared block is held
instead, and the next request of exactly its size takes it back; a forward whose
buffers repeat then never reaches gpu-allocator. Held buffers beyond the budget
are freed oldest first, so sizes that do not repeat (a last prefill chunk, a
depth-dependent buffer) cannot pile up. The held bytes stay counted where
gpu-allocator's blocks are (`device_used`, the pool blocks) and are not counted
as live activations; `INFR_PROF_VRAM=1` prints them as `held for reuse`. They go
back to gpu-allocator when an allocation is refused or fails (it is then tried
once more), when a KV buffer is refused for the allocation count, when a
unified-memory spill decision needs the room, and when the backend is torn down.
Readings of the device's free memory (`VulkanBackend::vram`, so `infr serve`'s
`/status`, the context fit and the placement planners) add them to what they
report, as an upper bound on the room they give, and change nothing. KV,
weights, staging, readback and the buffers large enough to be dedicated
allocations are never held. The default covers the per-forward transient set of
most of the models it was measured on, not every one (the exception that is
known is recorded as B-ACT-RECYCLE-MX550-CHURN in `docs/backlog.md`).

### Vulkan kernel tuning

Every hardware-shaped number a Vulkan kernel choice depends on — a split count,
a size threshold, rows per workgroup, a pinned subgroup width — is a **tuning
parameter**, named `family.param` (and `family.param@qualifier` where it varies
by quant format, e.g. `mmv_mw.decode_int8@q4_k`). `infr tune list` names every
one, with its range, its default rule and its value on your device;
`infr tune show` prints the device, the key the table matched it by, the matched
table rows, and each value with the level it came from:

```
$ infr tune show --dev Vulkan0
device:  AMD Radeon RX 7900 XTX (AmdRdna3, AMD_PROPRIETARY)
match:   vendor=amd arch=AmdRdna3 driver=AMD_PROPRIETARY integrated=false device_id=0x744c cu=96 subgroup=32-64 driver_version=0x800161
hash:    0d6200b5
rows:
  amd-proprietary-split-k [class row, maintainer] sets split_k.scale_by_cu
  amd-proprietary-i8cm-kq [class row, maintainer] sets gemm_i8cm_kq.enabled
  amd-proprietary-rx7900xtx-llc [device row, maintainer] sets device.llc_bytes

device.sg_pref               32         default
device.i8_dot                true       default
device.llc_bytes             100663296  device row amd-proprietary-rx7900xtx-llc
...
```

`--json` prints the same as a document. The `hash` is also in the device banner
(`tune:0d6200b5`), so a log says whether two runs tuned alike. It covers every
value the facts, the rows and the settings decide, and leaves out a measured
figure at its default (`device.llc_bytes`, below), so the same card, driver and
settings hash alike however a measurement came out.

`infr tune check <model>` says whether the device, with the values in effect, is
still within tolerance of the CPU reference on that model: run it after forcing
a parameter (`INFR_TUNE=…` or `--set kernels.vulkan.tune.…` on the same command
line), after a driver update, or on hardware no table row was written for. It
needs a model that has rows in the tolerance table, exits 0 within tolerance and
3 outside it, and takes `--dev` and `--json` like `show`
([`testing/gpu-tolerance.md`](testing/gpu-tolerance.md), "The command").

`infr tune audit` audits the built-in Vulkan tuning table (`table.toml`) offline
against the built-in device fixtures without opening a GPU. It warns on
redundant row entries that already equal the resolved value without the entry,
and lists non-default `(param, value)` pairs set by two or more rows (marking
cross-tier integrated + discrete spans) whose generic default should be reviewed
for promotion.

Four parameters carry kernels and choices contributed from an RX 580 under RADV
(PRs 105 to 107 and 112). `gemv.kq_fma` and `attn_split.decode_min_chunk`
default to what was measured there on that class of device only, so every other
device runs what it ran before them (but for the NVIDIA MX550 and integrated
Intel Xe1 `gemv.kq_fma` rows below); `gemm.kq_fma` is off everywhere unless set;
`queue.family` is on wherever it applies:

- `gemv.kq_fma` turns on the fp32 decode GEMVs (`native_gemv_kq_fma` for
  Q4_K/Q6_K with its MTP verify twin, `linear_f32_mo`, one-row bf16). Default:
  on where the driver does not report an accelerated packed int8 dot
  (`dot_accelerated` in `infr tune show --json`), on the NVIDIA MX550 by a
  device row (`nvidia-mx550-gemv-kq-fma`), and on integrated Intel Xe1 under
  Mesa ANV by a class row (`intel-xe-lp-anv-integrated-gemv-kq-fma`).
- `gemv.kq_warp` turns on the 1-warp (32-lane), zero-barrier fp32 Q4_K/Q6_K
  decode GEMV (`native_gemv_kq_warp`) and its bit-identical multi-row MTP verify
  twin (`native_gemv_kq_warp_mrow`), taking precedence over `gemv.kq_fma` for
  Q4_K/Q6_K decode and MTP verify while leaving `linear_f32_mo` and one-row
  `linear_bf16` under `gemv.kq_fma`. Default: off, enabled on the NVIDIA MX550
  by a device row (`nvidia-mx550-gemv-kq-warp`) and on integrated Intel Xe1
  under Mesa ANV by a class row (`intel-xe-lp-anv-integrated-gemv-kq-warp`).
- `gemv.kq_warp_rows` selects the number of output rows per workgroup for
  `native_gemv_kq_warp` and `native_gemv_kq_warp_mrow` (`2` or `4`). Default:
  `2`.
- `gemv.bf16_dot` turns on the opt-in native bfloat16 dot-product BF16
  decode/multi-row GEMV (`native_bf16_dot`, `native_bf16_dot_res`,
  `native_mrow_bf16_dot`, built from `native_gemv_bf16.comp -DUSE_BF16_DOT`),
  gated on `caps.f16 && caps.bf16 && caps.bf16_dot`. Takes precedence over
  `gemv.subgroup_rotate` when both are enabled. Default: `false`.
- `gemv.subgroup_rotate` turns on the opt-in `VK_KHR_shader_subgroup_rotate`
  butterfly reduction for the BF16 decode/multi-row GEMV (`native_bf16_sgrot`,
  `native_bf16_sgrot_res`, `native_mrow_bf16_sgrot`, built from
  `native_gemv_bf16.comp -DUSE_SGROT`), gated on `caps.subgroup_rotate`.
  Overridden by `gemv.bf16_dot` when both are enabled. Default: `false`.
- `gemv.coopvec` turns on the opt-in `VK_NV_cooperative_vector` F16 decode
  (`m = 1`) GEMV (`native_f16_coopvec`, `native_f16_coopvec_res`, built from
  `native_gemv_f16_coopvec.comp`, `M = 16, K = 32`), gated on
  `caps.f16 && caps.coopvec_f16_f32`, `in_f % 32 == 0 && out_f % 16 == 0`, and
  64-byte BDA alignment (unsupported shapes fall through cleanly to `linear_f16`
  / `linear_res`). `caps.coopvec_f16_f32` (`cvecf16:y` on the startup banner)
  means the device lists an F16-input / F16-matrix / F32-result entry in
  `vkGetPhysicalDeviceCooperativeVectorPropertiesNV` and has the
  `vulkanMemoryModel` feature, beyond the `cooperativeVector` feature bit
  (`cvec:y`). Activations are rounded to f16 on the way in, so one past 65504
  becomes inf. Default: `false`.
- `moe.coopvec` turns on the opt-in `VK_NV_cooperative_vector` MoE expert GEMV
  over an F16 expert bank (`native_idm_f16_coopvec`, built from
  `native_gemv_id_f16_coopvec.comp`, `M = 16, K = 32`), for MoE decode and the
  small-batch MoE path (`moe.small_m`) alike, in place of the float
  `native_idm_f16` build. Gated on `caps.f16 && caps.coopvec_f16_f32`,
  `in_f % 32 == 0 && out_f % 16 == 0`, and a 64-byte aligned arena base and
  per-expert byte stride; anything else keeps `native_idm_f16`. As with
  `gemv.coopvec`, activations are rounded to f16 on the way in, so one past
  65504 (an unnormalised down-projection input can get there) becomes inf.
  Unvalidated on hardware (compile-checked and `spirv-val`-validated;
  `moe_f16_coopvec_gemv_matches_host` is the parity test). Default: `false`.
- `gemm_bf16cm.enabled` turns on the opt-in native bfloat16 cooperative-matrix
  prefill GEMM (`native_gemm_warp -DBF16CM`), gated on `caps.bf16_coopmat`.
  Default: `false`.
- `gemm_f8cm.enabled` turns on the opt-in experimental FP8 (E4M3)
  cooperative-matrix Q8_0 prefill GEMM (`native_gemm_f8cm_q8_0`), gated on
  `caps.f8_coopmat`. Default: `false`.
- `gemm_f8cm.coopmat2` turns on the opt-in `VK_NV_cooperative_matrix2`
  in-fragment descale epilogue for the FP8 cooperative-matrix Q8_0 prefill GEMM
  (`native_gemm_f8cm_cm2_q8_0`, `native_gemm_f8cm_cm2_q8_0_n128`, built from
  `native_gemm_f8cm_q8_0.comp -DUSE_CM2`), gated on
  `caps.f8_coopmat && caps.coopmat2 && gemm_f8cm.enabled`. Default: `false`.
- `gemm.kq_fma` turns on the fp32 K-quant prefill GEMM (`native_gemm_kq_fma`:
  Q4_0/Q4_K/Q6_K weights dequantized in-shader, f32 activations) on a device
  without cooperative matrices, in place of the int8 GEMMs where the int8 dot is
  live and of the per-row f32 GEMV where it is not. Default: off on every
  device. Where int8 arms run, only those Linears move to f32, and gemma-3
  measured further from the CPU reference with that mix than all-int8; where
  none run, the tile put gemma-3 outside a float row that the per-row GEMV meets
  ([`testing/gpu-tolerance.md`](testing/gpu-tolerance.md), "Mixing f32 and int8
  prefill Linears" and "The fp32 K-quant prefill GEMM in the float runs"). Set,
  it still leaves a shape to the kernels it ran without it when the device's
  shared memory cannot hold the tile, the tile grid would pass
  `maxComputeWorkGroupCount[0]`, or the weight is past the 2³² addressing cap.
  Its split-k sum pass splits its grid in two dimensions past 65,535 workgroups,
  Vulkan's guaranteed minimum, on every device, whatever limit the device
  reports.
- `gemm.kq_fma_split_k` lets that GEMM split its k range across workgroups when
  its tiles alone would leave compute units idle; `splitk_reduce_kahan` sums the
  slices. Off, every shape runs one slice, which changes the last bits. Default:
  on for every device. On the NVIDIA MX550 one slice measured faster, but no row
  sets it there, since `gemm.kq_fma` has no row on that card either
  (B-MX550-FLOAT-FORWARD). The MX550 run used Qwen3-0.6B Q4_K_M with
  `gemm.kq_fma` on, three alternated rounds of `infr bench -r 3` under
  `agent-lock perf`:
  - **pp512:** 1415.7, 1385.2 and 1373.5 t/s with one slice, against 1308.0,
    1275.4 and 1267.6 split.
  - **pp2048:** 1081.7 to 1093.8 t/s with one slice. Split, every round hit the
    card's slow mode (B-MX550-SLOW-MODE) in one rep, with clean reps of 1018.7
    to 1047.6. One slice reaches that mode too, only later: it stalled in 3 of 3
    longer runs (`-r 6`).
  - **Accuracy:** on Qwen3-0.6B, `infr tune check` passes every row both ways.
    That is the only model measured with this parameter alone. gemma-3-1b fails
    its int8 rows under `gemm.kq_fma` with one slice (B-MX550-FLOAT-FORWARD),
    the fp32/int8 mix, not the slice count. One slice moved each configuration's
    checks both ways, the largest moves away being decode `kl_max` 8.3e-6 to
    1.4e-5 on `gpu-float` (bound 8.5e-5) and 5.3e-3 to 6.1e-3 on
    `gpu-kv-q8-float` (bound 0.039).
- `gemm_kq_fma.wide_fill_per_cu` (`0..=64`, default `1`) is the workgroups per
  compute unit the wide (`BN=128`) tile's grid must reach before that GEMM takes
  it over the narrow one; it is taken only where its shared memory fits and
  `out_f` is a multiple of 128 (`0`: whenever those hold). And
  `gemm_kq_fma.split_k_per_cu` (`0..=64`, default `8`) is the workgroups per
  compute unit its split-K aims at (a power of two capped by the kernel, each
  slice whole 256-element blocks; one slice when the grid already reaches the
  aim, and always at `0`).
- `gemv_kq_fma.rows` (`auto`, `4` or `8`) pins the output rows per workgroup of
  `native_gemv_kq_fma` and its MTP verify twin. `auto` (the default) takes 8
  only where that fills the last pass of k-items at least 10% better than 4 and
  leaves `gemv_kq_fma.min_wg_per_cu` (`0..=256`, default `4`) workgroups per
  compute unit.
- `gemv_f32.mo_tpo_log2` (`auto` or `0`..`8`) pins log2 of the threads per
  output of `linear_f32_mo`. `auto` (the default) takes 6 (64 threads) where a
  row gives every thread two vec4s (`in_f / 4 >= 128`), else 5.
- `attn_split.decode_min_chunk` is the fewest keys per chunk of decode split-K
  attention. Default: 16 on a discrete device in the slow class (wave64-only, or
  neither matrix units nor an accelerated int8 dot), 64 elsewhere. It changes
  the last bits of decode attention for every context under 32 times its value.
- `queue.family` chooses the queue family inference submits on (`auto`,
  `compute` or `graphics`). Default: `auto` on every discrete device (PR 106's
  rule, kept by the project owner's decision so that the desktop stays
  responsive), and on an integrated GPU under the AMD Windows driver by a table
  row; described under "Which queue inference runs on" below.
- `logits.decode_row` chooses where the LM head writes a session's decode logits
  row (`auto` or `direct`). `auto` (the default) writes a device-local buffer
  that the host reads through one copy per row it reads, unless the `Readback`
  buffer is itself mapped device-local memory (the Intel Xe1 iGPU), which the
  head writes directly. The Raphael iGPU's `Readback` is not, so `auto` copies
  there, at no measured cost. `direct` always writes the host buffer, with no
  device copy, and the context fit prices no device bytes for the row. Default:
  `auto`; the row `radv-rx7900xtx-logits-direct` sets `direct` for the RX 7900
  XTX under RADV, whose LM head loses its overlap with the work around it when
  it writes VRAM (Qwen3-0.6B `Q4_K_M` `tg128` 618.75 → 653.96 t/s). The per-call
  outputs (the prefill tap, the MTP verify batch and head) always write the host
  buffer. The output is bit-identical either way.

`gemv_id_sg.rows`, `gemv_id_sg.min_out` and `gemv_id_sg.max_out` set the
subgroup expert (id-indexed) decode GEMV's own rows per workgroup (only 2, 4 and
8 have builds; any other value keeps the tree id kernel) and output band.
Defaults: `2`, `2048` and `8192`, the values the dense `gemv_sg.*` parameters
default to, which used to govern this route too. `gemv_sg.enabled = false` still
turns both routes off.

`mmv_mw.fuse_quant` (default `false`) has the one-row int8 decode GEMV quantize
its activations inline (the `_fuseq` builds) instead of a separate `quant_q8`
dispatch, for the formats that have a fused build.

`gemm_proj.warp_min_m` (`1..=max`, default `768`) is the fewest rows that take
the 8-warp `BN=256` f16 projection GEMM (`gemm_proj_warp`) over the 64x64
`gemm_proj`, where `out_f` is a multiple of 256.

`gemm.i8_coopmat_q8` (default `false`) turns on the int8 cooperative-matrix Q8_0
prefill GEMM (`native_gemm_i8cm_q8_0`) where `caps.i8_coopmat` holds and the
accumulator-layout probe recognised the driver's layout.

`gemm.cm8` (default `false`) selects the 8x8x16 f16 cooperative-matrix tile, and
with it the `native_gemm_warp` `_cm8` prefill GEMM, on a device whose only
trusted f16 tile it is and that can pin a subgroup of 16 (Intel Arc / ANV XMX).
The device probe reads it when it picks the f16 tile, after the tuning set is
resolved; where the device has the 16x16x16 tile, or no usable 8x8x16 one, it
changes nothing, and both its line in `infr tune show` and the startup log say
why. Every other cooperative-matrix kernel is built only at 16x16x16 and stays
on its non-coopmat fallback on an 8x8x16 device. Cooperative matrix on Intel
pre-Xe2 is a documented regression in llama.cpp, so it stays off everywhere.

`deltanet.prefill_mode` picks the DeltaNet kernels a batched (two or more rows)
forward takes: `seq` (the default) the token-serial scan with the state in
registers (`deltanet_seq`), `chunked_split` the chunked delta rule with its prep
pass split out, `chunked` the monolithic chunked kernel, and `serial` the
one-token recurrence per row that decode runs. Each falls down that list when
its kernel cannot serve the shape: `deltanet_seq` needs `head_k` 128 and
`head_v` a multiple of `deltanet_seq.ncol`, and the split prep pass needs f16
cooperative matrices. It replaces `kernels.vulkan.dn_chunk_scan`, `dn_chunk` and
`dn_split` (`INFR_DN_CHUNK_SCAN`, `INFR_NO_DN_CHUNK`, `INFR_NO_DN_SPLIT`):
`serial` is what `INFR_NO_DN_CHUNK` did, `chunked` what `INFR_NO_DN_SPLIT` did,
and `chunked_split` what `INFR_DN_CHUNK_SCAN` did.

`attn_decode.enabled` (default `true`) lets the decode split-K pass 1 take the
decode-only `attn_decode` builds where one serves the shape; their output is
bit-identical to the general `attn_partial` builds, which `false` keeps for an
A/B. It replaces `kernels.vulkan.attn_decode` (`INFR_NO_ATTN_DECODE`).

`deltanet_seq.ncol` (2, the state columns one `deltanet_seq` workgroup owns),
`attn_decode.dsw` (32, the lanes that share one key's dot in the decode split-K
pass `attn_decode`) and `attn_decode.wg` (64, that pass's workgroup size) are
`fixed`: `infr tune list` reports them, and only the one value compiled into the
shader has a build.

`mmv_mw.decode_int8@<format>` decides, per weight format, whether a one-row
`Linear` takes the int8 decode GEMV (`native_mmv_mrow_*` at one row, its
activations quantized to int8 per 32-element block) on a device with an int8
dot, and an MTP verify batch the int8 multi-row GEMV, so that the two streams
match; off, both take the dequantizing float GEMVs. The formats are `q4_k`,
`q6_k`, `q2_k`, `q3_k`, `q5_k`, `q8_0`, `q4_0`, `q5_0`, `q4_1`, `q5_1`,
`iq4_nl`, `iq4_xs` and `q2_0`. Default: on for all 13 formats, with a table row
turning `q4_k` off on AMD RDNA4 under RADV (`radv-rdna4-q4k-decode-float`, where
the float GEMV measured faster; `CHANGELOG.md`).
`INFR_TUNE=mmv_mw.decode_int8=false` takes every format off the int8 decode
GEMVs, `=true` puts every one on; `mmv_mw.decode_int8@q4_k=false` one format.
Ordinary prefill does not read it.

`mmv_mw.min_elems` is the fewest weight elements (`in_f * out_f`) that take the
one-row int8 decode GEMV (`0` removes the floor; `max` disables it). Default:
`2097152` (2M, keeping tiny `k`/`v` projections off the int8 decode path where
per-dispatch `quant_q8` overhead dominated on RDNA3), lowered to `0` by built-in
rows for integrated Intel Xe1 under Mesa ANV
(`intel-xe-lp-anv-integrated-mmv-mw-min-elems`) and the NVIDIA MX550
(`nvidia-mx550-mmv-mw-min-elems`).

`mmv_mw.q2_warp` selects the 1-warp (32-lane) int8 dp4a `Q2_0` decode GEMV
(`native_mmv_q2_warp`) and its bit-identical multi-row MTP-verify twin
(`native_mmv_q2_warp_mrow`) for `Q2_0` weights with `in_f % 64 == 0` and
`w_base % 64 == 0`, controlled by `mmv_mw.decode_int8@q2_0`, `mmv_mw.moe_float`,
and `mmv_mw.min_elems`. Accepted values: `off` (default, keeping
`native_mmv_mrow`), `nr2` (32 K-lanes/output, 2 outputs/WG), `k16_nr1` (2×16
K-lanes/output, 2 outputs/WG), or `k16_nr2` (2×16 K-lanes/output, 4 outputs/WG).
Built-in rows set `nr2` on integrated Intel Xe1 under Mesa ANV
(`intel-xe-lp-anv-integrated-mmv-q2-warp`) and `k16_nr1` on the NVIDIA MX550
(`nvidia-mx550-mmv-q2-warp`).

`mmv_mrow.min_elems`, `mmv_mrow.min_m`, `mmv_mrow.narrow_max_m`,
`mmv_mrow.max_m`, `mmv_mrow.max_out_f`, `mmv_mrow.wide_out_f_max` and
`mmv_mrow.m16_wide_out_f_max` set the entry gates and band width ceilings for
the multi-row GEMV (`native_mmv_mrow_*` for int8 on devices with an int8 dot,
and `native_gemv_mrow` for float); a shape in the 2..=8 multi-row band that
misses an int8 gate keeps the dequantizing float multi-row GEMV
(`native_gemv_mrow`), while a shape outside its band (`m > narrow_max_m` with
`out_f > wide_out_f_max` or `out_f > m16_wide_out_f_max`, or `m > max_m`) or in
the 9..=16 band that misses an int8 gate falls through to the tiled GEMM:

- `mmv_mrow.min_elems` is the fewest weight elements (`in_f * out_f`) that take
  the int8 multi-row GEMV (`0` removes the floor). Default: `8388608` (8M),
  lowered to `0` by built-in rows for integrated Intel Xe1 under Mesa ANV
  (`intel-xe-lp-anv-integrated-mrow-int8-small`), integrated AMD RDNA2 under the
  AMD Windows driver (`amd-proprietary-rdna2-integrated-mrow-int8-small`), and
  the NVIDIA MX550 (`nvidia-mx550-mrow-int8-small`).
- `mmv_mrow.min_m` (`2..=16`) is the fewest token rows `m` that take the int8
  multi-row GEMV. Default: `3` (`m = 2` keeps the float multi-row GEMV), lowered
  to `2` by `intel-xe-lp-anv-integrated-mrow-int8-small`,
  `amd-proprietary-rdna2-integrated-mrow-int8-small`, and
  `nvidia-mx550-mrow-int8-small`.
- `mmv_mrow.narrow_max_m` (`1..=16`) is the max token rows `m` taking the narrow
  multi-row GEMV sub-band at any output width before `wide_out_f_max` /
  `m16_wide_out_f_max` apply. Default: `4`.
- `mmv_mrow.max_m` (`2..=16`) is the max token rows `m` admitted to the
  multi-row GEMV bands (setting `8` disables the 9..=16 two-slice int8 band).
  Default: `16`.
- `mmv_mrow.max_out_f` is the strict upper bound on output width
  (`out_f < max_out_f`; `max` removes the ceiling, `0` turns the int8 multi-row
  GEMV off). Default: `65536` (keeps vocab-sized `lm_head` projections on the
  float multi-row GEMV).
- `mmv_mrow.wide_out_f_max` is the inclusive output-width ceiling
  (`out_f <= wide_out_f_max`; `max` removes the ceiling, `0` restricts
  `MROW_BAND` to `m = 2..=4`) for 5..=8 rows (`m = 2..=4` ignores this ceiling;
  the int8 arm still checks `mmv_mrow.max_out_f`). Default: `65536` (promoted
  cross-tier win across RX 7900 XTX, integrated AMD RDNA2 under
  `AMD_PROPRIETARY`, integrated Intel Xe1 under Mesa ANV, and NVIDIA MX550;
  keeps fused `gate+up` projections on multi-row GEMV at `pp8`).
- `mmv_mrow.m16_wide_out_f_max` is the inclusive output-width ceiling
  (`out_f <= m16_wide_out_f_max`; `max` removes the ceiling, `0` turns the
  9..=16-row int8 band off) for 9..=16 rows (the int8 arm still checks
  `mmv_mrow.max_out_f`). Default: `65536` (promoted cross-tier win across RX
  7900 XTX, integrated AMD RDNA2 under `AMD_PROPRIETARY`, and integrated Intel
  Xe1 under Mesa ANV); built-in row `nvidia-mx550-mrow-wide-out-f` explicitly
  opts out to `8192` on the NVIDIA MX550 where 64x64 MMQ beats `m16` at
  `out_f = 13824`.
- `mmv_mrow.prefill_int8@<format>` lets an ordinary (non-verify) batched forward
  of a `Linear` of that weight format take the int8 multi-row GEMV, subject to
  the gates above; `false` keeps it on the dequantizing multi-row GEMV. An MTP
  verify batch follows `mmv_mw.decode_int8` instead, so its stream matches
  decode. Unqualified, it sets every format. Default: `true` for all 13 formats
  with an int8 multi-row arm.

`mmv_mrow.q4k_packed_meta` makes the Q4_K four-output int8 decode GEMV
(`native_mmv_mrow_q4k_o4`, `_o4_m4`, `_o4_m4_res`) read each super-block header
with one 16-byte load instead of six or eight byte reads, by sub-block; the
output is bit-identical. Default: on across all Vulkan devices (promoted after
proving bit-identical wins across AMD RDNA2 iGPUs under AMD Windows and RADV,
integrated Intel Xe1 under Mesa ANV, and NVIDIA MX550, while flat on discrete RX
7900 XTX; [`perf/vulkan-q4k-packed-meta.md`](perf/vulkan-q4k-packed-meta.md)).

`attn_nc_fa.pv_unroll8` picks the P·V loop of the non-coopmat flash prefill
attention (`attn_nc_fa_hd128`, `_hd256`, `_hd512`, the path a device without a
usable f16 cooperative matrix takes). On, it unrolls `PV_UNROLL` keys at a time
inside a loop the driver must not unroll, which avoids the register spill that
the full unroll causes on RADV GCN; off, it takes the `_pvfull` twins
(`-DPV_FULL_UNROLL`), whose plain loop over a block's keys the driver may unroll
whole. Both sum the same products in the same order. Default: on, on every
device; no table row turns it off yet (`CHANGELOG.md` has the measurements).

`attn_nc_fa.gqa_heads` (1, 2 or 4) is how many query heads of one KV group a
workgroup of the non-coopmat flash prefill attention takes. At 1 each workgroup
takes one head's 32-row query tile (16 rows at head dim 512), so the heads that
share a KV head each read the whole K/V prefix; at 2 or 4 (the `_g2` and `_g4`
builds) it takes 16 or 8 rows of each of 2 or 4 heads, 8 or 4 at head dim 512,
so each K/V block it stages serves that many heads. A layer whose heads per KV
head the value does not divide takes the largest of 2 and 1 that does (MHA takes
1). The output is bit-identical to 1. Default: 2 across all Vulkan devices
(promoted after proving bit-identical across all three measured non-coopmat
hardware classes: integrated Intel Xe1 under Mesa ANV, integrated AMD RDNA2
under the AMD Windows driver, and NVIDIA MX550).

`attn_nc_fa.min_head_rows` is the fewest `query rows * KV heads` tiles that take
the non-coopmat flash prefill below 64 query rows, once the cache holds
`attn_flash.min_kv_deep` keys; a smaller prompt stays on the split-K tier, which
spreads its keys over many more workgroups than a few query tiles fill. Models
with few KV heads (gemma-3) are the ones it moves; the unit is rows times KV
heads, so a model with more KV heads crosses it at fewer rows (the measurements
behind the defaults all used a 1-KV-head model). Default: `24`; lowered to `16`
for integrated Intel Xe1 under Mesa ANV
(`intel-xe-lp-anv-integrated-nc-fa-head-rows`) and raised to `28` for the NVIDIA
GeForce MX550 (`nvidia-mx550-nc-fa-head-rows`). The coopmat tiers' floor is
`attn_flash.min_head_rows`, below.

`attn_flash.min_head_rows` and `attn_flash.min_kv_deep` set the small-m deep-KV
entry floors for the flash prefill tiers (64+ query rows take flash at any
depth):

- `attn_flash.min_head_rows` is the fewest `query rows * KV heads` tiles that
  take coopmat flash attention below 64 query rows (and also the ceiling below
  which `attn_mrows` widens to 8 rows at `hd == 128`). Default: `64`.
- `attn_flash.min_kv_deep` is the fewest cached keys for the small-m flash tier
  across coopmat flash, GQA-folded flash (`flash_fold_plan`), and non-coopmat
  flash (`attn_nc_fa`). Default: `8192`; lowered to `1024` for integrated Intel
  Xe1 under Mesa ANV (`intel-xe-lp-anv-integrated-attn-depth-short`) and
  integrated AMD RDNA2 under the AMD Windows driver
  (`amd-proprietary-rdna2-integrated-attn-depth-short`).

`attn_mrows.mode`, `attn_mrows.min_rows`, and `attn_mrows.min_kv` control the
rows-batched split-K attention tier (`attn_partial_mrows_c256`) for small-m
deep-KV prefills:

- `attn_mrows.mode` picks when the tier runs: `auto` where the `min_rows` /
  `min_kv` heuristic below admits the shape, `off` never, `force` wherever the
  kernel serves the shape, bypassing the heuristic (a diagnostic escape).
  Default: `auto`. It replaces `kernels.vulkan.mrows_attn`: `off` is what
  `INFR_NO_MROWS_ATTN` did and `force` what `INFR_MROWS_ATTN` did.
- `attn_mrows.min_rows` (`2..=64`) is the fewest query rows that take the
  rows-batched split-K tier at `attn_mrows.min_kv+` keys (`hd == 128` shapes
  with `rows * nkv < attn_flash.min_head_rows` also enter from 8 rows). Default:
  `12`; lowered to `4` for integrated Intel Xe1 under Mesa ANV
  (`intel-xe-lp-anv-integrated-attn-depth-short`) and integrated AMD RDNA2 under
  the AMD Windows driver (`amd-proprietary-rdna2-integrated-attn-depth-short`),
  and to `2` for the NVIDIA MX550 (`nvidia-mx550-attn-depth-short`).
- `attn_mrows.min_kv` is the fewest cached keys that take the rows-batched
  split-K tier. Default: `8192`; lowered to `2048` for integrated Intel Xe1
  under Mesa ANV (`intel-xe-lp-anv-integrated-attn-depth-short`) and integrated
  AMD RDNA2 under the AMD Windows driver
  (`amd-proprietary-rdna2-integrated-attn-depth-short`), and to `1024` for the
  NVIDIA MX550 (`nvidia-mx550-attn-depth-short`).

`attn_flash.row_own` puts the cooperative-matrix flash prefill's O tile in
loop-carried accumulators (`attn_flash_own`) instead of the shared `Os` slab.
The online-softmax rescale goes through a 1 KB per-subgroup scratch, which drops
the tile's shared memory from 62,208 to 37,632 bytes at 64 query rows and lets
another workgroup fit a WGP. The output is bit-identical to `attn_flash_warp` at
the same split boundaries. Default: off, except on discrete RDNA3, where the
rows `radv-rdna3-flash-row-own` (RADV) and `amd-proprietary-rdna3-flash-row-own`
(the AMD Windows driver) turn it on.

`attn_flash.sg_rows` sends the coopmat flash prefill at head dim 128 over a
bound f16 KV cache to `attn_flash_sg`, in which each of a workgroup's four
subgroups owns 16 query rows outright: their scores and probabilities in a 4 KB
slab of its own, their O in coopmat accumulators across the whole key loop, and
no workgroup barrier. It sums the same products in the same order as
`attn_flash_warp` and `attn_flash_warp_bm32`, so the output is bit-identical,
and it takes 16 KB of shared memory where `attn_flash_warp_bm32` takes 31 KB. At
one split and at several it replaces the warp and `attn_flash.row_own` kernels;
every other flash build keeps the one it takes with the parameter off: another
head dim (`attn_flash`, `attn_flash_partial`), the BDA builds
(`attn_flash.kv_bda`), the staged and dequant-in-flash builds, and
`attn_flash.warp = false`. A device without subgroup shuffle and vote in compute
shaders keeps it off, and the tuning report says so. Default: off, and on for
AMD RDNA4 under RADV (`radv-rdna4-flash-sg-rows`) and discrete AMD RDNA3 under
the AMD Windows driver (`amd-proprietary-rdna3-flash-sg-rows`)
([`perf/vulkan-long-context.md`](perf/vulkan-long-context.md)).

`attn_flash.gqa_fold` makes a flash-prefill tile row a `(token, query head)`
pair: the `g = nh/nkv` query heads of one KV head take the tile's consecutive
rows, so a handful of tokens fills a 16-, 32- or 64-row tile instead of one
token a row. On flash-admitted small-m GQA calls
(`rows * nkv >= attn_flash.min_head_rows`, `rows < 64`,
`kv_len >= attn_flash.min_kv_deep`, bound f16 cache at head dim 128 with
`attn_flash.warp = true`), it selects the folded `attn_flash_own` build
(`attn_flash_own_fold{,_bm32,_bm16}`), taking precedence over
`attn_flash.sg_rows` and `attn_flash.row_own` while keeping unfolded prefill on
those builds, and raises the split-K count up to `attn_flash.fold_max_splits` as
the shrunken grid needs to fill the device's compute units, with at least
`attn_flash.fold_kv_per_split` keys a split (sizing the partials scratch for the
resolved count). Shapes below `attn_flash.min_head_rows` stay on `attn_partial`.
K/V reads, the online softmax and the split partial layout are unchanged; the
output bits may move: the tile row mapping alone keeps them, but the raised
split boundaries change them where the folded and unfolded partials pick
different split counts. Default: off, and on for discrete AMD RDNA3 under the
AMD Windows driver (`amd-proprietary-rdna3-flash-gqa-fold`)
([`perf/vulkan-long-context.md`](perf/vulkan-long-context.md)).

- `attn_flash.fold_max_splits` (`2..=64`, default `32`) is the most split-K
  partials the GQA fold raises to.
- `attn_flash.fold_kv_per_split` (`1..=max`, default `256`) is the fewest keys a
  raised GQA-fold split covers.

`attn_flash.warp`, `attn_flash.kv_bda`, `attn_flash.stage` and
`attn_flash.dequant` select among the cooperative-matrix flash prefill's builds:

- `attn_flash.warp` (default `true`) takes the register-tiled warp builds
  (`attn_flash_warp*`, and the `attn_flash_own`, `attn_flash_sg` and GQA-fold
  builds that run in their place) at head dim 128; off, the prefill takes
  `attn_flash` or `attn_flash_partial`.
- `attn_flash.kv_bda` (default `false`) reads the f16 KV cache by 64-bit device
  address (the `_bda` builds) instead of bound buffers; the staged and
  dequant-in-flash builds have no such arm and keep the bound read. Measured
  slower on RDNA3 under RADV.
- `attn_flash.stage` (default `false`) stages the f16 KV through shared memory
  (`attn_flash_partial`'s staged builds, always split-K partial and combine).
- `attn_flash.dequant` (default `false`) decodes a `Q4_0`, `Q4_1`, `Q5_0` or
  `Q5_1` KV cache (K and V in the same format) inside the flash kernel instead
  of a `dequant_kv_f16` prepass, and wins over `attn_flash.stage`.

`attn_flash.coopmat2` sends the coopmat flash prefill at head dim 128 over a
bound f16 KV cache to `attn_flash_cm2`, a `VK_NV_cooperative_matrix2` build that
holds the 64-row tile's scores, probabilities and O as workgroup-scope
cooperative matrices and does the online softmax in-fragment
(`coopMatPerElementNV` for the mask and exp, `coopMatReduceNV` for the row max
and sum), loading Q/K/V through tensor layouts clamped at the row and key
counts. It writes the same split partials as the other builds, for
`attn_flash_combine`. It takes precedence over `attn_flash.gqa_fold`,
`attn_flash.sg_rows` and `attn_flash.row_own`; every other flash build keeps the
one it takes with the parameter off. It only runs where the device passed the
coopmat2 gate (`cm2:y` on the startup banner) and has the 16x16x16 f16
cooperative-matrix tier, and with `attn_flash.warp` on (the path it replaces).
On a device without coopmat2 or the f16 tier the tuning report marks it off and
says why; `gemm_f8cm.coopmat2` gets the same note on a device without coopmat2
or the fp8 tier. It always takes the 64-row tile, whatever
`attn_flash.force_bm32` or the shared-memory tile pick would choose (which
matters on the 48 KB-shared NVIDIA parts that otherwise take the 32-row warp
build). Its output bits move against the warp builds (a different accumulation
order, and masked keys weigh 0 rather than being erased by a later correction),
within the same CPU-reference bound. Unvalidated on hardware: no device it has
been built on has coopmat2, so it is compile-checked and `spirv-val`-validated
only, and `attention_prefill_flash_coopmat2_matches_cpu` is the parity test for
an NVIDIA Ada or Blackwell run. Default: off.

`attn_nonfa.qk_warp` and `attn_nonfa.pv_warp` (both default `true`) pick the
8-warp builds of the non-flash cooperative-matrix attention prefill (prefills of
64 or more rows the flash tier does not take, such as head dims other than 128):
`attn_qk_warp` (BN=256) for Q·Kᵀ and, at a head dim that is a multiple of 128,
`attn_pv_warp` (BN=128) for P·V. Off, each stage takes its 4-warp build
(`attn_qk`, `attn_pv`).

`mla.sg_enabled` (default `true`) lets DeepSeek MLA attention take the subgroup
single-pass tier (`mla.comp`'s `-DMLA_SG` builds) on a device that can pin
`mla.sg_width`; off, it takes the scalar two-pass builds. The two are not
bit-identical (the tier's online softmax sums in another order).

`attn_split.decode_gqa_heads` (`auto`, 1, 2, 4, or a ladder) is how many query
heads of one KV group a workgroup of the decode split-K attention
(`attn_decode`) takes. At 1 each workgroup takes one head and one chunk of keys,
so the heads that share a KV head each load that chunk's K and V rows; at 2 or 4
(the `attn_decode_g2` and `attn_decode_g4` builds) each K and V row a workgroup
loads serves that many heads. It applies at head dim 128 without a sliding
window, where those builds exist; other layers take 1, and a layer whose heads
per KV head the value does not divide takes the largest of 2 and 1 that does.
The output is bit-identical to 1. It pays where a layer's K/V no longer fits the
device's last-level cache: on the RX 7900 XTX, Qwen3-8B decode at depth 32768 is
24.3% faster at 2 than at 1, on the Raphael iGPU Qwen3-1.7B at depth 8192 is
7.0% faster, on integrated Intel Xe1 Qwen3-0.6B is 11% to 43% faster at depths
16384 to 32768, and on the NVIDIA MX550 Qwen3-0.6B at depth 4096 is 3.5% faster
([`perf/vulkan-long-context.md`](perf/vulkan-long-context.md)). Default: `2`
(proven bit-identical cross-tier win across discrete AMD RDNA3, integrated AMD
RDNA2, integrated Intel Xe1, and NVIDIA MX550). `auto` selects the built-in
ladder `1@0;2@1;4@4` over the layer's K and V bytes together
(`kv_len · nkv · hd · element size · 2`) against `device.llc_bytes`: one head
while the K/V fits the cache, two from one cache's worth, four from four (two
query heads a KV head clamp the top step to 2; an unknown cache figure keeps 1).
An explicit `auto`, fixed value, or ladder in the tuning file, config,
`INFR_TUNE` or `--set` replaces the default.

#### Ladder values

A tuning parameter may take a **ladder**: steps chosen by how far a measured
axis has grown. The value is `value@threshold;value@threshold;…`, e.g.
`1@0;2@1;4@4` — the value in force once the axis has reached the threshold times
the parameter's unit. The first threshold is 0 (below every later one),
thresholds ascend, and a threshold is a decimal with up to three places
(`2@1.5`). Steps are separated by `;`, not `,`, because the tuning lists
(`INFR_TUNE`, `--set kernels.vulkan.tune=<list>`) already split their entries on
commas; the single-value form `--set kernels.vulkan.tune.<param>=<value>` takes
its value verbatim. `auto` selects the parameter's built-in ladder; a fixed
number is one value at every size. A ladder is a string value, so it round-trips
through a table row, the tuning file, `INFR_TUNE` and `--set`, and the tuning
hash sees its canonical spelling.

For `attn_split.decode_gqa_heads` the axis is the layer's K/V bytes divided by
`device.llc_bytes`, so the same ladder over another card reads:

```
INFR_TUNE=attn_split.decode_gqa_heads='1@0;2@0.5;4@2' \
  infr bench --dev Vulkan0 Qwen3-8B-Q6_K.gguf -p 0 -n 64 -d 32768 -r 3
```

which takes 1 while the K/V is under half a cache, 2 from half to two caches,
and 4 past two. A device row can carry its own ladder the same way
(`params = { "attn_split.decode_gqa_heads" = "1@0;2@1;4@4" }`).

The mechanism (`crates/infr-vulkan/src/tuning/ladder.rs`) is generic: a consumer
supplies the measured scalar and the unit its thresholds are counted in, so the
same value form can size a choice by cache ratio, by depth in tokens, or by a
model's size. `attn_split.decode_gqa_heads` is the first adopter. The next
natural one is `attn_nc_fa.gqa_heads`: the prefill recorder already knows the
prefix length and the layer's dims, so it can evaluate a ladder over the
prefix's K/V bytes against the same figure (a static forward, so no replay tape
to re-record). The decode chunk (`attn_split.decode_min_chunk`), the prefill
flash tile and the GEMM split-K picks can follow the same way; a parameter that
adopts it names its axis and unit in its `rule` and `doc`.

`device.i8_dot` lets the packed int8 dot kernels run: the dp4a decode GEMVs and
prefill GEMMs, and every other kernel choice that needs the device's int8 dot.
Off, the device runs what a device without the dot runs. `caps.i8_dot` requires
hardware-accelerated 4x8 signed packed int8 dot
(`integerDotProduct4x8BitPackedSignedAccelerated`), so software-emulated integer
dot paths are treated as unavailable (`i8dot:n` in the banner). Default: on
wherever the device has hardware-accelerated int8 dot. (An integrated Intel Xe1
GPU under Mesa ANV had it off by a table row until two int8 codes per
activation, `gemm.mmq_lo` below, replaced that row.) It narrows only what the
backend uses, never what the device reports: `kernels.vulkan.i8_dot = false`
(`INFR_NO_I8DOT`) still turns the dot off on every device, and either one off is
enough. Unlike that switch, the parameter leaves the integer dot feature enabled
on the device (and the `VK_KHR_shader_integer_dot_product` extension too, where
the driver lists it: on Vulkan 1.3 or later the feature is core and the
extension string is not needed). The device banner shows `i8dot:y(off)` where
the device has hardware-accelerated int8 dot and either switch keeps the backend
from using it.

`device.llc_bytes` is the GPU's last-level cache size in bytes, for the kernel
choices that size their work by it; 0 means not known. On an RDNA2 or later
discrete AMD card that is the Infinity Cache. Elsewhere the sweep below finds
whatever level the GPU's reads fall from last: on the Raphael iGPU a level below
1 MiB; on NVIDIA and Intel GPUs which level that is has not been checked, and an
Intel integrated GPU, which shares the CPU's last-level cache, may show that
cache. The cache-aware decode ladder reads it: `attn_split.decode_gqa_heads`'s
`auto` (or custom ladder) value compares a layer's K/V bytes against it, and a
decode forward settles it before recording when `auto` or a ladder is selected
([`plan/26-cache-aware-gpu-sizing.md`](plan/26-cache-aware-gpu-sizing.md));
`infr tune show` reads it too. It comes from the first of:

1. a setting: `INFR_TUNE=device.llc_bytes=<bytes>`,
   `--set kernels.vulkan.tune.device.llc_bytes=<bytes>` or
   `[kernels.vulkan.tune]` (0 says not known and turns the measurement off);
2. a device row holding the card's published figure: the RX 7900 XTX's 96 MiB
   and the RX 9060 XT's 32 MiB, under the AMD Windows driver and RADV, from
   AMD's product specifications (each row cites its page);
3. a measurement: a read-bandwidth sweep over buffers from 64 KiB to 1 GiB (or
   less: a quarter of the largest device-local heap, the device's largest
   storage buffer and allocation, and a quarter of the device memory free to the
   process after `kernels.vulkan.vram_limit`), four sizes to a doubling, each
   read until 256 MiB have gone by, the fastest of three reads counting. The
   figure is the size where the rate crosses halfway from the last cache level's
   to the memory's; 0 when the rates show no such drop inside the sweep. A sweep
   whose buffer does not land in device-local memory is refused (0 for that
   process).

A setting or row resolves when the device opens, with every other parameter. The
measurement does not: it is settled the first time something reads the figure,
so opening a device costs nothing for it. `infr tune show` reads it, and so does
a decode forward of a graph with a one-row attention when
`attn_split.decode_gqa_heads` is `auto` or a ladder: the grouped ladder is
chosen from it, so the first such forward (`adapter::settle_llc_for_decode`)
settles it before recording, running the sweep then when no figure is kept yet.
`infr devices` prints a row, a setting or the kept figure without settling. A
figure is kept in `~/.cache/infr/vk-llc-<vendor>-<device>-<name-hash>.bin`
(beside the pipeline cache, keyed by the driver version and the device name)
only when the sweep found a positive drop and read up to its fixed limits, the
ones that do not move with load: a sweep the free memory cut short, or one that
found no drop, holds for that process only, and the next process to read the
figure measures again. Once a figure is kept, a later read takes it from there
until a new driver version, or until the file is deleted, which measures again.
`kernels.vulkan.pipeline_cache_disk = false` (`INFR_NO_PIPELINE_CACHE`) turns
the file off too: every process that reads the figure then sweeps.

`infr tune show` prints the figure and where it came from: the row, the setting,
or `default; measured by the bandwidth sweep` with the file it is kept in (or,
when that run measured it, the knee and the two rates). `infr devices` prints it
without opening the device, from a setting, a row or the kept file, and says
`not measured yet` otherwise, or `not known: the tuning does not resolve (…)`
when the tuning file does. It resolves the tuning per device as an open does: a
conflicting tuning-file row and an unmatched `disable` id are a property of the
file and the config, so it warns about each once for the whole listing, and a
dropped row value or a contributed row in use once per device, where it applies.
To measure a card that has a row, bypass the row
(`--set kernels.vulkan.tuning.disable=<row id>`). The tuning hash leaves the
measured figure out (see above). The sweep reads the whole device's cache while
nothing else runs, so on a card shared with other work the cache a model can
count on is smaller; a fixed value is the override for that.

`gemm.mmq_lo` runs the non-coopmat tier's int8 prefill GEMMs (the dense `mmq`
tiles and the dp4a K-quant GEMM) on two int8 codes per activation: the quantizer
also writes a second code for what the first leaves, and the GEMMs dot both, for
about 16-bit activation precision at the cost of a second int8 dot. A format
with a `-DACT_LO` build reads both codes in one dispatch; any other format
without a block-sum term runs its plain GEMM once per code. Default: off, since
one code is faster, except on an integrated Intel Xe1 GPU (Xe-LP and Xe-LPG)
under Mesa ANV, where a class row turns it on because one code fails gemma-3's
Int8 row there (`CHANGELOG.md`). Cooperative-matrix devices, the decode GEMVs
and the routed experts' GEMMs do not read it. The accuracy and the prefill cost
measured are in [`testing/gpu-tolerance.md`](testing/gpu-tolerance.md), "Two
int8 codes per activation".

`gemm.dp4a_kq` and `gemm.dp4a_kq_min_rows` control the non-coopmat tier's Q4_K,
Q5_K and Q6_K prefill GEMMs on the register-blocked int8-dot GEMM
(`native_gemm_dp4a_kq`) wherever its shape contract holds and
`m > gemm.dp4a_kq_min_rows` (`1..=4096`, default `64`); at or below that row
floor, or with `gemm.dp4a_kq = false`, they take the per-dtype
`native_gemm_mmq_*` tile instead, on one int8 code or on two (`gemm.mmq_lo`)
alike. Default: `gemm.dp4a_kq = true` (except on integrated Intel Xe1 under Mesa
ANV via `intel-xe-lp-anv-integrated-no-dp4a-kq` and on the NVIDIA MX550 via
`nvidia-mx550-no-dp4a-kq`, where table rows turn it off) and
`gemm.dp4a_kq_min_rows = 64`. `INFR_TUNE=gemm.dp4a_kq=false` turns it off
everywhere; it has no older spelling.

`gemm_warp.bm32_max_m`, `gemm_warp.bm16_max_m`, `gemm_warp.wide_min_grid`,
`gemm_warp.wide_tile`, and `gemm_warp.direct_a` control tile selection for the
cooperative-matrix warp prefill GEMM (`native_gemm_warp`):

- `gemm_warp.bm32_max_m` (`0..=256`, default `24`) is the max token rows `m`
  selecting the `BM=32` tile over `BM=64` (`0` disables `BM=32`).
- `gemm_warp.bm16_max_m` (`0..=256`, default `16`) is the max token rows `m`
  selecting the `BM=16` tile over `BM=32` within the `BM=32` band (`0` disables
  `BM=16`).
- `gemm_warp.wide_min_grid` (`0..=65536`, default `128`) is the minimum `BN=256`
  tile grid count before taking the wide `BN=256` tile instead of narrow
  `BN=128`.
- `gemm_warp.wide_tile` (default `false`) enables the wide `BN=256` `A_GLOBAL`
  tile when its grid reaches `gemm_warp.wide_min_grid`.
- `gemm_warp.direct_a` (default `false`) fuses the `store_f16` pass into the
  warp GEMM by reading f32 activations directly and casting to f16 in shared
  memory.

`split_k.min_k` (`128..=65536`, default `1024`) and `split_k.max_splits`
(`1..=32`, default `8`) set the minimum input width `k` eligible for coopmat
prefill GEMM split-K and the maximum K split count (`1` disables split-K),
alongside `split_k.fixed_grid`, `split_k.fill_per_cu`, and
`split_k.scale_by_cu`.

`moe_mmq.bm32_max_avg_rows`, `moe_mmq.wide_bn_max_k`, and
`moe_mmq.wide_bn_small_tile` control tile selection for batched MoE expert MMQ
GEMMs (`native_gemm_mmq_*_xp*`):

- `moe_mmq.bm32_max_avg_rows` (`0..=256`, default `24`) is the max average rows
  per active expert (`rows * n_used / n_expert`) selecting `BM=32` over `BM=64`
  (`0` disables `BM=32`).
- `moe_mmq.wide_bn_max_k` (`0..=65536`, default `1024`) is the max input width
  `k` for the `BM=64` expert tile to take the wide `BN=128` kernel (`_xp128`) on
  `Q4_K`/`Q6_K` (`0` disables `BM=64` wide-N).
- `moe_mmq.wide_bn_small_tile` (default `true`) controls whether the `BM=32`
  expert tile is eligible for the wide `BN=128` kernel (`_xp32w`) on
  `Q4_K`/`Q6_K`.

`gemm.mmq_wide` and `gemm.mmq_wide_min_m` select the wide, register-cached,
bank-conflict-free non-coopmat dp4a prefill MMQ GEMM (`native_gemm_mmq_wide`:
`Q4_K`, `Q6_K`, `Q5_0`, `Q8_0`, and `Q2_0`, plain and `-DACT_LO` two-code alike)
when `gemm.dp4a_kq` does not take the shape. `gemm.mmq_wide` accepts `off`,
`128x64`, or `128x128` (default `off`; built-in rows set `128x64` on integrated
Intel Xe1 under Mesa ANV via `intel-xe-lp-anv-integrated-gemm-mmq-wide`, on
integrated AMD RDNA2 under `AMD_PROPRIETARY` via
`amd-proprietary-rdna2-integrated-mmq-wide`, and on the NVIDIA MX550 via
`nvidia-mx550-gemm-mmq-wide`). `gemm.mmq_wide_min_m` (`1..=max`, default `65`)
is the fewest rows `m` that take the wide tile; smaller batches stay on the
64×64 `mmq` tile. Requires `in_f % 64 == 0`, `out_f % bn == 0`, block-aligned
weight offsets (`256` for `Q4_K`/`Q6_K`, `64` for `Q2_0`, `32` for
`Q5_0`/`Q8_0`), and shared memory within the device's limit.

Four parameters are not kernel choices; they decide a forward's default prefill
chunk height and how a forward is cut into submits, so that no submit runs long
enough for a driver's watchdog to reset the GPU and drop the work. That limit is
a time, about 2 s by default on both systems measured: Windows' `TdrDelay`, and
amdgpu's `lockup_timeout` on Linux (2000 ms, issue 94). Vulkan does not report
either, so the defaults assume it.

`submit.initial_dispatches` is the submit splitter's dispatch cap before any
forward has been measured (`0` = no cap). Its default is 128 on an integrated
GPU, 64 on a discrete device that is wave64-only or has neither 16x16x16 f16
cooperative matrices nor an accelerated int8 dot (the device facts
`matrix_units` and `dot_accelerated` in `infr tune show --json`), and 0
otherwise. A device that reports neither fact, an unknown card included, starts
at 64: splitting a fast card's first forward costs a few submits, while not
splitting a slow one's lost the device (issue 94). The default spares
single-token forwards on a discrete card; a value set at any other level, or
`device.submit_dispatches`, applies to every forward. Whatever the starting
value, after each forward the splitter lowers the cap to what would have kept
that forward's submits at 250 ms each (never below 16), and never raises it
again in that process. So `device.submit_dispatches = N`
(`INFR_SUBMIT_DISPATCHES=N`) sets where the cap STARTS, not where it ends: on
issue 94's RX 580, 128 and 256 both ended on the 62 the measured forwards asked
for. `device.submit_dispatches = 0` is the kill switch: one submit per forward,
nothing measured, and no cut from the work bound below either.

`submit.budget_ms` bounds work rather than dispatches, on every device and from
the first forward. Its default is 250 on an integrated GPU or a slow-class
device (the ones above that start with a dispatch cap) and 500 elsewhere. The
heavy prefill kernels estimate their GPU time before they are recorded: the
prefill GEMMs and the per-row GEMV over more than one row, and the non-coopmat
flash prefill attention (backlog B226 names the GEMMs that carry no estimate
yet). A dispatch estimated past the budget is cut into ranges of its workgroup
grid, each in a submit of its own, with output bit-identical to the whole
dispatch; and a submit is closed at the next op boundary once the work recorded
into it reaches the budget. So the budget is where cutting starts, not a
ceiling: a submit that was just under it takes one more op and can hold about
twice the budget, and a dispatch has at most one range per workgroup along the
dimension that is cut, so a range of a very coarse grid can still pass it. The
watchdog counts a submit's time, not a dispatch's (on the integrated GPU
measured, eight dispatches of 0.39 s in one submit were reset like one dispatch
of 3.1 s, and the same eight in eight submits completed), so the ranges need
their own submits. 250 is an eighth of the 2 s limit: the estimate before a
kernel has been measured is a guess, a second program using the GPU stretches a
submit (by about a second in one measurement), and 250 ms is what the
dispatch-count splitter already aims at. 500 is a quarter of it: Windows'
`TdrDelay` is not per adapter, so a fast discrete card is under the same limit,
and once its estimates have been corrected to what its submits measure, a submit
of twice the budget is twice the budget of real work, 1 s, the forward time from
which the dispatch-count splitter treats any device as in danger. `0` turns the
work bound off; the dispatch-count splitter still applies.

The estimate is the op's FLOPs over a throughput: the one learned for that
kernel earlier in the process when there is one, else `submit.prior_gflops`, 8
GFLOP/s per compute unit (16 on a device that reports none), scaled up for the
faster kernel families (8 times for an accelerated int8 dot, 16 for matrix
units). The prior is meant to be pessimistic, so a device's first forward is cut
more than it needs, not less, and only what the GPU measured replaces it, in two
ways. A dispatch estimated at a thirty-second of the budget or more is timed,
and the kernel's rate is the slowest of its last four such samples, with the
prior counted for the ones it does not have yet: one slow reading is forgotten
after four more, and the rate only comes down when four in a row read faster,
from the first sample on. And the GPU time of every submit of a forward is set
against the estimate of the kernels in it that have no timed dispatch, as if
they had taken all of that time: when even so they ran faster than estimated,
they are scaled to it by one shared factor. Taken together, in the mix that
submit ran, those kernels are then never estimated under what was measured; one
of them that is slower against its prior than the others can still come out too
fast, within the bound below. A submit that ran slower changes nothing, and one
made mostly of timed kernels corrects nothing.

No measurement raises a kernel's throughput past a bound over its prior, so one
bad reading cannot take a kernel out of the work bound. The bound follows from
the budget: a submit holding twice the budget of work estimated at that floor
must still run within 1.5 s on an integrated or slow-class device if the prior
was exact, and within the 2 s limit itself, with no margin, on any other. That
is 3 times the prior at a budget of 250 and 2 times at 500; from a budget of 750
on the first kind, or 1000 on the others, no measurement lowers an estimate
below the prior (a slow timed sample still raises it). The bound covers what the
estimate covers: a submit holds more than twice the budget when work without an
estimate, a tagged dispatch that stays whole, or a range held to one workgroup
goes into it. A sample is bounded on the slow side too, at 64 times slower than
the prior. A kernel that cannot be cut the way it is tagged, and any dispatch
recorded where no submit can be opened (a decode replay, or under
`device.submit_dispatches = 0`), stays whole. Dispatches without an estimate
(everything but the kernels above, and every single-row forward) count as free:
the dispatch cap is what bounds those.

What that costs is in [plan 12](plan/12-low-capability-vulkan.md), with the
runs: the bound holds a kernel's estimate above its real time wherever the
kernel is more than that much faster than its prior, which is extra cuts, not
lost work. On the integrated GPU measured the int8 GEMMs and the flash attention
are, so its estimates read about twice the GPU time and a `pp512` forward of
Qwen3-1.7B is cut by work where the dispatch cap cut it before, at the same
number of submits and the same throughput. On the RX 7900 XTX a small or
mid-sized model's forward at the default batch takes no cut. SmolLM3-3B at
`-u 4096`, which really runs longer than the budget, takes two cuts on every
pass: one is owed, the other comes from its estimate standing above the real
time.

`submit.ubatch_rows` (range `16..=4096`) is the default prefill chunk height
(rows per forward) when `device.ubatch` / `INFR_UBATCH` / `--ubatch` is unset.
Its generic default is `1024` on a discrete GPU and
`infr_core::integrated_ubatch_rows(compute_units)` on an integrated GPU (`128`
at `<= 2` compute units or unknown, scaling up with compute units to at most
`1024`). Table row `intel-xe-lp-anv-integrated-submit-ubatch-rows` raises
integrated Intel Xe1 under Mesa ANV to `256`, where larger chunks amortize
dispatch and weight-streaming overhead across prefill (`+3.1%` to `+19.2%`
across `Qwen3-0.6B`, `Qwen3-1.7B`, and `gemma-3-1b-it`). Explicit
`device.ubatch` / `INFR_UBATCH` / `--ubatch` still takes precedence over
`submit.ubatch_rows`, and adaptive VRAM placement and multi-GPU conservative
capability merging may still clamp the chunk lower.

**Which queue inference runs on.** A GPU takes work on queues, and most devices
have at least two kinds: a universal one that does graphics and compute, which
is the one your desktop's compositor draws its frames on, and often a
compute-only one. `queue.family` says which of them infr submits its work to:

- **`auto`** (the default on a discrete GPU): the compute-only queue when the
  device has one that infr can use, otherwise the universal one. On the
  compute-only queue a long forward does not sit in front of the compositor's
  frames, so the desktop stays responsive while a model runs: an RX 580 under
  RADV held 130 fps in glxgears through a prefill that used to drop it to 7.
- **`compute`**: the same choice, asked for by name. If the device has no
  compute-only queue, or has one infr cannot use, infr falls back to the
  universal queue and logs a warning that says which of the two it was.
- **`graphics`**: always the universal queue. Choose it when throughput matters
  more than the desktop, for example on a headless machine or a dedicated
  inference box.

This is a trade-off, and the default sides with the desktop. On the compute-only
queue the model can run a few percent slower and the desktop stays usable. On
`graphics` the model gets that speed back, and on a machine whose GPU also draws
the desktop, windows and video may stutter or freeze for as long as a forward
runs. infr does not try to detect whether a GPU drives a display: if you want
the speed and can live with a laggy desktop, set `graphics`.

The difference in speed is measured, not assumed: on an RX 7900 XTX under the
AMD Windows driver the compute-only queue cost 4.2% of decode speed and 1.1% of
prefill speed, on a Ryzen integrated GPU under the same driver nothing
measurable, and the contributor measured about 6% of decode on an RX 580 under
RADV (the figures are in the changelog and in backlog B227 and B228; Linux
headless is not measured yet). An integrated GPU defaults to `graphics` unless a
table row for its driver says otherwise (the AMD Windows driver's sets `auto`):
under RADV the compute ring's hang budget measured tighter on one.

Set it in any of the three places every tuning parameter is set from:

```toml
# infr.toml
[kernels.vulkan.tune]
"queue.family" = "graphics"   # auto | compute | graphics
```

```sh
INFR_TUNE=queue.family=graphics infr run model.gguf
infr bench model.gguf --set kernels.vulkan.tune.queue.family=graphics
```

`--set` is accepted by `infr run`, `infr bench`, `infr serve` and
`infr tune show`. Any other word is an error that lists the three.
`infr tune show` prints the value, where it came from and the family that was
picked, and the startup log has the same line:

```
queue.family                 auto   default; picked queue family 1 (compute-only, timestampValidBits 64): a compute-only family that writes timestamps
```

"A queue infr cannot use" is one that writes no timestamps (`timestampValidBits`
0): the submit splitter, the work bound, the dropped-work check and
`INFR_PROF_OPS` all read timestamps from the submit queue. `auto` and `compute`
pass such a family over for the universal queue and log a warning. It is taken
only as a last resort, on a device where no other queue can compute, and `auto`
and `compute` warn there too. `graphics` asks for the universal queue; on a
device without one it takes a compute-only queue, one that writes timestamps if
there is one, and does not warn. Either way the line above names the family that
was taken and says why. The choice also decides which of the driver's watchdogs
applies. amdgpu documents a longer job timeout for its compute rings than for
the graphics ring, but the work budget does not count on it: the 2 s figure is
the tighter one, and it is the one that was measured, on the graphics ring.

Each value is resolved once, when the backend is created, from these levels —
the last one that sets a parameter wins, per parameter:

1. the **generic default**, derived from the device's facts;
2. **class rows** of the built-in table
   (`crates/infr-vulkan/src/tuning/table.toml`) — a vendor plus an architecture,
   driver, integrated flag, subgroup range or compute-unit range;
3. **device rows** of that table (PCI device ids, or a name);
4. your **tuning file**, `kernels.vulkan.tuning.file` / `INFR_TUNE_FILE`: rows
   in the same schema, so a row can be tried without rebuilding;
5. the **config file**, `[kernels.vulkan.tune]`;
6. the **environment**, `INFR_TUNE="family.param=value,…"`;
7. the **command line**, `--set kernels.vulkan.tune.family.param=value`.

```toml
[kernels.vulkan.tune]
"gemv_sg.rows" = 4
"mmv_mw.decode_int8@q4_k" = false

[kernels.vulkan.tuning]
rows = false              # INFR_TUNE_NO_ROWS: generic defaults only, no table rows
disable = ["amd-proprietary-split-k"]   # INFR_TUNE_DISABLE: drop rows by id
```

A value you set that is not a parameter, is out of range, or targets a `fixed`
parameter (one that must equal a literal compiled into a shader) refuses the
device with an error naming where it came from. A range is what the code after
it can hold: the attention split counts stop at 8 because the partials scratch
holds 8, `gemv.variant` takes only the names that have a build (`infr tune list`
prints them). A built-in row value that fails validation is dropped with a
warning instead, so a bad row cannot brick a device. Within one level a
qualified setting (`@q4_k`) beats an unqualified one. A tuning-file row whose
`driver`, `arch` or `vendor` is not a known name is an error (a typo would
otherwise match nothing); `name` is a free substring and cannot be checked.

**`rows = false` means generic defaults only, everywhere.** It drops every
built-in row, including the two the AMD proprietary driver's GEMM choices come
from: on that driver it turns off the int8 cooperative-matrix K-quant
(`Q2_K`–`Q6_K`) / `Q2_0` / `IQ4_NL` / `IQ4_XS` / legacy (`Q8_0`, `Q4_0`, `Q4_1`)
prefill GEMM and the compute-unit-scaled split-K window, so prefill takes the
f16 coopmat GEMM — about a third slower pp512 on the RX 7900 XTX (11.9k against
7.5k t/s on Qwen3-1.7B Q4_K_M when that GEMM landed). On an integrated Intel Xe1
GPU (Xe-LP and Xe-LPG) under ANV it puts the non-coopmat prefill GEMMs back on
one int8 code, which fails gemma-3's tolerance rows there, and the K-quant ones
back on the dp4a tile, which ran pp512 about 3.8x slower there on Qwen3-1.7B
Q4_K_M. `infr tune show` says `rows: off` when it is set. To drop just one row,
use `disable` with its id.

**`tuning.file` paths.** A relative path in a config file is relative to that
config file's folder; from `INFR_TUNE_FILE` or `--set` it is relative to the
working directory.

**What the device can use wins over what was asked.** A `device.sg_pref` of 16
on a device that cannot pin a 16-wide subgroup runs at 32, as it always has;
`infr tune show` reports 32 with the reason, and the banner hash is of 32.

**`[spec]`** — MTP / speculative decode: `mtp`, `k`, `decode_chain`, `draft` (a
draft-model path), the GPU-side sampling steps (`gpu_argmax`, `gpu_sample`,
`gpu_embed`, …). MTP is currently parked; see the README.

**`[multi]`** — multi-GPU splits: `pipeline`, `tensor_parallel` (both need ≥ 2
devices) and `expert_parallel` (≥ 1); too few devices is a hard error. The three
`*_p2p` flags choose GPU-to-GPU transport (`true`, the default) over staging
through host RAM. Two GPUs on different Vulkan drivers always stage through host
RAM: sharing memory across drivers is refused.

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
| `metal_device_time` | `off` / `flush` / `counters` — how Metal obtains per-op device time                                                     |
| `metal_debug`       | extra Metal profiler output                                                                                             |

`vram` on Vulkan also logs one `vram checkpoint '…' on <device>` line at backend
open, after the weight load and context fit (logged by the session's cold init
before it allocates its KV cache; the fit allocates nothing, so this is also the
device right after the weights), after the session init (the KV cache and step
buffers allocated, the weight-upload staging freed), after the first forward and
at the end of the run. Each line gives the heaps the VRAM guard counts
(device-local on a discrete card, every heap on unified memory), the driver's
`VK_EXT_memory_budget` budget and usage over them (or says the extension is
absent), the backend's own `device_used` tally, `usage - device_used`, the open
gpu-allocator pool blocks and how much of them is sub-allocated (unknown once
the pool's ledger has lost track), and the live and peak activation bytes.
`device_used` charges a device-only buffer by its own size, never its pool block
whole, so `usage - device_used` is the driver's own memory plus everything on
those heaps the tally leaves out: the free space of the open blocks,
non-device-only allocations (upload staging, readback), unified-memory spill
buffers, `kv.overflow` host KV buffers on unified memory and P2P allocations.

Each checkpoint then breaks the backend's live memory down by Vulkan memory
type, in further lines with the same prefix: one per memory type holding any,
with its property flags (`DEVICE_LOCAL`, `HOST_VISIBLE`, `HOST_COHERENT`,
`HOST_CACHED`), its heap (and whether the guard counts it), and its bytes. Those
are its open gpu-allocator shared blocks whole, with what they hold by memory
location (`GpuOnly`, `CpuToGpu`, `GpuToCpu`), plus every allocation with memory
of its own: gpu-allocator blocks of their own by location, the backend's own
mapped allocations (`mapped by the backend`, which nothing makes today), and the
unified-memory spill and `kv.overflow` host KV (`mapped spill (uncharged)`). A
last line sums the types on the counted heaps beside the driver's usage of them;
`usage - by type` is the driver's own memory and anything allocated outside the
backend's allocators. That line also holds gpu-allocator's blocks by the pool's
ledger and tally against gpu-allocator's own report, and says whether they
agree. P2P allocations (exported or imported) and the UMA probe test's imported
host memory are not in the breakdown. With `vram` on, the backend keeps every
live allocation's type and kind for this; with it off, nothing is kept.

Every forward is also sampled once its `execute` returns, which is after its
last submit has completed: the reading holds everything still allocated then
(the session's buffers, the pipelines and descriptor pools built so far), and
misses memory allocated and freed again within the forward. Each sample is a
`VK_EXT_memory_budget` query and a mutex, so do not time runs with `vram` on.
The end-of-run line gives the highest driver usage, `device_used` and
`usage - device_used` that any checkpoint or forward saw, each with the
checkpoint or forward number where it was reached.

On a tensor-, expert- or pipeline-parallel run each device logs its own lines,
with two limits: the context-fit line is not logged (the session's buffers wrap
one buffer per device, which the line does not unwrap), and a device's forward
number counts the segments of each forward it ran, not forwards.

`ops` prints its process-exit aggregate under `== per-op device report: …`.
Vulkan decode replays a recording that carries no timestamps, so a decode run
needs `kernels.vulkan.no_replay` (`INFR_SEAM_NO_REPLAY=1`) to be timed. A decode
the replay could serve then lowers as the replay does, so it times the replay's
kernels, less the replay's own position advance. Without `no_replay` the run
logs one line saying so and the report says how many replayed forwards (decode
steps and MTP draft-head forwards) it is missing. With `ops` on, a command that
runs a model (`run`, `serve`, `multi`, `bench`, `tune check`, and `compare` for
a diffusion-gemma model, the one it measures in its own process) always prints a
device section, and says why when it is empty (Metal times the device only with
`metal_device_time`).

Two consolidations are worth knowing if you have old scripts. Per-op profiling
answered to a different knob on each backend (`INFR_PROF2` on vulkan,
`INFR_PROF_OPS` on cpu, `INFR_METAL_PROFILE` on metal) — it is all `ops` now.
And host-side stage timing was five knobs, one per pipeline (`INFR_PROF`,
`INFR_PROF_DEC`, `INFR_PROF_PF`, `INFR_MTP_TIME`, `INFR_DIFFUSION_TIME`) — it is
all `stages`. Old spellings were dropped cleanly and are simply no longer read.

**`[serve]`** — `api_keys` (`INFR_API_KEYS`; the bearer tokens the API accepts,
one per client — a comma-separated list in the environment and `--set`, a list
in the file; unset, **empty** or only empty entries means no auth. It gates
`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/metrics` and
`/status`, never `/health`), `prefix_cache_per_key` (below), `max_tokens_cap`,
`request_timeout_secs` (per-request wall-clock deadline in seconds; `0`, the
default, means no deadline — a deadline truncates a legitimate slow reply, so it
is opt-in), and `stats_interval_secs` (`INFR_SERVE_STATS_SECS` — how often the
server logs its throughput line, default `5`; `0` switches the line off).
Per-request sampling is not here — it stays on the request. Four more keys shape
the HTTP surface:

| key                    | env                               | what it does                                                                                                                                 |
| ---------------------- | --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `prefix_cache_per_key` | `INFR_SERVE_PREFIX_CACHE_PER_KEY` | partition the KV prefix cache per API key (default off, one cache shared by every request); needs `api_keys`, or the server refuses to start |
| `allowed_hosts`        | `INFR_SERVE_ALLOWED_HOSTS`        | host names a request's `Host` header may carry (comma-separated in the environment, a list in the file); `*` turns the check off             |
| `sse_keepalive_secs`   | `INFR_SERVE_SSE_KEEPALIVE_SECS`   | how long a streamed reply may stay silent before the server sends an SSE comment line; `0` sends none                                        |
| `max_body_bytes`       | `INFR_SERVE_MAX_BODY_BYTES`       | the largest request body accepted; a larger one is a `413`                                                                                   |

**`prefix_cache_per_key` keeps one client from probing another's prompts.** With
the cache shared, a request whose prompt starts with something an earlier
request cached is answered faster and reports the reuse in
`usage.prompt_tokens_details.cached_tokens`, so a client can test whether
someone else's conversation starts with a prefix it guessed. Turn the setting on
when the keys belong to mutually distrustful clients: each key is then its own
tenant, a request reuses only what its own key cached, and a slot another key
filled is cleared before it is handed out. The costs are no reuse across keys (a
system prompt several keys send is prefilled once per key) and slots that are
still shared, so one key's traffic can evict another's cached prefix. The tenant
is the key's position in `api_keys`; the key itself is never logged or reported.
With the setting on and no key configured the server refuses to start, since
there is nothing to partition by. It covers the Vulkan engine and the Vulkan and
Metal conversation slots (the CPU backend keeps its weights between requests but
no KV cache, so it has no prefix to share); Metal speculative decoding refuses a
request with it on.

**The `Host` check is DNS-rebinding protection.** A web page whose hostname
re-resolves to `127.0.0.1` is same-origin with a local server and could drive
it, but its requests still carry the page's own hostname. With `allowed_hosts`
unset, the check guards only a server with no API key bound to a loopback
address: it accepts `localhost`, any `*.localhost` name, `127.0.0.1`, `[::1]`
and the bind host, on any port (so an SSH or container port forward works), and
a request with no `Host` at all, which no browser sends. Anything else is a
`403` whose body names this key. A server with an API key, or one bound to a
non-loopback address, is not checked unless the key is set; once set, the listed
names are allowed in addition to the loopback ones and the check always applies,
which is the reverse-proxy and custom-hostname case. An entry that could never
match (a URL, a path, a `*.x` pattern) stops the server at startup. `/health` is
never checked.

**`response_format`** is enforced, not ignored: `json_object` constrains the
reply to a JSON object and `json_schema` to the given schema, streamed or not,
on every path that can force a tool call (Vulkan at any `--parallel`, CPU, a
Metal session). A path that cannot constrain (DiffusionGemma, a Metal
speculative draft) answers `400`, as does a schema the grammar engine rejects.
Thinking is switched off for such a request. Numbers the schema leaves unbounded
are limited in length so a reply cannot run digits to `max_tokens`, and exponent
form is not produced; strings and nesting are not bounded.

The throughput line is **activity-only**: an interval in which nothing happened
emits nothing, so an idle server leaves a clean log and there is no heartbeat to
mistake for load. Its `prefill_tps`/`decode_tps` are the whole server's tokens
divided by the WALL time of that one interval — not cumulative, and not the same
number as the per-request `prefill_tps`/`decode_tps` on the `request done` line,
which are that one request's own speeds (`prompt_tokens / TTFT` and
`gen_tokens / (total - TTFT)`). Request logging carries **counts only, never
prompt text**.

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
infr run model.gguf "hi" --set rope.scaling=yarn --set rope.scale=4 \
  --set rope.yarn_orig_ctx=32768 --ctx 131072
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

Every KV type and compute path is allowed under YaRN, as in llama.cpp. YaRN
folds an attention gain into the score (mscale², about 1.14× at scale 2 and
1.30× at scale 4, with mscale = 0.1·ln(scale) + 1), which amplifies arithmetic
error: infr's quantized paths, a quantized KV cache (`kv.type_k` / `kv.type_v` =
`q8_0`) and int8 activations, carry more error under YaRN than without it, while
its float path stays tight. With a q8_0 KV cache the two engines are of the same
order of magnitude, with or without YaRN (llama.cpp's own prefill error grows
under YaRN and its decode error does not), and infr's float path is far tighter
than llama.cpp's default on both sides. Measured on Qwen3-0.6B Q4_K_M, RX 9060
XT (`Vulkan0`, AMD driver 26.11.2), llama.cpp `b3dceab`, the tolerance gate's
three prompts with 32 forced decode steps, worst KL against infr's CPU f32
reference, YaRN scale 4 with original context 1024 (the llama.cpp row with f16,
coopmat and int-dot off and an f32 KV cache gives 2.7e-5 under YaRN and 7.5e-6
without, so both engines compute the same model and every other gap is
precision):

| KV cache | Run                     | YaRN, prefill / decode | No YaRN, prefill / decode |
| -------- | ----------------------- | ---------------------- | ------------------------- |
| q8_0     | llama.cpp, default      | 6.0e-2 / 2.5e-2        | 2.4e-2 / 5.1e-2           |
| q8_0     | infr, `gpu-kv-q8-float` | 1.7e-2 / 4.1e-2        | 1.5e-2 / 1.4e-2           |
| f16      | llama.cpp, default      | 6.7e-3 / 1.1e-2        | 5.6e-3 / 4.5e-3           |
| f16      | infr, `gpu-float`       | 3.2e-5 / 6.2e-5        | 3.9e-5 / 9.4e-6           |

The tolerance harness reports YaRN's float runs and does not gate them, and
skips the quantized ones, until plan 23 S7 (`docs/testing/gpu-tolerance.md`,
"Under YaRN").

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

**`[debug]`** — poison/barrier/dump switches: `coopmat` (print the enumerated
and chosen coopmat shapes — useful on Intel Arc), `bda_chunk`, `wide_dispatch`,
`chat`, `moe_counts`, `moe_counts_dump`, `poison_uninit`, `no_barrier`,
`full_barrier`, `cpu_op_hash` (`INFR_CPU_OP_HASH=<path>`: the CPU interpreter
appends a hash of every tensor each op reads and writes, for diffing two runs to
the first op that differs).

## The `INFR_*` keys that are deliberately NOT config

Three keys keep reading the environment directly, for reasons a runtime `Config`
cannot fix:

| Key                        | Why                                                                           |
| -------------------------- | ----------------------------------------------------------------------------- |
| `INFR_TEST_GGUF`           | Test fixture: points `infr-gguf`'s tests at a `.gguf` on disk.                |
| `INFR_TEST_MODEL`          | Test fixture: overrides the HF-cache lookup for the model-backed tests.       |
| `INFR_LLAMA_DIFFUSION_CLI` | Dev fixture: points `infr compare` at a `llama-diffusion-cli` binary on disk. |

Two related notes. `INFR_DIFFUSION_VISUAL` is also not a `Config` field — since
it only steers CLI presentation it became the plain flag
`infr run --diffusion-visual`, whose clap `env =` fallback keeps the old
spelling working. And `INFR_CPU` / `INFR_METAL` are **dead**: they were removed
as backend selectors with no aliases. Use `--dev cpu` / `--dev metal`, or
`INFR_DEV=cpu` / `INFR_DEV=metal`.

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

The migration history — the layer machinery, the per-knob polarity tables, and
the slice-by-slice record — lived in the campaign's planning doc while the
migration was in flight; it was deleted at commit `3010e45` once the migration
landed, so that record now exists only in `git log`. What actually moved is
tracked today in
[`crates/infr-core/src/config/manifest.rs`](../crates/infr-core/src/config/manifest.rs).
