# Benchmarking & profiling

`infr bench` matches `llama-bench`'s `-p`/`-n`/`-d`/`-r` flags, so the two are
directly comparable. Pipelines are compiled and GPU state is first-touched at
model load (`Llama::warmup`), so timing measures compute, not one-time setup.
DiffusionGemma's one-time session state (the host `token_embd` table, the
self-conditioning weights, the denoise plans and per-session buffers) is built
by `DiffusionGemmaSession::prepare` before the reps and reported as
`setup <secs>` (`setup_secs` in `--json`), excluded from every rate; see
[`docs/models/diffusion-gemma.md`](../models/diffusion-gemma.md#benchmarking).
**Run benchmarks one at a time** — concurrent GPU work skews results.

```bash
M='unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M'   # MoE perf target

# Prefill (pp = n_prompt/time) and decode (tg = n_gen/time):
infr bench "$M" -p 2048 -n 0 -r 3       # prefill 2048 tokens
infr bench "$M" -p 8000 -n 0 -r 2       # prefill at depth
infr bench "$M" -p 512 -n 0 -d 4096 -r 2  # prefill 512 on top of a 4096-token KV (-d warms, untimed; --ngl 0 too)
infr bench "$M" -p 0 -n 64 -r 3         # decode 64 tokens
infr bench "$M" -p 0 -n 64 -d 2048      # decode at context depth 2048 (-d warms, untimed)
infr bench "$M" -p 0 -n 64 --workload text   # decode after real text, the model's own tokens
```

## The context

On Vulkan `infr bench` opens its context rounded up to a multiple of 256
(`SeamModel::bench_ctx`), as `llama-bench`'s is: llama.cpp pads `n_ctx` to it.
infr's coopmat attention kernels read whole tiles of keys, up to that many, and
are picked only where the read fits the cache. So a context sized to the cell
alone took them away from a chunk ending off the tile grid, which then ran on
the split-K kernels past 512 keys and on the scalar `attn_kv` up to there, and
the two tools did not measure the same thing. The padding stops at `--ctx`, or
at the trained context without one, and never cuts a cell below what it needs.

Decode changes too. The record-once replay takes its chunk count from the
cache's row capacity, so where `attn_split.decode_min_chunk` is 64 a short
decode at depth 0 (`tg32`) ran `attn_kv_dyn_bda` and now runs `attn_live` with
`attn_decode_*`.

Contexts from `attn_flash.min_kv_deep` up were padded already, so cells there
compare with earlier ones, on the tile grid or off it. Below it, a recorded
prefill cell that ends on a multiple of 256 (depth plus prompt) read within its
cache already, so it stands. These take the same kernels as before, checked on
Qwen3-0.6B, gemma-3-1b and Qwen3.5-0.8B (Q4_K_M) and LFM3-1.7B (F16), on an RX
7900 XTX under RADV: `pp512`, `pp2048`, `tg64` and `tg128` at depth 0, and
`pp4`, `pp512` and `tg64` at depth 4096.

On a nearly full card the rounded size can spill the cache, shorten the prefill
chunk or stream weights where the exact size just fitted.

The CPU and Metal benches are not rounded: the CPU's attention has no such tile
gate, and Metal rounds every cache's rows itself. Nor is the MTP arm:
`MtpBudget::of` sizes it in the driver it shares with generation, so padding
there would change a product route. A session's own context is not changed.

## The depth fill

With `-d`, `infr bench` fills the depth once per cell, untimed, and brings the
session back to it before every rep, as `llama-bench` does by saving and loading
its state:

- **Append-only KV caches** drop the rows past the depth
  (`Config::can_truncate_to_depth`).
- **Every other model** keeps a copy on the device of what a rep overwrites, and
  copies it back: each recurrent layer's state (Qwen3.5, Qwen3.6, LFM3), each
  sliding-window ring that can wrap (gemma 3 and 4, LFM3), and DeepSeek V4's
  compressor rings (on the CPU: Vulkan refuses its compressed layers). The copy
  holds those buffers whole, so its size does not grow with the depth.

The Metal bench still prefills the whole depth before every rep for a model it
cannot truncate (recurrent, sliding-window, compressed). So do the
DiffusionGemma bench, `--pg 0,G`, and on Vulkan a session with paged or streamed
weights (a copy would take room that placement uses) and a card with no room for
the copy beside what the timed reps still allocate. The log says so at `info`
for those last two, and for a copy that fails. A paged model on the CPU restores
like any other.

## The model set

Measure each change across a _set_, not one model: the decisions are
shape-driven (`nh/nkv`, `hd`, `n_embd`/`n_ff`, dense vs MoE), so one family
covers one corner of the grid.

- **Qwen3** (the reference shapes): 0.6B and 1.7B Q4_K_M (small, the fast loop),
  8B Q6_K (the 4:1 GQA ratio and the deep-context decode cell), 30B-A3B Q4_K_M
  (the MoE/pager cell).
- **Gemma-3** (a second family shape): `gemma-3-1b-it Q4_K_M` (cached) — a
  different head ratio, head dim and GEMM dims; `gemma-3-4b-it` for the
  deep-context cell (`vulkan-long-context.md`). It also pairs the perf number
  with the model the accuracy harness uses.
- **Bonsai / ternary** (small ternary models, which must run fast as well as
  correctly): the `Ternary-Bonsai-1.7B/4B/8B` GGUFs in the `Q2_0_g64` layout
  `docs/backends/igpu.md` lists as supported; the `TQ1_0`/`TQ2_0` and `Q2_0_g64`
  kernels exist, and the models are cached and benched (`devices/`).
  `bitnet-b1.58` is tested (`docs/models/bitnet.md`) but not benched.

One model at pp512 does not make a tuning decision — the `fixed_grid`
128/256/512 run was one model, which is why it is a revisit — so exercise the
shape a decision branches on, on every device it ships to.

## Workloads

`--workload` says what a run feeds the model, and every result line ends with it
(`[workload llama-bench]`; `"workload"` in `--json`):

- **`llama-bench`** (the default) is `llama-bench`'s workload: the prefill, the
  depth fill and every decode step feed random token ids, so no decode step's
  input depends on what the model generated. Compare infr's figures with
  `llama-bench`'s on this one. On a routed-expert (MoE) model the ids choose the
  experts, so a decode fed the model's own tokens is a different load; before
  this was the default (2026-12-01), `infr bench` decoded the model's own
  tokens, so **earlier MoE decode figures do not compare with `llama-bench`'s**,
  nor with later ones. Dense models compute the same either way.
- **`text`** prefills, and fills the depth, from a built-in text (the GPU
  tolerance gate's frozen deep-context prompt,
  `docs/testing/gpu-tolerance/yarn-and-depth.md`: infr's own docs and code, no
  repetition), and decodes the model's own greedy tokens, as a real session
  does. **`text:FILE`** does the same from FILE. A text that holds fewer tokens
  than the run feeds is refused, never repeated; the built-in text is 52715
  tokens in Qwen3's tokenizer, so prompt plus depth stays below that there. Use
  it for realistic MoE numbers: random ids load the experts unlike text does (on
  Qwen3-30B-A3B one expert per layer takes most of a random prompt,
  `docs/perf/cpu.md`, "The bench prompt's routing, before and after").

The ids are drawn as `llama-bench` draws them (uniform over the vocabulary, one
id per step), not the same ids: infr's are a fixed-seed xorshift stream (the
`rngr` crate's), the same every rep and on every platform, where `llama-bench`
runs the C library's unseeded `rand()` on across its warmup and reps; infr's
vocabulary is the model's embedding rows, `llama-bench`'s the tokenizer's token
count (smaller by any padding); a Windows `llama-bench` draws only ids below
32768 (MSVC's `RAND_MAX`); and on a model that asks for BOS, `llama-bench` puts
one at the start of every prefill it runs (the depth fill, and the timed prompt
after it, so a prefill at depth has a BOS mid-sequence) and feeds one as its
decode's first token, which infr does not.

On a GPU the `llama-bench` workload decodes one step per submit: the chained
decode (`spec.decode_chain`) feeds each step the id the device sampled, which a
fixed feed replaces. A `text` run chains as `infr run` does.

### The workloads on an MoE, measured (2026-12-01)

Qwen3-30B-A3B Q4_K_M on the RX 7900 XTX (`Vulkan0`, AMD proprietary driver,
Windows 11), resident, tg64 at d0. infr at `c34d1e8c` plus the workload change,
release build; llama.cpp `5676dfbe0`, its Vulkan build. One `agent-lock perf`
run, nothing else registered; three rounds, the four arms in the same order each
round, each arm `-r 3`:

- infr default: `infr bench MODEL -p 0 -n 64 -r 3` (`INFR_DEV=Vulkan0`)
- llama-bench: `llama-bench -m MODEL -dev Vulkan0 -ngl 99 -p 0 -n 64 -r 3`
- infr text: the same with `--workload text`
- infr text, unchained: also `--set spec.decode_chain=1`

| Arm                                 | Round 1 | Round 2 | Round 3 |  Mean |
| ----------------------------------- | ------: | ------: | ------: | ----: |
| infr, `llama-bench` workload        |   165.0 |   164.0 |   165.9 | 165.0 |
| llama-bench                         |  202.44 |  202.81 |  202.93 | 202.7 |
| infr, `text` (chained)              |   168.5 |   168.4 |   168.5 | 168.5 |
| infr, `text`, `spec.decode_chain=1` |   166.9 |   166.2 |   167.5 | 166.9 |

Against `llama-bench` on its own workload infr's decode is −18.6% here. The
workload moves infr's figure by little on this card: the model's own tokens read
2.1% above random ids, about half of it the chain (text chained against
unchained, +1.0%) and the rest the routing (text against random ids, both
unchained, +1.2%). An MoE figure taken before this change decoded the model's
own tokens, chained, so it compares with the `text` row, not with
`llama-bench`'s.

On dense models the ids change nothing a step computes, so what moves is the
chain alone. The same run shape right after (one `agent-lock perf` run, nothing
else registered, the arms in the order default, `text`, `text` unchained,
`llama-bench`), means of three rounds in t/s:

| Model             | infr default | infr `text` | `text`, `decode_chain=1` | llama-bench |
| ----------------- | -----------: | ----------: | -----------------------: | ----------: |
| Qwen3-1.7B Q4_K_M |        451.7 |       463.3 |                    451.5 |       380.3 |
| Qwen3-8B Q6_K     |        117.0 |       118.3 |                    116.4 |       112.0 |

Rounds: Qwen3-1.7B default 454.3 / 453.2 / 447.6, `text` 463.1 / 463.4 / 463.3,
unchained 450.9 / 454.1 / 449.6, llama-bench 379.73 / 378.95 / 382.23; Qwen3-8B
default 117.4 / 115.8 / 117.7, `text` 118.3 / 118.3 / 118.2, unchained 117.0 /
115.8 / 116.5, llama-bench 111.96 / 112.08 / 112.07. The default workload reads
as the unchained `text` run does (within 0.5%), and the chain is worth +2.6% on
Qwen3-1.7B and +1.6% on Qwen3-8B: the default workload's GPU decode figure
understates `infr run`'s decode by that much (
[`bench-fed-decode-chain`](../backlog/bench-fed-decode-chain.md)). Not measured:
the iGPU, Metal, and depth.

A diffusion-gemma model has workloads of its own, since its sampler needs real
text: fixed chat prompts when no size is given (`prompt:coding`,
`prompt:question`, `prompt:document`; `--workload prompt:NAME` runs one), and a
repeated sentence (`[workload sentence]`) for the worst-case line and for runs
with `-p`, `-n` or `-d`. It takes neither `llama-bench` nor `text`. See
[`docs/models/diffusion-gemma.md`](../models/diffusion-gemma.md#benchmarking).

## Embedding models

`infr bench <model> -p N` on an embedding-only model times the forward that
`/v1/embeddings` runs, pooling and normalisation included, on a prompt of N
random ids. It prints prompt tokens per second and embeddings per second (`t/s`
divided by N); `--json` has `avg_ts` (tokens per second), `embeddings_per_s`,
`n_prompt`, `reps_ts`, `workload` and `device`. One untimed warm-up comes first,
and every rep's prompt opens with another id than the one before, so a causal
encoder reuses nothing; a rep that reports cached tokens fails the run. It keeps
one KV slot (`kv.slots`), so that the warm-up's allocation serves every rep.

Inputs are embedded one after another, as serve does them. Short texts matter
most, so measure `-p` 16, 128, 512 and 2048, as far as the model's context goes.
`-n`, `-d`, `--pg`, `--mtp`, `--rep-pause-ms`, a `[multi]` split and the `text`
workload are refused, as is a `-p` past the context. `-p` may equal it, which
`/v1/embeddings` does not take: serve keeps one token of the context back.
`infr compare` refuses an embedding model: it has no `llama-bench` arm for one
yet.

## Short runs can measure clock ramping, not kernels

On the RX 9060 XT under Mesa RADV 25.3.5 (Qwen3-1.7B Q4_K_M, sclk read from
`pp_dpm_sclk` after each run), a roughly one-second `-p 512 -n 0 -r 3` run never
reached full clocks: eight such runs at a 1-min load of 0.86–0.94 read 1302–1519
MHz, the reps of one run spread 7–17%, and the four runs of one build ranged
from 6536.5 to 7553.7 t/s. Eight `-p 2048 -n 0 -r 10` runs of the same build
read 2569–2642 MHz. Twelve runs at depth on another build (`14549709`;
`-p 512 -d 8192` and `-d 32768`, `-r 2`, `INFR_PROF_OPS=1`, half of them with
`attn_flash.force_bm32=true`), run back to back with no cooldown, read 2954–3278
MHz. The reps of a pp2048 `-r 10` run still spread 22–26%, but the four runs of
one build agreed within 0.2%. So on that card and driver, compare kernels with
pp2048 and more reps, or at a depth, and read sclk after each run; this was
measured on no other card.

## Run-to-run spread and the bench warmup

Recorded 2026-08-02, when the prefill columns' run-to-run spread was diagnosed
and fixed:

The prefill columns' 6.8–34.5% run-to-run spread was **not** tier
nondeterminism, which is what an old backlog entry originally claimed:
`INFR_PROF_OPS=1` over six back-to-back runs produced a byte-identical (op name,
dispatch count) signature while throughput moved 1029.5 → 1120.4 t/s, and
nothing feeds a tier decision live VRAM at bench scale. The cause was that
`bench_vulkan`'s untimed warmup was a hardcoded `(8, 2)` turn, so the first
TIMED rep of any other shape paid that shape's one-time costs — pipeline
variants, first-touch scratch pools — inside the measured window. Fixed by
warming at the measured shape. `pp4@d4096` peak-to-peak went 8.4% / 20.2% to
4.3% / 7.9% over four sweeps each way, and the worst named row (Qwen3.6-35B-A3B
UD-IQ3_S) 20.2% → **1.4%**.

**The residual, accepted.** Qwen3-0.6B and gemma-3-1b keep ~8% peak-to-peak on
`pp4@d4096`. That column times four tokens — ~3.7 ms wall per rep of which ~2.8
ms is device time — so roughly a quarter is host-side record/submit/fence and
its jitter is what is left. Options if it ever matters: raise `-r` for that
column only, report the median instead of the mean, or accept that a four-token
measurement resolves nothing under ~10%. `infr bench` prints the per-rep min-max
and spread on every line, so this is visible in the output rather than inferred.

**Methodology that outlived the diagnosis:** alternate A/B legs at least twice
and report every repeat, never a single value or an average that hides the
spread. A single-leg A/B on this box has been wrong by 9% — that outlier (one
leg in thirteen, gemma-3-12b `tg128 @ d8192`, 75.9 against a 83.0–83.3 cluster,
and it was the FIRST leg run against that model) was measured on the pre-fix
binary and never re-run, so it is a reason for the rule and not evidence about
the current tree.

### Short-turn cells re-run one at a time (2026-12-12)

Moved here on 2026-12-15 from `perf/devices/rx7900xtx-radv.md` (the RX 7900 XTX
under Mesa 26.3.1 RADV, `Vulkan0`, infr release `c3367895`, `llama-bench`
`89a6a470`), where it checked that page's 2026-12-12 sweep.

Each model's short-turn cells were re-run one at a time, at depth 0, 16384 and
32768: `pp2`, `pp4`, `pp8`, `pp16` (`-n 0`) and a 64-token decode, both tools,
`-r 3`, with the load at each cell. The commands, per cell and depth `D`, with
`--ctx` set to `D` plus 1024:

```sh
infr bench <model> --dev Vulkan0 --ctx <D+1024> -p P -n N -d D -r 3 --json
llama-bench -m <gguf> -dev Vulkan0 -ngl 999 -p P -n N -d D -r 3 -o json
```

They reproduce the short-turn rows to within 4.3% (0.6B, from
`Vulkan0-q06deep.cells.txt`), 5.6% (1.7B), 4.6% (8B) and 13.3% (30B-A3B,
`pp4@d0`: 313.85 t/s there at load 1.61 against 277 in the sweep) on either
tool, so single short-turn cells are good to a few percent and the MoE's
`pp4@d0` less. `Vulkan0-q06.cells.txt` is the same cells for the first 0.6B pass
(load about 1.9 at its start, 1.04 (`pp8@d32768`) to 1.90 (the `@d0` cells) per
cell), run before the depth rerun; its figures sit within a few percent of the
rerun's (for example `pp8@16k` 705.95 against 718.48 t/s infr, 892.88 against
900.90 llama.cpp).

## Profiling per-op time

Profile per-op GPU time (timestamp queries) with `INFR_PROF_OPS=1`. Every
dispatch is timestamped and labeled **automatically with its kernel name** (plus
a few role overrides like `expert_gateup`/`expert_down`); no manual stamping. It
prints ONE `[prof:vulkan]` table at process exit, folded over every submit of
the run, beside ONE aggregate headed `== per-op device report: …` (per-kernel
totals, counts, avg, %GPU over all timed submits; warmup runs unprofiled). Add
`INFR_PROF_OP_SHAPES=1` for shape-itemized GEMV/GEMM buckets
(`mmvr:m4:1536x24576`). Folding the table is what keeps a run readable when one
forward is many submits (expert parallelism splits at each all-reduce boundary):
the table prints once, while each segment's timestamp readback — the query pool
belongs to the segment's recorder — is still paid on every segment. Details in
[`playbook.md`](playbook.md).

Prefill:

```bash
INFR_PROF_OPS=1 infr bench "$M" -p 2048 -n 0 -r 1 2>&1 | tail -30   # exit aggregate
```

Decode needs `INFR_SEAM_REPLAY=0`. By default decode replays a recording that
carries no timestamps, so its dispatches are not timed:

```bash
INFR_PROF_OPS=1 INFR_SEAM_REPLAY=0 infr bench "$M" -p 0 -n 64 -r 1 2>&1 | tail -30
```

An empty report is not a bug: it means no dispatch was timed. A run that
replayed decode says so twice, once in a log line when the first replay runs and
once in place of the table at exit
(`== per-op device report: empty. N replayed forwards ran from the replay tape …`).
When prefill was timed and decode replayed in one run (`infr run`,
`infr serve`), the table covers prefill alone and a line under it counts the
replayed forwards it is missing. `infr bench` measures one test per invocation:
the `--pg` turn when set, else decode when `-n` is above 0 (`-p` is then
ignored), else prefill of `-p` tokens. So profile prefill and decode in separate
runs, as above.

## GPU micro-benches

A test takes its timings only under `INFR_MEASURE=1`; without it, it says
`not measured` and runs its checks alone, if it has any.

GPU micro-benches (`crates/infr-vulkan/tests/`: `decode_gemv_bw`,
`float_gemv_bw`, `kq_fma_gemv`, `logits_tail`) time their reps through
[`infr_vulkan::bench::run`](../../crates/infr-vulkan/src/bench.rs), never
through a raw `Recorder` they submit once. A recorder never closes a submit
between ops, so N reps recorded into one put all N in a single submit, and a
slow kernel at a large N passes the hang watchdog of an integrated GPU (about 2
s on RADV; "Why the runner exists", below). `run` probes a few ops, packs as
many into a segment as fit the budget (`submit.budget_ms`, never above
`infr_core::SUBMIT_BUDGET_NS`), submits the segments through the same cut
decision the forwards use, and returns a
[`BenchReport`](../../crates/infr-vulkan/src/bench.rs). Writing a new one:

- **Pass the op as the closure** (`record(&recorder, k)` records op `k`; a new
  segment opens with a barrier, so op `k` may read what op `k - 1` wrote), and
  take every time from the report. A fixed rep count is fine; a bench that sizes
  its reps from a probe uses `infr_testkit::bench::reps_for`. Take the best of N
  with `best_of` and convert with `gbps`.
- **Know what it guarantees.** Segments are cut by the largest per-op average
  measured so far, so ops must cost the same or _step_ rarely: a step in cost
  overruns the segments cut before it was measured (`BenchReport::over_budget`
  says one did), but after a few segments the cuts catch up; a cost that _ramps_
  continuously overruns by an unbounded multiple. A sweep over depth or size
  therefore calls `run` once per point, not once over the whole sweep. A queue
  without timestamps is an error, not a fallback.
- **Warm up first.** The probe assumes steady clocks and built pipelines; one
  untimed `run` before the timed ones keeps pipeline creation, first touch and
  clock ramp out of it (the same ramping the "Short runs can measure clock
  ramping, not kernels" section measures for `infr bench`).
- **Pick a window and say which.** `BenchReport::host_ns` is the wall time
  around the run, recording and submission included; `gpu_ns` is the sum of the
  segments' GPU time. The benches above print the host window per op
  (`host_per_op`), because every figure already on the device pages was recorded
  that way. A bench that also reports `gpu_ns` labels it and keeps it out of the
  host column; do not mix the two in one table.

`tests/bench_seam.rs` fails the build of a bench that bypasses this: it scans
every file under the crate's `tests/` and `examples/` for an item that builds a
recorder, reads a clock and submits it. A bench that is deliberately raw (one
dispatch per submit, say) adds an entry to the guard's `ALLOWED` list with the
file, the function name and the reason; an entry that no longer matches also
fails, so the list cannot go stale. The guard's header lists what a text scan
misses.

### Why the runner exists

`kq_fma_mrow_bw` reset the Raphael integrated GPU (RADV, a hang watchdog of
about 2 s). It recorded 32 dispatches of `native_mrow_q4k` on the 2560x262144
`lm_head` shape at m=2 into one raw-recorder submit. Measured on Vulkan1
(9950X3D Raphael, Mesa 26.3.1): 1, 2, 4 and 8 dispatches took 90.0, 174.1, 347.3
and 693.6 ms, so time is linear in dispatches and nothing hangs at those counts;
32 take about 2.77 s. `kq_fma` mrow costs 35.5 ms per dispatch at m=2 and 136.7
ms at m=8. Production was not exposed (`gemv.kq_fma` defaults to
`!dot_accelerated`, off on this device). The cause was that each GPU benchmark
decided for itself how much work goes into one submit, and nothing checked it,
while production solved the same problem in the adapter's `execute_static` with
no shared code ([how it splits](../internals/dispatch.md)).

Benches outside the runner, and why they are safe:

- **Through the production seam**: `dispatch_budget_probe.rs`,
  `work_split_parity.rs`, and `infr bench`
  (`seam/model/vulkan.rs::bench_vulkan`, `seam/model/metal.rs::bench_metal`) go
  through `execute_static`. `infr compare` shells out to llama-bench.
- **`tests/bench_support/mod.rs`**, a bounded harness of its own (`time`,
  `submit`, `measure`, `batch_operations`, `Timing`, `Outcome`) that several
  micro-benches share (grep `mod bench_support`). It uses the host clock,
  `BATCH_BUDGET` 50 ms, `MAX_DISPATCHES` 16, `MAX_OPERATIONS` 16, and one op per
  batch on integrated GPUs. Its cold first op is unguarded, its window includes
  CPU recording, and it is per-binary (`mod bench_support;`). It is on the
  guard's allow-list, as is `bw_scan` (one dispatch per submit).
- **Transfer and system probes** (`bandwidth_probe`, `interconnect_probe`,
  `many_backends`, `uma_probe`, `llc`): no bulk compute, not a watchdog concern.
- **Metal** (`gemv_bw`, `moe_bw`, `deltanet_bw`, `dispatch_overhead`): one graph
  execute per rep, host clock, no splitter, no observed hang.
- `examples/coopmat2_test.rs` is raw ash with per-dispatch timestamps, the only
  per-dispatch GPU timing in the tree, and has no budget.

The timing helpers live in `infr-testkit` (`reps_for`, `best_of`, `gbps`); the
runner lives in `infr-vulkan` because a `testkit -> infr-vulkan` edge would be a
dev-dependency cycle. `Recorder::finish_timed() -> Result<Option<u64>>` and
`PendingSegment::wait_timed` give the closing segment's GPU time to the caller
(`Recorder::finish() -> Result<()>` discards it); `None` is a queue without
timestamps. Three facts of the production side (`../internals/dispatch.md`)
shape what a bench can share:

- The work estimate covers only multi-row GEMM and GEMV and
  `attention_prefill_nc_fa` (`tag_gemm*` for m>1, `work_next`); `work.rs` says a
  decode step is never split, timed or cut by it. The work budget therefore
  cannot protect m=1 GEMV benches, `quant_q8` or any untagged kernel.
- A raw `Recorder` range-cuts one heavy tagged dispatch (`record_dispatch` in
  `recorder/work_cut.rs`, when not persistent and splitting is enabled) but
  never closes a submit between ops. The cut decision (`SegmentLimits::cut`) is
  taken by the adapter's `execute_static` and decode recording, and by the
  runner (`infr_vulkan::bench::run`).
- `submit_cap_from_measurement` clamps to at least `MIN_SPLIT_DISPATCHES` (16),
  which is wrong for a bench whose dispatches take 60 ms or more.

### The runner's design choice

The owner chose option (d) on top of (a), on one shared core, on 2026-12-09. The
question was whether benchmarks and production share one segmenting core or stay
separate. The options, with what each guarantees:

- **(a) A shared test-side harness in `infr-testkit`** (policy, stats, GB/s,
  best-of-N, `reps_for`): one copy of the duplicated loops, one place to fix
  them, cheap, and fits Metal as is. It does not guarantee a bench stays under
  the watchdog: it is a convention.
- **(b) The raw `Recorder` guards itself.** Guarantees structurally that a
  recorder submit stays bounded, but only for tagged dispatches. Declined: it
  changes semantics for every raw-recorder user (parity tests,
  `rec.dispatches()` accounting) and injects barriers into timed windows, high
  risk for a test problem; Metal has no recorder, so nothing carries over.
- **(c) A bench API on the `Backend` trait.** Guarantees the same bound on every
  backend through one entry. Metal fits naturally. Declined: a pre-1.0 breaking
  change to the trait, and it either loses direct control over the kernel
  variant or is Vulkan-only.
- **(d) A segmented runner owned by the backend crate, `infr_vulkan::bench`**,
  the one built, with the `bench_seam` source-scan guard and both timing windows
  offered and labelled (the host window the default, so device-page history
  holds). A bench through the runner cannot put more than the budget into one
  submit, and a raw-recorder bench is a test failure. Metal gets a sibling
  driver over the shared policy (open:
  [metal-parity-through-ci](../plan/metal-parity-through-ci.md) K0).

The intent behind (d) is one shared `Segmenter` core: the budget, the cut
decision (`segment_cut`, `submit_cap_from_measurement`, `SUBMIT_BUDGET_NS`, the
`WorkModel` math), per-segment GPU time, and a "close and continue" step in the
style of `Recorder::rollover`. Production keeps its estimate, calibrate and
ratchet front-end; benchmarks get a thin measured-time front-end. Two
independent reviews (a survey of every GPU benchmark and a review of production
dispatch handling, on `main` at `cbc06bf3`) reached this: the survey recommends
(d) on (a), and the production review recommends sharing the pure decision core
and does not recommend making `execute_static` itself reusable. What is shared
is in `crates/infr-vulkan/src/segmenter.rs`: the bounds and the cut decision
(`SegmentLimits`) and the window of unwaited segments (`InFlight`). The
estimate, the ratchet and per-segment GPU time stay where they were.

### Bounded iGPU benchmarks (2026-10-09)

The following synthetic `bench_support` runs were made headlessly and serially
on native Windows with `Vulkan1` (AMD Radeon(TM) Graphics, integrated RDNA2).
Confirm the integrated index with `infr devices` on your machine before setting
`INFR_DEV`. No model download is needed. Run from a headless terminal; process
launchers should use no-window process creation and drain both output streams.

```powershell
$env:INFR_DEV = "Vulkan1"
$env:INFR_MEASURE = "1"
cargo test --release --locked --offline -p infr-vulkan --test small_m_bench --test attn_dsplit_probe --test attn_ktile_probe --test gemm_bench --test moe_id_gemv_real_dims -- --include-ignored --nocapture --test-threads=1
```

These binaries select small integrated shapes before allocating test buffers.
Their shared `bench_support` helper reports the selected device, capabilities,
built kernels, logical-operation and actual-dispatch counts, and
record/submit/wait wall time. Integrated submissions contain one logical
operation; the dispatch cap is checked before submission. The completed-batch
budget stops further batches, **not a dispatch already running**. Cold timings
are separate, and stopped or insufficient samples produce no throughput result.
One cold expert-GEMM sample stopped in the combined validation run; this is not
complete timing coverage of every case. TDR settings and production submission
policies are unchanged.

Attention retains finite/nonzero reference checks and its numerical tolerance.
MoE checks all grid formats, both projection orientations and every bank after
execution; integrated coverage is scaled parity, not real-dimension performance.
The original discrete timing budgets still fail on incomplete required samples.
`gemm_bench` uses zero inputs for performance only and does not establish
parity.

Unsupported cooperative-matrix and shared-memory-heavy variants are reported
before recording, not replaced with another kernel under the same label. On this
device that excludes direct cooperative-matrix GEMMs, non-FA attention, DeltaNet
variants and the `w128` K-tile. Those paths, discrete-device execution and other
vendors remain unverified by this Windows run.

## Validating Vulkan work

Any change touching `infr-vulkan` (kernels, recorder, adapter, pager) must run
its GPU tests and at least one end-to-end generation under the Khronos
validation layer, and fix every error AND warning it reports before landing
(validation silence is the bar, not "it produces the right tokens" —
robust-access reads, missing barriers, and binding-range overflows can return
plausible garbage instead of crashing):

```bash
VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation cargo test -p infr-vulkan -- --ignored
VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation infr run "$M" "smoke prompt"
```

A change to a barrier or to the recorder's hazard tracking also runs the
recorder tests with synchronization validation, which reports an access that no
barrier orders:

```bash
VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation VK_LAYER_VALIDATE_SYNC=1 \
  VK_LAYER_SYNCVAL_SHADER_ACCESSES_HEURISTIC=1 \
  VK_LAYER_DUPLICATE_MESSAGE_LIMIT=1000000 \
  cargo test -p infr-vulkan --lib recorder:: -- --ignored --test-threads 1
```

It sees bound buffers and indirect arguments. It does not see a read or a write
by device address (weights, and the KV cache where a kernel takes its address),
so silence there proves nothing. Show first that it reports a planted fault.
Without the message limit in the command, the layer drops a report after its
tenth copy, also those of later tests. The `recorder::` tests are clean under
synchronization validation (0 validation errors/warnings expected).

The layer ships with the `vulkan-validation-layers` package. It slows GPU work
noticeably — use it for correctness passes, never inside timed benches.

## Comparing to llama.cpp

`infr compare` shells out to `infr bench` and `llama-bench` (from `PATH` or
`--llama-bench <path>`) with matching flags on coding-agent-shaped workloads
(prefill, decode-at-depth, whole turns). `--ctx` is the comma-delimited depth
list, 16384 and 32768 by default:

```bash
infr compare "$M" --ctx 16384,32768 --gen 256 --turn 2048,256 --reps 2
```

Cells print under canonical names: `pp<P>@d<D>`, `tg<G>@d<D>` and
`pg<P>,<G>@d<D>`, always with `@d`. D, and the size of a `pp`, print in k when
exactly divisible by 1024 (`pp4k@d16k`, `pp512@d0`), so 8000 stays `8000`. `tg`
and `pg` token counts stay plain digits. Figures print to one decimal below 100
`t/s` and as integers from 100; the ratio prints as `0.000`.

Every `infr compare` mode (single-model, `--sweep`, `--standard`) emits the same
self-describing run record and supports two output formats via
`--format md|json` (default `md`). `compare` is the only command with
`--format`, while `infr bench`, `infr tune show`, and `infr tune check` keep
`--json`:

- **Markdown (`--format md`, the default):** emits the device-page layout first
  — the 7-column summary table
  (`Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama | Run`, with
  `Run` filled with `1`) and the `### Runs` provenance list built from the run
  record — followed by mode-specific details (`--standard` adds the per-cell
  spread/load detail table; `--sweep` adds the `BIGGEST GAPS` ranking; single
  model adds the MTP speedup and `dg-e2e` lines).
- **JSON (`--format json`):** carries the run record under `"run"` beside each
  mode's structural rows (`"models"` / `"cells"` for `--standard`, `"models"` +
  `"biggest_gaps"` for `--sweep`, `"sections"` for single model), with every rep
  and its time and whether it counted (infr's rate at 2 decimals, llama.cpp's at
  full precision) and the means unrounded. Which reps count is
  [the warm-up rule](#the-warm-up-before-a-figure).
- **`--out-dir <DIR>`:** optional archive output (`--out-dir` is the only way to
  write an archive file; stdout is unchanged). The output is streamed into a
  temporary `.partial` file in `DIR` and committed without replacing existing
  files (`-2`, `-3` on collision) as
  `<DIR>/<utc>-<sha>[-dirty]-<device>.<md|json>` when the run completes (even if
  cells recorded `error:` or `not run:`), printing `wrote <path>` on stderr; an
  interrupted or errored run removes `.partial` and writes no final file.
- **Provenance and redaction:** `--host-label <NAME>` attaches an optional host
  label to the record (hostname is never recorded), and
  `--llama-build-type <TYPE>` records llama.cpp's build type (such as `Release`
  or `RelWithDebInfo`; `llama-bench` does not report it, so unset prints
  `not recorded`). The command line, config paths, and overrides are redacted:
  the home directory becomes `~`, models become `repo:quant` or file name,
  binaries become their file name, and secret config keys (`serve.api_keys`) are
  recorded by key without values.

```bash
# Default Markdown table + `### Runs` block and archive file:
infr compare --standard "$M" --out-dir target/perf --host-label xtx-linux --llama-build-type Release

# Sweep archive (replaces the old perf-sweep wrapper): build first, `--dev MTL0` on macOS:
cargo build --release -p infr-cli && ./target/release/infr compare --sweep --out-dir target/perf "$M"

# JSON output (with `--out-dir` writing `<utc>-<sha>-<device>.json`):
infr compare "$M" --format json --out-dir target/perf --host-label xtx-linux --llama-build-type Release
```

`infr compare` forwards configured `kv.type_k` / `kv.type_v` formats (for
example `--set kv.type_k=q8_0 --set kv.type_v=q8_0`) to `llama-bench`, and to
the `llama-cli` / `llama-diffusion-cli` arms, as `-ctk` / `-ctv`. Unset and
`f16` omit both flags, and a format llama.cpp cannot hold (`turbo*`) is refused
before any model is resolved. Both tools are not guaranteed to run the same
format: `infr` can still fall back to `f16` where a model or backend gates a
mixed or non-f16 cache (Metal mixed `q8_0`/`f16`, MLA), and the `--standard`
provenance records each tool's actual KV formats (`kv_k` / `kv_v` for `infr`,
`type_k` / `type_v` for llama.cpp).

`infr compare --standard <models...>` runs the standard set of
[`benchmark-standard`](../plan/benchmark-standard.md) for each model:

- The cells: `pp512`, `tg128` and `pp2/4/8/16` at `d0`; `tg64` and `pp4` at
  `d4k`; `pp8k` and a `pp<D>` at `d0`; and at each `--ctx` depth `pp512`,
  `pp4k`, `pp2/4/8/16`, `tg<--gen>` and one `pg<P>,<G>` per `--turn`.
  `--turn 8192,512` adds the large turn, and `--ctx 16384,32768,65536` adds the
  64k cells.
- The method: each cell runs infr, llama.cpp, llama.cpp, infr (ABBA), and at
  depth on a Vulkan device llama.cpp, infr, infr, llama.cpp, since infr's reps
  pause as long as llama.cpp's restore took
  ([depth cells](#depth-cells-start-from-an-idle-card)). Each run has at least
  `-r` counted reps ([the warm-up rule](#the-warm-up-before-a-figure)), and the
  figure is the mean of the 2 rounds' means of counted reps, so that a round of
  many reps weighs no more than one of few. A tool that fails on its second
  round keeps the first: its figure is the mean of the rounds that ran, printed
  as `<t/s> (partial: <cause>)`, with no ratio; nor has a cell with slow reps
  ([the warm-up rule](#the-warm-up-before-a-figure)). The details table prints
  each side's `min-max` over the counted reps, each run's first rep, the rep
  pause (`infr rep pause ms` beside `llama.cpp restore ms`) and the 1-minute
  load at the cell's start (read from `/proc/loadavg`, so `n/a` off Linux).
- What it records: the run record under `"run"` / `### Runs` — UTC start/end,
  infr build (`INFR_BUILD_SHA`, the short git sha, `-dirty` when the tree had
  changes, `unknown` outside a checkout) and crate version, resolved
  `infr bench` device + `llama-bench` device fields, OS/CPU/RAM and optional
  `--host-label`, `llama-bench` file name / `build_commit` / `build_number` /
  git fork (when running from a checkout) / `--llama-build-type`, `gatr perf`
  window (when `GATR_PERF_ID` matches `gatr status --json`), redacted command
  line, each tool's ubatch and KV types, tuning report hash and match key,
  redacted `--set` and `INFR_TUNE` overrides, start/end and per-cell 1-minute
  load, and each model's trained context.
- A cell whose depth + prompt + reply passes the model's `context_length` is not
  run (`not run: context`). One that does not fit the device is
  `not run: memory`: `infr bench` refuses after its measured context clamp, and
  `llama-bench` fails to allocate. Any other tool failure shows as `error:` and
  its last line. No cell is dropped.
- A model that does not run at all is a row of its own, and an entry in the
  `--format json` object with `"cells": []`: `error: …` when it does not
  resolve, `not run: unsupported` for a diffusion-gemma model, and
  `not run: context unknown (…)` when its trained context cannot be read.
- `--json-out <FILE>` keeps the `--format json` object in FILE, with or without
  `--format json`. FILE is replaced whole (written beside it, then renamed)
  before the first cell and after every cell, so a run that is killed or crashes
  leaves a valid object with `complete` false and the cells not come to listed
  as `not run: not reached`. It replaces what an earlier run left there, so give
  each run its own. A FILE that cannot be written fails before anything is
  measured; a later write that fails is warned of, and fails the command where
  the last one did.

### Stopping a run

`SIGINT` or `SIGTERM` (Ctrl-C, `timeout`) stops `infr compare` in every mode: it
starts no further process, retry or replacement run, and exits 130 or 143. It
signals no child. Ctrl-C and `timeout` signal the whole process group
themselves, and killing `llama-bench` in the middle of a submit can
[wedge a GPU](../known-issues.md#a-process-that-dies-mid-submit-wedges-an-integrated-amd-gpu),
so where only `compare` is signalled it waits for the child's run to end. A run
that then ends whole is kept; one that fails is put down to the stop, its error
in the log. An `infr bench` child that the signal reached too gives no figure,
since it exits with the signal's status, and neither does the DiffusionGemma run
that `compare` makes in its own process where the signal cut a rep. A second
signal ends `compare` at once, with a warning on stderr and no result printed.

A stopped `--standard` run still prints the whole plan, as the table or the
object with `complete` false. A cell or model not measured says
`not run: stopped`. A cell cut in the middle keeps the whole rounds of each side
as `partial: stopped`, with no ratio. A round whose replacement run (for too few
reps) was not started is not whole.

### Prism ML Bonsai

Performance comparisons for Prism ML Bonsai models must pass `--llama-bench`
pointing to a `llama-bench` built from the Bonsai fork (`ref/llama.cpp-bonsai`,
https://github.com/PrismML-Eng/llama.cpp) rather than upstream `ref/llama.cpp`,
because the fork carries better overall Bonsai support. Record the fork and
commit in the run's provenance alongside `build_commit` and the rest of the
run's metadata.

### DiffusionGemma

`infr bench <model>` with no size runs the chat prompts, whose `coding` line is
the figure to quote; the worst-case line and any run with `-p`, `-n` or `-d` use
the repeated sentence
([`docs/models/diffusion-gemma.md`](../models/diffusion-gemma.md#benchmarking)).
`infr compare` uses a prompt of its own, described below.

DiffusionGemma has no upstream-merged `llama-bench` support, so
`infr compare`/`infr compare --sweep` route `arch=diffusion-gemma` models to a
different oracle: the reference fork's `llama-diffusion-cli` (the author's
checkout of llama.cpp PR #24423, resolved via `INFR_LLAMA_DIFFUSION_CLI` >
`PATH` > the fork's `build-vulkan`/`build` directories — see
`ModelBench::llama_diffusion_cli_path` for the exact precedence and its PATH
fallback caveat). It prints two rows instead of the usual pp/tg matrix:
`dg-step` (in-step-parallel tok/s ratio — the apples-to-apples number, since
both implementations run entropy-bound and take a different number of denoise
steps) and `dg-e2e` (informational end-to-end tok/s, each side's own step count
folded into the row so the mismatch is visible; infr's side also shows the
one-time `setup` time, excluded from both rates). Details in
[`docs/models/diffusion-gemma.md`](../models/diffusion-gemma.md).

Useful knobs: `--temp` / `--top-k` / `--top-p` (sampling; `--temp 0` → greedy),
`--max-new`, `--ctx` — or the `sampling.*` / `device.*` config paths, or their
`INFR_*` twins. See [`config.md`](../config.md).

## The warm-up before a figure

`infr compare`, in every mode that runs `llama-bench` and `infr bench`, treats
both tools' reps by one rule (`crates/infr-cli/src/compare/reps.rs`):

- At depth 0 a run's leading reps are left out until they add up to
  `WARMUP_WORK_SECS` of timed work, always at least one.
- `-r` is the least number of counted reps. A run of reps shorter than
  `SHORT_REP_SECS` counts at least `SHORT_MIN_COUNTED`.
- A run that leaves too few is run again with enough reps, planned from its
  fastest rep (the last of at most `MAX_MEASURE_RUNS` runs with a much larger
  margin), until one counts enough, and only the latest is used. No run does
  more than `MAX_RUN_REPS` reps. A run that still counts too few is marked, and
  each rerun says so on stderr.
- A run whose first and second half of counted reps differ by more than
  `DRIFT_MAX` is marked. Runs with fewer than `DRIFT_MIN_REPS` counted reps are
  not checked, so no mark can also mean that.
- At depth the first rep alone is left out, `-r` reps are counted, and infr's
  reps pause as long as llama-bench's restore
  ([depth cells](#depth-cells-start-from-an-idle-card)).
- A cell is not comparable when a counted rep of either tool is under
  `SLOW_REP_SHARE` of that tool's fastest rep of the cell, at any depth. One
  such rep is enough, however many are counted. The fastest is taken over all
  its rounds and every rep, counted or not, those of runs replaced for too few
  reps too, since all the counted ones can be slow beside a rep that was not; a
  slow rep that is not counted marks nothing by itself. The figure keeps its
  value with a `§`, the cell gets no ratio and names the tool (`--standard` in
  the ratio column, the other modes at the end of the row), `--sweep` leaves it
  out of its ranking, and the MTP speedup is not taken of such a base figure.
  `--standard`'s details table gives that fastest rate beside the side's
  `min-max`, and `--format json` gives it per round (`fastest_t_s`), each side
  that ran a `slow_reps` flag, each cell the sides in `not_comparable` and the
  run settings `slow_rep_share`. The tool cannot know the cause; the
  [MX550's slow mode](../known-issues.md#the-nvidia-mx550-drops-into-a-slow-mode-under-sustained-prefill)
  looks like this. A rep at that share or above is not marked, so no mark does
  not mean the reps agree, and a cell where every rep is slow is not caught,
  since nothing in the cell shows it.

The first rep and the figure answer different questions: the first is a short
request after a pause, the figure is taken after the warm-up. The details table
of `--standard` shows the first rep beside the figure, and `--format json` holds
every rep. Both tools still do their own warm-up before it. The MTP arms and the
DiffusionGemma oracle run one process per rep and count every one, so the
slow-rep rule does not apply to them; `infr bench` on its own is unchanged.

**Figures recorded before this rule include every rep** from the first, so a
short cell's recorded ratio can be far from what the same builds give now.

### Why 1 s: the slow start at depth 0

`pp4`, `pp16` and `pp32` at `d0` with `-r 40`, two runs each, on 2026-12-28:
infr at `2f95b438` (release, `--dev`), `llama-bench` `89a6a470`
(`ref/llama.cpp`), Q4_K_M, Mesa RADV, run under `gatr perf` at a 1-minute load
of 2.1 falling to 1.8.

```bash
llama-bench -m <gguf> -ngl 999 -dev VulkanN -fa auto -p P -n 0 -d 0 -r 40 -o json
infr bench <gguf> --dev VulkanN -p P -n 0 -d 0 -r 40 --json
```

"Settles" is the first of three reps in a row at 95% or more of the median of
reps 21 to 40; "work" is the timed time before it. Both runs are given. On the
RX 7900 XTX:

| Model | Shape | Tool      | First rep t/s | Settled t/s | Settles at rep | Work before, ms |
| ----- | ----- | --------- | ------------: | ----------: | -------------: | --------------: |
| 0.6B  | pp4   | llama.cpp |    1242, 1457 |  2255, 2366 |         20, 28 |          44, 56 |
| 0.6B  | pp4   | infr      |    1365, 1404 |  1407, 1404 |           1, 1 |            0, 0 |
| 0.6B  | pp16  | llama.cpp |    1989, 1998 |  4277, 4324 |         17, 19 |          79, 86 |
| 0.6B  | pp16  | infr      |    3002, 3082 |  4325, 4339 |         20, 20 |          82, 84 |
| 0.6B  | pp32  | llama.cpp |    3889, 3795 |  8022, 8053 |         18, 16 |          88, 79 |
| 0.6B  | pp32  | infr      |    4569, 4285 |  6999, 7179 |         20, 27 |        107, 142 |
| 1.7B  | pp4   | llama.cpp |      925, 923 |  1500, 1500 |         17, 17 |          53, 52 |
| 1.7B  | pp4   | infr      |      923, 978 |  1048, 1071 |           6, 4 |          21, 12 |
| 1.7B  | pp16  | llama.cpp |    1286, 1278 |  1948, 1953 |           7, 7 |          60, 61 |
| 1.7B  | pp16  | infr      |    2392, 2382 |  3299, 3435 |         17, 22 |         92, 117 |
| 1.7B  | pp32  | llama.cpp |    2537, 2537 |  3864, 3861 |           7, 7 |          61, 62 |
| 1.7B  | pp32  | infr      |    3220, 3184 |  4579, 4579 |         15, 14 |        115, 106 |

The Raphael iGPU showed no slow start in any of these cells, for either tool. On
the XTX, llama.cpp settles after 7 to 28 reps and 44 to 88 ms of timed work;
infr after 1 to 27 reps and 0 to 142 ms, its `pp4` rows settling at reps 1, 4
and 6. Both ranges spread severalfold, so these figures do not settle whether a
time or a count ends the slow start. The time was chosen because a rep's length
differs by far more between cells; from `digitaloten`'s rates on an Arc A750
(issue #199) we work out about 0.4 s of work there, and `WARMUP_WORK_SECS` is
set over that.

### Depth cells start from an idle card

`llama-bench` with `-d` fills the depth once, saves the state, and restores it
before every rep, with no shader work meanwhile. `infr bench` truncates or
restores its cache, so on its own its reps follow each other. On the RX 7900 XTX
(same builds, Qwen3-0.6B), the graphics clock was sampled every 0.4 ms from
`hwmon`'s `freq1_input` and split by the lines `llama-bench --progress` prints:

| Cell        | Gap between reps, ms | Rep, ms | Clock in reps, MHz (p10 / p50 / p90) |   t/s |
| ----------- | -------------------: | ------: | ------------------------------------ | ----: |
| pp4@d0      |                 0.00 |    1.56 | 2712 / 2894 / 2985                   |  2559 |
| pp512@d0    |                 0.02 |    17.9 | 2639 / 2828 / 2867                   | 28540 |
| pp4@d4096   |                 21.6 |    3.99 | 10 / 41 / 1293                       |  1003 |
| pp512@d4096 |                 21.5 |    56.9 | 1198 / 1551 / 2012                   |  9006 |

More reps do not help `llama-bench` here: its `pp4@d4096` is flat from rep 2 to
rep 40, about 27 ms of wall time a rep for 4 ms timed (infr: 3.5 ms a rep,
Raphael: 65 ms for both). The owner's choice is that both tools start cold:

- `infr compare` runs llama.cpp first on a depth cell (on a Vulkan device), and
  times its restore: from the end of a rep's timed work to the
  `depth run … (cached)` line that `llama-bench` prints once it has restored.
- Its infr children get that as `infr bench --rep-pause-ms`: a busy-wait before
  each rep, after the cache is truncated back, restored or refilled.
  `infr bench` on its own does not pause.
- The pause is in the details table, in `### Runs`, and in `--format json`
  (`rep_pause_ms`). Where it could not be read, infr does not pause and the row
  says so.

infr's thread spins in the pause (`std::hint::spin_loop`), because
`llama-bench`'s host thread is busy for the whole of its restore where the
card's memory is host-visible, as on the XTX: there `ggml_vk_buffer_write_2d` is
a `memcpy`. A sleeping thread would add a cold host that `llama-bench` does not
have. Where the memory is not host-visible, `llama-bench` submits a transfer and
waits for it, so its thread is partly idle and the card works meanwhile.

The choice was measured on the RX 7900 XTX (Qwen3 0.6B and 8B, Q4_K_M,
`llama-bench` `89a6a470`, `d4096`, under `gatr perf`), on `fb8e2ac9c` with an
uncommitted probe that switched what fills the pause, with the RADV driver of
Mesa 26.3.3. The order was llama.cpp, sleep, busy-wait, upload, upload,
busy-wait, sleep, llama.cpp; each figure is the mean of two runs, without each
run's first rep. Ratios are infr over llama.cpp.

| Cell           | llama.cpp t/s | sleep: t/s, ratio | busy-wait: t/s, ratio | upload: t/s, ratio | Pause, ms | 1-min load |
| -------------- | ------------: | ----------------: | --------------------: | -----------------: | --------: | ---------: |
| 0.6B pp4@d4k   |          1033 |        699, 0.677 |            769, 0.745 |         724, 0.701 |      21.3 |  0.49-0.76 |
| 0.6B pp512@d4k |          9031 |      12740, 1.411 |          12616, 1.397 |       13573, 1.503 |      21.3 |  0.71-0.78 |
| 8B pp4@d4k     |           283 |        231, 0.815 |            238, 0.840 |         234, 0.827 |      27.4 |  0.68-1.90 |
| 8B pp512@d4k   |          2338 |       2691, 1.151 |           2728, 1.167 |        2762, 1.181 |      27.4 |  0.65-1.28 |

The two runs of each arm, in t/s:

| Cell           |  llama.cpp |        sleep |    busy-wait |       upload |
| -------------- | ---------: | -----------: | -----------: | -----------: |
| 0.6B pp4@d4k   | 1033, 1034 |     690, 709 |     767, 771 |     725, 724 |
| 0.6B pp512@d4k | 8913, 9150 | 12807, 12673 | 12565, 12667 | 13525, 13620 |
| 8B pp4@d4k     |   283, 282 |     231, 230 |     238, 238 |     234, 234 |
| 8B pp512@d4k   | 2348, 2327 |   2701, 2681 |   2704, 2751 |   2760, 2763 |

- Sleeping reads 9% lower for infr than the busy-wait on one cell, 0.6B pp4.
- The upload arm wrote the KV's size to the card (470 MB and 604 MB, from the
  models' shapes). That took 45 to 66 ms, so it is no equal pause. It is the arm
  closest in kind to what `llama-bench` does, and on 0.6B pp512 it reads 7.6%
  above the busy-wait although its gap is 2 to 3 times as long: infr's figure on
  that cell may be too low.
- The clock samples do not tell the modes apart: at pp4 all of them and
  llama.cpp read 41 to 53 MHz at p50, and at 0.6B pp512 sleep and busy-wait both
  read about 1220 MHz against llama.cpp's 1308 and 1331.
- **The known difference that stays:** `llama-bench` copies its state back to
  the card in the gap, and infr moves nothing for a model that truncates, like
  the Qwen3 ones measured here; a recurrent or window model copies its state on
  the device just before the pause.

Without a pause, in another run at `a59837663` (1-minute load 2 to 12), these
ratios were 1.17 and 1.21 (0.6B pp4), 2.15 and 2.14 (0.6B pp512), 1.29 (8B pp4)
and 1.36 (8B pp512): a busy infr against an idle llama.cpp, as in every ratio at
depth recorded before the pause. That the low clock is what lowers llama.cpp's
figure is not proven: that needs the clock pinned. The sensor is coarse (the
lowest readings are not believable as clocks of a working card). The other ways
to bring both tools to one state are in the backlog
([other ways to one state](../backlog/compare-depth-state.md)).

At depth 0, another run read infr's `pp4` reps at 1313 / 1352 / 1379 MHz (p10 /
p50 / p90) against llama.cpp's 2885 / 2916 / 2940.

### What a pause does to the RX 9060 XT's clock

On the RX 9060 XT under RADV the graphics clock has two levels after a pause,
and a pause near 100 ms can end in either. Measured 2026-12-28: Qwen3-8B
`Q4_K_M` `pp512@d16384`, infr at `56a4c56ba`, `llama-bench` at `89a6a470`, both
with throwaway time marks and `llama-bench` patched to rewind its cache and
busy-wait, so that both had the same pause. Eight reps a run, order A, B, B, A
over the pauses, under `gatr perf`, 1-minute load 0.3 to 1.4. The clocks are
`amdgpu`'s `gpu_metrics`, read every 1 ms; runs without the reader gave the same
times.

| Pause, ms | infr, ms per rep  | llama.cpp, ms per rep | infr/llama (t/s) |
| --------: | ----------------- | --------------------- | ---------------: |
|         0 | 376.6             | 331.5                 |            0.880 |
|        10 | 376.3             | 330.3                 |            0.878 |
|       100 | rises, 444 to 490 | falls, 473 to 331     |     0.68 settled |
|      1000 | 493.2             | 472.5                 |            0.958 |

- After a pause the graphics clock stays near 1790 MHz; warm it runs near 2640.
  The memory clock is back within about 60 ms. The card draws 98 W at the low
  level, against a cap of 160 W, so neither power nor heat holds it there.
- infr's three segments slow down alike (27, 202 and 146 ms to 36, 264 and 188),
  and the time outside the GPU is 1 to 3 ms a rep: the loss is not in the first
  submit, the upload or a waiting thread.
- The cost is once per pause, not per token: `pp2048@d16384` after 1000 ms goes
  from 1537 to 1668 ms in infr and from 1350 to 1489 in llama.cpp. The clock
  leaves the low level after about 495 ms of work in infr and 320 to 500 in
  llama.cpp.
- Why llama.cpp climbs at 100 ms and infr does not is unknown. More submits do
  not change it (`device.submit_dispatches` at 16 and 64), and both tools
  compute on the compute queue.

**Compare a paused depth cell within one session, or by its ratio.** The same
infr code gave 1099, 1004 and 1055 t/s on this cell in three sessions of one
day, while two runs inside a session agreed within 0.5%. Where llama.cpp's
restore takes about 100 ms, as for Qwen3-8B at d16384, the ratio itself is a mix
of both levels: the sweep of that day read 0.78.

### The restore pause on an Arc A750

`digitaloten` measured `llama-bench` as it is (`5090ef2882aa`, restoring its
state before every rep) against the same build with `ggml-org/llama.cpp#33254`,
which reuses the state in place, and infr (`f627af3be`) with and without that
pause: Arc A750, Mesa ANV 26.3.3, `Q4_K_M`, 2026-12-28, 11 to 81 reps, two runs
an arm ([#199](https://github.com/kryptic-sh/infr/issues/199)). t/s:

| Model      | Shape        | llama.cpp | with #33254 | infr | infr, paused | Pause, ms |
| ---------- | ------------ | --------: | ----------: | ---: | -----------: | --------: |
| Qwen3-0.6B | pp4@d4096    |       210 |         281 |  254 |          199 |      32.9 |
| Qwen3-1.7B | pp4@d4096    |       174 |         243 |  210 |          180 |      33.4 |
| Qwen3-0.6B | pp4@d16384   |       100 |         113 | 87.0 |         77.2 |     136.5 |
| Qwen3-0.6B | pp16@d16384  |      66.2 |        66.5 | 98.6 |         98.3 |     133.6 |
| Qwen3-0.6B | pp512@d16384 |       920 |         923 |  809 |          809 |     132.3 |
| Qwen3-1.7B | pp512@d16384 |       818 |         825 |  681 |          684 |     133.4 |
| Qwen3-0.6B | tg64@d16384  |      71.5 |        71.8 | 83.0 |         82.6 |     133.6 |

There the pause distorts `pp4` alone: at d4096 the clock fell from 2400 MHz to
between 1550 and 1900 in both tools, and the paused runs drifted by up to 37%.
The longer cells moved by about 1%. So how far up the effect reaches depends on
the card, and the cells of a short turn at depth are the ones to distrust first.

## Paging and streaming

Paging and streaming (`INFR_CACHE`, `INFR_PAGER_STATS`, the size grammar): the
settings are in [`config.md`](../config.md#what-is-tunable) under `[paging]`;
how MoE expert paging, dense layer streaming and the resident-BDA arena work,
and what streaming costs in throughput, is in
[`internals/disk-streaming.md`](../internals/disk-streaming.md#13-the-vram-tier-moe-expert-paging-dense-layer-streaming-and-the-resident-bda-arena).
