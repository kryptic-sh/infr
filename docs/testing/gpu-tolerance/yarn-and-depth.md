# GPU tolerance: YaRN and depth

Opt-in YaRN rope-scaling gate, llama.cpp rope-scaling checks, and deep-context
(`gpu_deep_tolerance_*`) runs. See [`../gpu-tolerance.md`](../gpu-tolerance.md)
for the gate overview and run commands.

## Under YaRN

**Gated against the emulated reference since
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S7** (retiring
the pre-S7 report-only mode). With `INFR_ROPE_SCALING=yarn` (and
`INFR_ROPE_SCALE`, `INFR_ROPE_YARN_ORIG_CTX`; `docs/config.md`, `[rope]`) the
gate and the deep gate make the runs of float compute on a float KV cache only
(`gate::runs_under_rope`): the Float class (`gpu-float`, `gpu-float-ub32`,
`gpu-float-static`) and the FloatNoCoopmat class (`gpu-float-nocoopmat*`). Every
other run is skipped, one `skip:` line each: the Int8 runs (`gpu`, `gpu-ub32`,
on a quantized model) and the KV-Q8 run (`gpu-kv-q8-float`).

On the regular gate, `gate::check_cached` switches to `GateMode::Emulated`: each
float run is held directly to the
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S7 shadow bound
against its emulated CPU reference (`(offset * 2.5).max(floor)`, fixed near-tie
`top1` with `MIN_TOP1_SCORED` anti-vacuity, MoE `route_flips`, and
`PhaseMath::mixed()`), together with the greedy check and every harness check
(run error, non-finite logit, vacuity, greedy recording or chain failure).
Because the emulated reference models f16/bf16 operand rounding under YaRN's
attention gain, its offset automatically absorbs the gain's natural precision
amplification without weakening the check against real kernel bugs. Runs without
a precision report (Metal, `precision: None`) and deep cases without
`INFR_TOL_DEEP_EMULATE=1` (which skip emulation by default) record `NotEmulated`
in `not_exercised` while still running the harness checks (and greedy checks on
non-deep runs); on Vulkan regular runs and deep cases with
`INFR_TOL_DEEP_EMULATE=1`, an inconsistent or untagged precision report or a run
with zero emulated prompts fails the verdict. Without the `INFR_ROPE_*`
variables every run uses `GateMode::TableWithShadow` as normal.
`measure_gpu_tolerance` gates nothing and keeps printing every configuration.

A case that leaves prompts out of its emulation (`gate::Case::emulated_prompts`,
as `glm47-flash-q2k`'s does) is refused here, before any reference is computed:
the table rows do not bind, so those prompts would be held to nothing.

Verified gated on `Vulkan0` (AMD Radeon RX 7900 XTX, RADV NAVI31, Mesa
`26.3.1-arch1.3`, `INFR_TOL_REFCACHE=on`) with
`INFR_ROPE_SCALING=yarn INFR_ROPE_SCALE=4 INFR_ROPE_YARN_ORIG_CTX=1024` on
`gpu_seam_tolerance_qwen3`: **PASS** (`gpu`, `gpu-ub32`, `gpu-kv-q8-float`
skipped; `gpu-float` and `gpu-float-static` 3/3 prompts PASS, worst decode
`kl_max = 6.3802e-5` vs `offset = 4.0068e-5` / `bound = 1.0017e-4`,
`kl_mean = 4.2525e-6` vs `bound = 2.0000e-5`, `top1 = 29/29`; `gpu-float-ub32`
2/2 PASS on prompts 0 and 2 with prompt 1's pre-existing 169-op tail-chunk
conflict in `not_exercised`; greedy check passed).

The quantized runs are skipped because YaRN folds an attention gain into the
score, and the gain amplifies the error of the quantized paths past rows
calibrated without it. Measured on qwen3-0.6b (Q4_K_M), YaRN scale 4 with
original context 1024, on the RX 9060 XT (`Vulkan0`, AMD Windows driver
26.11.2): the Int8 decode row reached KL 1.05e-1 against a bound of 4.5e-2, and
the KV-Q8 decode row 4.08e-2 against 3.9e-2, while with the gain forced to 1 the
same runs pass. llama.cpp's q8_0 KV cache lands in the same order of magnitude
as infr's with or without YaRN (`docs/config.md`, `[rope]`), so this is
arithmetic and not a defect.

**Why YaRN float runs are gated against the emulated reference instead of
`TABLE`.** The `TABLE` float rows were calibrated without the gain, and a float
run under YaRN can sit a little above them without a defect. Diagnosis on
qwen3-0.6b Q4_K_M, RX 9060 XT (`Vulkan0`, AMD Windows driver 26.11.2), reference
cache off, from a frozen tree taken before the commit (the exact-commit table is
below):

- `gpu-float`, prompt 2, decode mean KL at scale 4 (original context 1024):
  7.3921e-6, against the row's 7.3e-6. Six reruns were bit-identical, so this is
  not noise. At scale 2 it is 3.2160e-6, and with the file's rope (gain 1)
  1.4946e-6.
- The mean logit deviation grows modestly in both phases: on prompt 2, prefill
  1.19x and decode 1.35x at scale 4 against gain 1.
- Decode's KL at scale 4 is a few spike positions: position 198 at 6.2e-5, then
  197, 192, 184, 180 and 200; those six carry most of the mean over the 32
  steps. Prefill has spikes of the same size, but averaged over 177 rows.
- Against the emulated reference the decode mean KL grows 1.56x from gain 1 to
  scale 4, about gain squared (1.68), and the worst value does not grow at all;
  against the f32 reference it grows 4.95x.
- Decode takes the YaRN-divisor rope builds (`qk_norm_rope_dyn_ff`), the same
  angles as prefill's `qk_norm_rope_ff`.

The reading: no defect. The growth against the f32 reference is the f16
precision the emulation already models, landing on a few sharp positions.

Exact-commit figures, `gpu-float` on prompt 2 (180 tokens), KL mean / worst and
the mean logit deviation, against each reference. Measured on commit `ee0732a1`
(the slice commit before its rebase onto `main`, which touched no math), built
from a `git archive` export, on the RX 9060 XT (`Vulkan0`, AMD Windows driver
26.11.2) with qwen3-0.6b Q4_K_M and `INFR_TOL_REFCACHE=off`, by
`measure_gpu_tolerance` (`INFR_TOL_ONLY=gpu-float`, `INFR_TOL_PROMPTS=2`) and
the `gpu_seam_tolerance_qwen3` "distance from the GPU" lines, and equal to the
frozen tree's figures above bit for bit; YaRN is scale 4 with original context
1024, gain 1 is the file's own rope. The row's bound is 7.3e-6 (Qwen3-0.6B
Float, steady mean).

| Phase   | Rope    | Against the f32 reference                  | Against the emulated reference             |
| ------- | ------- | ------------------------------------------ | ------------------------------------------ |
| prefill | gain 1  | 3.6731e-6 / 3.8720e-5, deviation 4.5591e-4 | 2.6354e-6 / 1.4670e-5, deviation 3.9892e-4 |
| prefill | YaRN s4 | 4.4193e-6 / 3.1511e-5, deviation 5.4122e-4 | 2.8737e-6 / 1.4515e-5, deviation 4.4872e-4 |
| decode  | gain 1  | 1.4946e-6 / 7.9840e-6, deviation 3.7521e-4 | 2.7264e-6 / 2.9218e-5, deviation 3.6430e-4 |
| decode  | YaRN s4 | 7.3921e-6 / 6.2125e-5, deviation 5.0715e-4 | 4.2559e-6 / 2.6206e-5, deviation 4.2950e-4 |

Mean KL, scale 4 over gain 1: decode 4.95x against the f32 reference and 1.56x
against the emulated one (gain squared, (1 + 0.1 ln 4)^4, is about 1.68);
prefill 1.20x and 1.09x.

**Run it on one supported model's gate test.** `env_cfg()` applies the
environment's rope to every model the shared test support loads, so a run with
`INFR_ROPE_*` set over the whole suite would have the synthetic models and the
other families refused at load (YaRN is for qwen2, qwen3, qwen3moe and smollm3).
Name the gate test of a supported model:

```text
INFR_ROPE_SCALING=yarn INFR_ROPE_SCALE=4 INFR_ROPE_YARN_ORIG_CTX=1024 INFR_DEV=Vulkan0 \
  cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored all \
  --test-threads 1 --no-capture -E 'test(=gpu_seam_tolerance_qwen3)'
```

## Against llama.cpp: rope scaling a file declares

Both checks are one prompt and one row, scored by `cpu_act_quant`'s
`llama_cpp_last_row_against_the_reference`; neither is a sweep.

- **Bonsai-1.7B YaRN, against the Prism fork (2026-12-07).** The fork at
  `ba8becb` (`ref/llama.cpp-bonsai`, Vulkan build), whose loader reports `yarn`,
  `freq_scale_train` 0.25 and `n_ctx_orig_yarn` 8192, dumped the logits of a
  13-token prompt (`llama-debug --save-logits`, `-ngl 0` and `-ngl 99` on the RX
  7900 XTX under RADV). Scored against infr's CPU at `9d07fade`'s YaRN (release
  build of `7aa9925e`): fork CPU against infr's reference KL 1.891e-4, logit
  deviation 0.0042; infr's production CPU against the fork's CPU KL 3.024e-4,
  deviation 0.0047; fork Vulkan against infr's reference KL 4.582e-4, deviation
  0.0083; infr's production CPU against the fork's Vulkan KL 5.509e-4, deviation
  0.0090; the top-1 token agrees in all six. The fork's own CPU and Vulkan
  differ by up to 0.274 in a logit.
- **gemma-3 4B `linear` factor 8, against llama.cpp (2026-12-07).**
  `unsloth/gemma-3-4b-it-GGUF` `Q4_K_M` (blob sha256 `04a43a22…7a7d19`,
  verified), a 1487-token prompt (the first 6500 bytes of `README.md`, past the
  1024-token sliding window, so global and local layers both matter), at
  `fbbf2f56` (release), on the token ids llama.cpp used (identical in every
  dump). llama.cpp CPU (`ref/llama.cpp`, `llama-debug` build 556 `030ebb5`)
  against infr's reference: KL 1.757e-2, logit deviation 0.0305; llama.cpp
  Vulkan on the RX 7900 XTX (the Prism fork's Vulkan build at `ba8becb`, RADV
  Mesa 26.3.1; `ref/llama.cpp`'s build has no GPU): KL 8.020e-3, deviation
  0.0159; infr's production CPU against its reference: KL 3.240e-3, deviation
  0.0229; infr production against llama.cpp CPU 1.373e-2, against its Vulkan
  1.340e-2. Top-1 agrees in all five. Control: the same CPU dump with
  `--rope-scaling none` sits KL 1.242 (deviation 0.1361) from infr's reference,
  about 70 times farther, so infr applies the file's `linear` factor rather than
  ignoring it. The 1.8e-2 between llama.cpp's CPU and infr's reference at this
  depth is not attributed (its own CPU and Vulkan differ by about as much as
  either does from infr). The table has gemma-3-1b rows only (no rope scaling in
  its file), so no existing row reads a `linear` file.

The `llama-debug` in `ref/llama.cpp/build/bin` was built older than the checkout
(`version: 556 (030ebb5)` while the tree is at `89a6a470`); each fixture's
header names the build.

## At depth

The gate's prompts end within a couple of hundred tokens, so nothing above holds
GPU attention to the CPU reference where a coding agent runs it: thousands of
tokens deep. The deep case does. It is opt-in, outside the GPU gate's filter,
because each of its runs is a prefill `DEEP_DEPTH` tokens long:

```text
INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --test gpu_tolerance \
  --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_deep_tolerance)'
```

**A change to the attention kernels, the KV formats or paths, or the chunked
prefill runs it** on each device the change reaches, and says so in its pull
request (the template has the box).

**`attn_partial_mrows` reachability.** The standard gate's prompts never reach
the rows-batched split-K tier (`attn_partial_mrows*`): `attn_nc_fa` takes short
prompts first, split-K requires more than one 256-key chunk, and only
`hd <= 128` models enter the tier. Holding an `attn_partial_mrows*` change to
the CPU reference therefore requires the deep case on an `hd <= 128` model (such
as Qwen3-0.6B, at a chunk height and tuning that routes chunks there, or with
`attn_mrows.mode=force` and `attn_nc_fa` declined) alongside its host-reference
kernel tests and per-kernel precision cases
(`kernel_precision::attention::attn_mrows_matches_its_emulation`).

**The prompt.** `crates/infr-llama/tests/fixtures/deep_context.txt`: files of
this repository (its README and `docs/config.md`, two modules of the tolerance
code, and the retired CPU bit-identity plan), joined in a fixed order at a fixed
commit, both named on its first line. Real prose and code, as an agent's context
is, and no repetition: a prompt that repeats itself turns attention into
copying, whose confident rows hide errors. It is frozen
(`the_deep_text_is_the_frozen_one` pins its SHA-256 and its LF line ends, which
`.gitattributes` keeps on a Windows checkout), so the rows below stay measured
on the prompt they are scored on. It is also the text
`infr bench --workload text` feeds (`infr_llama::BENCH_TEXT_BUILTIN`), so
changing it changes those figures too. A model's prompt is the text's first
`gate::deep_prompt_len(DEEP_DEPTH)` tokens, so its batched prefill ends half a
`DEEP_TAIL` past `DEEP_DEPTH`; a text shorter than that in a model's tokens
fails the test by name.

**What is scored.** The last `DEEP_TAIL` prefill rows and the `N_DECODE` decode
rows after them, nothing earlier: every row of a prompt that deep would be
gigabytes of logits. Both runs take the head over those rows only
(`PrefillHead::From`; a chunk that straddles the tail's start runs the head over
its rows from there, `forced_run_scores_exactly_the_tail_it_names`). The tail
reaches back across the chunk boundary at `DEEP_DEPTH`, which every chunk height
that divides it puts there, so the scored rows include a chunk's first rows
appended onto a deep cache, and the decode reads every row of it. A chunk height
that puts no boundary inside the tail (a device's default can be one) is not an
error: the verdict lists that run as not exercising one, naming where its chunks
start (`ForcedLogits::chunk_starts`). Every scored position is far past
`FIRST_ROWS`, so a deep case has the `prefill` and `decode` phases only, each
held to `MIN_TOP1_SCORED` as above. No greedy check runs at depth (the verdict
lists that as not exercised): the chained and replayed decode are compared with
the per-token path bit for bit, which does not depend on the depth.

**Runs and rows.** `gate::deep_runs_for` reads a model's runs off its rows in
`DEEP_TABLE` (`crates/infr-llama/src/tolerance/table/table_rows.rs`), fewer than
the gate's: the shipped kernels (`gpu`), and the int8-free ones at both chunk
heights (`gpu-float`, `gpu-float-ub32`); the int8-free ones with the
cooperative-matrix tier off for gemma-3 (`gpu-float-nocoopmat`); the q8 KV cache
(`gpu-kv-q8-float`) for Qwen3, the format a user sets to fit a long context that
does not fit in f16. The static decode and the int8 kernels at `SMALL_UBATCH`
run the same attention as the replayed decode and the int8 ones at the default
chunk. The rows are set by the rule [The table](../gpu-tolerance.md#the-table)
gives, from `measure_gpu_tolerance` at `INFR_TOL_DEPTH=16384` on the devices
their comments name, and nothing in `TABLE` moved for them. A deep row looser
than the same model's short row is an accuracy gap at depth, recorded in the
backlog to be closed.

The rows' sources, all at 16K on the Windows box's two AMD GPUs (`DEEP_TABLE`'s
comments say which run set each value), against the same model's short row:

| Model, class              | Worst KL at 16K (where)                       | Short row's steady KL bound | Deep row's KL bound |
| ------------------------- | --------------------------------------------- | --------------------------- | ------------------- |
| Qwen3-0.6B Float          | 9.66e-5 (RX 7900 XTX, `gpu-float-ub32`)       | 8.5e-5                      | 2.0e-4              |
| Qwen3-0.6B Int8           | 1.96e-2 (RX 7900 XTX without coopmat)         | 4.5e-2                      | 4.0e-2              |
| Qwen3-0.6B KvQ8           | 7.26e-2 (RX 7900 XTX without coopmat, decode) | 3.9e-2                      | 1.5e-1              |
| gemma-3-1b Float (smoke)  | 2.32e-4 (RX 7900 XTX, `gpu-float`)            | 2.1e-2                      | 4.7e-4              |
| gemma-3-1b Int8 (smoke)   | 9.76e-2 (integrated GPU, decode)              | 5.2e-1                      | 2.0e-1              |
| gemma-3-1b FloatNoCoopmat | 2.03e-5 (RX 7900 XTX)                         | 1.8e-3                      | 4.1e-5              |
| Qwen3.5-0.8B Float        | 2.12e-5 (RX 7900 XTX, `gpu-float`)            | 1.8e-5                      | 4.3e-5              |
| Qwen3.5-0.8B Int8         | 5.17e-3 (integrated GPU)                      | 2.0e-2                      | 1.1e-2              |

Four rows come out looser than the short ones' steady bounds: Qwen3-0.6B's Float
and KvQ8 rows and Qwen3.5-0.8B's Float row, whose worst KL at depth is past the
short bound, and Qwen3-0.6B's Int8 cosine bound, which the rule's margin alone
puts below the short row's. Each is an accuracy gap at depth, in
[`deep-tolerance-gaps`](../../backlog/deep-tolerance-gaps.md). gemma-3's rows
are far tighter than its short ones: the short rows are set by the first
positions and by prompts ended early, which the deep case does not score.

**What the iGPU showed at depth.** When the rows were set, every int8-free run
of Qwen3-0.6B and gemma-3 on the integrated GPU under the AMD Windows driver was
wrong at 16K (NaN logits, or logits about 1e6 off), while the shipped int8
configuration and Qwen3.5 were clean; those runs set no row. gemma-3's cause was
that driver's `tanh`, which returns NaN for a large argument: a GELU gate of
16.8 at position 74 of the deep text, which the short prompts never reach, put a
NaN into the K/V every later row reads. With `tanh`'s argument clamped
(`safe_tanh.glsl`) gemma-3's deep test passes there (float runs at worst KL
1.8e-5). Qwen3's failure did not reproduce on a later tree and has not been
re-run since on the 9950X3D's iGPU
([`deep-igpu-float-rerun`](../../backlog/deep-igpu-float-rerun.md)). The short
gate passed the same configurations: this is the kind of failure the deep case
exists to catch.

**The planted window.** `Planted::FullAttentionWindow` narrows every
full-attention layer's causal mask to a window of `DEEP_DEPTH / 4` keys, as a
length clamp or a window applied to the wrong layers would. Every gate prompt
fits inside the window and computes what it did, so the short prompts cannot see
it; that is the defect class this case exists for.
`gpu_deep_tolerance_planted_window_qwen3` (built with `--features mutations`)
holds it to both: the planted copy passes the short prompts' Float row and fails
the deep one, after the clean copy passes both.

**Measured 2026-12-01** on the RX 7900 XTX (`Vulkan0`, AMD proprietary driver
`driver_version=0x800161`, Windows 11), Qwen3-0.6B, `gpu-float`, a window of
4096 keys: on the gate's three prompts the planted copy's worst KL is 5.85e-5
(prompt 2, position 155), under the short Float row's 8.5e-5, and it passes; at
16K it fails every limit of the deep Float row, worst KL 14.5 in the tail
(position 16362, mean 2.14) and 17.3 in the decode (position 16462, mean 2.58),
with top-1 tokens lost across the tail. The clean copy passed both first.

**Cost.** The CPU reference at 16K takes about 6 minutes for Qwen3-0.6B (and as
long again for its q8-cache reference), 3.4 for gemma-3-1b and 2.9 for
Qwen3.5-0.8B on the Ryzen 9950X3D, once; the reference cache keeps it after
that, about 100 to 170 MB an entry (`DEEP_TAIL` plus `N_DECODE` rows of the
vocabulary). A run on the RX 7900 XTX takes under a minute; an int8-free run of
Qwen3-0.6B on the integrated GPU about 12 minutes, so a deep test there runs for
most of an hour, inside `DEEP_GATE_TIMEOUT`.

**On the Arc A750** (Vulkan0, Mesa ANV 26.3.3): the discrete gemm rows make
`gpu_deep_tolerance_qwen3` pass at 8,192 tokens; the two-code row's arms,
figures and limits are under
[Two int8 codes per activation](../../internals/int8-activations.md#two-int8-codes-per-activation-gemmmmq_lo).

Recorded 2026-12-01, when the deep case first ran: the exact times and the
conditions they were taken under:

- **Cost.** The CPU reference at 16K took 345 to 349 s for Qwen3-0.6B (another
  6.5 minutes for its q8-cache reference), 204 s for gemma-3-1b and 171 s for
  Qwen3.5-0.8B, on the Ryzen 9950X3D: the first figure under `agent-lock perf`,
  the others timed inside the measurement runs, under `agent-lock job`. The
  reference cache keeps them after the first run. An int8-free run of Qwen3-0.6B
  at 16K takes about 12 minutes on the iGPU.

**Memory.** The CPU reference holds the model and its KV cache at depth in host
memory, and so does a run on an integrated device. Before anything runs,
`forced::deep_device_for` prices both (the model at `UNIFIED_RESIDENT_FACTOR`
per file byte and an upper bound on the KV cache: every layer at full attention,
f32 rows of the wider head), the logit rows of both runs, and the margin
`hostroom` keeps free for the machine's other sessions, and skips the case,
saying why, when the host does not have it, on a discrete device too
(`the_deep_host_check_refuses_a_host_without_the_room` holds the check to that).
The device gets a check too, also before the reference. For each run,
`SeamModel::forced_ctx_vulkan` loads the model on the device and sizes the run's
session as the run would (`gate::capacity_verdict`). A run whose placement
grants less KV context than the depth asks for skips the case, naming the run
and both figures. On the NVIDIA MX550 the placement holds Qwen3-0.6B to 5120
tokens, so its deep case skips in under a second; without the check it computed
the reference for an hour and then overflowed in the run.

Recorded 2026-12-14, when the Intel laptop's host memory blocked most of the
deep case there:

The `attn_nc_fa.rows` slice ran `gpu_deep_tolerance_*` on both of its devices
with 7.3 to 7.5 GB of host memory available (15 GiB total, desktop and other
sessions up): the MX550 ran and passed gemma-3-1b and Qwen3.5-0.8B, but
Qwen3-0.6B skipped there ("needs 8.9 GB … 7.5 GB available"), and all three
skipped on the Xe1 (9.4, 13.4 and 9.8 GB needed for gemma-3, Qwen3 and Qwen3.5).

**Where the figure comes from** (`deep_host_verdict` in
`crates/infr-llama/tests/support/forced.rs`), for Qwen3-0.6B: the CPU
reference's model at `UNIFIED_RESIDENT_FACTOR` times the GGUF (0.79 GB), its KV
at depth as `kv_upper_bytes` prices it in f32 (16,481 positions × 28 layers × K
and V × 8 heads × 128 × 4 B = 3.78 GB), two sets of logit rows (0.19 GB), and
`unified_host_margin`, a quarter of the host's total (4.1 GB): 8.9 GB. On an
integrated GPU the reference's share is counted twice, since the device run's
model and KV are host memory too: 13.4 GB. The f32 reference KV and the
fixed-share margin are the bulk.

**The reference cache.** A deep case goes through the cache like the gate's own
cases (its entries hold the tail and decode rows only). Its canary is not the
deep prompt, which would recompute minutes of reference every run, but the
prompt's first 64 tokens, of the same model and code, when the cache serves
them; a run that had to store that prefix canaries the deep entry it was served
instead (`a_deep_case_canaries_its_deep_entry_without_a_stored_prefix`).

**Running or measuring at another depth.** `INFR_TOL_DEPTH=<tokens>` (a positive
token count) overrides the deep prompt's depth in both `gpu_deep_tolerance_*`
(`steps::gate_deep`, which defaults to `DEEP_DEPTH` = 16384 when unset) and
`measure_gpu_tolerance` (8192 and 32768 are the ones in use; 4096 is used on
hosts whose memory cannot hold 16K; no rows hold any depth but 16384). In
`steps::gate_deep` the override runs the deep gate (`gate::check_cached`, scored
against `DEEP_TABLE`'s 16K rows, with the reference cache) at that depth —
skipping emulated shadow runs by default and always skipping the greedy check as
at 16K — printing a note that the rows were measured at 16384, without changing
the default depth or any row. Set `INFR_TOL_DEEP_EMULATE=1` (a boolean variable:
unset keeps the default, and a word it does not take fails before touching a
model or GPU) to opt `steps::gate_deep` into running each configuration's
emulated CPU reference and S7/S9 shadow + order-floor verdict on the deep tail
and decode rows (cached through `INFR_TOL_REFCACHE` as on short prompts;
`KNOWN_DEFECTS` matching and staleness stay off on deep cases, because its
entries are calibrated and staleness-checked on the short-prompt suite).
`measure_gpu_tolerance` (`steps::measure`) goes through the reference cache
(`INFR_TOL_REFCACHE`) at every depth too: both its main CPU reference and each
configuration's `reference_kv` CPU reference (`gpu-kv-*`) are served and stored
through `Reference::cached` / `Reference::along_kv` under the same keys and
canary as `steps::gate` and `steps::gate_deep`, and its `time` lines report
per-config and per-prompt KV reference compute/read time alongside the three
reference-summary lines (weights hashed, computed, and read from the cache).
With `INFR_TOL_UBATCH` set, every configuration runs at that chunk height, its
own included, so `gpu-float-ub32` then measures the same thing as `gpu-float`.

**Gating a route change at depth (decided by the owner, 2026-12-14).** Deep KL
moves with the prefill chunk height (`INFR_TOL_UBATCH`) as well as with the
route, so a pass at the shipped heights alone says little about a tuning row or
route change that alters small-chunk prefill at depth. Such a change is judged
on a spread: `measure_gpu_tolerance` on one build, at each depth the change
reaches, for chunk heights 2 to 7 and the default (`INFR_TOL_UBATCH` unset, the
only point where `gpu-float-ub32` runs at 32), on the default route and on the
changed one, restricted with `INFR_TOL_ONLY` to the runs `deep_runs_for` gates.
Each gated cell (run and phase) and each of its checks against `DEEP_TABLE`'s
row (KL, mean KL, top-k cosine, logit deviation, top-1 misses, rank) is judged
on its own: take the change's worst value of that check over the whole spread.
The change passes the check when that worst is within the row's bound, or, where
it is over, when it is no worse than the default route's worst of the same check
over the same spread. A change may move a check that stays inside its bound; it
may not add an exceedance the default does not have, however small, nor make the
default's worse. The change's report lists every check that moved, with both
arms' worst values, so the trade-offs it makes inside the bounds are visible.
The bounds themselves do not change, and a default route that is already over a
bound at some height is a defect of its own, in the backlog.

**The AMD Windows mrows row at ub4 (2026-12-14).**
[`amdwin-mrows-row-depth4096`](../../backlog/amdwin-mrows-row-depth4096.md)
keeps the findings and the spread still owed. The chunk height was 4 in every
run below (`INFR_TOL_UBATCH=4`), so only the route's effect was measured; the
spread rule above is what the row waits on.

**Setup.**
`cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(=measure_gpu_tolerance)'`
on origin/main at `3dee7434`; RX 9060 XT, AMD Windows driver 26.11.2 (2.0.416),
AMD_PROPRIETARY, `Vulkan0`. `INFR_TOL_MODELS=qwen3-0.6b`, `INFR_TOL_UBATCH=4`,
`INFR_TOL_DEPTH=16384` or `4096`, `INFR_TOL_REFCACHE=on`. Two arms: default
(`INFR_TUNE` unset) and row
(`INFR_TUNE=attn_mrows.min_rows=3,attn_mrows.min_kv=4096`). Each run was under
`gatr job`, and each printed `1 test run: 1 passed`; the measure test asserts no
bound, so the verdicts below were scored by hand against `DEEP_TABLE`
(`crates/infr-llama/src/tolerance/table/table_rows.rs`) on the runs
`deep_runs_for` gates, mapping `gpu` to Int8, `gpu-float` and `gpu-float-ub32`
to Float, and `gpu-kv-q8-float` to KvQ8. The three Qwen3-0.6B rows, as
`t(kl_max, kl_mean, topk_cos_min, logit_dev_max, near_tie, rank_max)`:

- Float: `t(2.0e-4, 1.4e-5, 0.9998, 2.5e-3, 0.25, 1)`
- Int8: `t(4.0e-2, 2.4e-3, 0.9514, 2.9e-2, 1.00, 1)`
- KvQ8: `t(1.5e-1, 6.4e-3, 0.8539, 8.2e-2, 1.00, 3)`

The scorer applies `Tolerance::checks` to the TOL line's fields. Top-1 misses
were scored as the gate scores them: a miss counts only when its margin
(`widest_miss`) is above the row's `near_tie`. The KvQ8 misses have
`widest_miss` of at most 0.151 against a `near_tie` of 1.00, so `top1_misses`
stays 0, even though the line's `near=0` uses a lower threshold.

**Measured, d16384** (prompt length 16449; default / row; `gpu-float-ub32`
printed the same as `gpu-float` in both arms, because `INFR_TOL_UBATCH` sets
every configuration's chunk height, its own 32 included, so it is not a separate
row):

| Run (bound class)      | Phase   | kl_max default | kl_max row | Other metric, default / row                | Verdict default / row |
| ---------------------- | ------- | -------------- | ---------- | ------------------------------------------ | --------------------- |
| gpu (Int8)             | prefill | 2.7940e-5      | 3.4951e-5  | none over                                  | ok / ok               |
| gpu (Int8)             | decode  | 3.4580e-3      | 4.6672e-3  | none over                                  | ok / ok               |
| gpu-float (Float)      | prefill | 3.2742e-5      | 1.3019e-4  | none over                                  | ok / ok               |
| gpu-float (Float)      | decode  | 2.6575e-4      | 4.9185e-5  | cos_min 0.999735 / 0.999978 (bound 0.9998) | OVER / ok             |
| gpu-kv-q8-float (KvQ8) | prefill | 4.4134e-2      | 4.9909e-2  | none over                                  | ok / ok               |
| gpu-kv-q8-float (KvQ8) | decode  | 5.4341e-2      | 8.3898e-3  | none over                                  | ok / ok               |

**Measured, d4096** (prompt length 4161; default / row):

| Run (bound class)      | Phase   | kl_max default | kl_max row | Other metric, default / row                  | Verdict default / row |
| ---------------------- | ------- | -------------- | ---------- | -------------------------------------------- | --------------------- |
| gpu (Int8)             | prefill | 2.3614e-5      | 2.3614e-5  | none over                                    | ok / ok               |
| gpu (Int8)             | decode  | 2.4931e-3      | 1.7132e-3  | dev_max 2.3067e-2 / 3.1543e-2 (bound 2.9e-2) | ok / OVER             |
| gpu-float (Float)      | prefill | 2.7610e-5      | 2.7610e-5  | none over                                    | ok / ok               |
| gpu-float (Float)      | decode  | 1.6434e-5      | 9.5880e-6  | none over                                    | ok / ok               |
| gpu-kv-q8-float (KvQ8) | prefill | 1.4311e-2      | 1.4122e-2  | none over                                    | ok / ok               |
| gpu-kv-q8-float (KvQ8) | decode  | 9.5228e-3      | 4.5367e-3  | none over                                    | ok / ok               |

**The AMD Windows mrows row, the spread (2026-12-15, scored 2026-12-24).**
`measure_gpu_tolerance` on `caa5c9be`, RX 9060 XT, AMD Windows 26.11.2,
Qwen3-0.6B, `INFR_TOL_ONLY=gpu,gpu-float,gpu-float-ub32,gpu-kv-q8-float`,
`INFR_TOL_REFCACHE=on`; default against
`attn_mrows.min_rows=3,attn_mrows.min_kv=4096`. d4096: heights 2 to 7 and the
default, both arms. d16384: heights 2, 3, 4 and the default, both arms, and 5 on
the default arm only; 5 with the row and 6 and 7 were not run. Every check of
every gated cell is inside its `DEEP_TABLE` bound in both arms, except these
(`gpu-float-ub32` prints the same as `gpu-float`):

| Depth | Cell               | Check (bound)            | Default, by height             | Row, by height                              |
| ----- | ------------------ | ------------------------ | ------------------------------ | ------------------------------------------- |
| 4096  | `gpu` decode       | logit deviation (2.9e-2) | none over; worst 2.5582e-2 (3) | 3.1543e-2 (4), 3.2461e-2 (5), 3.1166e-2 (6) |
| 16384 | `gpu-float` decode | KL (2.0e-4)              | 2.0716e-4 (2), 2.6575e-4 (4)   | 2.0716e-4 (2)                               |
| 16384 | `gpu-float` decode | top-k cosine (0.9998)    | 0.999795 (2), 0.999735 (4)     | 0.999795 (2)                                |

So the row fails the spread rule at d4096. At d16384 it passes on what was run:
height 2 is the same route in both arms and reads the same. The tier takes a
chunk only when it has `min_rows` rows and `min_kv` keys (`batched_attn_ok`): at
d16384 only `min_rows=3` matters for the chunks past the default `min_kv` of
8192, and at d4096 both halves are needed and reach only the last 65 or so
prompt tokens. One-row decode never takes the tier, so a decode difference comes
through the K/V the prefill wrote. A q8 KV cache is expanded to f16 for a chunk
of several rows and takes the tier too.

**The RDNA4 RADV mrows row, ub3 to ub7 (2026-12-14).**
[`rdna4-mrows-min-rows-row`](../../backlog/rdna4-mrows-min-rows-row.md) keeps
the row's status. The row, `radv-rdna4-mrows-min-rows`
(`attn_mrows.min_rows = 3`), was held back and is not in `table.toml`.

**Accuracy at the row's row counts, what was run.** The gate's deep case
(`gate_deep`, `gpu_deep_tolerance`) has no chunk-height knob, so it never takes
the tier at 3 to 11 rows (its runs prefill in 1024 or 32 rows).
`measure_gpu_tolerance` does take one:
`INFR_DEV=Vulkan0 INFR_TOL_MODELS=qwen3-0.6b INFR_TOL_DEPTH=16384 INFR_TOL_UBATCH=<n> INFR_TOL_ONLY=gpu-float INFR_TOL_ROWS=1`,
with and without the row (`INFR_TUNE_DISABLE=radv-rdna4-mrows-min-rows`),
release build, `Vulkan0`, Mesa RADV 26.3.1, `gatr job`, serially, one run per
cell. It is a measurement, not a gate, and it does not read the reference cache:
each run recomputed the 16449-token CPU reference (870.6 s to 879.1 s over the
twelve runs, so a cell is about 16 minutes). Worst KL / mean KL @ worst position
of the `gpu-float` run, against the Float `DEEP_TABLE` row for Qwen3-0.6B (worst
2.0e-4, mean 1.4e-5, cosine 0.9998, logit deviation 2.5e-3):

| ub  | prefill, row             | prefill, off             | decode, row                  | decode, off              |
| --- | ------------------------ | ------------------------ | ---------------------------- | ------------------------ |
| 3   | 6.40e-5 / 4.23e-6 @16347 | 5.53e-5 / 4.58e-6 @16347 | 9.23e-5 / 6.34e-6 @16476     | 1.00e-4 / 5.04e-6 @16476 |
| 4   | 4.98e-5 / 3.90e-6 @16347 | 8.38e-5 / 4.82e-6 @16347 | **2.06e-4** / 1.12e-5 @16461 | 5.50e-5 / 5.54e-6 @16461 |
| 5   | 4.69e-5 / 3.59e-6 @16347 | 4.86e-5 / 3.83e-6 @16347 | 1.38e-4 / 8.57e-6 @16461     | 7.85e-5 / 5.45e-6 @16476 |
| 6   | 4.92e-5 / 4.03e-6 @16347 | 1.19e-4 / 6.04e-6 @16347 | 1.22e-4 / 8.67e-6 @16476     | 9.63e-5 / 8.32e-6 @16461 |
| 7   | 3.93e-5 / 4.35e-6 @16392 | 4.70e-5 / 3.76e-6 @16347 | 5.20e-5 / 4.45e-6 @16459     | 8.36e-5 / 5.19e-6 @16476 |

The ub 4 pair ran first, row then off, with `INFR_TOL_ONLY=gpu,gpu-float`, which
adds the `gpu` (Int8) configuration. The `gpu-float` runs followed: ub 3 (row,
off), ub 5 (off, row), ub 6 (row, off), ub 7 (off, row) and a repeat of ub 4
(row, off), which is the table's ub 4 row. Every cell above was read off the
runs' `TOL` lines on 2026-12-14, and the reference times off their
`time ... reference` lines.

- **One cell is over its row:** ub 4 with the row, decode, worst KL 2.06e-4
  against 2.0e-4. Every other KL cell, and every mean (the highest is 1.12e-5
  against 1.4e-5), is inside.
- **Two other measures are close to the Float row too:** the same ub 4 cell's
  minimum cosine is 0.999807 against 0.9998, and ub 5 with the row, decode, has
  a worst logit deviation of 2.4220e-3 against 2.5e-3 (1.8056e-3 without the
  row).
- **The `gpu` (Int8) configuration at ub 4 is nowhere near its row:** decode
  worst KL 1.0326e-3 with the row and 1.1213e-3 without it, against the Int8
  row's 4.0e-2.
- **The ub 4 pair was run twice** (the first pair and the repeat): all eight KL
  values and the four positions are bit-identical. A given binary and
  configuration is deterministic, so the 2.06e-4 is that route's own result at
  that chunk height, not run-to-run noise.
- **What the data shows, and what it leaves open.** With the row, decode worst
  KL is higher than off at ub 4, 5 and 6 and lower at ub 3 and 7. Decode mean KL
  is higher with the row at ub 3 to 6, by ratios of 1.26, 2.02, 1.57 and 1.04
  (6.34e-6 / 5.04e-6, 1.12e-5 / 5.54e-6, 8.57e-6 / 5.45e-6, 8.67e-6 / 8.32e-6),
  and lower at ub 7 (4.45e-6 / 5.19e-6). Prefill worst KL is lower with the row
  at ub 4 to 7 and higher at ub 3. One run per cell. Whether this is a shift
  from the row or the spread of the chunk height is not settled by these runs.
  The off arm alone moves decode worst KL from 5.50e-5 (ub 4) to 1.00e-4 (ub 3)
  with the chunk height, so the 2.0e-4 bound sits inside the spread of one
  route's results.

**The RDNA4 RADV flash few-rows row (2026-12-14 and 2026-12-15).**
`attn_flash.min_rows=2`, `attn_flash.min_head_rows=16`,
`attn_flash.gqa_fold=true`, held back and not in `table.toml`. RX 9060 XT (Mesa
26.3.1), `measure_gpu_tolerance`, Qwen3-0.6B, `gpu-float`, `INFR_TOL_ROWS=1`.

- **16k, plain accumulate, height 5** (the height that dispatches
  `attn_flash_own_fold_bm16`): prefill KL 2.2407e-4 in both reps of one build,
  4.8550e-5 with the row off, against a bound of 2.0e-4. The default route's
  worst over heights 3 to 7 is 1.19e-4 (the table above), so the row fails the
  spread rule. The first run's tree was not recorded.
- **16k, `attn_flash.fresh_acc` on in both arms, heights 8, 16 and the
  default:** inside every bound. The row runs `attn_flash_own_fold_bm16_fa` at 8
  and `_bm32_fa` at 16, the default `attn_flash_sg_fa`; at the default height
  the two are bit-identical. Heights 2 to 7 were not run this way.
- **32k, `attn_flash.fresh_acc` on, height 8, row arm only:** prefill is over
  the 16k Float row: KL 5.6264e-4 (2.0e-4), mean KL 1.6393e-5 (1.4e-5), cosine
  0.999556 (0.9998), logit deviation 5.4611e-3 (2.5e-3), rank 1, top-1 127
  of 128. Decode is inside (KL 5.83e-5, deviation 1.71e-3). It cannot be judged
  without the default arm. The default route was already over the deviation
  bound at d8192 (up to 4.356e-3).

Per layer, Qwen3-1.7B at d16384 (one `INFR_PROF_OPS` profile, not a throughput
figure): 224 us for `attn_flash_own_fold_bm16` at 4 rows against 880 for
`attn_partial_bda`, and 244 for `attn_flash_sg` at 2 rows against 493.

**The kernel tests, in `crates/infr-vulkan/src/attn_mrows_tests.rs` (ignored,
`INFR_DEV=Vulkan0`).** Figures below are from the final run of both tests, one
`gatr job` on `Vulkan0` (`Summary [73.453s] 2 tests run: 2 passed`; after the
switch to `rngr`'s `SplitMix64` it reproduces every result line of the run
before it byte for byte, only the two `finished in` timings differ), and from
the three red runs of `attn_partial_mrows_matches_per_row_route_on_noisy_inputs`
(scale, mask, dropped chunk).

Both tests run the per-row pass with `attn_split.rows_x` pinned off
(`attn_partial_bda`) and on (`attn_partial_bda_rx`), whatever the device's row
says, each held to the same bound. The route counts and figures below are of the
off setting alone.

- `attn_partial_mrows_small_rows_deep_matches_host_reference`: 3, 4, 8 and 11
  rows over 8192 and 8269 keys, three routes against an f64 reference with
  planted dominant keys (72 printed route-cases); worst error
  3.0131522654741616e-6 on all three routes, under per-case bounds of
  3.529484474792418e-4 to 4.394232071204823e-3. Red, at rows=3, kv=8192,
  16/8/128 over a bound of 2.98958740950012e-3 (the bound before the `exp`
  slack, below), with the reference perturbed: the mask one position long, max
  error 1.1788124492176535e0; the scale 1% off, 1.570868559500731e-1; the head
  mapping `h % nkv`, 3.262865520198078e0; each restored after.
- `attn_partial_mrows_matches_per_row_route_on_noisy_inputs`, the tighter check:
  `attn_partial_mrows_c256_bda` against `attn_partial_bda` on the same noisy
  inputs (rows 3 to 7, 8269 and 16449 keys, three seeds, hd 128 with 16/8 and
  32/8 heads and hd 64 with 8/2, 90 cases), each element's difference held to a
  bound built from the f64 weights (`2 A (gamma_a + gamma_b) + 2 S`: each
  route's summation depth, chunk plus combine plus the `exp` and division slack
  (`EXP_ULPS`, which includes `DIV_ULPS`), over the weighted sum of `|v|`, and
  the first-order effect of the score's own rounding error). Verdict: green. The
  largest `|d|` is 6.822e-3 of its bound, the largest ulp distance on outputs
  above 0.25 is 20, and the largest per-case `|z|` of the signed mean of mrows
  minus per-row is 2.80 (the assertion is 4); pooled over the 90 cases that z is
  +1.44. Both routes share the inputs and `attn_combine.comp`, so a bias they
  share cancels in that difference, and that asserted mean test is the check
  that the rows-batched kernel is no more biased than the per-row route.
- **Observation, not asserted:** each route's signed mean error against the f64
  reference, pooled over the 90 cases by inverse variance: mrows -3.748e-9 +-
  1.1e-9, per-row -5.808e-9 +- 9.9e-10 (both negative, each a few standard
  errors from zero, about 0.03 to 0.05 of an f32 ulp at 1). A small bias against
  f64 is legitimate (Vulkan allows `exp` an error of `3 + 2|x|` ULP), so no
  assertion rests on it. The test prints the per-case values.
- Red cases of that test, failing at rows=3, kv=8269, 16/8/128, seed 1: the
  per-row output times `1 + 2^-10` standing in for mrows, `|d|` 7.121 times its
  bound (z +670.03); the mrows mask one key too long, 4.773 times; one 256-key
  chunk dropped from mrows, 150.8 times; each restored after. The pair test's
  red runs ran with `EXP_ULPS` at 43, so today's bound (46) is slightly looser:
  the rows=3 kv=8269 16/8/128 seed=1 `max |d|/bound` was 2.070e-3 in a green run
  at 43 and is 2.064e-3 in the final run, 0.29% looser, which scales the reds'
  ratios down by that much (the mask 4.773 to 4.759). The first test's red runs
  ran with no `exp` slack, over a bound of 2.98958740950012e-3 against today's
  3.0389418851295017e-3 (rows=3 kv=8192 16/8/128), 1.7% looser. Against today's
  bounds every red still fails by at least 4.7 times its bound (the smallest is
  the pair mask, 4.759). The check does not claim to see an error under about
  `2^-11` relative in one element, or a bias under a few standard errors of the
  rounding noise.
- This test says the kernel's output matches the per-row route within rounding
  and its difference from it is not biased; it does not explain why the
  model-level decode KL at ub 4 with the row is the highest in the sweep. The
  arithmetic differences found in the two shaders (`attn_partial_mrows.comp`,
  `attn_partial.comp`, the same `attn_combine.comp`) are the chunk (a fixed 256
  against the adaptive one, so a different number of combine terms) and the V
  accumulation depth that follows from it; no f16 rounding, scale placement or
  `exp` variant differs. Whether the two `subgroupAdd` forms lower to the same
  reduction order was not checked (no ISA dump).

Recorded 2026-12-01 and 2026-12-02, from deep runs on devices the rows were not
set from:

- **Run on the RADV box (2026-12-02).** `gpu_deep_tolerance_*`,
  `INFR_DEV=Vulkan0`, RX 7900 XTX under Mesa RADV 26.3.1, one test at a time:
  gemma-3-1b and Qwen3-0.6B pass; Qwen3.5-0.8B skips (not in this box's HF
  cache). Qwen3-0.6B at 16,449 prompt tokens, both configurations:
  - Float: worst KL 7.28e-5 (decode), top-k cosine 0.999929, top-1 122 of 122 in
    the prefill and 32 of 32 in the decode above a 0.25-nat margin.
  - KvQ8: worst KL 2.86e-2 prefill and 2.47e-2 decode, cosine 0.9886/0.9764,
    top-1 97 of 97 and 29 of 29 above a 1-nat margin (one miss at a 0.219-nat
    margin). So the loose KvQ8 row holds on RADV as it does on the AMD Windows
    driver.
- **The Raphael iGPU under RADV, partly (2026-12-02).** `INFR_DEV=Vulkan1`, the
  same test, Qwen3-0.6B at 16,449 prompt tokens. The Float configuration passes:
  worst KL 4.52e-5 prefill and 2.16e-5 decode, cosine 0.9999787/0.9999806, logit
  deviation 8.66e-4/1.12e-3, top-1 122 of 122 and 32 of 32.
- **Run on the Intel laptop (2026-12-01).** `gpu_deep_tolerance_*` on `main` at
  `83f34846` or later, one test at a time:
  - **Intel Xe1** (`INFR_DEV=Vulkan0`, Mesa ANV 26.3.1): gemma-3-1b and
    Qwen3.5-0.8B pass.
    - gemma-3's worst KL is 1.56e-5 Float (decode) and 1.08e-3 Int8 (decode).
    - Qwen3.5's worst is 5.1e-7 Float (prefill) and 9.47e-4 Int8 (decode).
    - Qwen3-0.6B skips: "the deep case needs 13.4 GB of host memory … 11.5 GB
      available" on the 15 GiB laptop.
  - **NVIDIA MX550** (`INFR_DEV=Vulkan1`, 620.73.04): gemma-3-1b and
    Qwen3.5-0.8B pass.
    - gemma-3's worst KL is 2.72e-5 Float and 4.59e-2 Int8 (prefill).
    - Qwen3.5's worst is 8.8e-7 Float and 4.12e-3 Int8.
    - Qwen3-0.6B fails without being scored, after its 16K CPU reference had
      taken 3437.8 s: "prompt 16449 + gen 0 exceeds the session KV capacity
      5120". The card's placement clamps that model's context to 5120. It now
      skips in under a second instead (`gate::capacity_verdict`).
  - Neither device showed a "tail without a chunk boundary" line. The only line
    the deep verdict reports as not exercised is its greedy check.
  - The laptop's CPU took 883.9 s for gemma-3's 16K reference and 793.7 s for
    Qwen3.5's.

**Not covered.** The deep rows were measured on two GPUs of one machine, without
forced wave64 or the tuning rows off; Qwen3-1.7B, Llama-3.2-1B, LFM3, ERNIE and
the MoE models have no deep rows; the int8 kernels at `SMALL_UBATCH`, the static
decode and the greedy check do not run at depth.
[`deep-tolerance-gaps`](../../backlog/deep-tolerance-gaps.md) keeps the list.

**The past-16k shared-memory overrun.** 5b2206d3's `sc[GQA_G * 512]` was indexed
past its end beyond 16k keys: silent wrong output on RADV, a lost device on
NVIDIA. afafc120 caps the decode chunk at `SC_MAX`.

### Qwen3-0.6B at 32k on RDNA3 against the 16k rows (2026-12-27)

RX 7900 XTX (`Vulkan0`), RADV Mesa 26.3.3, release build of `e1a9bd342`,
`qwen3-0.6b` Q4_K_M, `measure_gpu_tolerance` at `INFR_TOL_DEPTH` 16384 and 32768
with `INFR_TOL_REFCACHE=on`, one run per cell. The bounds are the 16k
`DEEP_TABLE` rows. No emulated score.

**Int8 (`gpu`), d32768.** Prefill KL max and mean (bounds 4.0e-2, 2.4e-3):

| Chunk height and setting            | KL max  | mean KL | Ranked above (bound 1) | Attention kernel           |
| ----------------------------------- | ------- | ------- | ---------------------- | -------------------------- |
| ub 4                                | 2.71e-2 | 2.82e-3 | 2                      | `attn_flash_own_fold_bm16` |
| ub 5                                | 2.20e-2 | 2.67e-3 | 2                      | `attn_flash_own_fold_bm16` |
| ub 6                                | 1.70e-2 | 2.47e-3 | 2                      | `attn_flash_own_fold_bm16` |
| ub 7                                | 2.28e-2 | 2.86e-3 | 1                      | `attn_flash_own_fold_bm16` |
| default                             | 6.76e-5 | 1.15e-5 | 0                      | `attn_flash_sg`            |
| ub 5, `mmv_mrow.prefill_int8=false` | 9.04e-5 | 9.30e-6 | 0                      | `attn_flash_own_fold_bm16` |

- Besides these, decode at ub 5 ranks 3 above, and at ub 6 its logit deviation
  is 2.907e-2 (2.9e-2). Every other check at these heights is inside.
- Float activations in the multi-row Linears (`mmv_mrow.prefill_int8=false`) put
  ub 5 inside every bound, so the excess comes through the int8 multi-row GEMV.
- At ub 5, other attention routes (the few-rows row off, the fold off, forced
  `attn_partial_mrows`) read a prefill mean KL of 2.27e-3 to 2.60e-3: none
  removes the excess, and the few-rows row (2.67e-3) is no longer better than
  the route without it (2.60e-3).
- Guesses, not checked: this is the cost of int8 activations and not a broken
  kernel, and the default chunk height is inside because its large chunks take
  the float warp GEMMs.

**Float (`gpu-float`), the flash fold with and without `attn_flash.fresh_acc`.**
D is the shipped default. A is `fresh_acc` with `radv-rdna3-flash-gqa-fold` and
`radv-rdna3-flash-few-rows` disabled, B is `fresh_acc` with both on. Worst KL
max / mean KL over ub 2 to 8, 16 and the default (bounds 2.0e-4, 1.4e-5):

| Arm | 32k prefill       | 32k decode        | 16k prefill       | 16k decode        |
| --- | ----------------- | ----------------- | ----------------- | ----------------- |
| D   | 4.83e-4 / 1.61e-5 | 1.54e-4 / 2.24e-5 | 1.18e-4 / 5.64e-6 | 1.29e-4 / 6.97e-6 |
| A   | 4.83e-4 / 1.61e-5 | 1.13e-4 / 1.84e-5 | 1.33e-4 / 5.21e-6 | 5.94e-5 / 5.10e-6 |
| B   | 4.83e-4 / 1.68e-5 | 1.53e-4 / 1.74e-5 | 9.95e-5 / 4.90e-6 | 5.78e-5 / 4.64e-6 |

- At 16k every cell of every arm is inside every bound.
- At 32k all three arms are over, with or without the fold or `fresh_acc`. B is
  worse than A only in prefill mean KL.
- The 32k prefill KL max comes from ub 2, where the three arms all run
  `attn_partial_bda` (also cosine 0.999604, logit deviation 4.54e-3).
- The shipped default at ub 8 reads 2.10e-4 KL max.

### Int8 at 16k on the Raphael under AMD's Windows driver

Raphael iGPU, `gpu` (int8), 16,449 prompt tokens. A commit names a build by the
commit it landed as. No emulated score.

**Qwen3.5-0.8B**, `gpu_deep_tolerance_qwen35`, `driver_version=0x800161`. The
bound on the prefill's top-k cosine is 0.991800:

| Prefill, int8      | `70cb7b8e`        | `25e1b4a2e`       |
| ------------------ | ----------------- | ----------------- |
| worst top-k cosine | 0.990054 at 16376 | 0.997796 at 16328 |
| mean KL            | 4.74e-4           | 5.00e-4           |
| verdict            | fail              | pass              |

The pass is not a fix: the mean is slightly worse and only the worst position
moved.

**Qwen3-0.6B**, `gpu_deep_tolerance_qwen3`, driver 26.12.1 (2026-12-28). Decode,
32 rows of one prompt, KL against the same CPU reference; the bounds are 4.0e-2
on the worst and 2.4e-3 on the mean. `INFR_TOL_ROWS=1` on
`measure_gpu_tolerance` prints each row. The last two columns are the
`11c083cd8` build with `rmsnorm.fuse_q8=false`, and with a prefill ubatch of 96
(`INFR_TOL_UBATCH=96`):

| Decode, int8, KL   | `70cb7b8e` | `11c083cd8` | `fuse_q8=false` | ubatch 96 |
| ------------------ | ---------- | ----------- | --------------- | --------- |
| worst              | 1.386e-2   | 4.401e-2    | 2.185e-2        | 3.411e-2  |
| position 16468     | 8.740e-4   | 2.928e-3    | 7.734e-5        | 3.017e-2  |
| mean               | 1.364e-3   | 2.307e-3    | 1.179e-3        | 2.654e-3  |
| mean without 16461 | 9.605e-4   | 9.620e-4    | 5.121e-4        | 1.639e-3  |
| median             | 1.355e-4   | 7.965e-5    | 7.827e-5        | 7.708e-5  |
| verdict            | pass       | fail        | pass            | fail      |

- The worst row is position 16461 in every run. The shipped build fails on it;
  its mean is just under the bound. At ubatch 96 the worst is inside and the
  mean is over, with a second high position, 16468. `fuse_q8=false` passes on
  both.
- The switch takes `rmsnorm_q8` and `rmsnorm_wide_q8` out of the run (checked in
  the kernel list), and all 128 prefill rows print the same KL. The model's
  one-row norms, 1024 wide, take `rmsnorm_wide_q8` with the fusion and the
  narrow `rmsnorm` without, which add the squares in another order, while
  prefill rows take the narrow build either way
  ([`rmsnorm-q8-wide-sum-order`](../../backlog/rmsnorm-q8-wide-sum-order.md)).
- Against the shipped build, the KL is lower with the switch in 17 of the 32
  rows, and at ubatch 96 in 15.
- So the verdict is marginal on both figures under this driver. The fused norm's
  sum order accounts for the failure at 16461 on this prompt, and the median
  does not move between the three `11c083cd8` runs. The rest of the rise against
  `70cb7b8e` with the fusion off (1.386e-2 to 2.185e-2) is unexplained. All of
  it rests on one prompt.

The same card under RADV (Mesa 26.3.3) at `1a45735d4` passed: int8 decode worst
1.5851e-2 at 16476, `KvQ8` worst 4.2177e-2 at 16461.

On the AMD Windows driver, `KvQ8`'s worst decode KL fell from `70cb7b8e` to
`11c083cd8` (1.291e-1 to 8.232e-2) while its mean without 16461 rose (9.03e-4 to
1.44e-3). A repeat gave the `70cb7b8e` worst, 1.291e-1, to every printed digit;
the `11c083cd8` figures rest on one run. The float configurations pass.
