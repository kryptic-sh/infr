# Commands, shell, and local tests

Reference for running `infr` commands, profiling, benchmarking, tolerance
testing, and local test environments. Key always-on invariants live in
[`AGENTS.md`](../../AGENTS.md).

## Shell and local tests

- Use Git Bash on Windows when available. Do not use PowerShell.
- Keep Windows builds and tests native to Windows; do not substitute WSL for
  Windows verification.
- Run all local tests and their subprocesses headlessly, without visible console
  windows. Use hidden or no-window process creation when a runner needs it.
- Both GPUs on the Windows box may be used: the integrated GPU and the RX 7900
  XTX. Pick the device with `INFR_DEV` after checking `infr devices`, say which
  one a result came from, and run GPU workloads serially.
- Prefer cached small models. Downloading a model to test with is allowed while
  disk space lasts; check the free space and the file size first.
- Use model files only from official or reputable sources: the model's own
  publisher, `ggml-org`, `unsloth`, `lmstudio-community`, `mlx-community`; and
  `turboderp`'s own repos, for EXL3 models only (the format's author; no listed
  source publishes EXL3). Never an individual's re-upload, merge or fine-tune,
  to keep malware out. Never load pickle files (`.bin`, `.pt`, `.pth`, `.ckpt`)
  or run code a model repo ships.

## Common commands

`infr <cmd> --help` is the flag reference; [`docs/config.md`](../config.md) maps
each flag to its config key and `INFR_*` variable. `--set <config.path>=V`
(repeatable) works on every command. Run GPU commands one at a time.

- `infr devices`: lists the Vulkan GPUs with their index. Pick one with
  `--dev Vulkan1` or `INFR_DEV=Vulkan1`; unset means the first discrete GPU. Say
  which device a result came from.
- `infr pull <org/repo>[:<quant>]`: downloads into the HF cache
  (`~/.cache/huggingface/hub`), quant default `Q4_K_M`. Known sources only (see
  above); compare the blob's `sha256sum` with its file name before trusting it.
- `infr run <model> "<message>"`: one reply and exit; without the message it
  opens a REPL. Auto-pulls. `--max-new`, `--temp 0 --seed N` for repeatable
  output, `--no-think` for `<think>` models.
- `infr serve <model> [--addr 127.0.0.1:8080] [-n <slots>] [--ctx <tokens>]`:
  the OpenAI-compatible server. By default each of the `-n` slots gets what fits
  in VRAM divided by the slot count, at most the trained context; a percentage
  `--ctx` is a share of that fit, divided the same way, and a token count is per
  slot. Routes and request fields are in [`docs/server.md`](../server.md).
- `infr bench <model> -p 512 -n 0` (prefill) or `-p 0 -n 128` (decode), with
  `-d <depth>`, `-r <reps>`, `--ctx`, `--pg P,G`, `--json`, `--mtp`. The default
  workload is random ids, as `llama-bench` feeds, so figures compare;
  `--workload text` is the opt-in real-text mode. A short run can measure clock
  ramping, so use pp2048 and more reps
  ([`docs/perf/benchmarking.md`](../perf/benchmarking.md)). Plain `infr bench`
  matches `llama-bench` and never loads an MTP head; `--mtp` adds the MTP
  self-speculative decode arm (`mtp<n>` line, `mtp_ts` and friends in `--json`)
  beside the baseline, and needs a dense qwen35 model whose MTP head infr can
  load, `-n > 0`, no `--pg`, and one Vulkan or Metal device
  ([`docs/models/mtp.md`](../models/mtp.md)). On a diffusion-gemma model,
  `infr bench <model>` with no `-p`, `-n` or `-d` runs fixed chat prompts and a
  worst-case line, and `--workload prompt:NAME` runs one of the prompts
  ([`docs/models/diffusion-gemma.md`](../models/diffusion-gemma.md#benchmarking)).
  On an embedding-only model `infr bench <model> -p 128` times embeddings
  ([`docs/perf/benchmarking.md`](../perf/benchmarking.md#embedding-models)).
- `infr compare <model> --ctx 16384,32768 --gen 256 --turn 2048,256`: infr
  against llama.cpp at depth (these are the defaults; `--ctx` is the depth list,
  16384 prints as `16k`). `--sweep <models...>` prints the gap matrix over
  `pp512@d0`, `tg128@d0`, `tg64@d<--sweep-depth>` and `pp4@d<--sweep-depth>`.
  `--standard <models...>` runs the benchmark standard
  ([`docs/plan/benchmark-standard.md`](../plan/benchmark-standard.md)): every
  cell twice per tool in ABBA order, at least `-r` counted reps each after a
  warm-up left out of both tools' figures
  ([`docs/perf/benchmarking.md`](../perf/benchmarking.md), "The warm-up before a
  figure"); at depth llama.cpp goes first and infr's reps pause as long as its
  restore took (`infr bench --rep-pause-ms`). It emits the device-page layout
  (`Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama | Run` plus
  `### Runs` provenance) by default (`--format md`, or `--format json` for one
  JSON object with the run record under `"run"`), with an unrunnable cell listed
  as `not run: context` or `not run: memory`, and one with slow reps as
  `not comparable: slow reps`. `--out-dir <DIR>` writes the identical output to
  `<DIR>/<utc>-<sha>[-dirty]-<device>.<md|json>` without replacing existing
  files (`--host-label <NAME>` and `--llama-build-type <TYPE>` fill the host
  label and llama.cpp build type in the record). `--json-out <FILE>` keeps the
  `--standard` JSON object on disk after every cell, and a signal stops the run
  with the whole plan reported (`--out-dir` writes no file on stop or error). It
  shells out to `llama-bench` (on `PATH`, or `--llama-bench <path>`; build it
  from `ref/llama.cpp` with Vulkan), same device and `-ngl` for both. For Prism
  ML Bonsai models, always pass `--llama-bench` pointing to a `llama-bench`
  built from the Bonsai fork (`ref/llama.cpp-bonsai`,
  https://github.com/PrismML-Eng/llama.cpp) rather than upstream
  `ref/llama.cpp`, because the fork carries better overall Bonsai support, and
  record the fork and commit in the run's provenance. `--dev` defaults to
  `Vulkan0` here, unlike `run` and `devices` (first discrete GPU). `--turn P,G`
  is one shape per flag; repeat it for several (`--turn 8192,512` adds the large
  turn). Record both tools' `t/s`.
- Per-op profiler: `INFR_PROF_OPS=1` prints per-kernel device time at exit
  (`INFR_PROF_OP_SHAPES=1` itemizes by shape); every submit folds into one
  `[prof:<backend>]` table printed once at exit, so an expert-parallel run (many
  submits per forward) still prints one table, though each submit's timestamp
  readback is still paid. Decode replays an untimed recording, so add
  `INFR_SEAM_REPLAY=0` for decode op times. `INFR_PROF_STAGES=1` prints
  host-side stage timing; `INFR_PROF_VRAM=1` logs VRAM checkpoints, each costing
  a budget query and a mutex, with the live `VkDeviceMemory` count (P2P and
  UMA-probe imports included) on every checkpoint line and a
  `vram forward N on <dev>: live memory objects BEFORE -> AFTER, opened K, empty kept X MiB`
  line per forward, taken around the backend's `execute` call only (each count
  takes the pool lock to sum its block counters): K is the blocks the pool made
  in the call (blocks destroyed = K - (AFTER - BEFORE), when nothing outside the
  pool, P2P or UMA-probe imports, changed in it), X the bytes of the
  device-local empty blocks it holds after it. Profiling slows the run: never
  quote its `t/s`.
- `infr tune show [--dev Vulkan0]`: the tuning rows the device matched and every
  parameter's value with where it came from. For an A/B, change one parameter
  and alternate the arms: `--set kernels.vulkan.tune.<family>.<param>=V` or
  `INFR_TUNE=<family>.<param>=V`.
- Tolerance gate: the `gpu_seam_tolerance_*` tests, serially on one device:
  `INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_seam_tolerance)'`.
  The numbers come from `-E 'test(=measure_gpu_tolerance)'` instead; without a
  filter the run takes every ignored test, `gpu_planted_*` included.
  `INFR_TOL_REFCACHE` picks the CPU-reference cache mode. See
  [`docs/testing/gpu-tolerance.md`](../testing/gpu-tolerance.md), which also
  says how to run `infr-llama`'s other ignored GPU tests once per release.
  `INFR_TOL_STEP=prepare|run|score` splits the gate so the card is held only
  while it is used (that doc, "In three steps").
- Wrap heavy runs in `gatr job` and timings in `gatr perf` (the global rules say
  how).
