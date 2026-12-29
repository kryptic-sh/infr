# GPU tolerance: the reference cache

On-disk caching of the CPU reference (`INFR_TOL_REFCACHE`) and how model
directories are keyed and opened. See
[`../gpu-tolerance.md`](../gpu-tolerance.md) for the gate overview and run
commands.

## The reference cache

The CPU reference is the same for every GPU, configuration and tuning mode of
one commit, so the gate keeps it on disk and computes it once per build rather
than once per run. The cache is `infr_llama::tolerance::oracle`; the gate reads
it through `gate::check_cached` in one step, whose reference is built by
`Reference::cached`, and through the calls of each step when split
([In three steps](../gpu-tolerance.md#in-three-steps)). Only the
`gpu_seam_tolerance_*` cases that call `steps::gate`, the `gpu_deep_tolerance_*`
cases that call `steps::gate_deep`, and `measure_gpu_tolerance`
(`steps::measure`) go through it.

`INFR_TOL_REFCACHE` picks what it does, read by the test support only (the
library takes an opened cache and reads no environment):

| Value     | What a lookup does                                                                                                                                                                                                                                                                                                                                                                       |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `on`      | The default. Serve a stored entry, compute and store a missing one. The shortest prompt among a case's served greedy runs is recomputed and compared bit for bit (the canary); a case with none served recomputes the first other run served. Emulated entries carry a separate canary of their own: the first served emulated run of a case is recomputed and compared bit for bit too. |
| `verify`  | Always compute; fail on a stored entry that differs bit for bit, naming it, or that is sealed and does not decode, naming it and the reason; store a missing one.                                                                                                                                                                                                                        |
| `refresh` | Always compute and store; never read.                                                                                                                                                                                                                                                                                                                                                    |
| `off`     | No cache: the reference is computed, as before the cache existed.                                                                                                                                                                                                                                                                                                                        |
| `clear`   | Remove everything the cache owns, then run as `off`.                                                                                                                                                                                                                                                                                                                                     |

To check that two machines compute the same references,
`python3 scripts/refcache-payload-hashes.py list --name NAME --out FILE` on each
lists a generation's entries by a hash of their key without the `machine` line
and a hash of their payload, and `compare --greedy A B` asks every one of the
reference's own greedy runs, which no card has a part in, to be in both lists,
and fails on any key with two payloads (`--help` says what the other entries are
worth). Its test is
`python3 -B -m unittest scripts/refcache_payload_hashes_test.py`, which CI does
not run.

The library has one mode more, `Mode::Stored`, which no value here selects: it
serves stored entries only, without the canary, and fails where there is no
usable one.

It is off whenever `CI` is set. It lives under the user cache directory,
`$XDG_CACHE_HOME/infr/tolerance-reference`
(`~/.cache/infr/tolerance-reference`), not under `target/`, so it survives
`cargo clean` and is shared by worktrees whose hashed sources match. To clear
it, run one case with `clear`:

```text
INFR_TOL_REFCACHE=clear INFR_DEV=Vulkan0 cargo test --release -p infr-llama \
  --test gpu_tolerance -- --ignored gpu_seam_tolerance_synthetic_f32
```

**What separates entries.** A code fingerprint `crates/infr-llama/build.rs`
hashes over the sources and manifests of every crate the CPU reference runs
(`infr-core`, `infr-cpu`, `infr-gguf`, `infr-llama`, `infr-chat`, `infr-plat`,
`infr-prof`, `infr-prof-rt`; a test fails when infr-llama gains a workspace
dependency that is in neither this list nor the list of crates the reference
does not run), the workspace manifest and lockfile, the compiler version, the
target, profile, opt level, debug info, flags, `infr-llama`'s own
`CARGO_FEATURE_*` flags (not dependency crates' features, none of which change
the reference math today), and every `CARGO_CFG_*` value (debug assertions,
overflow checks, the panic strategy, target features). It names the generation
directory, whose marker holds it whole: an open whose fingerprint differs from
the marker's is refused. Within a generation, each entry's key is stored in the
entry verbatim and compared on read: a SHA-256 over every shard of the model
file and, for a Hugging Face directory, a line for each file beside the shards
that the loader reads (`config.json`, the tokenizer files, the chat templates,
the shard index and `quantization_config.json`; name, length and SHA-256, or
`absent`); the prompt's length and a SHA-256 of its ids (written out, a deep
prompt's ids would pass the envelope's key limit), the step count, the prefill
head, the tokens forced along (or greedy, likewise as a length and digest), a
digest of any forced routing; every path of the engine configuration as text;
the architecture and OS; and for an emulated reference
([tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S3d) a digest of
its table and its graph shape, in place of the plain reference's backend line.
`infr-vulkan` and `infr-metal` are not hashed, so a shader edit keeps the cache
warm; an edit to any hashed crate starts a new generation cold. The fingerprint
covers what computes the reference, so the sources that only judge a finished
run are out of the hash: `EXCLUDED` in
`crates/infr-llama/src/tolerance/oracle/fingerprint.rs` lists them, each with
its reason (today `tolerance/known_defects.rs` with `tolerance/known_defects/`,
`tolerance/order_floor.rs`, `tolerance/table/table_rows.rs`,
`tolerance/shadow.rs` with `tolerance/shadow/`, and `tolerance/metrics.rs` with
`tolerance/metrics/`), and editing one keeps the generation warm. Every other
file under `src/` of those crates is hashed, a new one included, and a source in
doubt stays in. Three tests hold the list. Each entry must exist under
`infr-llama/src/tolerance/` and be a `.rs` file or a directory. Every `impl` in
an excluded file must be for a type the excluded files declare. And the guard
reads every non-excluded `.rs` file under `crates/infr-llama/src` (no other
crate) and fails when a line outside line comments and in-file test modules
holds an excluded module's name as a whole identifier, in a path, a grouped or
multi-line import, a field or a variable. Only a `#[cfg(test)]` module
(`mod name { .. }` at column 0, or `mod name;`) is skipped; a `#[cfg(test)]` on
one item, and code after a test module, is read. The files that judge runs
(`tolerance.rs`, `table.rs`, `offsets/measure.rs` and those of `gate/`) pin each
such line verbatim, as a multiset. The guard cannot tell a verdict use from a
reference use of an item already imported, nor see a glob or `pub use`
re-export, a child module that takes an item through its parent's private `use`,
a name a macro builds by token pasting, or another crate's use; it does not
recognise block comments, raw strings or strings spanning lines. The reference
takes no decision from the GPU backends: the dtype tables it reads
(`NATIVE_DENSE_DTYPES` and `EMBED_GATHER_DTYPES`, which pick the on-device
embedding gather or the host embed) are in `infr-core`, which is hashed, and the
`embed_gather_host_parity` test of `infr-cpu` holds the gather and the host
embed bit-identical for every dtype in the second. The reads of `infr-vulkan`
that remain are in the backlog. A build with no fingerprint (no sibling sources)
refuses to open the cache. The reference case is the model file loaded again
under the shipped defaults (`forced::reference_case`), as `infr tune check`
loads its own, so the key does not split by device or mode. The one setting that
reaches it is the rope: a run with `INFR_ROPE_SCALING`, `INFR_ROPE_SCALE` and
`INFR_ROPE_YARN_ORIG_CTX` loads the model under test and the reference with the
same `rope.*` settings (it is model math, not GPU configuration;
`forced::env_rope`), so a run-time YaRN (`docs/config.md`, `[rope]`) is scored
against a reference with the same YaRN. The `rope.*` paths are among the engine
configuration paths of the key, so a scaled reference is never served to an
unscaled run, nor the reverse; with the variables unset the load is the shipped
defaults, as before (the key's text now names the `rope.*` paths at their
defaults, so the entries stored before this change miss once).

Excluding a source keeps the generation warm. Measured on `Vulkan0` at
`f71a9130` (2026-12-13): a full-gate run after a comment line was added to
`known_defects/defects.rs` opened no new generation (the cache root listed the
same `g-*` directories before and after, and every snapshot named
`g-ef4c84706f415e92ab4594bcfcf2f4e1`, the generation the cold runs in the table
of
[Measured: the S9 order floor overflows the size cap (2026-12-13)](precision-and-op-tap.md#the-precision-report)
filled).

**When it cannot open.** A cache directory that is read-only or full, or a
cleanup lock that cannot be made, does not fail the gate: one line,
`refcache: OFF, the cache at ... could not be opened, so every reference is computed: <error>`,
and the gate runs as `off`. A build with no fingerprint does the same when
`INFR_TOL_REFCACHE` is unset, and fails the run when it names `on`, `verify` or
`refresh`.

**What it logs**, on stderr: one line per lookup, `refcache hit`, `stored` (a
miss, computed and written), `miss, not stored (<error>):` (computed, the write
failed) or `verified`, with the entry's file name and the query;
`refcache canary` when a served entry was recomputed and matched;
`refcache: <path> failed its checksum and was deleted` when a stored entry is
damaged; and `refcache: <path> could not be read (<error>), treating as miss`,
`refcache: <path> is malformed, treating as miss` (followed by `: <reason>` when
the entry is sealed and does not decode; `verify` fails on such an entry
instead) or `refcache: <path> had a key mismatch, treating as miss` when a
stored entry cannot be used and falls back to recomputing. Each case also logs
three timing lines with the others,
`time <key>: the CPU reference's weights hashed <s>` (the SHA-256 of the model
file for the key, zero without a cache),
`time <key>: the CPU reference computed <s>` and
`time <key>: the CPU reference read from the cache <s>`, so a report can say
which reference it used and what it cost.

**How old values go.** One directory per code fingerprint, with a marker and a
last-used stamp, each entry one file in `infr_core::kernel_cache`'s envelope
(magic, version, verbatim key, checksum, atomic durable write); a checksum
failure deletes the entry. When a process first opens the cache, and only if it
wins the cleanup lock, it removes another generation unused for three days, an
entry of the current one unused that long, the least recently used entries past
16 GB in all, and files of an older layout. It never deletes a file modified in
the last hour, a symlink, anything outside its directory, or a file it cannot
prove its own by name and header, and removes a directory only once it is empty.

**Why the cache is not committed to the repo (asked by the owner, 2026-12-22).**
An entry holds every scored position's logits as raw f32, exact to the bit. On
mxaddict-pc 309 entries averaged 79 MB, the largest 221 MB; zstd saved 11% of a
67 MB one. An edit to any hashed crate retires them all, and 175 commits in the
14 days before did that. The f32 reference is the same for every card; only the
emulated ones differ by card. What makes the wait shorter instead is storing
only what the checks read
([`reference-cache-cap`](../../backlog/reference-cache-cap.md)).

**Measured: the S9 order floor overflows the size cap (2026-12-13).** On
windows-9060xt-infr (RX 9060 XT, AMD Windows), the full `gpu_seam_tolerance`
gate on `Vulkan0` with `INFR_TOL_REFCACHE=on` took `Summary [2171.521s]` before
the order floor (`66199bc8`) and `Summary [8133.857s]` on the same tree rebased
onto that commit, 3.7× as long. The canary was bit-identical both times, so the
cache worked as designed; it was cold, and the floor gives it far more to
compute:

- Stores: the pre-floor `Vulkan0` run stored 89 emulated references
  (`refcache stored … (emulated, …)`); the post-floor run stored 504, plus 36
  with forced routing. `Vulkan1` (Ryzen 5 7600 iGPU) stored 387.
- Eviction: after the two post-floor runs the current generation held 371 files,
  15 GB, against `Limits::DEFAULT.size_cap` of 16 GB, and single cleanup passes
  in those runs removed 198 and 191 files.

The working set is over twice the cap, and LRU at that size gives a warm run
nothing. At `f71a9130`, full gate, `INFR_TOL_REFCACHE=on`, cold `Vulkan0` then
cold `Vulkan1` then warm `Vulkan0` (the entry sizes come from listing the
generation's `e-*.ref` files every 30 s, so an entry stored and evicted between
two listings is missed and the sizes are lower bounds):

| Run            | Summary                                        | `refcache hit` | `refcache stored` | cleanup passes |
| -------------- | ---------------------------------------------- | -------------- | ----------------- | -------------- |
| `Vulkan0` cold | `[8255.553s] 26 tests run: 26 passed (7 slow)` | 198            | 646               | 8              |
| `Vulkan1` cold | `[8050.843s] 26 tests run: 26 passed (7 slow)` | 234            | 527               | 7              |
| `Vulkan0` warm | `[8135.267s] 26 tests run: 26 passed (7 slow)` | 198            | 646               | 7              |

`Vulkan0`'s run touched at least 528 distinct entries, 35.80 GB (mean 67.8 MB,
largest 221.3 MB; the 143 entries of 100 MB or more hold 21.1 GB); `Vulkan1`
added 424 entries `Vulkan0` had not stored, 18.63 GB; both devices together at
least 952 entries, 54.43 GB. The warm run stored exactly the cold run's 646
entries again and hit only what it had itself stored earlier in the run: none of
its 198 hits was on one of the 369 entries on disk when it started, and 113 of
those were evicted and then recomputed. The cleanup (`oracle::cleanup`, rule 3)
removes the least recently used entry first (a hit sets the entry's modification
time, which the order reads), and the gate reads its references in the same
order every run, so with a working set larger than `size_cap` each entry is
evicted shortly before it is next needed: the classic LRU-under-cyclic-scan
miss. The cache still pays for itself inside a run (198 hits), not across runs.

**Never read from the cache:** every test whose subject is the CPU reference or
CPU production — `forced_run_reproduces_the_cpu_reference_on_every_path`, the
self-checks, the red-path tests and the planted demonstrations (whose reference
is `Reference::new`), the `cpu_act_quant` tests, the CPU goldens, the int8
prefill accuracy test — and every test that calls `gate::forced_reference`
directly. `infr tune check` stays uncached; it logs the same three timing lines.

**Recorded when the cache landed (2026-11-26).** From the closed reference-cache
plan (last present at `90540239`), which built it: the measurement that
motivated it and one cleanup rule not written out above (its rules 2 and 3 are
the age and size limits). The one measured split: on ERNIE-21B-A3B the reference
took 3.9 to 10.5 s a prompt against 1.1 to 3.2 s for each GPU configuration.
ERNIE-21B's first GPU run took 6.4 s against 1.1 s after, which is why keeping
one backend across runs (`docs/plan/serve-model-manager.md`, T1) is the larger
saving.

- Rule 4 of the cleanup (a foreign magic or version) removes a file whose name
  is the cache's and whose magic is of the cache's family (`INFRTR`) in another
  version, or whose envelope version differs; a file of another family under one
  of the cache's names is not provably the cache's and is left alone. Temp files
  a dead writer left count as entries for rules 2 and 3.

**Recorded 2026-11-26 (ff3568e9).** The gate's timings with the cache, from what
slice 1 of the reference-cache plan left. The cache saves less than hoped,
because the reference is about a quarter of the gate. `gpu_seam_tolerance`, 14
of 14 in every run, not in a quiet window: on the RX 7900 XTX 401 s with the
cache off, 284 to 289 s warm; on the integrated GPU 989 s warm against 1087 to
1166 s in earlier uncached runs of other commits (not a same-commit comparison).

**Recorded 2026-11-26 (ff3568e9), amended 2026-12-01 (cdc113bc).** Known limits
of the cache as built, from what slice 1 of the reference-cache plan left: the
canary recomputes one run per case, so a key gap that only affects longer
prompts or the KV-format and forced-along runs is caught by
`INFR_TOL_REFCACHE=verify`, not by `on`. The fingerprint does not cover external
crates' feature unification or a local `[patch]`. A generation was about 2.2 GB
before the 16K deep cases, which add their 100 to 170 MB entries, and a new one
starts with most commits that touch the hashed crates; old ones go after three
days or past the 16 GB cap.

**Recorded 2026-12-07 (0215b2c5).** Besides the two reads left in the backlog, a
grep of the non-test `infr_vulkan::` uses in `crates/infr-llama/src` found
these:

Those in `seam/stream_fit.rs`, `seam/kv_spill.rs`, `seam/kv_size.rs` and
`seam/binders/moe/` were traced by reading their callers, and the CPU reference
does not reach them:

- **`linear::dense_stream_supported`** (in `dense_stream_groups`): its two
  callers are `dense_stream_load_held`, which takes a `&VulkanBackend`, and
  `vulkan_moe_binder`; both read `vk.capabilities()`.
- **`kv_vram_bytes` and `kv_overflow_vram_cap`** (in `kv_spill_split` and
  `kv_spill_cap`): the callers are `spill_split_held` (its caller in
  `seam/model/ctx_fit.rs` has a `VulkanBackend`), `refuse_unhostable_forks`
  (called on `self.vk`), `vulkan_moe_binder`, and `reclamp_ctx_with_host`, which
  returns before the split when the backend has no `Backend::memory`, as
  `CpuBackend` has none.
- **`VRAM_GUARD_MIN_ALLOC`** (in `kv_guarded_bytes`): `refuse_unallocatable_kv`
  is called from the runner's cold init with the CPU backend too, but
  `kv_guarded_bytes` returns `None` before the constant is read when `room` is
  `None`, which it is for `CpuBackend`.

Read from the code, not run.

**Recorded 2026-12-07 (af80e9ab).** A read-only review of the cache. No gap
found lets a stale reference pass the gate on today's models. The
directory-model gap is out of reach (every gate model, synthetic ones included,
is a GGUF file), and the emulated reference is report-only. Checked and sound
(by reading): key lines compared verbatim on read, token lists as length plus
SHA-256, weights hashed as a chunked tree with the length; every engine-config
path plus the whole `EngineConfig`'s `Debug`; the emulation fingerprint; the
fingerprint's length-prefixed inputs, including `target-cpu=native` through
`CARGO_ENCODED_RUSTFLAGS`; the transitive crate list; writes through a temp
file, fsync and rename with length and checksum checks; `verify` recomputing
every lookup and comparing every stored field without swallowing errors; and
`CI` turning the cache off.

## A model directory as a subject

A case is usually a GGUF file in the HF cache (`forced::MODELS`). One that is a
Hugging Face directory, such as an EXL3 model, is listed in `forced::DIR_MODELS`
instead: its key, the environment variable naming its directory
(`INFR_EXL3_DUMP_MODEL` for the EXL3 model of
[model-formats](../../plan/model-formats.md) S7a), the name its table rows go by
and the SHA-256 of its weights file. The name is fixed in the list because a
directory's own name differs from machine to machine; the hash is checked when
the case opens, and a directory holding other weights is refused rather than
scored against rows measured on these. The case skips, or fails under
`INFR_TEST_REQUIRE_MODELS`, when the variable is unset or names no directory.

Two things differ from a GGUF. The reference case is reloaded from the directory
(`Gguf::hf_dir`), not from a shard's file. And the cache key must cover more
than the shards: `config.json` (rope scaling, norm epsilon, head counts), the
tokenizer and the EXL3 description each change what the same weights compute or
how a prompt is tokenized. Until 2026-12-08 the key hashed the shards alone, so
two directories with the same weights and another `config.json` shared one
cached reference; `a_directory_models_key_covers_its_config_and_tokenizer_files`
edits each file in turn and asks for another key, and
`a_ggufs_key_is_its_shard_lines_alone` holds a GGUF's key to the shard lines it
had.

**The reference of an EXL3 model carries no f16 weight rounding.** The CPU
reference mode takes an EXL3 weight as the f32 `W` of
`infr_gguf::exl3::dequant_exl3`, unrounded (`Capabilities::exl3`,
`Exl3Weights::DenseF32`); production CPU and Vulkan take the F16 weight, so the
rows measure the f16 rounding of the dense weight together with the GPU's own
arithmetic. The native path ([model-formats](../../plan/model-formats.md) S7d-3)
keeps `W_hat` exact in f16 and rotates in f32, and is held to the same
reference; the model's one Float row holds both routes (rows are keyed by model
and class), set by the worst of the native path on two devices and the dense
fallback, and the gate runs the native path (the dense fallback does not fit
every device, and the gate has no per-model configuration). The row's comment
names each route's worst values and which prefill GEMM each measuring device
ran. `the_cpu_reference_takes_an_exl3_weight_as_f32` (`tests/hf_safetensors.rs`)
holds the reference to the f32 dense twin bit for bit.
