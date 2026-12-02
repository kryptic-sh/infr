# 14 — Expert placement that recovers

**Why.** A MoE run pages every expert layer for the whole process when the one
VRAM read at first load comes out short (`vulkan_moe_binder`,
`moe_expert_budget` in `infr-llama` `seam/mod.rs`). A run started within about
150 ms of another process exiting reads that process's memory as in use and runs
five times slower for good (backlog B-PP-SLOW-RUNS, with the evidence). The
owner decided 2026-11-25: wait briefly at start-up, promote experts back into
VRAM when room appears later, and label the placement in the bench output.

Nothing here budgets past the live `VK_EXT_memory_budget` figure; budgeting
against the heap size stays declined.

## How placement works today

- `vram_info` (`infr-vulkan` `lib.rs`) reports free memory per counted heap as
  budget minus usage; `VramInfo` does not say how much of the used part other
  processes hold.
- The automatic tier reads it once, and if the budget is below the expert bytes
  pages every layer. Explicit `paging.cache` (`INFR_CACHE`) pins paging and
  never reaches that arm.
- A paged `_exps` bank is a small placeholder buffer registered with
  `MoePagerSession` under its `buffer_identity`; `execute_static` asks the pager
  whether a layer's gate bank is paged and takes `execute_paged_moe` (`_xpg`
  builds, no decode replay) or the resident arm (`_xp` builds). `Bindings` are
  rebuilt on every call and the replay plan is decided per generate call.
- Each pager pool is one contiguous arena, so it cannot grow in place.
- Pipeline and tensor parallel reject MoE and expert parallel binds resident
  only, so multi-GPU never pages.

## Slices

Each ships alone, through coder then reviewer, with a test that can fail.

1. **L: placement label.** `BenchPlacement` (`seam/model.rs`) gains the paged
   and total MoE layer counts; `placement_note` and `bench_json_line`
   (`infr-cli`) print `experts paged N/M` and the JSON fields `experts_paged`,
   `expert_layers`, for MoE models only. The pager log line counts MoE layers,
   not `n_layer`. Test: the JSON line, and a GPU run with paging forced (N = M)
   against a resident one (0).
2. **W: bounded wait.** `VramInfo` gains what other processes hold (heap size
   minus heap budget over the counted heaps; absent without the extension). A
   pure helper beside `moe_expert_budget` takes the first reading, a reader and
   a sleeper; it arms only when the budget is short and would not be short if
   the others released, polls on a named interval up to a named bound, stops at
   the first reading that fits, and stops early when the others no longer
   explain the shortfall. Logged at info level on arming and on exit. Never arms
   without a live budget or under explicit `paging.cache`. Tests on scripted
   readings: fits at once, no live budget, shortfall larger than the others,
   frees on poll k, never frees, others grow mid-wait, capped snapshot. Measure:
   the twelve back-to-back `-p 512 -n 0` runs (none paged), and the start-up
   delay under real pressure. It must also cover the binder's refusal arm, where
   `moe_expert_budget` returns `None` because the dense weights and KV alone
   exceed the reading. On a 16 GB card the same lag refused ERNIE-4.5-21B-A3B at
   d32768 outright (B-PP-SLOW-RUNS, re-check 2026-12-01).
3. **M0: measure, no code.** Qwen3-30B-A3B Q4_K_M, RX 7900 XTX, quiet window,
   interleaved: resident against `INFR_CACHE` holding every expert, pp512 and
   tg128; and the time to upload one layer's banks. This decides whether
   per-layer promotion is worth more than a bigger arena.
4. **A: weight alias map.** A backend map from a placeholder's identity to a
   resident buffer, applied to `Bindings` at `execute`, `execute_chain` and
   `decode_replay_ready`, behind a flag so a run with no alias pays nothing.
   Test on the `gpu_seam_paged_moe_matches_*` harness: alias one layer to an
   uploaded bank and compare with the resident run. Measure: resident pp512 and
   tg128 unchanged.
5. **P: promote one layer.** `MoePagerSession::unregister_layer` and a
   `promote_layer` that uploads every role of the layer through the pager's
   ring, aliases them and unregisters, all roles together (the paged check reads
   only the gate role). Test: tokens equal the resident run and the pager stats
   show the layer untouched afterwards.

6. **Q: policy at safe points.** Promote the next layer when the live room
   covers its banks, the observed activation peak and a slack; two qualifying
   reads a named interval apart; back off after a refused allocation; never
   demote. Checked at the end of a generate call under the serve step gate, and
   once between the bench warm-up and its timed reps. Disarmed on unified
   memory, without a live budget, and under explicit `paging.cache`. Tests: the
   policy on scripted rooms and a scripted clock; end to end with a test-owned
   ballast buffer that forces paging, is dropped, and the next call promotes.
7. **D: drop the pager.** When the rest fits, idle the queue, stop the fill
   reader, drop the session and promote the rest, so decode replay returns on
   the next call; on a failed allocation rebuild a session for the remaining
   layers. Test: replay is ready after full promotion; an injected failure
   leaves a working paged session.
8. **U (only if M0 or serve traces call for it): upkeep inside a long call.**

**Built so far (2026-12-02).**

- **L** shipped as `BenchPlacement::{experts_paged, expert_layers}` plus
  `seam::moe_expert_layers`; the CLI prints `experts paged N/M` and the JSON
  carries both keys, for MoE models only. It reads `vk.moe_paged()`, so it must
  grow a live paged-layer count once slice D can leave a session with some
  layers promoted.
- **W** shipped as `settle_vram_reading`: the wait arms on the DECISION (the
  reading would page or refuse) rather than on a `VramInfo` field naming what
  other processes hold, so the backends gained no field; 1 s bound, 25 ms step,
  injected sleeper, and it covers the binder's refusal arm as this slice
  required. Tests on scripted readings, and twelve back-to-back `pp512` runs on
  the RX 7900 XTX under RADV (none paged; one logged the rescue).
- **A and P** shipped together as `pager::WeightAliases` and
  `VulkanBackend::promote_moe_layer`, with
  `MoePagerSession::{layer_banks, layer_sources, unregister_layer, bank_bytes, stop_fills, commit_promotion}`.
  The alias is consulted first in the paged-or-resident decision, the map is
  read-locked for a whole forward (empty ⇒ `None` ⇒ one branch per resolution),
  and decode replay is refused once any alias exists, because a recording bakes
  the bound handles and the placeholders do not move. Bytes come from the
  pager's `ExpertSource`, never the arena, so no device-to-device copy was
  needed. Test: an in-crate GPU test that promotes one layer of a synthetic
  paged `MoeFfn`, asserts the promoted run is bit-identical to the resident one,
  `layer_sources` no longer returns the layer and the counters stop moving; plus
  GPU-free tests that a refused allocation leaves the layer registered and
  unaliased and that unregistration gives back exactly its experts. **No caller
  yet: Q is what promotes.** M0 measured 2026-12-02 (RX 7900 XTX, Mesa RADV
  26.3.1, Qwen3-30B-A3B Q4_K_M, `-r 3`, no other GPU work on the card): resident
  `pp512` 3929.2 t/s and `tg128` 217.9 t/s; all 48 layers paged with
  `INFR_CACHE=18g` (a wholly held arena) `pp512` 3793.3 t/s and `tg128` 88.4
  t/s. Prefill pays 3.5%, decode loses 59% -- the decode replay a pager cannot
  use -- so promotion's decode win is real and a bigger arena does not buy it.
  One layer's banks are about 0.37 GB (17.55 GB of host tier over 48 layers);
  the timed upload was not measured, because that needs a caller, which is Q.

- **Q** shipped as `seam::next_promotable` + `MoePromotion` +
  `seam::promote_moe_expert_layer`, driven from the end of a generate call
  (`runner.rs`, inside the serve step gate) and from the bench's warm-up/reps
  seam (`model.rs`). The budget is `device_alloc_room() - baseline` (the room at
  the end of the cold init), never a re-run of `moe_expert_budget`; two readings
  25 ms apart confirm, a refusal backs off 5 s, nothing demotes, and it disarms
  on unified memory, no live budget, or an explicit `paging.cache`. The Vulkan
  backend keeps the per-layer placeholder ids it registers
  (`note_paged_layer`/`paged_moe_layers`), and `Backend` gained
  `live_budget`/`moe_paged_layers`/`promote_paged_moe_layer` with inert defaults
  so other backends are untouched. The bench label now reads the live paged set,
  which closes the trap this plan recorded about slice L. End to end on the RX
  7900 XTX under RADV: ballast forces the pager, is dropped, the next call
  promotes a layer, ids identical to the resident run. **D is what is left.**
  the test's ballast is a set of 1 GiB chunks, because one buffer may not span
  the device's 4 GiB `maxStorageBufferRange`.

- **D** shipped: `WeightAliases` carries a `revision` that every install bumps,
  a recording stores the revision it resolved at, and `replays` drops a tape
  whose revision is stale (so a recording made after the last promotion is
  replayable and one made before is not). When the last paged layer is promoted,
  `retire_pager` stops the fill reader and drops the session; if the reader
  cannot be stopped the session is kept and paging carries on, with a warning.
  Test: an in-crate GPU test that promotes every layer of a paged synthetic
  `MoeFfn`, asserts `moe_paged()` false, `moe_pager_totals()` gone,
  `decode_replay_ready` true, the stale tape dropped, and the ids still equal to
  the resident run; plus a GPU-free revision test. **Plan 14 is complete.**

## To measure or check before the slice that needs it

- What "held by others" reads on an idle RX 7900 XTX and on the integrated GPU;
  a driver that holds back a constant share makes the wait arm on every paged
  start there (W).
- Whether the context clamp before the load (`kv_fit_ctx`, `vulkan_slot_ctx`) is
  also hit by the stale read, and whether the dense-streaming automatic tier,
  which has the same single read, should reuse the helper (W).
- Whether a weights buffer allocated outside a load scope is addressable the way
  the resident kernels need, and the upload rate (P).
- Whether every static execute waits before returning, and how the MTP trunk's
  backend is scoped (U, Q).
- Whether the host tier should be dropped with the pager under an explicit
  `INFR_DRAM_CACHE`: the owner's call (D).

## Considered and declined

- **Whole re-placement** (drop KV and weights, load again): seconds of upload,
  serve loses its KV and prefix cache, and a failure midway leaves no model.
- **Only a bigger arena**: cheap, but a fully held paged model still runs the
  paged kernels without decode replay (plan 06 measured 177 against 186 t/s);
  kept as a fallback if M0 shows the gap is small.
