# Every GPU accuracy test on computed limits

**Status:** started 2026-12-28, with step 1.

**Goal:** no limit set by hand is left. The CPU repeats the card's own rounding
and the limit is computed from that, so that a new model, format or card does
not bring the limit question back.

This plan orders the open parts of
[tolerance-by-data-type](tolerance-by-data-type.md) (S9 and S10) and of
[retire-exact-tests](retire-exact-tests.md), which stay as its design record and
its inventory until the steps that use them are done.

## Steps

1. **Land what is finished:** the gate in three steps (CPU reference, device
   run, scoring), so that a card does not wait for the CPU; the switch per card
   with the rule for phases that mix data types; the 4096-wide norm's order and
   limit. No card is switched by this step.
2. **Explain the known gaps before switching.** Each gets a fix in the emulation
   or the kernel, never a wider limit:
   - Bonsai's short prompt, and GLM-4.7-Flash's routing misses
     ([`glm47-shadow-findings`](../backlog/glm47-shadow-findings.md));
   - the deep Qwen3 position that the fused norm's order of summation explains
     only in part;
   - **Gemma 3's shaky cases, a task of their own:** run the 24 slightly changed
     files against the computed limits on the Raphael and the RX 7900 XTX. If
     they still pass or fail by chance, judge the case over several such files,
     so that no single unlucky run decides.
3. **Switch card by card**, each on its own machine: Intel Xe1 and MX550 first,
   then RX 7900 XTX, RX 9060 XT and Raphael under Linux, then the AMD cards
   under Windows. A switched card ignores the old rows (failing `forced::settle`
   in `crates/infr-llama/tests/support/forced.rs` on
   `gate::Verdict::unexpected_shadow_failures`, carrying them into
   `infr tune check` via `gate::evaluate_with` under `GateMode::Emulated` only,
   adding a test that an `UNEXPECTED` verdict fails while a matched known defect
   does not, and updating [tolerance-by-data-type](tolerance-by-data-type.md)
   S9, `docs/testing/gpu-tolerance/precision-and-op-tap.md`, and `CHANGELOG.md`;
   known limit: `SHADOW_KL_MULTIPLE` × emulated offset lets a bias smaller than
   the prompt's offset pass there, e.g. LFM3-F16 prompts 1–2 `first` on RX 9060
   XT where prompt 1's `1.8629e-4` offset lifts the bound to `4.6573e-4` while
   prompt 0 fails). A card that misses a computed limit for a known cause is
   switched, and that one case is listed as a known defect.
4. **Move the deep tests** (16k and more) to computed limits.
5. **Cover what has no such test:** DiffusionGemma beyond its first case,
   gpt-oss, the large MoE models (before each release rather than per slice,
   since their references need 39 to 50 GB of free memory), and streamed or
   split models.
6. **Replace the bit-for-bit tests** as
   [retire-exact-tests](retire-exact-tests.md) lists them: write the missing
   case, show it red on a planted mistake, delete the old test. Copied bytes and
   integer maths stay exact.
7. **Delete the old table**, its measuring rule and the exceptions nobody needs.
   A test then fails when a limit set by hand comes back, or when a listed model
   has no computed one. With the rows gone, no limit is in the reference cache's
   fingerprint ([`reference-cache-cap`](../backlog/reference-cache-cap.md)).
8. **Write it down:** one short rule in `AGENTS.md`, and
   `docs/testing/gpu-tolerance.md` cut down to how it works then.

## Faster tests, part of this plan

The owner's order (2026-12-28). No step weakens a check: what a slimmed test
caught before, planted mistakes included, it still catches, and the change shows
it. Each step gives the time before and after.

1. **A limit is not in the reference cache's fingerprint**, right after step 1
   and before the first card switches, since every switch edits limits: the rows
   and bounds move to files that no reference depends on
   ([`reference-cache-cap`](../backlog/reference-cache-cap.md)).
2. **Measurements leave the GPU suite.** A test that only times and reports
   returns at once without `INFR_MEASURE=1`, and one that also checks keeps its
   checks and gates its timings (`interconnect_probe`, `decode_gemv_bw` and
   others: `crates/infr-core/tests/measurements_on_request.rs` lists them).
   Nothing is left to gate: the check `measure_reduction_orders` made of its
   inputs, that most sums round, runs in host tests on a few rows of each case,
   and its attention classes are cases the attention families run. On an RX 7900
   XTX (RADV, `f627af3be` with the int16 block sums) `measure_reduction_orders`,
   `interconnect_probe` and `decode_gemv_bw` took 262 s of the 2,218 s that the
   626 timed tests of `infr-vulkan`'s ignored suite took.
3. **One machine computes a reference, the others copy it.** The CPU's output is
   meant to be bit-identical on every platform. First prove the bits match at
   one commit across Linux and Windows, and across an AMD CPU with AVX-512 and
   an Intel one without (`aarch64` not covered), on one small case and
   `ERNIE-4.5-0.3B` `F16` (verifying `F16` stays bit-identical in reference mode
   despite `crates/infr-cpu/src/simd.rs`'s AVX-512 non-reference exception): on
   each machine run
   `python3 scripts/refcache-payload-hashes.py list --name NAME --gen GENERATION --out FILE`
   and `compare --greedy`, requiring every plain entry of the reference's own
   greedy runs to match with no key holding two payloads (other entries add
   where matched and say nothing where missing). Then find a key that does not
   name the machine (decoupling `CARGO_CFG_TARGET_FEATURE` from
   `.cargo/config.toml` `target-cpu=native`, `CARGO_ENCODED_RUSTFLAGS`,
   `TARGET`, `HOST`, `CARGO_CFG_TARGET_OS`, `rustc -vV`'s `host:`, the key's
   `machine <arch> <os>` line, and the configuration path + `config-debug`), and
   a safe way to copy that rejects damaged or foreign entries. Emulated
   references may be shared only between cards running the same kernels and
   orders (`emulation` line; unproven candidates: RX 9060 XT across RADV and AMD
   Windows, Raphael iGPU across two PCs). The canary, which recomputes one
   served entry per case, stays.
4. **Slim down the slowest tests.** In that run 16 of the 626 took 55% of the
   time, and two of `attn_flash_few_rows` 325 s alone. Fewer or smaller cases,
   chosen by which planted mistakes each one catches.
5. **Profile the emulated reference, then speed it up.** It is the largest part
   of a cold gate: 510 s of 774 s for Qwen3-0.6B
   (`docs/testing/gpu-tolerance.md`, "In three steps"). Nobody has profiled it
   yet. Its bits must not change.

## Questions the steps have to answer

- The float rows of `Q1_0`, where the emulated run and the row disagree.
- `exl3_qwen3` scores no phase today, and no gate runs `exl3_mmv_mrow` on the
  real model.
- gemma-3-1b never reaches the coopmat attention at short prompts
  (`forced_want_ctx`).

## Done when

- Every card we own passes on computed limits or has a listed, explained defect,
  and the planted mistakes are still caught.
- A new model gets its limits by being added to the test list, with no figure
  typed by hand.
- Gemma 3 no longer passes or fails by chance, shown with the 24 changed files.
- Editing a limit recomputes no reference, and a machine can take its references
  from another one.

## Not in this plan

- Metal: nobody runs the emulated gate on a Mac yet, so it keeps its tests.
- Cards nobody here owns get the same computed limits, unconfirmed.
