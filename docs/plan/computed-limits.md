# Every GPU accuracy test on computed limits

**Status:** in progress since 2026-12-28. Step 1 is landed but for the switch
per card and its rule for mixed phases, which are on `rdna4-linux/gate-switch`.
Of "Faster tests", steps 1 and 2 are done. No card is switched.

**Goal:** no limit set by hand is left. The CPU repeats the card's own rounding
and the limit is computed from that, so that a new model, format or card does
not bring the limit question back.

This plan orders the open parts of
[tolerance-by-data-type](tolerance-by-data-type.md) (S9 and S10) and of
[retire-exact-tests](retire-exact-tests.md), which stay as its design record and
its inventory until the steps that use them are done.

## Steps

1. **Land what is finished:** the switch per card with the rule for phases that
   mix data types. The gate in three steps (CPU reference, device run, scoring;
   `2a8195d0a`) and the 4096-wide norm's order and limit (`5e3833aa3`) are in.
   No card is switched by this step.
2. **Explain the known gaps before switching.** Each gets a fix in the emulation
   or the kernel, never a wider limit:
   - Bonsai's short prompt;
   - **GLM-4.7-Flash's routing misses** (`gpu_seam_tolerance_glm47_flash`,
     `Q2_K`, RX 9060 XT, RADV 26.3.1, 2026-12-28): on prompt 0 (12 tokens) in
     the Int8 runs, 11 of 1,327 selections differ over the emulated near tie of
     7.8e-3, the widest at a reference margin of 1.87e-2, in layers 21 to 33.
     The Float runs have none, nor has any run on the model's own prompt (46
     tokens), and KL is inside its bound wherever there is a verdict (all
     configurations there, six of eight on prompt 0). The f32 row's near tie
     (3.0e-2) holds them, but it was set from these same runs. Find the cause,
     then fix it or enter known defects. The case's other refusals are mixed
     `Linear` data types in the prefill of every coopmat configuration (`gpu`,
     `gpu-ub32` and the three float ones; the `nocoopmat` ones pass), which step
     1's rule is for. It emulates only the prompt that `emulated_prompts_of`
     names, so its other prompts are held to nothing once the f32 rows stop
     binding: decide whether they are emulated too or dropped;
   - **one int8 decode row of Qwen3-0.6B on the Raphael** under AMD's Windows
     driver 26.12.1 (`gpu_seam_tolerance_qwen3`, `gpu`, prompt 1, position 39,
     2026-12-28): `kl_max` 1.9864e-2 against a limit of 1.2162e-2, the row's
     rounding floor. It was at most 6.7432e-3 before the int8 block sum became
     an integer (`2a3a5a905`), while the same position under `gpu-ub32` went
     from 1.7116e-2 (limit 3.4142e-2) to 5.24e-3; the limit fell with the
     emulated run's own offset, from 1.3657e-2 to 2.5328e-3. Over the gate's 18
     int8 phases the mean of the `kl_mean` went from 1.506e-3 to 1.235e-3, and
     the float phases did not change. That the row tips with rounding is a
     reading, not shown. To settle it: the row's margin and entropy in the f32
     and the emulated reference; the first op whose int8 codes differ between
     GPU and emulation there, and by how many steps; and the same gate under
     RADV on that chip. The RX 7900 XTX logs a like line
     ([`int8-code-sum-xtx`](../backlog/int8-code-sum-xtx.md));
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
   has no computed one.
8. **Write it down:** one short rule in `AGENTS.md`, and
   `docs/testing/gpu-tolerance.md` cut down to how it works then.

## Faster tests, part of this plan

The owner's order (2026-12-28). No step weakens a check: what a slimmed test
caught before, planted mistakes included, it still catches, and the change shows
it. Each step gives the time before and after.

1. **Done (2026-12-29):** a limit is not in the reference cache's fingerprint
   (`EXCLUDED` in `tolerance/oracle/fingerprint.rs`), so a switch recomputes no
   reference.
2. **Done: measurements leave the GPU suite.** A test that only times and
   reports returns at once without `INFR_MEASURE=1`, and one that also checks
   keeps its checks and gates its timings (`interconnect_probe`,
   `decode_gemv_bw` and others:
   `crates/infr-core/tests/measurements_on_request.rs` lists them). Nothing is
   left to gate: the check `measure_reduction_orders` made of its inputs, that
   most sums round, runs in host tests on a few rows of each case, and its
   attention classes are cases the attention families run. On an RX 7900 XTX
   (RADV, `f627af3be` with the int16 block sums) `measure_reduction_orders`,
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
   and `compare --greedy` (the script first has to read today's entries, see
   below), requiring every plain entry of the reference's own greedy runs to
   match with no key holding two payloads (other entries add where matched and
   say nothing where missing). Then find a key that does not name the machine
   (decoupling `CARGO_CFG_TARGET_FEATURE` from `.cargo/config.toml`
   `target-cpu=native`, `CARGO_ENCODED_RUSTFLAGS`, `TARGET`, `HOST`,
   `CARGO_CFG_TARGET_OS`, `rustc -vV`'s `host:`, the key's `machine <arch> <os>`
   line, and the configuration path + `config-debug`), and a safe way to copy
   that rejects damaged or foreign entries. Emulated references may be shared
   only between cards running the same kernels and orders (`emulation` line;
   unproven candidates: RX 9060 XT across RADV and AMD Windows, Raphael iGPU
   across two PCs). The canary, which recomputes one served entry per case,
   stays.

   The script still has `ENTRY_MAGIC = b"INFRTRE4"`, while entries carry the
   oracle's `ENTRY_MAGIC` (`INFRTRE7` on 2027-01-02), so it refuses them, and
   its `# magic` list header would name the old format. Take the oracle's magic,
   keeping the comment that names the oracle's constant as the source, and check
   for other readers of that header. `scripts/refcache_payload_hashes_test.py`
   pins the old magic in a hand-written sealed fixture and in the expected
   headers, so its check that the two constants are equal fails, and no CI job
   runs the file: derive the magic from the script, or regenerate the fixture.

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
- A machine can take its references from another one.

## Not in this plan

- Metal: nobody runs the emulated gate on a Mac yet, so it keeps its tests.
- Cards nobody here owns get the same computed limits, unconfirmed.
