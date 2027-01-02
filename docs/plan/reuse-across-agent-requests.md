# Reuse across agent requests: slots, shared prefixes and turns

**Status:** planned (2027-01-02).

**Goal:** sub-agents that share a system prompt and tools do not each read them,
a conversation that changed slightly keeps its slot, and a lone request runs as
fast on a server with several slots as on one with a single slot.

## Waiting on the owner

- **How many slots `infr serve` starts with** (R5): one, as today, or more. Each
  slot divides the context, and one slot makes agents take turns. R0's figures
  come first.

## What exists today

`ParallelSeam::checkout` (`crates/infr-llama/src/parallel.rs`) and the prefill
loop (`crates/infr-llama/src/seam/runner/prefill.rs`):

- **Slot choice:** a slot continues a conversation only if the prompt extends or
  equals its cache. If the prompt differs in its last few tokens, the request
  takes an empty slot or recycles one: first of its own session, then an unowned
  one, then the least recently used. So another agent's cache can go while the
  conversation's own old copy stays.
- **Shared prefixes:** a new conversation copies the longest match from another
  **free** slot. A busy slot cannot give its prefix, so agents started together
  each read the same system prompt and tools. Nor does a copy work for a model
  that cannot rewind its state, or from a sliding-window ring that has wrapped.
- **The copy:** `SeamKv::seed_from` copies each layer's K and V in submits of
  their own.
- **Chunks:** with two or more slots, `effective_prefill_ubatch` cuts every
  prompt into `device.ubatch_parallel` rows, also when no other request is
  active. `infr launch` starts two slots by default.
- **Turns:** `StepGate` is first come, first served: one prefill chunk, then one
  decode chain, whatever they cost.

## What it can bring

- `docs/server.md` puts Claude Code's first request at about 13,000 tokens. With
  four slots, four agents started together read about 39,000 tokens more than
  needed: about 15 s on the RX 7900 XTX with Qwen3-8B (`pp16k@d0` at 2,656 t/s).
- The cost of small chunks for a lone request, and how often a slot is lost, are
  unmeasured.

## Slices

1. **R0: measure.** Replay a recorded session with several sub-agents and report
   per request the prompt, the tokens reused and the time to the first token.
   Also `pp16k@d0` for a lone request with one slot and with two. Cards: RX 7900
   XTX (Qwen3-8B), Xe1 (Qwen3-0.6B).
2. **R1: full chunks for a lone request** (RX 7900 XTX, Xe1). Use the whole
   `submit.ubatch_rows` while nobody else waits or runs, decided at every chunk.
   The ring size and the activation reserve must already cover it. Small, and
   useful alone.
3. **R2: keep a slot that differs only at its end** (RX 7900 XTX). Where most of
   the prompt matches a free slot, reuse that slot in place. llama.cpp does this
   with `slot_prompt_similarity`. Recurrent models need
   [conversation-checkpoints](conversation-checkpoints.md) first.
4. **R3: a prefix from a busy slot** (RX 7900 XTX). For models whose cache can
   be copied (above), a request whose prefix is being read by another one waits
   for it and copies it, if that is cheaper than reading it. Put the copies of
   all layers into one submit.
5. **R4: turns by time** (RX 7900 XTX, Xe1). Size a shared chunk by measured
   time, so that a long prompt cannot cut another conversation's decode rate
   below a set share. [batched-decode](batched-decode.md) replaces this part
   once it lands.
6. **R5: the default number of slots** for `infr serve` (one today),
   [decided by the owner](#waiting-on-the-owner) from R0's figures, since each
   slot divides the context.

## Rules that stay

- A tenant sees only its own slots. R2 and R3 apply the same check as
  `visible_score`, with a test for two tenants that send equal prompts.
- No change in output: a seeded or reused slot gives the tokens of a fresh one,
  within the tolerance that holds for other chunk cuts.

## Risks

- Waiting for a busy slot can take longer than reading the prefix. R3 compares
  both estimates and has a limit.
- R1 lets a full chunk delay a request that arrives during it, by at most that
  one chunk.
