# Prompt-lookup speculation for coding sessions

**Status:** planned (2027-01-02).

**Goal:** find out whether guessing the next tokens from text already in the
conversation speeds up real coding sessions, and if so make it work at depth and
decide whether it becomes a default.

## Waiting on the owner

- **May a check of several rows pick another token than plain decode on a tie?**
  (P3) A faster attention order for the check's rows at depth would, which costs
  the exact match with greedy decode. Options: allow it, or keep the check on
  the decode order. The same question is open for MTP
  ([`mtp-verify-bit-identity`](../backlog/mtp-verify-bit-identity.md)). P3's
  timing comes first.
- **Default on or off** (P5), from the figures of P0 to P4.

## What exists today

`--spec-ngram` (`PromptLookupDrafter` in
`crates/infr-llama/src/seam/model/spec/ngram.rs`, `SpecChat`) needs no second
model. It is off by default, and nothing records its speed or how many guesses
are accepted. Four things stand in the way of agent sessions:

- without `--ctx`, the context is capped at 8,192 tokens
  (`crates/infr-llama/src/chat/spec.rs`);
- a request with a grammar (`response_format`, a forced tool call) is refused;
- every check of the guesses runs as `mtp_verify`
  (`crates/infr-llama/src/seam/runner/verify.rs`), which keeps its rows on the
  decode order and so off the faster attention for several rows;
- `infr serve` runs speculation on one slot only, and MoE models are refused
  except `qwen35moe` (`docs/models/mtp.md`).

## What it can bring

Unmeasured. Edits and file rewrites repeat much of their input, which favours
it; free prose does not. A check of 7 rows pays only if it costs clearly less
than the decode steps it saves, which at depth is not a given on a small card.

## Slices

1. **P0: measure.** Accepted tokens per round and t/s, with and without
   `--spec-ngram`, on two recorded transcripts (a code edit, a prose answer) at
   depths 0, 16k and 32k, against llama.cpp's n-gram speculation. Cards: RX 7900
   XTX (Qwen3-8B), RX 9060 XT (Qwen3-8B), Xe1 (Qwen3-0.6B). At temperature 0,
   also compare the text with plain decode at each depth. **Stop here** if the
   code edit gains less than 1.2 times at 16k on both discrete AMD cards.
2. **P1: stop guessing when it does not pay** (RX 7900 XTX, Xe1). Track
   acceptance per request and fall back to plain decode, so that prose loses
   nothing.
3. **P2: fit the context to memory,** as plain chat does.
4. **P3: a cheaper check at depth** (RX 7900 XTX, RX 9060 XT, Xe1). Time the
   check's rows per op at 16k and 32k. A faster attention order for them changes
   which token a tie picks, so this needs
   [the owner's decision](#waiting-on-the-owner).
5. **P4: grammars,** then more than one slot.
6. **P5: default on or off,** [the owner's decision](#waiting-on-the-owner),
   from P0 to P4.

## Accuracy

At temperature 0 the output should equal plain decode. Today that is checked on
a tiny synthetic model and 20 tokens (`synthetic_spec_decode`, its Vulkan tests
ignored by default). The MTP path computes a close decision again with one row
(`run_m1_reverify`), and `generate_spec_core`, which this mode uses, does not.
So P0 compares real text at depth, and if it differs, that is fixed first,
before any speed work. Every slice repeats the comparison, and P3 also runs the
tolerance gate.
