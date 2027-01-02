# The activation split's ratio: 16 or 8

2026-11-18.

**Tag:** cpu · accuracy · perf · **Kind:** measurement, with the owner's rule

`quant::HI_RATIO` is 16. At 8 more blocks are split, which is more exact
(ERNIE-4.5-0.3B's position 1 reaches 0.029 against 0.13 at 16) and was slower:
14 to 17% on Qwen3-1.7B pp512, in three disturbed pairs and before the exact
sparse dot made a split block cheap. llama.cpp splits no block at all.

**The rule (owner, 2027-01-02):** 8 if it is more exact over the test models and
costs less than 3% of the speed; else 16, with the figures as the reason.

1. Accuracy: both ratios in the emulated reference (`ActEmu::Candidate`) on
   every gate model, per position against the f32 reference.
2. Speed: prefill (pp512) and decode (tg128) of the CPU at both ratios, in a
   quiet window, on Qwen3-1.7B, ERNIE-4.5-0.3B and one larger model, and on a
   CPU without AVX-512 too.

It changes output bits, so a switch to 8 takes the CPU goldens with it. The
figures so far and the other ratios are in `docs/internals/cpu-activations.md`,
"Options measured"; the grid formats' sparse dot is
[`activation-split-grid-formats`](activation-split-grid-formats.md).
