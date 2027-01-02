# A tool for the third accuracy gate

2027-01-02.

**Tag:** tests · precision

The third accuracy gate
([engineering rules](../contributing/engineering-rules.md#what-to-work-on)) asks
that on real text infr's logits are no further from the f32 reference than
llama.cpp's on the same device.
`crates/infr-llama/tests/int8_prefill_accuracy.rs` is the start of it. What it
lacks:

- a choice of the kernel under test: it compares `gemm_i8cm_kq.enabled` off with
  the defaults and nothing else;
- decode: it scores batched prefill logits only;
- an uncertainty for the mean KL, which the gate judges by;
- deep windows: its documented run uses 512 tokens;
- scoring in pieces: it keeps every position's logits, about 10 GB per arm at
  16k on Qwen3;
- Metal and the CPU backend.

**Text and positions:** wikitext-2 `wiki.test.raw`, the tokens of llama.cpp's
own dump, the second half of each window scored: 6 windows of 512 tokens and one
of 16,384 to start with, each depth judged on its own.

**Uncertainty:** the 95% interval of the mean per-position difference in KL,
infr minus llama.cpp, both in the dump's encoding, by a bootstrap over blocks of
128 consecutive positions, since neighbours are not independent.

**Verdict:**

- the whole interval at or below zero: pass;
- the whole interval above zero: fail;
- zero inside it: pass if its half-width is at most 10% of llama.cpp's mean KL,
  which leaves infr at most about 20% above; otherwise undecided, and the run
  takes more windows.

The 10% is a proposal; the owner confirms it before the first verdict that rests
on it.

Wanted: one command that takes a model, a text, the settings of the two arms and
llama.cpp's dump, and prints mean KL with its uncertainty, worst KL, top-1
agreement and perplexity for both tools. Until it exists, a change that needs
the gate reports what the test can measure, and the owner decides on the
figures.
