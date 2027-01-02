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
- Metal and the CPU backend.

**Text and positions:** wikitext-2 `wiki.test.raw`, the tokens of llama.cpp's
own dump, the second half of each window scored; 6 windows of 512 tokens and one
of 16,384, more where the uncertainty is wider than the difference.
**Uncertainty:** that of the per-position difference in KL, infr minus
llama.cpp, by a bootstrap over blocks of positions, since neighbours are not
independent. infr passes where the whole interval is at or below zero and fails
where it is all above. Where it straddles zero, infr is level if the interval is
narrower than llama.cpp's own mean KL; otherwise the run is undecided and takes
more text.

Wanted: one command that takes a model, a text, the settings of the two arms and
llama.cpp's dump, and prints mean KL with its uncertainty, worst KL, top-1
agreement and perplexity for both tools. Until it exists, a change that needs
the gate reports what the test can measure, and the owner decides on the
figures.
