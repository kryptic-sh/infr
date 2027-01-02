# Prompt chunks run Gemma's shared-KV layers for nothing

2027-01-02, found on issue #248.

**Tag:** seam · performance

In Gemma 4 E2B and E4B, and in gemma3n, the last layers write no KV of their own
(`Config::has_own_kv`): they read an earlier layer's. So for a prompt token
whose logits nobody reads, their work has no effect. E4B has 18 such layers
of 42.

llama.cpp drops the rows without an output before the first of them
(`prune_shared` in `src/models/gemma4.cpp`). infr has no such step in its
prefill graph. On the Raphael, float kernels at 64 lanes, E4B Q4_0 reads
`pp512@d0` at 34.6 t/s against llama.cpp's 124.4 (0.28), where models without
shared layers are at 0.52 to 0.56.

**Wanted:** a prefill chunk that returns no logits ends after the last layer
with its own KV, on every backend. The estimate for E4B from the layer count is
up to 1.75 times faster; E2B shares more. The output stays the same bits, since
nothing skipped is read. Every layer still has to run for rows whose logits or
hidden state are used: the last prompt token, verify rows, MTP taps, embeddings
and runs that score every position.

**Tests:** logits and later tokens bit-identical with and without the skip, on a
synthetic model whose chunk ends at each of those cases; and a red run with the
skip applied to a row that is read.
