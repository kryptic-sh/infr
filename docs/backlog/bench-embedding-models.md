# `infr compare` has no arm for an embedding model

2027-01-02. Reported on issue #248 (`@netkid4ever`, EmbeddingGemma 2 on an Arc
A770 and a Vega 7).

**Tag:** bench · embeddings

[`infr bench`](../perf/benchmarking.md#embedding-models) times an encoder, but
`infr compare` refuses one, so there is no figure beside llama.cpp.

What it would take:

- Check on a real encoder that `llama-bench -embd 1` works (`llama_decode` falls
  back to `encode` for a model without memory), and that both sides time the
  same work (pooling and normalisation included or not).
- Run the same `-p` lengths on both: 16, 128, 512 and 2048, as far as the
  context goes.

Serving runs the inputs of one request one after another (`run_embeddings`), so
embeddings per second for many short texts will likely trail a batched encoder.
The figures should show whether batching is worth building.

Related: the real files to run it on are in
[`encoders-diffusion-drafters-real-file-sweeps`](encoders-diffusion-drafters-real-file-sweeps.md).
