# `infr bench` cannot time an embedding model

2027-01-02. Reported on issue #248 (`@netkid4ever`, EmbeddingGemma 2 on an Arc
A770 and a Vega 7).

**Tag:** bench · embeddings

`infr bench` refuses an embedding-only encoder ("is an embedding-only encoder
without an LM head"), since it times token generation. So no encoder has a speed
figure, and `infr compare` has nothing to set beside llama.cpp.

The forward to time already exists for `/v1/embeddings`: `embed_ids_with_stats`
on Vulkan, Metal and the CPU, returning the vector and the number of cached
tokens.

What it would take:

1. **`infr bench` on an encoder** times `embed_ids_with_stats` at each `-p`
   length and reports tokens per second and embeddings per second, in the text
   and the `--json` output. `-n` and `-d` are refused with a reason: an encoder
   generates nothing and has no depth. A `-p` past the model's context is
   refused too.
2. **No rep may be served from the cache.** The call can reuse a cached prefix
   where the model is causal (`llama-embed` by default), so each rep needs
   different tokens, and a rep that reports cached tokens is an error.
3. **`infr compare`** runs the same lengths against llama.cpp.
   `llama-bench -embd 1` should work, since `llama_decode` falls back to
   `encode` for a model without memory; check that on a real encoder first, and
   that both sides time the same work (pooling and normalisation included or
   not).
4. **Cells:** short texts matter most here, a search query being a few tokens
   and a passage a few hundred: 16, 128, 512 and 2048, as far as the context
   goes.

Serving runs the inputs of one request one after another (`run_embeddings`), so
embeddings per second for many short texts will likely trail a batched encoder.
The bench comes first, to show whether batching is worth building.

Related: the real files to run it on are in
[`encoders-diffusion-drafters-real-file-sweeps`](encoders-diffusion-drafters-real-file-sweeps.md).
