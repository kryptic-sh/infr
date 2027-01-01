# Reranker classification heads: two local reranker GGUFs offered, none wired

2027-01-02.

**Tag:** models

On #248 `@netkid4ever` offered two local reranker GGUFs they hold —
`jina-reranker-v3.5-Q8_0.gguf` and `qwen3-reranker-0.6b-q8_0.gguf` — and noted
that reranker classification heads are not in the model list.

**Open:** whether to wire a reranker family, and in what shape. Nothing in the
tree knows a reranker: `docs/models/README.md` has no row, `infr-llama`'s arch
list has none, and `infr serve` exposes `/v1/embeddings` but no rerank route
(`docs/server.md`). `infr bench` and `infr run` refuse embedding-only encoders
because there is no LM head, so a reranker would need its own graph/head path
and, for serving, an endpoint.

**What it takes first:** the files' GGUF metadata (`general.architecture`, the
classification head's tensors) from the reporter, to see how far each is from an
encoder already wired (the encoders are open in
[`encoders-diffusion-drafters-real-file-sweeps.md`](encoders-diffusion-drafters-real-file-sweeps.md)).

**Decision for the owner:** support rerankers at all, and if so which shape
(score head plus a `/v1/rerank` route, or nothing beyond loading).
