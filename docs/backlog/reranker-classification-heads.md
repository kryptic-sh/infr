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

**What the files hold** (GGUF headers from the reporter, 2027-01-02): both are
`general.architecture=qwen3`, 28 blocks, 1024 wide, 16 heads and 8 KV heads, so
the trunk is the decoder infr already runs.

- `qwen3-reranker-0.6b-q8_0.gguf`: `qwen3.pooling_type=4`, two
  `qwen3.classifier.output_labels`, a `tokenizer.chat_template.rerank`, and a
  score head `cls.output.weight` (1024 x 2, `Q8_0`); no `output.weight`.
- `jina-reranker-v3.5-Q8_0.gguf`: no pooling type, no `cls.output.weight` and no
  `output.weight`, so the file alone doesn't say how it scores.

**Decision for the owner:** support rerankers at all, and if so which shape
(score head plus a `/v1/rerank` route, or nothing beyond loading).
