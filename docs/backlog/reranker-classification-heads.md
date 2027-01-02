# Load reranker models and serve `/v1/rerank`

2027-01-02.

**Tag:** models

On #248 `@netkid4ever` offered two local reranker GGUFs they hold —
`jina-reranker-v3.5-Q8_0.gguf` and `qwen3-reranker-0.6b-q8_0.gguf` — and noted
that reranker classification heads are not in the model list.

**Today** nothing in the tree knows a reranker: `docs/models/README.md` has no
row, `infr-llama`'s arch list has none, and `infr serve` exposes
`/v1/embeddings` but no rerank route (`docs/server.md`). `infr run` refuses
embedding-only encoders because there is no LM head, and `infr bench` times only
their embedding, so a reranker would need its own graph/head path and, for
serving, an endpoint.

**What the files hold** (GGUF headers from the reporter, 2027-01-02): both are
`general.architecture=qwen3`, 28 blocks, 1024 wide, 16 heads and 8 KV heads, so
the trunk is the decoder infr already runs.

- `qwen3-reranker-0.6b-q8_0.gguf`: `qwen3.pooling_type=4`, two
  `qwen3.classifier.output_labels`, a `tokenizer.chat_template.rerank`, and a
  score head `cls.output.weight` (1024 x 2, `Q8_0`); no `output.weight`.
- `jina-reranker-v3.5-Q8_0.gguf`: no pooling type, no `cls.output.weight` and no
  `output.weight`, so the file alone doesn't say how it scores.

**Reference scores** of llama.cpp's `llama-server --reranking` from the same
reporter, for the query "What is Vulkan compute?" against "Vulkan is a
low-overhead cross-platform 3D graphics and compute API." and "Bananas are
yellow tropical fruits grown in warm climates.": the Qwen3 reranker gives
0.998809 and 0.000081 (179 prompt tokens). The Jina file comes out inverted
(2.98e-7 and 0.881520), since it lacks the head and the template.

**Decided by the owner (2027-01-02):** support them, after the work in progress:
load a reranker and serve it on `/v1/rerank`. Start with the Qwen3 reranker,
whose file holds its score head and its template; Jina's needs its scoring read
from its publisher first. To settle on the way: the route's request and reply
shape (Cohere's and Jina's are the ones clients know), and the check against
llama.cpp's `--reranking` server on the same file.
