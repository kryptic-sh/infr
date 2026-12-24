# llama.cpp rotates every quantized KV cache; infr rotates none on main

2026-12-06.

**Kind:** accuracy, needs measurement and a decision. llama.cpp (upstream and
the Prism fork) rotates Q and K after RoPE, V before the cache write and the
attention output after it, by an orthonormal Sylvester Hadamard matrix
(`build_attn` in `llama-graph.cpp`, with the rotation inputs `self_k_rot` and
`self_v_rot`). **The fork's rule**, read in `src/llama-kv-cache.cpp` on
2026-12-13: K is rotated (`attn_rot_k`) when rotation is not disabled
(`LLAMA_ATTN_ROT_DISABLE=1`, or the per-model switch `llama_model_set_attn_rot`
setting `model.attn_rot` false), `n_embd_head_k_all > 0`, `type_k` is quantized
(`ggml_is_quantized`) and `hparams.n_embd_head_k()` (layer `il = 0`'s width) is
a multiple of 64; V (`attn_rot_v`) likewise with `n_embd_head_v_all` and
`n_embd_head_v()`. `n_embd_head_k_all` is the head width shared by every layer
of that cache, or -1 when its layers differ, so a sliding-window model's two
caches each rotate at their own width (gemma4: 256 and 512). K's block is the
widest power of two dividing that width, from 64 up; V's is 64 (the widening is
commented out). The DeepSeek 3.2, V4, GLM-DSA and dots3 architectures also set
`attn_rot_k` when the full K head width equals the indexer head size.

On `main` infr rotates no quantized cache. The parked pq2_0m branch (plan 38)
rotates only a session that names pq2_0m (`crate::seam::AttnRot`; in such a
session a quantized other side is rotated too). So even on the branch, a session
without pq2_0m leaves its q8_0, q4_0, q4_1, q5_0, q5_1 and iq4_nl caches
unrotated, where llama.cpp rotates them.

What the fork's CPU build measured on 2026-12-06 (branch
`xtx-win/s6-pq2_0m-kv-parked`; not re-run), one 1258-token prompt, KL of the
last row's next-token distribution from the same build's f16 cache, both sides
at the named type:

| KV   | Bonsai 2 2B, rot | Bonsai 2 2B, off | Qwen3.5-0.8B, rot | Qwen3.5-0.8B, off |
| ---- | ---------------: | ---------------: | ----------------: | ----------------: |
| q8_0 |          2.08e-6 |          1.49e-6 |           2.10e-4 |           1.89e-4 |
| q5_1 |          8.67e-6 |          5.57e-6 |           4.19e-4 |           1.92e-3 |
| q5_0 |          4.99e-6 |          3.87e-6 |           1.05e-3 |           6.42e-4 |
| q4_1 |          2.43e-5 |          1.13e-5 |           5.96e-4 |           2.69e-3 |
| q4_0 |          1.50e-5 |          3.90e-5 |           1.67e-3 |           1.78e-3 |

One row is too noisy to decide on: the differences go both ways and stay small,
unlike pq2_0m's (5.5e-4 against 2.4e-2 on Bonsai 2). To decide, score both with
and without the rotation over many rows (the `kv_check_prompt` rows, or
`measure_gpu_tolerance`'s prompts) and at depth, where a cache's error
accumulates. If it helps, widening `attn_rot` to every quantized format is a
change to `attn_rot_named` on the parked branch (which asks for pq2_0m on either
side), plus the `Kv8` profile's `offsets.toml` entries and the `SHADOW_FLOORS`
of every KV class it moves, re-measured. Two things it must keep: the rotation
is decided per layer (`attn_rot` takes the layer), since the reference rotates a
sliding-window model's two caches each at its own head width (gemma4: 256 and
512); and TurboQuant (turbo2/3/4), infr's own format with its own rotation and
no reference, stays out of the `quantized` test, so a turbo side is never
rotated twice.

Not measured on `main`; no decision.
