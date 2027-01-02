# llama.cpp rotates every quantized KV cache; infr rotates none on main

2026-12-06.

**Kind:** accuracy, needs measurement and a decision. llama.cpp (upstream and
the Prism fork) rotates every quantized KV cache by a Hadamard matrix. On `main`
infr rotates none; the parked pq2_0m branch
([pq2_0m-kv-cache](../plan/pq2_0m-kv-cache.md)) rotates only a session that
names pq2_0m (`crate::seam::AttnRot`; in such a session a quantized other side
is rotated too). The fork's rule and its 2026-12-06 one-row KL table, too noisy
to decide on, are in [`models/bonsai.md`](../models/bonsai.md), "The fork's KV
rotation".

To decide, score both with and without the rotation over many rows (the
`kv_check_prompt` rows, or `measure_gpu_tolerance`'s prompts) and at depth,
where a cache's error accumulates. If it helps, widening `attn_rot` to every
quantized format is a change to `attn_rot_named` on the parked branch (which
asks for pq2_0m on either side), plus the `Kv8` profile's `offsets.toml` entries
and the `SHADOW_FLOORS` of every KV class it moves, re-measured. Two things it
must keep: the rotation is decided per layer (`attn_rot` takes the layer), since
the reference rotates a sliding-window model's two caches each at its own head
width (gemma4: 256 and 512); and TurboQuant (turbo2/3/4), infr's own format with
its own rotation and no reference, stays out of the `quantized` test, so a turbo
side is never rotated twice.

**DeepSeek V4** has the same gap (`docs/models/deepseek-v4.md`, "What the
Hadamard rotation actually gates"): at a quantized `type_k` with a head width
divisible by 64 (V4-Flash's 512) llama.cpp also rotates the compressed row and
the attention output. No quantized KV format has been run on a V4 file, the
compressed and indexer (LID) caches included, which take the raw cache's format.
To measure: the `hca` oracle case at `INFR_KV_TYPE_K=q8_0` against llama.cpp at
`--cache-type-k q8_0`, with a fixture head width divisible by 64 (the oracle
fixture's is 48).

Not measured on `main`; no decision.

**Decide with it (owner, 2027-01-02): K-cache mean-centering.** The Bonsai
fork's `--kv-mean-center FNAME` (`q4_0` K only) subtracts a per-model bias read
from a file that a separate calibration tool writes, and refuses a file whose
recorded rotation (`kv_mean_center.k_rot`) differs from the run's. In the common
case the bias is defined in the rotated basis, so the rotation comes first. Its
gain is not measured in infr, and it would be one more KV path on three
backends.
