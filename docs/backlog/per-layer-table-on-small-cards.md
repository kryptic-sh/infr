# gemma-4-E2B is refused on a 2 GB card that could stream it

2026-12-26.

`weight_upload_units_for` now excludes host-gathered
`per_layer_token_embd.weight` (and untied `token_embd.weight` when GPU embed
gather is off), and dense fit/placement automatically falls back to
host-gathering `per_layer_token_embd.weight` (`gpu_ple = false`) when keeping
the 1.504 GiB table on device would exceed the VRAM budget.

What remains is the hardware verification on the MX550 (1.9 GiB driver budget):

- Run `gpu_seam_matches_cpu_gemma4_e2b` and
  `gpu_seam_streamed_e2b_stays_chunk_major` on MX550 with `gemma-4-E2B-it`
  Q4_K_M and confirm it starts, streams, and matches the CPU reference without
  setting `INFR_GPU_EMBED=0`.
- Measure the host-upload latency cost per token (host rows are uploaded per
  token and `gpu_ple = false` disables chained decode on E2B), and confirm on a
  card with room that `per_layer_token_embd.weight` stays on device and speed is
  unchanged.
