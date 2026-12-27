# gemma-4-E2B is refused on a 2 GB card that could stream it

2026-12-26.

`gemma-4-E2B-it` Q4_K_M does not start on the MX550 (driver budget 1.9 GiB):
"0.00 GiB allocatable", 0.29 GiB needed, refused before the load. Its
`per_layer_token_embd.weight` is one tensor of 1.504 GiB; `token_embd.weight`
adds 0.211 GiB and is needed on the device anyway, as the tied output layer.
Neither is in a streamable layer group, so streaming the layers leaves no room.

`INFR_GPU_EMBED=0` gathers the per-layer rows from host memory, but the model is
refused with the same numbers (run on the MX550 at `dcf9c56cf`, with and without
it), so a user has no workaround on the device. The cause below is read from the
code, not proven by a run.

Two parts, and neither helps alone:

- **The estimate counts a table that is not uploaded.** `weight_upload_units`
  (`seam/stream_fit.rs`) includes `per_layer_token_embd` when the on-device
  gather is off; the doc comment of `weight_arena_floor` calls that the safe
  direction. It must follow what placement actually chooses (`gpu_ple` in
  `seam/runner/setup.rs`), not the setting: an estimate that leaves out a table
  which is then uploaded lets a load start that runs out of memory. The same
  goes for `token_embd` on an untied model.
- **Placement never turns the gather off.** `gpu_ple` follows `spec.gpu_embed`
  and the dtype, not the room. When the model does not fit with the table on the
  device, it should stay in host memory without a setting, and a log line should
  say so.

The cost to measure: host rows are uploaded per token, and `gpu_ple` is what
allows chained decode on E2B, so decode loses the chain. Check with E2B on the
MX550 (it runs, and matches the CPU reference), and on a card with room (the
table stays on the device and speed is unchanged).
`gpu_seam_matches_cpu_gemma4_e2b` and `gpu_seam_streamed_e2b_stays_chunk_major`
fail on the MX550 for this reason.
