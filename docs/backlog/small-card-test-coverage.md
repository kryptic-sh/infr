# What the GPU tests skip on a 2 GB card

2026-11-30.

**Kind:** coverage gap. The MX550 is a candidate for the shadow gate's switch: a
case its gate skips leaves the test green and is named on a `NOT SCORED: ` line
(`docs/testing/gpu-tolerance.md`, "Running it"). A full sweep of both candidate
cards is due, and prunes this list of the gate's cases not scored there:

- `lfm3-q4`: fits, having opened and run; the run was stopped inside it, so no
  verdict yet.
- `lfm3-f16`: not reached. Expected to be skipped for lack of room, unconfirmed.
- `exl3_qwen3`: passed its rows; the emulated verdict is owed, the emulation
  having refused every prompt before its fix.
- `ernie-21b-moe` (in the MoE decode switch check, which then scores
  `qwen3-0.6b` neither) and `qwen3-30b-moe` (the precision router check): not
  downloaded, and neither can fit on the 2 GB card.
- Deep, as last recorded 2026-12-14: `gpu_deep_tolerance_qwen3` skipped
  (`docs/testing/gpu-tolerance.md`, "At depth"). The other deep passes recorded
  then were judged by the rows: neither candidate card has a deep emulated sweep
  ([`shadow-gate-switch-over`](shadow-gate-switch-over.md)).

The list and figures that follow are of 2026-11-30, and the list needs a
re-check, its Qwen3-1.7B tests included: the gate's `lfm3-q4` case has since
opened and run there. On the MX550 the tests that need Qwen3-1.7B or LFM3-1.7B
resident skipped on `placement_room::resident_floor` (the weights, the upload
staging, `POST_KV_DEVICE_RESERVE` and `RESIDENT_LOAD_ALLOWANCE`, beside the
run's own backend; both models needed 1.64 GB there, against an `alloc_room` of
1.36 GB read on a probe backend beside `cpu_backend`'s reader and 1.55 GB on one
opened alone; see the reconciliation below):
`gpu_seam_dense_stream_matches_resident_and_cpu`,
`gpu_seam_dense_stream_host_tier_matches_resident`,
`gpu_seam_dense_stream_prefill_matches_resident`,
`gpu_seam_dense_stream_prefill_layer_major_matches_chunk_major`, the Qwen3-1.7B
half of `gpu_seam_dense_stream_holding_every_block_replays`,
`gpu_seam_lfm3_decode_replays_from_one_recording` and
`gpu_seam_resident_upload_releases_mapped_pages`. Their streamed legs are the
case a small card exists for, and they skip with the resident leg they compare
with. A streamed leg is held to the CPU reference instead
(`gpu_seam_dense_stream_matches_resident_and_cpu` already compares with both),
priced by `paged_run_need`; **built 2026-12-12** for the four dense-stream tests
(`..._matches_resident_and_cpu`, `..._host_tier_matches_resident`,
`..._prefill_matches_resident`, `..._prefill_layer_major_matches_chunk_major`):
where the resident leg does not fit, the streamed leg runs and is held to the
CPU reference (`cpu_ids_of`), and the resident comparison is unchanged wherever
it runs. On `Vulkan1` all four pass that way (the fallback assert was shown red
by perturbing the oracle); on `Vulkan0` they run the resident comparison
unchanged. A 200 MiB cache leg of Qwen3-1.7B fits the MX550, measured 2026-12-12
with
`INFR_DEV=Vulkan1 infr bench unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -r 1 --set paging.cache=200m --json`:
168 weight blocks across 6 pools, 38 slots cached (0.20 GiB arena plus 0.27 GiB
host ring, budget 0.21 GiB), ctx 528, `pp512` at 906.06 t/s. Still open:
`gpu_seam_dense_stream_holding_every_block_replays`'s Qwen leg skips on the
MX550 because `paged_run_need` charges the upload ring as VRAM (1.91 GB priced)
while the dense stream places it in host memory there, so the run would place
about 1.27 GB against 1.36-1.55 GB free; pricing the ring through
`pager_ring_vram_bytes` would likely let the leg run, but that helper is shared
with five other tests, so measure first. ERNIE-4.5-0.3B F16 (not cached), the
LFM3 tests and `gpu_seam_resident_upload_releases_mapped_pages` are untouched.
Two test-side nits the review left for a follow-up: the four repeated
`STREAM_CACHE` 200 MiB declarations in `cpu_backend/dense_stream.rs` want one
module-level const, and each fallback test takes two `settled`-backed room
readings where one `VramRoom::now()` would price both. In `max_vram_tests` every
test at `SPILL_ROOM` skips there (the card has under 1880 MiB free with the
reader open), as do the spilled-logits test (Qwen3-0.6B's trained window does
not fit resident) and, where their room is past what is free, the two
streamed-spill tests. The clamped-context sweeps (`clamped_sweeps`) run rooms up
to 2600 and 3200 MiB, past what the card has free, and are not held to
`device_holds`: a room past it runs at the card's own room. Not changed, since
they pass there.

The allowance is stated, not derived. What it was held against, on the MX550 on
2026-11-30, from two runs (not one reading): a backend opened alone read an
`alloc_room` of 1.55 GB, and a resident Qwen3-1.7B Q4_K_M run (1.107 GB file,
0.134 GB staging) read 0.16 GiB (0.17 GB) allocatable after its weights, so
about 0.14 GB of the load is neither the file's bytes nor the staging: slightly
more than `RESIDENT_LOAD_ALLOWANCE`. A model whose floor fits by less than that
can still be refused after its weights, as a failure, not a skip.

How the room figures reconcile. The driver reports a device-local heap of 2.24
GiB on the MX550 (the guard's refusal: "1.99 GiB budget (2.24 GiB device-local
minus 256 MiB headroom)"), not 2 GiB. With idle use at 352 MiB, one backend open
puts use at about 557 MiB, and `available` read on the reader was 1736 MiB (the
`device_holds` skip lines). `alloc_room` is `available` less the guard's
`GUARD_HEADROOM` (256 MiB) on the backend it is read on: on a probe opened
alone, 2.24 GiB less 352 MiB idle, about 205 MiB for the probe itself and 256
MiB is about 1481 MiB (1.55 GB, as read); on a probe beside the reader, a
further 205 MiB less, about 1276 MiB (1.34 GB against the 1.36 GB read, so the
second backend cost a little under 205 MiB there).
