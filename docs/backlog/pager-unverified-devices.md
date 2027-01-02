# The expert pager: tests not run on an integrated GPU, or on Llama 4 Scout

2026-11-13, cut down 2027-01-02.

The pager has run on the Raphael integrated GPU (the fill tests, and the
recorded runs of [`disk-streaming.md`](../internals/disk-streaming.md), section
1.5) and on the RX 9060 XT (Qwen3-30B-A3B, every expert layer paged). Open:

- **On an integrated GPU:** the Vulkan pager parity tests (`moe_tier_parity`,
  `pager_gemv_parity`, `pager_gemv_multi_parity`, `pager_mmq_parity`) and the
  seam tests `gpu_seam_paged_moe_matches_resident_and_cpu` and
  `gpu_seam_paged_moe_host_tier_matches_resident`.
- **Llama 4 Scout:** `gpu_seam_paged_moe_matches_scout_oracle` skips without the
  file, so it has never checked this pager.
- **The 18 GB end-to-end configuration** was not run again.
