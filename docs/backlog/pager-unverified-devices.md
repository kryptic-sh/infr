# The slot-indexed pager was only run on the RX 7900 XTX

2026-11-13.

Run the Vulkan pager parity tests and the paged MoE seam tests on an integrated
GPU too. `gpu_seam_paged_moe_matches_scout_oracle` skips without a Llama 4 Scout
file, so it has not checked the new pager, and the 18 GB end-to-end
configuration was not rerun.
