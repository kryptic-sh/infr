# `deltanet.prefill_mode = chunked_split` misses the Qwen3.5-0.8B tolerance row on the RX 7900 XTX

2026-12-06.

**Kind:** accuracy defect on a non-default DeltaNet prefill route; no shipped
configuration is affected.

**What was measured:** RX 7900 XTX (`Vulkan0`, AMD Windows),
`INFR_DEV=Vulkan0 INFR_TUNE=deltanet.prefill_mode=chunked_split cargo nextest run --release --locked -p infr-llama --test gpu_tolerance --run-ignored ignored-only -E "test(=gpu_seam_tolerance_qwen35)"`,
reference cache on (the default), two runs with identical figures. The
`gpu-float` and `gpu-float-static` configurations fail prompt 2 (180 tokens)
prefill: KL worst 2.358887e-5 at position 155 (mean 1.824208e-6) against the
1.8e-5 bound. The default `seq`, and the other non-default modes `chunked` and
`serial`, pass on the same device and tree.

**Pre-existing, newly reachable:** the old switch for this route
(`INFR_DN_CHUNK_SCAN`, `kernels.vulkan.dn_chunk_scan`) never reached the
tolerance harness. `infr_testkit::env_device_config` carries only the device,
the GPU masks, the tuning-resolution settings and `INFR_TUNE`, so a gate run
with the old variable set measured `seq`, and the route was never gated. Slice
3b of [`tunable-shape-cells-behind`](tunable-shape-cells-behind.md) made it a
tuning parameter, which `INFR_TUNE` does carry. The route itself
(`deltanet_chunked_split`: `deltanet_prep.comp`'s coopmat D/Dq contractions, the
gates pass and the chunked scan) is unchanged by that slice.

**Next:** find the accumulation the split path does differently from the CPU
reference (the coopmat prep contractions and the chunked scan's triangular solve
are the candidates; the monolithic `chunked` kernel passes), and close it. The
bound is not widened.
