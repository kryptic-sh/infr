# gpt-oss-20b `MXFP4` MoE prefill and decode trail llama.cpp on Vulkan

2026-12-30, updated 2027-01-02.

**Tag:** vulkan · perf · **Blocked on:** nothing

`ggml-org/gpt-oss-20b-GGUF:MXFP4` on the RX 7900 XTX under RADV (`275d32cfe`,
`-r 3`), t/s:

| Shape           |    infr | llama.cpp |
| --------------- | ------: | --------: |
| `pp512@d0`      | 5,223.6 |     5,677 |
| `pp4096@d16384` | 3,385.1 |         — |
| `tg64@d0`       |   237.9 |       243 |

- **Prefill.** The expert GEMMs take 73.9% of `pp512`'s device time
  (`native_gemm_mmq_mxfp4_xp`, gate/up 48.8%, down 25.1%), on the scalar int8
  dot. The cooperative-matrix tile (`native_gemm_i8cm_mxfp4_xp`,
  `moe.coopmat_mxfp4`) is about 15% slower per dispatch, so it stays off
  ([the A/B](../kernel-tuning/moe.md#moecoopmat_mxfp4)). Next: make its staging
  cheaper (`FMT_MXFP4` unpacking and loads in `kq_stage.glsl`) and measure
  gpt-oss-20b again before a row turns it on.
- **Decode** is within 2%. `native_idm_mxfp4_sg2` is at the DRAM's bandwidth
  (about 820 GB/s); what is left is `lin_vocab_out`, the dense streamed GEMVs
  and the launch and barrier cost per token.
