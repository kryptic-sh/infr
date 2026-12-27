# The run decode is not fully checked off AMD Windows

2026-12-22.

Owed on ANV and NVIDIA: the old-against-new kernel output comparison
(`crates/infr-vulkan/tests/decode_output_dump.rs`, its doc gives the commands)
and `run_decode_of_every_byte_matches_host_exactly`.

Owed on ANV, NVIDIA, the RX 9060 XT (RADV), the Raphael iGPU of the other Linux
machine and the two cards under AMD Windows (the RX 9060 XT and the Ryzen 5 7600
iGPU), with the `Int8` rows: `gpu_seam_tolerance_bonsai_q1_0` and
`gpu_seam_tolerance_bonsai2_ptq1_0`. `Q1_0` is expected red on the RX 9060 XT
([`rdna4-q1-float-row`](rdna4-q1-float-row.md)).

Owed on the RX 7900 XTX: old against new t/s for both models, at depth too,
beside the Bonsai fork.

`PQ1_0`, `TQ1_0`, `TQ2_0` and `MXFP4` have no tolerance gate, so the comparison
is their only check of kernel outputs on other drivers.
