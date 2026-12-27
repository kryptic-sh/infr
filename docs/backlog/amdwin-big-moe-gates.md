# ERNIE-21B and Qwen3-30B are not gated on RDNA4 under AMD Windows

2026-12-26.

**Tag:** vulkan · accuracy · amd · moe

On the RX 9060 XT under Windows, ERNIE-4.5-21B-A3B-PT Q4_K_M's six runner tests
(`cpu_backend`, `ernie::`) passed on the build that landed as `1713e80d6`; they
have not been rerun with the speed fix `11c083cd8`. Its gate that compares two
runs bit for bit fails for a known reason
([`ernie-moe-float-bits`](ernie-moe-float-bits.md)). The gates that load
Qwen3-30B-A3B Q4_K_M have not run: the model is not on that machine, and its
disk holds one of the two at a time.

**To do**, ERNIE first, since its int8 and MoE routes are covered least
elsewhere: run the rest of the gates that name it with
`INFR_TEST_REQUIRE_MODELS=all`. Then delete ERNIE-21B before pulling Qwen3-30B:
check the file size against the free space (30 GB stays free), pull it, compare
its sha256 with the blob's name, and run its gates.
