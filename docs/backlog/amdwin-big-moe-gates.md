# ERNIE-21B and Qwen3-30B are not gated on RDNA4 under AMD Windows

2026-12-26.

**Tag:** vulkan · accuracy · amd · moe

The tolerance gates that load ERNIE-4.5-21B-A3B-PT Q4_K_M and Qwen3-30B-A3B
Q4_K_M have not run on `25e1b4a2e` or later on the RX 9060 XT under Windows: the
models are not on that machine, and its disk holds one of them at a time.

**To do**, on the tree to be released, ERNIE first, since its int8 and MoE
routes are covered least elsewhere: check the file size against the free space
(30 GB stays free), pull one model, compare its sha256 with the blob's name, run
the gates that name it with `INFR_TEST_REQUIRE_MODELS=all`, delete it, then do
the other.
