# The recipe for a MoE port lacks the test that catches a wrong router

2026-11-14.

`gpu_seam_matches_cpu_ernie4_5_moe` compares Vulkan with the CPU in the loose
form. With a router that ignored its bias it still passed (cosine 0.9976 against
0.9986 with the fix). `gpu_seam_matches_cpu_ernie4_5_moe_tokens`, on a prompt
with measured leads, failed. `docs/models/adding-an-architecture.md`, step 3,
names only the loose form. Add the token test, and the tolerance gate's routing
comparison, to it.
