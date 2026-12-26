# Qwen3-0.6B Q2_K's exact-match test sits on near ties

2026-12-26.

Waiting on the owner: how the test should compare.
`gpu_seam_matches_cpu_qwen3_q2k` (16 greedy tokens, "What is the capital of
France? Answer briefly.") must equal `CpuBackend::reference` token for token. At
`c04bf9276` it fails on the Xe1 (Mesa 26.3.1) and on the MX550 (620.85.02), with
the same text on both. Its IQ4_XS twin, `gpu_seam_matches_cpu_qwen3_iq4xs`,
passes on both.

The reference's own lead over its second choice is small at several of the 16
tokens: 0.079, 0.166, 0.184 and 0.415 nats at the closest. The test leaves the
reference at the 0.184 one.

Measured beside it, the same prompt through `infr serve` with `logprobs`, up to
the first token that differs:

| Run                                  | Largest shift of a top-2 score | Leaves the reference |
| ------------------------------------ | ------------------------------ | -------------------- |
| Xe1, default                         | 0.527 nats                     | at the 0.415 token   |
| MX550, default                       | 0.345 nats                     | at the 0.415 token   |
| MX550, `kernels.vulkan.i8_dot=false` | 0.012 nats                     | no                   |

So the float route matches, and the default int8 route moves scores by more than
these leads. No kernel was compared op by op, and why the server and the test
part at different tokens was not looked into. The test's doc comment (a float
GEMV that matches token for token) no longer describes the default. IQ4_XS
passes with little room: smallest lead 0.184 nats, largest shift 0.255 (Xe1) and
0.174 (MX550).

- **(a)** Move Q2_K (and IQ4_XS) to the tolerance harness: a
  `gpu_seam_tolerance_*` case with bounds by its rule, then retire the exact
  test. It needs measurements on every card, and scores far more than 16 tokens.
- **(b)** Keep the exact test on a prompt whose leads are all well above the
  int8 shift. Cheap, but a Q2_K model this small may have no such prompt.
- **(c)** Pin the exact test to the float route. It then checks the float
  kernels only, and int8 needs (a) anyway.

Recommendation (not an answer): (a).
