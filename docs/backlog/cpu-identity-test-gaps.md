# CPU bit-identity: what no test would catch

2026-11-17.

- **`mul_add_exact`:** double rounding is tested only by the constructed cases.
- **`powf` is not proven correctly rounded** (math.md, "What it guarantees");
  needs a worst-case search over RoPE's pairs.
- **Never run through a model on the new math:** the final-logit softcap, MTP's
  `ArgmaxProb`, `MoeSharedExpertAdd`, diffusion with self-conditioning. The ops
  themselves are in `op_hashes.rs`.
