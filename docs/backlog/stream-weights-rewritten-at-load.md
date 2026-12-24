# Stream weights that are rewritten at load

2026-11-13.

Two rewrites make a weight differ from its bytes in the file, so it cannot be
read again and stays resident: qwen2's NEOX q/k row permute (`permute_qk_neox`)
and BitNet's `I2S` to f16. Options: apply the rewrite per block on the read path
(a `BlockIo` wrapper; kernels untouched; the plan's default), or move the
permute into the kernels' indexing. Check: tokens equal to resident under a
budget that evicts.
