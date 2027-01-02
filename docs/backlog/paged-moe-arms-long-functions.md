# Cut the two long functions of the paged MoE arms at their steps

2027-01-02.

**Kind:** refactor, no change in behaviour

`paged_batched_ffn` (`crates/infr-vulkan/src/adapter/paged_moe/batched.rs`,
about 730 lines) and `paged_small_m_ffn` (`paged_moe/small_m.rs`, about 744
lines) moved whole when the file was split. `AGENTS.md` asks for the cut
afterwards, in a commit of its own per function.

**What it takes:** read each function for steps with few inputs and one result
(the scratch buffers, the gate/up input and its GEMMs or GEMVs, the activation,
the down pass, the write-back) and cut there. The proof is the one `AGENTS.md`
gives for a cut: the reviewer puts the pieces back and compares them with the
old function. Then the paged MoE tests on a GPU.

**Order:** [paged-moe-staging](../plan/paged-moe-staging.md) changes the same
code, so the cut goes before the first of its slices that touches these arms.
