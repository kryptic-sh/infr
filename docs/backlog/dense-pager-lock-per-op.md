# The static forward locks the dense pager once per op

2026-12-23.

**Tag:** perf · vulkan

`execute_static` (`infr-vulkan/src/adapter/exec.rs`) calls `dense_paged()` for
every op, and that takes the dense pager's mutex only to ask whether a pager
exists. The answer could be read once per forward, if no pager can appear or go
during one (not checked). The cost is unmeasured.
