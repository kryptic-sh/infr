# What a read of `infr-gguf` left open

2026-12-30.

**Tag:** loader · perf · **Blocked on:** nothing

## GGUF tensor lookup is O(n) per call (CR-N2, perf half)

Re-read 2026-11-12 and declined as it stands: each lookup scans the tensor
names, so a load costs about n² name comparisons — around 10⁶ at n ≈ 10³,
milliseconds against seconds of load. Four more `tensors().iter().find` scans in
infr-llama mean indexing `resolve` alone would not remove the cost. Worth doing
only after measuring total name-lookup time on a model with about 2000 tensors.
