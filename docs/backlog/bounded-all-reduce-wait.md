# Measure the host publish-fence wait in the tensor-parallel all-reduce

2026-11-12.

`AllReduce` (`tp_allreduce.rs`) waits for each rank's publish fence on the host
in slices before submitting gathers, so no cross-device wait is ever pending,
poisons the world on failure or timeout with an error naming the lost rank, and
is tested via `AllReduce::reduce_p2p_with` under a simulated `DEVICE_LOST` and
timeout hook.

To do: measure the latency cost of the host publish-fence round trip per
all-reduce on a multi-GPU machine. If it is worth removing, order the ranks with
the opaque-fd timeline semaphores in `tp_sem.rs` instead, keeping the bound and
the poisoning. Nothing calls those primitives today and
`AllReduceMode::P2pSemaphore` is never selected, so if the wait is cheap they
are dead code to delete.
