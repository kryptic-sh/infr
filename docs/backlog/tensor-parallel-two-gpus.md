# Tensor parallel has never been shown to run on two GPUs

2026-08-01.

`TensorParallelBackend` needs two GPUs, so CI cannot run it. An ignored test
exists, `tensor_parallel_matches_single_device`
(`crates/infr-llama/tests/cpu_backend/multi_gpu.rs`), and returns early with
fewer than two devices. A pass is on record for the Windows box (2026-11-13),
but not whether the test executed or returned early.

To do: run it on a machine with two GPUs, such as the RX 7900 XTX and the
Raphael iGPU, and check in the output that it did not skip.

It does not reach the KV checkpoints, where the one known bug was (allocated at
`full/W²`, copied at `full/W`). MTP (`mtp_enabled() == true`) and `SpecChat`
recurrent rollback use them. Their byte counts have unit tests; the multi-GPU
path itself has never run.
