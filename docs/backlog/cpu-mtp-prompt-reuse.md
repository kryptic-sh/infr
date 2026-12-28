# CPU MTP reads the whole prompt every turn

2026-12-28.

The CPU chat keeps its conversations' KV caches between turns (`CpuSession`,
`infr-llama/src/seam/model/cpu_session.rs`), but with MTP on (`INFR_MTP=1` on a
qwen35 GGUF with a head) `CpuDenseChat::generate` takes
`mtp::generate_mtp_spec_cpu_timed`, which loads the head and prefills the whole
conversation every turn. A sampled or constrained reply takes the kept slot, so
only the speculative path is left.

It would take the head and its draft state living beside the slot, and the
rollback the recurrent trunk needs (`SeamKv::mtp_snapshot_delta`) carried over a
slot's growth (`SeamKv::grow` leaves the snapshot behind). CPU MTP is the
reference for the GPU's acceptance rate more than a way to serve, so nobody may
need it.
