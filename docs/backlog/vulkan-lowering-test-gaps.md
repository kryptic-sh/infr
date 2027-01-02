# What the Vulkan lowering fixes left untested

2026-11-12.

The prefill over-read of the dequantised KV scratch, both MoE placeholder
buffers, the pager claiming blocks from a discarded segment, and the two
error-path leaks are fixed. What is left is all test coverage:

- **The over-read test only bites in a debug build.**
  `attention_q8_kv_prefill_off_tile_matches_host` fails before the fix because
  of the `debug_assert!`s in `Recorder::attention_prefill_flash` /
  `attention_prefill_nonfa`. In release the old read is out of bounds with
  undefined contents; on RADV it returned zeros and the test stayed green. It
  also needs the f16 cooperative-matrix tier, so it skips on the iGPU.
- **"Destroyed while bound" has no test.** The validation layer reported no
  error for the old `hash_buf` even before the fix, presumably because the
  binding goes through push descriptors. A test needs a recorder hook that
  checks every bound buffer outlives the recording. The arena-growth assertion
  in `moe_ffn_graph_matches_host` covers the leak half, and not the replay-tape
  path.
- **Failed submits and failed `end_command_buffer` are fixed by reading only.**
  `submit_nowait` / `submit_wait` undo a recording's staged placements when its
  submit fails, and `Recorder::end_segment` / `discard` free their command
  buffer and pools on an error. Nothing in the repo can make a submit, an
  `end_command_buffer` or a memory bind fail, so none of these, nor the
  `make_buf_ex` bind-failure cleanup, has a test. The same holds for the op
  errors that leave `execute_static`'s walk (`StaticLowering::record_op`)
  through `abort_segment`: only the `lower_op` route has been seen, under the
  validation layer (`mla_oversized_dims_are_refused`). The `resolve`s of the
  paged MoE gate and of a streamed weight, `execute_paged_moe` and
  `stage_dense_linear` fail only on a broken binding or a paging I/O error,
  which no test makes. The `record_decode_replay` leak does:
  `tests/replay_error_teardown.rs` makes the recording fail and reads the
  validation layer's log, and skips visibly without the layer.
- **The pager's staged-placement journal assumes one recording at a time per
  backend.** Under `serve --parallel N` that holds: every GPU step in
  `generate_dense_backend`, each prefill chunk included, takes the `StepGate`
  (read, not run). The diffusion-gemma denoise, MTP verify and the `mtp/`
  forwards execute without it; the parallel server cannot reach them today, and
  wiring any of them in would break the assumption.
- The dense-streaming `forget_unsubmitted` and the host-read-failure ordering
  have no direct test.
