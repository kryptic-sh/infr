# Tie the buffers a recording names to its submission

2026-12-26. **Decided after v0.11.0** (the orchestrating session).

The `Recorder`'s methods (`crates/infr-vulkan/src/recorder/`) take their buffers
as `&dyn Buffer`, borrowed for the call. A recording keeps its own command
buffer, descriptor sets and scratch until its work has been waited for
(`lease.rs`, `RecordedCmd`, `PendingSegment`); the buffers it names are the
caller's to hold until then, and nothing enforces that.

**The proposal:** the recording takes a counted handle of each buffer it names,
passed on to `RecordedCmd` and `PendingSegment`, and a typed buffer address
carries one too. A `Recorder<'a>` lifetime is the alternative; it changes every
caller that keeps a recording beside its buffers, the decode replay first.

**What reading the code at `7b62fa79` showed** (nothing was built or measured):

- No place was found where a handle would keep memory that is needed at once. A
  decode's replay is dropped before the next prompt's prefill allocates (`drive`
  in `seam/runner/decode.rs`), before it is recorded again, and a forward's
  segments go in `ForwardSegments::finish`, before its scratch.
- Buffers dropped before a plan that may name them are locals of one function
  (`dispatch` in `seam/runner/prefill.rs`, `run_step` in `decode/step.rs`,
  `forward_draft` in `mtp/session.rs`): held until it returns.
- No reference cycle, as long as `VulkanShared` stores no such handle.
- No single place sees every buffer. Device addresses passed as `u64` to the
  `*_at` functions, `dispatch_indirect`, and command buffers made outside the
  `Recorder` (one-shots, staging, `tp_sem.rs`) bypass the binding helpers.

**Missing before a decision:**

- the activation arena, which is newer than that reading: how it releases
  memory, and its locks;
- model unload in the server, and tests that keep a plan past its buffers;
- the host cost of a handle per bind: `INFR_PROF_STAGES=1`, before and after, on
  an MoE prefill, a dense pp512 at 16k and a decode whose replay is rebuilt.

[`recorder-arg-structs`](recorder-arg-structs.md) changes the same call sites.
