# Conversation checkpoints: no full re-read after a template rewrite

**Status:** planned (2027-01-02).

**Goal:** a model that cannot rewind its state resumes a conversation from a
saved point close to where the prompt changed, instead of reading it again from
the first token.

## What exists today

- A recurrent state (Qwen3.5 and Qwen3.6, LFM, DeepSeek V4's compressor) cannot
  go back to an earlier position. `session_start`
  (`crates/infr-llama/src/seam/runner/session_start.rs`) reuses it only if the
  new prompt extends the cached tokens, resumes from one snapshot if that
  applies, and otherwise starts at 0.
- There is one snapshot per slot, taken at the last request's prefill boundary,
  and only if decode can chain (`snapshot_at_boundary` in `decode/chain.rs`).
- A sliding-window ring (Gemma, gpt-oss) keeps its window and about one chunk
  more, so a deeper rewind also starts at 0 (`SwaRing::keeps`).
- **Chat templates force such rewinds.** Qwen3.5's writes the thinking of
  assistant turns only after the last user question
  (`crates/infr-chat/tests/fixtures/qwen35_chat_template.jinja`,
  `last_query_index`). When the next user message arrives, the turns of the
  question before it lose theirs, and the prompt changes before the snapshot.
- `docs/server.md` says dropped reasoning "is then read again from there". For
  these models it is read again from 0.
- llama.cpp keeps up to 32 context checkpoints per slot by default
  (`n_ctx_checkpoints`).

## What it can bring

Qwen3.6-35B-A3B on the RX 7900 XTX reads 32k at 3,865.9 t/s since its paging fix
([`qwen36-deep-prefill-xtx`](../backlog/qwen36-deep-prefill-xtx.md)): about 8.5
s before the first token of an answer, at every new user message with a thinking
history, and longer on every slower card. With a checkpoint in the right place,
only the last turns are read. This answers item 3 of
[`long-context-priority`](../backlog/long-context-priority.md) for these models.

## Slices

1. **C0: measure and pin it down.** A test per template (Qwen3.5, Qwen3.6,
   gpt-oss, Gemma 3, LFM3) that renders a tool session over two user messages
   and reports the tokens reused. Time to first token of the second message with
   Qwen3.5-4B on the RX 9060 XT and Qwen3.6-35B-A3B on the RX 7900 XTX. Look at
   the real files' templates: some offer `preserve_thinking`, which may avoid
   the rewind without new code. Correct `docs/server.md`.
2. **C1: several snapshots per slot** (RX 9060 XT) for recurrent models, in
   device memory, counted by the context fit (`kv_bytes_estimate_fmt`). One goes
   before the last user message, where a template may rewrite what follows.
   Prefill is cut at that position. Qwen3.5-0.8B's state is 20,201,472 bytes
   (`docs/models/qwen35.md`).
3. **C2: the paths that take none today** (RX 9060 XT): grammar and
   log-probability replies, the per-token decode, and the MTP path, whose failed
   snapshot still fails the request (`?`) where the decode loop degrades: one
   warning, no snapshot on that slot, and the next mid-chain turn re-prefills
   from zero. The fit counts the snapshot, so an auto-sized context leaves room
   for it; the refuse rung does not, since the decode loop survives its refusal,
   so an explicit `--ctx` that fills the device can still have it refused.
4. **C3: rings** (Gemma 3 on the Xe1, gpt-oss on the RX 7900 XTX). Save the
   window's rows with the checkpoint, so that Gemma and gpt-oss can resume too.
5. **C4: more checkpoints in host memory,** with a byte budget and the oldest
   dropped first (RX 7900 XTX). They belong to a slot and its tenant and are
   dropped when the slot changes tenant, as `ParallelSeam::checkout` clears the
   slot itself, with a test for two tenants that send equal prompts.
   [kv-disk-store](kv-disk-store.md) S8 and S9 need the same capture for the
   disk: build it once, here, and let the store use it.

## Accuracy

A resumed prefill may be cut into other chunks than a full one, so it is held to
the tolerance gate, not to equal bits. Each slice compares a resumed
conversation with the same one read from 0, on the CPU and on one device.

## Risks

- Snapshots take memory from the context. C1 caps their number and reports it.
- A stale snapshot gives wrong text without an error. Its token prefix is stored
  and compared, and a test plants a snapshot of another conversation.
