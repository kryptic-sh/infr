# The CPU chat rereads the whole prompt every turn

2026-12-28.

`CpuDenseChat` (`infr-llama/src/chat/cpu.rs`) has no KV cache across turns: each
turn prefills the whole rendered conversation, where the Vulkan and Metal chats
prefill only what follows the prefix their session holds. It hits every
`infr run` and `infr serve` on a machine without a usable GPU, and grows with
the conversation.

Seen with Qwen3-0.6B `Q4_K_M` on a Ryzen 5 7600 at `d303711a9`, replaying the
turns of a coding client: prompts of 13,035 to 13,425 tokens, each extending the
one before, took 387 to 557 s a turn, with `cache_read_input_tokens` 0 (one run,
other builds running beside it: no benchmark). Nothing but pings comes in that
time, longer than the 5 minutes Claude Code waits by default.

**What is there already.** `generate_dense_cpu_session` runs the CPU forward on
a kept `SeamKv`, which is how `infr bench -d` fills a depth once. `DenseSession`
and its `SlotPool` (slot choice by prefix, `kv_slots`, tenants per key) only see
a `&dyn Backend`. The weights stay bound between generations (`CpuResident`,
`SeamModel::with_cpu`).

**How.** A CPU session as `DenseSession<CpuBackend>`, opened on the first
generation and used by `CpuDenseChat` as `MetalSeamChat` uses its own, with
`reset_kv`, `max_prompt_tokens` and `ctx_len` read from it. The one-shot
`generate_cpu` stays for the reference runs, whose results must not depend on an
earlier turn.

**Size:** one slice, mostly `chat/cpu.rs`, `seam/model/cpu.rs` and tests.

**To settle, none of it a blocker:**

- Memory: a session holds a KV cache for its whole context, times the slots.
  Today it is sized to one prompt. The default context needs a bound by free
  RAM.
- The resident is lent to one generation at a time, and the session has to live
  with it, a paged model's included.
- Recurrent state is reused only by a prompt that extends it
  (`session_start.rs`), as on the GPU.
- MTP on the CPU loads its head each turn and would keep doing so at first.

**Shown by:** a second turn that reports its shared prefix as cached, and gives
the logits of a full prefill within the CPU's own bounds, on a dense, a
sliding-window and a recurrent model; one slot per key; and the time of a turn
at 13,000 tokens before and after.
