# Vulkan findings confirmed by reading and not fixed

2026-11-12.

Confirmed by reading and left:

- **`sample_topk` tie-break: the decode A/B is still owed.** The tie-break
  shipped in `83e5dac3`, but the owner's condition (tg128 before and after on
  one device, a measurable slowdown goes back to the owner) has no recorded run.
- **UMA budget drift.** On a unified-memory device without
  `VK_EXT_memory_budget`, spilled bytes are never added to `device_used` while
  the total counts every heap (`budget_snapshot`). Both GPUs here expose the
  extension, so no test can fail here.
- **The replay guard is silent.** A replay whose bound buffers differ from the
  recording now drops the tape and records again (`execute`) or declines
  (`execute_chain`). No path in the tree rebinds a replay-eligible plan, but a
  caller that alternated a binding would re-record every token with no log line;
  a one-time debug message would make that visible. A non-`VkBuffer` wrapper
  (multi-GPU) is identified by object address, so a freed address being reused
  can hide a rebinding.
- **The Q3_K decoders read one word past an odd last block** in source, into the
  unused `.w` lane. Not observable: a 610304-row tensor exactly filling its
  arena block ran under GPU-assisted validation with no report, the dead load
  being removed by the compiler. Left as is.
- **`cmd_pool`'s Mutex serialises nothing**; only its comments were corrected.
  The pool's external synchronisation relies on one thread driving a backend at
  a time (`StepGate` under `serve --parallel`). The same holds for the queue in
  `tp_sem.rs` and `upload_staged_ring`: they submit on the raw handle, without
  the lock `submit_queue` takes. Recordings have their own pools and take that
  lock (`lease.rs`); moving these submits onto leases closes both.

Not verified, because no device here can show it:

- `store_q8` / `store_q8_dyn` now pin a 32-wide subgroup. Both RADV devices
  already have a minimum of 32, so no test fails without the pin; it needs a
  device whose default subgroup is narrower (Intel ANV at SIMD16).
- A device missing `shaderInt8` or `computeFullSubgroups` is refused at backend
  creation with the feature named, after the subgroup check. The check itself
  has a unit test; the call site has never run against a device that lacks
  either.
- An `Activations` or `KvCache` buffer larger than `maxStorageBufferRange` is
  refused at creation, since both are bound whole. On RADV no buffer can be
  created that large. On a driver with a lower limit, an over-size KV cache
  fails model load with a clear error and an over-size activation scratch fails
  mid-generation, and nothing in the fit ladder reads the limit. Binding the
  inert KV descriptor with an explicit capped range would remove the KV half.
- The `mmv_mrow_tall_head` and `mmq_scratch_rows` tests can only fail through
  GPU-assisted validation: the over-read changes no output. Without the Khronos
  validation layer they check the numeric result only and print a warning saying
  so. They are `#[ignore]`, so CI never runs them.

Worth measuring in a quiet window: decode on a 262144-token head with a narrow
embedding (padding workgroups now exit at once, so it should be faster), and the
KV-store kernel on RADV after the subgroup pin.
