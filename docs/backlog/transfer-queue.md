# A second queue for transfers, as llama.cpp has: a candidate for the streaming work

2026-11-23.

**Tag:** vulkan · streaming · pager · submit · **Kind:** candidate, not
researched past the reference

infr submits everything on one queue. llama.cpp's Vulkan backend (checkout at
`57291f2`) also creates a transfer queue: `ggml_vk_find_queue_family_index`
looks for a family with the transfer bit that has neither the compute nor the
graphics bit, falls back to any other family than the compute one, and its
copies can then go out on that queue (`async_use_transfer_queue`, on by default
only for AMD discrete, non-GCN devices when the graphics queue is avoided, else
by `GGML_VK_ASYNC_USE_TRANSFER_QUEUE`).

**Where it could matter here.** Not decode: infr's pipeline is GPU-resident and
a decode step moves almost nothing between host and device, so a transfer queue
would not touch the compute-only queue's decode cost
([`compute-queue-on-linux`](compute-queue-on-linux.md)). The candidate is
streaming (`docs/internals/disk-streaming.md`): the pager's weight uploads on a
queue of their own while a forward runs on the compute queue, where today they
share one submit stream.

**What is known.** Read with `vulkaninfo` on the Linux machine under RADV (Mesa
26.3.1): neither the RX 7900 XTX nor the Ryzen integrated GPU has a
transfer-only family. Each has a universal family (1 queue), a compute and
transfer family (4 queues), video decode, video encode, and a sparse-binding
family with no timestamp bits. So on RADV the choices are a second queue of the
compute-only family, or the universal family, which is where llama.cpp's
fallback lands there.

**Not known, needed before building anything:** whether the AMD Windows driver,
NVIDIA or Intel expose a transfer-only family (not read); whether uploads on a
second queue overlap a running forward at all on one device, or the hardware
serialises them; what the cross-queue synchronisation costs (a buffer written on
one queue and read on another needs a semaphore or a fence between the two); and
how it sits with the work bound, which times and cuts one queue's submits. The
measurement that decides it: a streamed model that does not fit, uploads on one
queue against two, tokens per second and the pager's upload time.
