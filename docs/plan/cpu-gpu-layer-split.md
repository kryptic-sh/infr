# Dense models over VRAM: some layers on the CPU

**Status:** planned (2027-01-02).

**Goal:** a dense model that does not fit into VRAM decodes faster than by
streaming its weights, by running the layers that do not fit on the CPU, where
they already are.

## What exists today

- Such a model streams: every decode token copies the missing layers over PCIe
  (`docs/internals/disk-streaming.md` §1.3). Prefill spreads that cost over a
  whole chunk and is fine.
- The same section gives Qwen3-14B `Q8_0` with about 7 GB missing 3.1 t/s
  streamed and 4.4 t/s on the CPU alone, in July (`9bfd76df`) and without naming
  the device.
- No mode runs some layers on the CPU and the rest on the GPU. `multi.pipeline`
  splits layers between Vulkan devices only.
  [Asymmetric expert parallel](../setup.md#dgpu--igpu-moe-offload-asymmetric-expert-parallel)
  runs MoE experts on a second GPU and names the CPU as an alternative.
- llama.cpp does this with `-ngl`.

## What it can bring

From those figures: 45% of the layers on the CPU take 0.45 / 4.4 = 0.10 s a
token, plus the GPU's part, so up to about 9 t/s against 3.1. July's figures are
old, and the CPU backend has become faster since, so this needs measuring first.

## Slices

1. **L0: measure.** `tg128` at 0 and 4k with two dense models per card, one
   whose weights exceed the VRAM by about a fifth and one by about half: infr
   streamed, infr on the CPU, llama.cpp at its best `-ngl`. RX 9060 XT (16 GB)
   with the Ryzen 5 7600: Qwen3.8-27B in files near 20 GB and 25 GB (its
   `Q4_K_M`, 18 GB, barely overflows). MX550 (2 GB) with the i7-1355U: Qwen3-4B
   `Q4_K_M` (about 2.5 GB) and its `Q6_K`. Add a smaller overflow where the CPU
   wins at a fifth: the share from which streaming beats the CPU, with its
   device and recorded on that device's page, replaces the unnamed device's
   "around a quarter of the model" in `docs/internals/disk-streaming.md` §1.3.
   **Stop here** if llama.cpp's split is less than 1.3 times infr's streaming on
   both.
2. **L1: two spans in one forward** (RX 9060 XT). The GPU runs the first layers,
   the hidden state crosses once, the CPU runs the rest and the head runs where
   it is cheaper. Layer spans exist for streamed prefill. KV of the CPU's layers
   lives in host memory.
3. **L2: placement** (RX 9060 XT, MX550). Choose resident, split or streamed
   from the memory left and a measured rate, with a key to force one.
4. **L3: prefill stays on the GPU** with streamed weights (RX 9060 XT), and the
   KV of the CPU's layers is copied back once per chunk, if L1 shows that CPU
   prefill costs more than that.
5. **L4: `serve` with several slots, and the model manager's budgets.**

MoE experts on the CPU are left out: `docs/internals/disk-streaming.md` §3.8
shows infr level with llama.cpp at the same share in VRAM.

## Accuracy

Both halves are already held to the tolerance gate. A split run gets a case of
its own at two split points, against the CPU reference.

## Risks

- CPU work competes with the host threads that feed the GPU.
- On laptops both share one power limit, so the split can slow the GPU's half.
