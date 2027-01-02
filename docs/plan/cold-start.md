# From process start to the first token

**Status:** planned (2027-01-02). Measurement first; the rest depends on it.

**Goal:** know where the time goes from starting `infr` to the first token, and
remove what is avoidable.

## What exists today

No measurement covers it. What the code shows:

- **Order:** parse the file, build the tokenizer, upload the weights, warm up,
  each after the other. `infr serve` builds the tokenizer twice
  (`SeamModel::load_with`, `OaiRenderer::open_with_tokenizer`).
- **Reading:** on a cold page cache the weights are read by page faults during
  the copy to the card. `map_file` (`crates/infr-gguf/src/file.rs`) asks for
  read-ahead once with `WillNeed`, on Unix only; how much the kernel then reads
  ahead was not checked.
- **Kernels:** each is compiled at its first use, one at a time (`kernel_inner`
  in `crates/infr-vulkan/src/cached_kernels.rs`). The warm-up is a very short
  prompt, so those a long prompt needs are compiled during the first real
  request.
- **Longer shapes have met this twice** (2027-01-02, both by reading): the
  warm-up of an embedding model covers only a one-row batch, and
  DiffusionGemma's bench built the kernels of a reply's second block inside the
  timed run.
- After an upgrade that changed any shader, the kernel cache starts empty
  ([`pipeline-cache-per-shader`](../backlog/pipeline-cache-per-shader.md)).

[serve-model-manager](serve-model-manager.md) T0 times reloads inside a running
server, not this.

## Slices

1. **T0: measure.** Phase times from start to first token, as an option of
   `infr bench`, in four states: weights in the page cache or not, kernel cache
   full or empty. Prompts of 16 and 2,048 tokens, against llama.cpp. Cards: RX
   7900 XTX (Qwen3-8B), Xe1 (Qwen3-1.7B), MX550 (Qwen3-0.6B). Only phases above
   10% of the total get a slice below.
2. **T1: read ahead of the upload,** in order, on a thread of its own (RX 7900
   XTX).
3. **T2: compile during the upload** (all three cards), several kernels at once,
   from a list of the kernels this model used last time on this device. A wrong
   list costs only time.
   - For `infr run`, `infr serve` and `infr bench` alike (owner, 2027-01-02).
   - The first start of a model on a device has no list. Get one by choosing the
     kernels for the usual shapes without running them: one decode step and
     prompts of 2, 8, 32, 128 and 512 rows, and one full chunk.
   - `infr bench` waits for the builds before it times anything. `infr run` and
     `infr serve` may answer while the rarer ones are still being built.
4. **T3: a warm-up that covers a long prompt,** or none, if T2 covers it.
5. **T4: one parsed file and one tokenizer** per process.

## Accuracy

Nothing here changes what is computed. T2 must build exactly the kernels the
first request asks for: a counter shows how many were built on demand after it.

## Risks

- Servers run for days, so this mostly helps `infr run`, restarts and the model
  manager's reloads. T0 may end the plan.
- Compiling beside the upload raises the peak of host memory.
