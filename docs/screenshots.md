# Screenshots

Terminal captures of `infr` running on Vulkan (RX 7900 XTX, Mesa RADV).

## Harness launch (`infr launch`)

```bash
infr launch hrdr unsloth/Qwen3.5-4B-MTP-GGUF:Q4_K_M --no-think
```

![hrdr running on a local model served by infr launch](images/launch-hrdr.png)

`infr launch` starts an embedded server on an ephemeral loopback port, points
`hrdr` at it, and mutes `infr` tracing while the harness owns the terminal.

## Model downloads (`infr pull`)

```bash
infr pull HuggingFaceTB/SmolLM2-135M-Instruct
```

![infr pull downloading a model directory with progress bars](images/pull.png)

Completed files print `✓` status lines while active transfers render a `█▓░`
progress bar with transfer rate and ETA, followed by SHA-256 verification.

## Interactive chat (`infr run`)

```bash
infr run unsloth/Qwen3-8B-GGUF:Q4_K_M --no-think
```

![Interactive multi-turn chat in infr run](images/chat.png)

Running `infr run` without a one-shot message opens a persistent-KV interactive
chat loop showing per-turn prefill and decode speeds.
