# Pre-tokenizers infr does not have

2026-11-11.

A `tokenizer.ggml.pre` without a row in `BPE_PRE_TYPES` gets the GPT-2 regex and
a warning, where llama.cpp has a regex for it. Compared with llama.cpp
`89a6a470`, by reading:

- **One table row each**, since the split is `\p{N}` followed by the GPT-2
  regex: `starcoder`, `refact`, `command-r`, `smollm`, `codeshell`, `exaone`,
  `minerva-7b`, `mellum2`.
- **A regex of their own:** `minicpm5`, `youtu`, `falcon`, `flint`, `spark2_5`,
  `jais-2`, `superbpe`, `bailingmoe`, `bailingmoe2`, `llada-moe`, `seed-coder`,
  `grok-2`, `afmoe`, `laguna`, `exaone-moe`, `chameleon`, `tiny_aya`,
  `cohere2moe`, `raon`, `viking`, `poro-chat`, `bloom`, `gpt3-finnish`,
  `k2-horizon`, `ufakzeka`, `soprano`, `zonos3`, the two
  `granite-embed-multi-*`, `sarvam-moe`, `domyn-small`, `mmbert`, `default`.
  Some may match a regex infr has; compare before adding.
- `nemotron-3.5-embed` has Tekken's regex but also strips a ZWNJ after `[` and
  `<` first, which infr cannot do yet.

Add one when a supported family uses it. Also open:

- `gemma4`: llama.cpp splits at newline runs and has a whole-token case. infr
  has neither; the fixture matches without them.
- **`minimax-m2` EOG markers** were added and checked against upstream
  (`4056fe37e`, `minimax_m2_eog_markers_stop_without_matching_turn_headers`);
  still open: `minimax-m3` and real GGUF verification.

- mmbert's `<mask>` strip rule: port it with the pre-type.
