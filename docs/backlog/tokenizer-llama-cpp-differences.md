# Tokenizer differences from llama.cpp

2026-12-30.

Tokenization moved to `tknz`, which covers all 15 `llama.cpp` vocab fixtures
(including `falcon`, `refact`, `starcoder`, and `bert-bge`) and the mapped GGUF
pre-tokenizers. Remaining gaps against llama.cpp:

- `nemotron-3.5-embed`: uses Tekken's regex in `tknz`, but llama.cpp also strips
  a ZWNJ after `[` and `<` first.
- `gemma4`: llama.cpp splits at newline runs and has a whole-token case; the
  fixture matches without them.
- **`minimax-m2` EOG markers** were added and checked against upstream
  (`4056fe37e`, `minimax_m2_eog_markers_stop_without_matching_turn_headers`);
  still open: `minimax-m3` and real GGUF verification.
- `mmbert`'s `<mask>` strip rule: port it with the pre-type.
