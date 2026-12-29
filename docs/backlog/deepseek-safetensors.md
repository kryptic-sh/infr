# Load DeepSeek's own safetensors directories

2026-12-24.

**Tag:** deepseek · formats · **Kind:** new model support, so last in the order

infr loads a Hugging Face safetensors directory for `qwen2`, `qwen3` and `lfm3`
only, and [model-formats](../plan/model-formats.md) has no slice for a DeepSeek
family. It would take the config keys, the tensor names, the tokenizer, and one
tensor per expert joined into stacks, which S2g builds for the other MoE
families, so it comes after S2g. Releases stored as FP8 also need that dtype.
The proof is the one the other families have: the directory against a GGUF
converted from it.
