# Multimodal and audio backbones: real-file sweeps, vision splicing and vocoders

2026-12-29.

All 10 text/phoneme backbones (`qwen2vl`, `qwen3vl`, `qwen3vlmoe`, `paddleocr`,
`deepseek2-ocr`, `moshi`, `pockettts`, `qwen3tts`, `zonos3`, `kokoro`) plus
`hunyuan_vl` now pass synthetic CPU (`llama-debug`) and Vulkan parity
(`crates/infr-llama/tests/`). Metal parity stays in
[`39-metal-parity-through-ci.md`](../plan/39-metal-parity-through-ci.md).

Still open:

- **Real-file tolerance and ABBA sweeps:** dump real GGUFs where available,
  verify metadata/tokenizer/EOG, capture CPU goldens, and run real-file
  computed-limit `gpu_tolerance` rows and `infr compare` ABBA sweeps.
- **Vision projectors & image splicing:** `mmproj` / `clip` vision towers,
  deepstack feature injection, and `image_url` splicing for `qwen2vl`,
  `qwen3vl`, `qwen3vlmoe`, `paddleocr`, `deepseek2-ocr`, and `hunyuan_vl` belong
  to [`29-image-input.md`](../plan/29-image-input.md).
- **Audio codec heads & vocoders:** Conv1D/transposed-Conv1D vocoders, iSTFT
  waveform synthesis (`kokoro`), RVQ audio-token heads (`qwen3tts`),
  depformer/full-duplex speech codecs (`moshi`, `zonos3`), and Mimi-style audio
  decoding (`pockettts`) belong to future audio-IO work.
