# No way to give a model another chat template

2026-12-24.

**Tag:** chat · cli · config · **Kind:** feature, approved (owner, 2026-12-24):
to be built once all the refactors are in · **Waits for:** the refactor landing

infr reads the chat template from the GGUF only. A file with a wrong template
cannot be used with `infr run` or `/v1/chat/completions`; the way around it is
`/v1/completions` with the prompt written out by hand.

- **The case that shows it.** `microsoft/bitnet-b1.58-2B-4T-gguf`: its template
  ends the prompt with `<|end_of_text|>`, and transformers' own model then
  starts a new text too. With the template of Microsoft's original repository
  the same model answers "The capital of France is Paris.".
- **What it takes.** A path to a Jinja file as a config key and as a flag of
  `infr run` and `infr serve`, like llama.cpp's `--chat-template-file`; an error
  that names the file when it cannot be read or parsed; `docs/config.md`,
  `infr.example.toml` and `docs/server.md`; a test that the given template
  replaces the file's own.
