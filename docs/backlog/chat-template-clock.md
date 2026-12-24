# Chat templates cannot be given a fixed date

2026-11-19.

`strftime_now` in `crates/infr-chat/src/template.rs` reads the system clock with
no hook, so SmolLM3's dated system block makes `cpu_act_quant`'s prompts
tokenize differently every day. Fix: a render option or a test-only clock, then
use it in `cpu_act_quant`. gemma-4-E2B's template was not checked.
