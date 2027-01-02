# Every later `<think>` block is reasoning

2026-12-07, decided by the owner 2027-01-02.

With thinking on, `ChatStream` treats only a reply's first `<think>` as
reasoning; a later one in plain text is content. In a held stretch (from a tool
opener on) `settle_held` runs `reasoning_spans`, which splits out every one.

**Decided:** later blocks are reasoning everywhere, which keeps the documented
rule for tool loops (`docs/server.md`, "Streamed tool calls"). `emit_with` needs
a reasoning region per block. Not tried yet.

`chat_stream_agrees_with_reasoning_spans_on_generated_replies` leaves such
replies out today and has to take them in.
