# A constrained text reply can carry a marker character on Harmony and Mistral

2027-01-01.

**Tag:** server · chat

Found while reviewing the Cohere2MoE reader
(`crates/infr-cli/src/cmd/serve/constrained.rs:42-44`): when
`calls == Some(false)` (a `response_format` reply with no callable tools)
`ConstrainedReply::push` emits `Delta::Content(text)` verbatim, and `text` came
through `reply_piece` (`reply.rs`), which keeps markers for the formats whose
reader needs them. A Harmony or Mistral reply under `response_format` without
tools can therefore put a marker character (U+FDD5–U+FDDF) in the text.
`Cohere2Moe` cannot reach it — `response_constraint` refuses that format whole —
so it is pre-existing, not caused by the Cohere change.

Same defect shape as the forced custom-tool `input` fix in `reply.rs`
(`strip_markers` on the way out); fix by stripping at the content boundary in
`constrained.rs` (or route those formats through their `ChatStream`), with a
test per format.
