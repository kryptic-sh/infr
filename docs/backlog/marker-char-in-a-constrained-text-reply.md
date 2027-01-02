# A constrained text reply can carry a marker character on Harmony and Mistral

2027-01-01.

**Tag:** server · chat

Found while reviewing the Cohere2MoE reader (`ConstrainedReply::push` in
`crates/infr-cli/src/cmd/serve/constrained.rs`): when `calls == Some(false)` (a
`response_format` reply with no callable tools) `ConstrainedReply::push` emits
`Delta::Content(text)` verbatim, and `text` came through `reply_piece`
(`reply.rs`), which keeps the markers of the formats whose reader needs them:
Mistral's U+FDD0–U+FDD4 (its call markers and `[THINK]`/`[/THINK]`), harmony's
U+FDD5–U+FDDB. `ConstrainedReply::marked` is `None` in that state for every
format — Cohere2MoE's included — so no format escapes that line by its reader.

What keeps a marker out of content today is the grammar, not this boundary: with
no callable tools the reply is held to the bare JSON schema, and `mskr`'s token
trie makes a control or special token unmatchable by an ordinary byte literal,
so no marker token can be sampled into the reply, for any format. (A Cohere2MoE
reply with callable tools — the one whose reply is marker-wrapped — is read by
its `ChatStream`; with none it is bare JSON, its `<|START_TEXT|>` primed in the
prompt.) The hole is latent: it rests in the mask rather than here, so a reply
carrying a marker for any other reason (a future marker-wrapped reply with no
tool offered, a decoder change) puts it into `content`. Pre-existing, not caused
by the Cohere change.

Same defect shape as the forced custom-tool `input` fix in `reply.rs`
(`strip_markers` on the way out); fix by stripping at the content boundary in
`constrained.rs` (or route those formats through their `ChatStream`), with a
test per format.
