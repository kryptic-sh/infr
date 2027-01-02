# Should the released 0.4.0 changelog MTP claims be edited?

2026-11-26.

**The released `0.4.0` changelog describes MTP gating that was parked until
2026-12-30. Waiting on the owner.** While `mtp_enabled()` was `false` (until
2026-12-30), the `0.4.0` section of `CHANGELOG.md` said an MTP-enabled model
applied a request's penalties and skipped the MTP loop on `logit_bias` or
`logprobs`. MTP is now enabled (`mtp_enabled() == true`), with full `RequestCtx`
support (`docs/models/mtp.md`). The released `0.4.0` section still describes a
version where `mtp_enabled()` was false, so the options remain: (a) edit the
`0.4.0` section to note it was parked at the time, which rewrites released
history; or (b) leave released history untouched and state the re-enablement in
the next release notes.

`[Unreleased]` already announces the re-enablement, which is what (b) asks for.

Recommendation (not an answer): (b), and delete this item once the next release
is cut.
