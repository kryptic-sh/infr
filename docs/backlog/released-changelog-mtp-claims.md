# Should the released 0.4.0 changelog MTP claims be edited?

2026-11-26.

**The MTP gating for penalties and `logit_bias` is unobservable, and the
released changelog describes it as live. Waiting on the owner.** `mtp_enabled()`
returns `false` (MTP is parked), yet the `0.4.0` section of `CHANGELOG.md` says
an MTP-enabled model now applies a request's penalties ("An MTP-enabled model
applies a request's penalties.") and that a request carrying a `logit_bias`
skips the MTP draft-verify loop, and the logprobs entries describe skipping that
loop too. The section is released, so the options are: (a) edit the `0.4.0`
section to say MTP is parked, which makes the released text true but rewrites
released history; or (b) leave it and state in the first release that un-parks
MTP what the gating does, which keeps released history as it was and leaves the
wrong claim in the file until then. If MTP is un-parked: no MTP entry point
(`generate_mtp_spec_*`) takes a `RequestCtx`, so that path would also ignore the
request's temperature, top-p, top-k, seed and min-p, miss the stop-sequence
abort, and never see the server's deadline or a disconnect; a slot would be held
until `max_new`.
