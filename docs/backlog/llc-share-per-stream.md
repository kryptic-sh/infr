# Give each stream its share of the GPU's cache

2026-12-02.

**Decided by the owner (2026-12-02), not built.** The figure a decision compares
against is `device.llc_bytes` divided among the streams active on that device.
It follows the live count at the next plan build and never changes output bits.
Other processes stay a documented limit, covered by the tuning override. Each
slice measures one stream and two concurrent ones (two models, and two sessions
of one), each rate and the sum; every device uses its own figure.

Every reader of `llc().bytes` uses the whole figure today. It matters only where
a ladder reads it: `attn_split.decode_gqa_heads` as `auto` or a row's ladder
(Xe1, MX550, RX 9060 XT RADV). The doc of `gqa_current` (`adapter/exec.rs`)
speaks of a live count where the code follows the live KV depth: fix it with
this.
