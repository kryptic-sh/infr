# A specialized drafter's tap prefill takes decode kernels for the prompt

2027-01-02.

**Tag:** vulkan · metal · speculative · correctness

`SpecTarget::prefill_first_token_with_taps`
(`crates/infr-llama/src/seam/model/spec/target.rs`), which the `eagle3`,
`dflash` and `gemma4-assistant` drafters prime through, runs the whole prompt as
one speculative verify: the layer and shared-KV taps exist there and not on the
batched prefill. `Graph::mtp_verify` then picks decode's kernels for prompt rows
that plain generation prefills, so the target's KV and state can differ from
plain generation's, and a greedy token with them. Read off the code, with no
flipped token seen. The MTP prime had the same fault and now runs plain prefill
(`docs/models/mtp.md`, "The prime"). The resets this path does are cold starts,
and a drafter that takes no taps primes through the ordinary prefill.

What it would take: the taps on the batched prefill (`seam/runner/prefill.rs`),
chunk by chunk as `ForwardJob::h_fed` collects `h`, and this call switched to
it.
