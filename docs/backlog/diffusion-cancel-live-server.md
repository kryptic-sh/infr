# Cancelling a DiffusionGemma request has never been tried on a live server

2026-08-03.

`diffusion_generate` checks for a cancelled request at each block and each
denoise step, and
`diffusion_generate_honors_cancellation_between_blocks_and_mid_block_steps`
covers that. The server's side is not covered: that a client's disconnect, or
`serve.request_timeout_secs`, reaches that check.

To close it: `infr serve` with a DiffusionGemma model, a long request, and a
disconnect; the generation should stop within a step. Both causes set the same
flag, so one run is enough.
