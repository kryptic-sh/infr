# Split-K prefill partials pass `maxStorageBufferRange` at about 131k keys on the 512 chunk

2026-12-14.

**Tag:** limits · vulkan · not a regression

A prefill chunk on the split-K tier (a ring past its wrap, or a short cache)
pools `split_pacc` as `rows * nh * n_chunks * hd * 4` bytes in
`adapter/lower/attention/record.rs`, with the fixed 512-key chunk
(`adapter/lower/attention/route.rs`) for 64 or more rows. For a 1024-row chunk
at 16 heads and head dim 256 that passes a 4 GiB binding range at 131,072 keys
(256 chunks). The failure is an allocation error, read from the code and not
run: `pooled` calls `alloc_uninit`, whose `make_alloc` runs
`check_bindable_size` for activation buffers and returns an `Err` naming
`maxStorageBufferRange`, host-side before any dispatch is recorded, so not a
device loss. Options: split the chunk's rows across several split-K dispatches
so each partials buffer fits, or bound the prefill microbatch by depth where the
placement reserve is computed. Not decided.

The route the non-flash coopmat tier takes for a chunk whose non-flash score
tile does not bind is in `docs/kernel-tuning/attention.md` (`nonfa_route`,
beside `attn_nonfa`). What is left (none of it a new error):

- **Slower, unmeasured:** a chunk whose tile fit the old 2-byte score layout but
  not the 4-byte one, and whose split-K partials bind, used to take the
  non-flash tier and takes split-K (1024 rows, head dim 256: 65,536 to 130,816
  padded keys for 16 heads, 43,776 to 87,296 for 24). Split-K is probably slower
  there, and more accurate. Nothing deeper than d32k is measured.
- **Unverified on a device:** the f16-score build of the non-flash tier serves
  1024 rows of 16 heads at head dim 512 from 130,049 to 130,816 keys, and chunks
  of 64 rows past 1,048,576 keys (to 2,096,896 at 16 heads), where split-K
  cannot bind or stage. It is built, its precision table row and tokens are
  checked, and the routing is tested, but no GPU ran the 130k/1M-key fallback
  route end-to-end when it landed; its accuracy is the tier's before the 4-byte
  tile, being the same kernel. Past a million keys only an `INFR_KV_OVERFLOW`
  context reaches it.
