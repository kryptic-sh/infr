# What the per-key prefix cache leaves open

2026-12-07.

The prefix cache is kept apart per key by default as soon as more than one key
is configured (`999807267`; [`server.md`](../server.md));
`serve.prefix_cache_per_key` overrides that either way. Open:

- **Diffusion-gemma (every backend) and Metal speculative decoding keep one
  cache** and clear it when the key changes (`CacheOwner`), so keys that take
  turns reuse nothing, their own earlier turns included.
- **A key containing a comma, or equal to `none`,** cannot be given through
  `INFR_API_KEYS` or `--set` (the shared list grammar); an array in the config
  file takes it.
