# What the per-key prefix cache leaves open

2026-12-07.

The prefix cache is kept apart per key by default as soon as more than one key
is configured (`999807267`; [`server.md`](../server.md));
`serve.prefix_cache_per_key` overrides that either way. Open:

- **Diffusion-gemma (every backend) and Metal speculative decoding keep one
  cache** and clear it when the key changes (`CacheOwner`), so keys that take
  turns reuse nothing, their own earlier turns included.
- **Decision for the owner: a dedicated CLI flag?** The decision asked for one,
  but no `serve.*` knob has a flag (`api_key` had none, nor do `allowed_hosts`
  or `request_timeout_secs`), so adding one makes this setting the odd one out.
  The alternatives already work: `--set serve.prefix_cache_per_key=true` and
  `INFR_SERVE_PREFIX_CACHE_PER_KEY=1`. Options: keep `--set` and the variable
  (nothing to do), or add a `serve` flag for this one knob.
- **A key containing a comma, or equal to `none`,** cannot be given through
  `INFR_API_KEYS` or `--set` (the shared list grammar); an array in the config
  file takes it.
