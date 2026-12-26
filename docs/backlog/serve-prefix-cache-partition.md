# What the per-key prefix cache leaves open

2026-12-07.

`serve.prefix_cache_per_key` landed (`ParallelSeam::checkout`, the session
`SlotPool::pick`, `RequestCtx::with_tenant`). Not done, or not verified:

- **The Metal session pick is unbuilt here.** `SlotPool::pick` is shared and was
  exercised on Vulkan only
  (`synthetic_session_prefix_cache_is_partitioned_by_tenant`); the macOS-only
  call site in `generate_metal_session_constrained` was edited but not compiled
  on this Linux machine. CI's macOS job is the first check.
- **Diffusion-gemma and Metal speculative decoding keep one cache** for every
  key and clear it when the key changes (`CacheOwner`), so keys that take turns
  reuse nothing, their own earlier turns included. A cache per key would keep
  each key's (for Metal speculative, by passing the tenant through
  `SeamModel::generate_metal_spec` to its slot picks). The call in
  `SpecMetalChat::generate` is macOS-only and is not run by a test.
- **Decision for the owner: a dedicated CLI flag?** The decision asked for one,
  but no `serve.*` knob has a flag (`api_key` had none, nor do `allowed_hosts`
  or `request_timeout_secs`), so adding one makes this setting the odd one out.
  The alternatives already work: `--set serve.prefix_cache_per_key=true` and
  `INFR_SERVE_PREFIX_CACHE_PER_KEY=1`. Options: keep `--set` and the variable
  (nothing to do), or add a `serve` flag for this one knob.
- **A key containing a comma, or equal to `none`,** cannot be given through
  `INFR_API_KEYS` or `--set` (the shared list grammar); an array in the config
  file takes it.
