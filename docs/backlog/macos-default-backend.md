# On macOS the default backend is Vulkan

2026-12-08.

Waiting on the owner
([metal-parity-through-ci](../plan/metal-parity-through-ci.md), open question
4).

`resolve_backend` ends in `Backend::Vulkan(None)` on every OS, so a Mac user has
to pass `--dev metal`. Whether Vulkan runs there at all (MoltenVK) is
unverified.

- **Default to Metal on macOS**, with a test of the default and an update of
  `docs/setup.md` and `docs/README.md`.
- **Keep Vulkan.**

Recommendation (not an answer): Metal, after one run of the CLI on a Mac.
