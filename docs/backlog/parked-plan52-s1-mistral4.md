# Parked branch: `wrap/plan52-s1-mistral4` (`mistral4` support)

2026-12-26.

**Tag:** models · **Blocked on:** nothing

Plan 52 S1 (`mistral4`, Mistral Small 4) is implemented and parked on branch
`wrap/plan52-s1-mistral4` (branched from `af6abd916`).

- **Done:** `arch::MISTRAL4` wiring across `infr-llama` and `infr-cli`, private
  `Config::deepseek2_arch` gate for
  `llama_model_deepseek2::get_yarn_attn_factor`, four synthetic `mistral4` tests
  (`synthetic_deepseek2/mistral4.rs`), docs and `CHANGELOG.md` updates, and
  green light gate (`cargo clippy`, Metal cross-clippy, 730 `infr-llama` lib
  tests, 59 `synthetic_deepseek2` tests, 14 sampling tests).
- **Left to land:**
  1. Fix the single Neon review nit: drop the `plan 52 S1` slice citation in
     `docs/models/adding-an-architecture.md` and run prettier.
  2. Complete the dual review (second reviewer was stopped at wrap-up) to 0
     blockers / 0 nits.
  3. Rebase onto `main`, squash/reword the commit to
     `feat(llama): add mistral4 (Mistral Small 4) architecture support`, run the
     light gate, push `main`, delete `wrap/plan52-s1-mistral4`, and remove this
     backlog item.
