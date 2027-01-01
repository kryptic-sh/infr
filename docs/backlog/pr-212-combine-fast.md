# PR #212 (`attn_split.combine_fast`) is rebased and parked on a branch

2027-01-02.

`digitaloten`'s PR #212 (`arc750-linux/combine-fast`, packed replay combine for
decode attention on discrete Xe1) was rebased onto `main` (after #213 landed) by
coder #635 in `.worktrees/wt-pr-212` and pushed as the branch
`mxaddict-pc/pr-212-combine-fast`:

- `1a5d41b31 perf(vulkan): add a packed combine for replayed decode` and
  `c87b9b714 perf(vulkan): packed replay combine on discrete Xe1` — the
  contributor's two commits, authorship kept, conflicts resolved against main's
  `intel-xe1-discrete-decode-g4-rowsplit` row and the regenerated snapshots
  (`INFR_TUNING_SNAPSHOT_UPDATE=1`); `table.toml` keeps main's rows and adds
  `intel-xe1-discrete-decode-combine-fast`.
- `bc243dc03 docs(vulkan): record the A770 numbers for attn_split.combine_fast`
  — `@netkid4ever`'s A770 ABBA table (Qwen3-1.7B +4.1% / +0.3%, gemma-4-E2B
  +3.4% / +2.3%, gemma-3-1b −0.8% both depths) folded into the evidence.

Each gate the coder ran passed on that tree; the rebased tree has not had an
independent review yet.

**Left:** (1) a fresh reviewer reads
`git diff origin/main..mxaddict-pc/pr-212-combine-fast`; (2) force-with-lease
push the branch to the fork's `arc750-linux/combine-fast` (old tip `3abe5c08a`)
so the PR shows the rebased head; (3) watch CI on that head and
`gh pr merge 212 --rebase`; (4) the `CHANGELOG.md` entry on main under
`[Unreleased]` → `Added` (`attn_split.combine_fast`,
`Co-authored-by: digitaloten` and `netkid4ever`); (5) the thanks comment on #212
and removing `.worktrees/wt-pr-212` and the local `pr-212` branch. The PR body's
own "Changelog entry" section holds the entry text to adapt.
