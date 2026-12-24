# One man page per subcommand

2026-12-22.

**Decided (owner, 2026-12-22):** every kryptic-sh CLI generates a man page and
completions, every package format installs them, and there is one page per
subcommand. infr-windows-9060xt has this.

`infr --man` renders the root command only, so `infr.1` names `infr-run(1)` and
the others, which do not exist, and no subcommand's flags appear.

1. Add `--man-dir <DIR>`: write `infr.1` and `infr-<sub>[-<sub>].1` for every
   visible subcommand with `clap_mangen::generate_to`. `--man` keeps printing
   the root page. Tests: `--max-new` is in `infr-run.1`; every page `infr.1`
   refers to exists; no two subcommands share a page name.
2. Set `man = "dir"` in `[package.metadata.kryptic]`, and move every
   `kryptic-sh/actions` pin (`ci.yml`, `cron.yml`, `metal.yml`) to v0.9.0
   (`501f4ba05ab261fc2d767cca3dc1a9d11c2c7a79`) in the same commit or before:
   v0.8.x refuses that value.
3. Put the whole directory into the completions and man page archive that
   `publish-github-release` builds.

Watch for (`kryptic-sh/krypt` `d353f8d`, `kryptic-sh/gatr` `219db6b`): act on
the flags before config, logs or the GPU; `clap_complete` lists hidden
subcommands where `clap_mangen` does not; an ASCII banner in `long_about`
garbles the page.
