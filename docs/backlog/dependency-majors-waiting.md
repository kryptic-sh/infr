# Dependencies held back at an old major version

2026-12-07.

Each is a change of its own, outside a release cut.

Locked now, with the latest seen on 2026-12-07 (not re-checked): `dirs` 5.0.1
(7.0.0), `indicatif` 0.17.11 (0.18.6), `minijinja` and `minijinja-contrib`
2.24.0 (3.1.0), `reqwest` 0.12.28 (0.13.5), `sha2` 0.10.9 (0.11.3), `syn`
2.0.119 (3.0.10, direct in `infr-prof`), `tokenizers` 0.20.4 (0.23.2), `toml`
0.8.23 (1.2.3), `windows` 0.58.0 (0.101.0). None was read for what it breaks.

`axum` 0.8.9 landed. This tree has no `:param` routes (0.8's `{param}` syntax)
and `axum::serve` still takes `tokio::net::TcpListener`, so the bump needed no
source change beyond the changelog.

**minijinja 3.x:** `build_env` wraps several filters by their signatures, and
the Python text rules lean on `Value::is_kwargs`, `Kwargs::args` and `peek`, the
formatter hook, and a wrapped `DynObject` (`pystr.rs`, `pyformat.rs`,
`pyvalue.rs`). Look for a hook for `~`, a tuple type, and a way to register a
statement: each would close a gap or remove the `{% generation %}` rewrite.
