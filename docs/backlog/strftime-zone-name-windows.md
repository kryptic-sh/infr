# `%Z` in `strftime_now` was never run on a non-English Windows

2026-11-23.

From the UCRT's source, a localized zone name that is not ASCII makes `%Z` fail,
and a template that uses it does not render
(`crates/infr-plat/src/localtime.rs`, "`%Z` on Windows can fail"). CI runs `%Z`
only with an ASCII `TZ`. No cached template is known to use it, but they were
not surveyed.

To do: run `strftime_now('%Z')` on Windows with a non-English display language.
If it fails, take the name from `wcsftime` or `GetTimeZoneInformation` and
convert it to UTF-8 in Rust.
