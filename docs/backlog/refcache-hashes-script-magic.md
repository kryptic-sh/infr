# The refcache payload-hashes helper still thinks the format is INFRTRE4

2026-12-31.

**Tag:** tolerance · tooling

`scripts/refcache-payload-hashes.py` carries its own
`ENTRY_MAGIC = b"INFRTRE4"`, commented as mirroring the oracle's `ENTRY_MAGIC`,
but the reference-cache envelope format has moved on since then (the
DiffusionGemma gate's shape fields bumped it, and the sparse self-conditioning
graph-shape byte bumped it again). Real entries now carry the later magic
(`INFRTRE7` on 2027-01-02), so the script refuses them, and its `# magic` list
header prints `INFRTRE4` for an entry it would accept.

`scripts/refcache_payload_hashes_test.py` pins `INFRTRE4` in a hand-written
sealed fixture and in expected `# magic` header text. Its check that the
script's constants equal the oracle's fails for this reason, and no CI job runs
the file.

Open:

- Bump the script's `ENTRY_MAGIC` to the oracle's current magic, keeping the
  comment that names `oracle.rs`'s constant as the source of truth.
- Decide whether the test derives its magic from the script or keeps a fixed
  fixture of its own; if fixed, regenerate the fixture against the current
  magic.
- Check for any other reader of the `# magic` header (docs, scripts) and update
  it.
