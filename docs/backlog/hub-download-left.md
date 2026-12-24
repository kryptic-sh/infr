# Model downloads: what is unmeasured and untested

2026-08-10.

Concurrent files, byte ranges and the shared connection budget (`infr-hub`:
`pull.rs`, `ranged.rs`, `http.rs`) are tested against a local origin
(`testhttp.rs`), and a 161 GB single file and a two-shard model were pulled for
real. Open:

**Measure again**

- `HubCfg::pull_jobs`'s doc and docs/config.md, `[hub]`, say one connection
  gives 8.8 MB/s and so the connection, not the link, is the ceiling. In the
  2026-11-25 pull one connection ran at 44 to 64 MB/s. Measure against today's
  CDN, then correct both places.
- More than 8 connections, and chunks of 32 or 128 MiB instead of 64.
- One connection on the range path against a plain stream: an `fdatasync` and a
  sidecar write per chunk (35 to 40 ms for 64 MiB). If it shows, sync every few
  chunks.

**Never exercised**

- Two `infr` processes pulling the same model (the lock is unit-tested only).
- A repo with far more files than connections (`DeepSeek-V3.2-REAP` has 236
  shards): `indicatif` drops a finished bar only once every bar above it is
  done, so the block may outgrow `pull_jobs` lines. The lever is
  `finish_and_clear` per bar.
- A gated repo with `HF_TOKEN`; a real server that refuses ranges; an object
  replaced during a real download; an `ETag` that differs between CDN edges (it
  would restart as one stream with one `warn!`); a chunk retry against the CDN.
- The progress block on a live terminal, and a failed attempt giving its bytes
  back to the bar (`ProgressBar::dec`).
- Windows: a real pull that splits a file or fans out was not checked as such
  (docs/perf/devices/rx9060xt-amdwin.md records one 8B file pulled on
  2026-12-14).

**Known behaviour, change only if it is seen to matter**

- Freed connections go to whoever reaches a chunk boundary first, so two
  survivors can end up unequal, and a file inside its last chunk takes none.
- A file that is starting holds off everyone's growth until it takes its share
  or stands aside (`ConnBudget::try_grow`), also when it turns out not to split.
- Growing from one worker drops its request mid-body: one new TLS connection per
  growth. The old socket can outlive the next request's start, which the test
  hub cannot see.
