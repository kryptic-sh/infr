# Compute a CPU reference on one machine and share it with the others

2026-12-28. Step 3 of "Faster tests" in the
[computed limits plan](../plan/computed-limits.md). Open, in order:

1. **Prove the bits are the same** on Linux and Windows, and on an AMD CPU with
   AVX-512 and an Intel one without: one small case and `ERNIE-4.5-0.3B` `F16`.
   At one commit (an entry's key does not hold the code), on each:
   `python3 scripts/refcache-payload-hashes.py list --name NAME --gen GENERATION --out FILE`,
   then `compare --greedy` on the files. The proof is that every plain entry of
   the reference's own greedy runs is in every list and equal, and that no key
   has two payloads. Other entries add to it where they match and say nothing
   where missing: forced along the GPU's tokens or the reference's own (keys do
   not tell which), in configurations a card may skip, or emulating it.
   `aarch64` is not covered. `crates/infr-cpu/src/simd.rs` names one exception
   to the same bits on every tier, the f16/bf16 dots from AVX-512 up outside
   reference mode; the reference runs in reference mode, so the `F16` case
   checks that.
2. **A key that does not name the machine.**
3. **A safe way to copy,** refusing damaged or foreign entries; canary stays.

What names the machine but, by the CPU backend's promise of the same bits on
every system, tier and thread count ([`math.md`](../internals/math.md)), not the
result:

- `CARGO_CFG_TARGET_FEATURE` in the code fingerprint: `.cargo/config.toml`
  builds x86-64 Linux and Windows with `target-cpu=native`, so CPUs with
  different features get different values. A machine's own rust flags are in
  `CARGO_ENCODED_RUSTFLAGS`.
- `TARGET`, `HOST`, `CARGO_CFG_TARGET_OS` and the like; `rustc -vV`'s `host:`.
- Line endings: sources are hashed as checked out, and `.gitattributes` pins LF
  for two fixture paths only.
- The key's `machine <arch> <os>` line.
- The configuration, by path and again as `config-debug`, neutral settings and
  any paths in it included.

An emulated reference is shared only between cards that ran the same kernels and
orders (its `emulation` line): the RX 9060 XT (one card, RADV and AMD's Windows
driver) and the Raphael iGPU (two PCs) are candidates, unproven, as the drivers
may dispatch other kernels ([`perf/devices/`](../perf/devices/)).
