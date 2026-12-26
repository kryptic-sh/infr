# Review findings on the PR 105 to 107 follow-ups, not yet fixed

2026-11-22.

**Tag:** vulkan · review · **Kind:** findings, not fixed (the session ended)

A reviewer read the follow-up commits on PRs 105 to 107
([`rx580-pr-parameters-open`](rx580-pr-parameters-open.md)) and found nothing
that blocked landing them. These were left; each was read in the code by the
reviewer, none was run.

- **Verify batches on the slow class cut at floor 16, unmeasured.** PR 105
  applied 16 to one-row decode only; `uses_decode_floor` extends it to every MTP
  verify batch that reaches split-K, so an RX 580 verify batch under 2048 keys
  runs up to four times the workgroups it did as merged.
- **`attn_combine.comp` changed on every device with no timing.** PR 105's
  rewrite (shared arrays, an extra barrier, batched loads) is ungated. The sum
  order reads unchanged and the goldens pass; no old-against-new timing exists.
- **GPU skips: what the helper does not cover.** Every test that opened a Vulkan
  backend or listed the devices and returned on an error now goes through
  `infr_testkit::gpu_or_skip_noted` or `gpu_devices_or_skip_noted`
  (`gpu_env.rs`), which fail when `INFR_FORCE_WAVE64` is set or `INFR_DEV` names
  a Vulkan device, as `infr_core::config::vulkan_dev_spec` reads it (the
  predicate `resolve_infr_dev_index` is built on, so a bare index or a padded
  value counts). What is left:
  - **Three skip policies, not one.** `tests/bench_support/mod.rs`
    (`unavailable`) skips only on a no-driver or no-device message and fails on
    any other init error, but only when no device is named;
    `tests/work_split_parity.rs` fails when a device is present or named and the
    backend did not open; the testkit helpers skip on any error unless a device
    is named. Unifying them, and classifying "no driver, no device" against a
    real init failure on a present GPU so that the latter fails with no device
    named, is not done. There is no switch that makes a GPU test fail when none
    opens and none is named (`INFR_TEST_REQUIRE_MODELS` is about models only).
  - **A listing does not fail for a missing named device.**
    `VulkanBackend::enumerate_devices` drops the pick error (`.ok()`) and
    returns the list with no device marked `is_default_pick`. The tests that
    list devices are refused in `gpu_devices_or_skip_noted` instead, which
    panics when a Vulkan device is named and none of the listed ones is the
    pick. The production listing is unchanged.
  - **Left as they are, by design.** `resident_room`
    (`infr-llama/tests/cpu_backend/main.rs`) treats a failed listing as "no
    verdict": the load that follows reports the failure itself. `integrated()`
    (`infr-vulkan/tests/work_split_parity.rs`) reads a failed listing as "not
    integrated": the test has already opened its backend through that file's own
    policy.
  - **Not uniform under capture.** The integration tests under `crates/*/tests`
    that already called `gpu_or_skip` still print their own skip line with
    `eprintln!`, which libtest captures on a pass; only the unit tests and
    `interconnect_probe.rs` use the noted helpers. nextest hides a passing
    test's output either way.
  - **Metal:** its tests open the backend with `expect` or `unwrap`; no test
    there returns on a failed open, and no Metal skip helper exists.
- **No host-referenced cover for canvas split-K spans.**
  `tests/attn_split_host.rs` holds exactly-once scanning against a host
  attention for full-causal spans only, and is ignored; windowed and ring spans
  are held by `attn_decode_builds_match_their_emulation`, while
  `tests/attn_decode_parity.rs` compares two kernel builds.
  `the_chunks_cover_each_key_once`, which only checked a helper of its own, is
  deleted.
- **The AMD integrated `queue.family` row cannot be limited to Windows.** The
  tuning table's `Match` has no OS field, so an AMD integrated GPU on a Linux
  driver reporting the same driver id would get the compute-only family,
  unmeasured. The row also rests on one integrated GPU.
- **`precise` does not cover every add in the kq_fma kernels.** `hsum`, the
  accumulator adds, the cross-subgroup sum and `subgroupAdd` are undecorated. No
  multiply is uncovered. The per-device parity tests are the guard.
- **Smaller:** the two Q4_K kernels do not spell identical float operations (one
  multiplies by a power of two where the other shifts; equal except at subnormal
  products); the `rule` strings of the tuning parameters in `tuning/families/`
  still spell their defaults' digits beside the constants (the convention of
  every parameter there, left alone), and comments in
  `adapter/lower/attention/route.rs` and `recorder.rs` that spell the split
  policy's numbers were not touched.
