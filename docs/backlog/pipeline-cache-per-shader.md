# Plan a pipeline cache that survives a shader edit

2026-11-27.

**Kind:** a plan to write, raised by the owner; nothing designed in detail or
built. Decide whether to build from
[serve-model-manager](../plan/serve-model-manager.md)'s T0 measurement.

The on-disk `vkPipelineCache` (`crates/infr-vulkan/src/pcache.rs`, one file per
device under the cache directory) is keyed on `SHADER_SET_FINGERPRINT`, a hash
over every compiled SPIR-V blob, so changing one shader discards the whole file
and every pipeline is compiled again. That is deliberate (entries of retired
variants would otherwise accumulate), but every kernel slice then starts cold.
What it costs is not measured for the tests: the module's doc records about 5 s
of pipeline creation for one cold DiffusionGemma forward, and Mesa's own shader
cache softens a cold start.

To write as `docs/plan/<kebab-name>.md`, if T0
([serve-model-manager](../plan/serve-model-manager.md): backend creation, weight
upload, pipeline creation warm and cold, and the run, per forced run) shows
pipeline creation is worth it:

- **One entry per pipeline** (or per shader family: to settle in the plan),
  keyed by that kernel's SPIR-V content and everything else that decides the
  binary (specialization constants, pipeline flags, driver version, the driver's
  cache UUID, the device), merged into the in-memory cache at start-up. A
  changed shader then misses alone.
- **Cleanup in place of wholesale discard:** last-used age and a size cap,
  deleting only files the cache can prove its own (the rules of the reference
  cache, `testing/gpu-tolerance.md`).
- **What it must hold to:** a stale binary is a hung GPU, not a wrong number
  (the project has had a poisoned pipeline cache), so the key is stored verbatim
  and compared on read, with a test that changes one byte of one shader and sees
  that entry miss while the others hit; the device-loss tripwire kept, per
  entry, naming the kernels in use; a verify mode showing results bit-identical
  with the cache off and warm; the tolerance gate on both GPUs in both states;
  tests that can fail for a tampered entry, each cleanup rule, two processes
  writing at once, and a planted device loss;
  `kernels.vulkan.pipeline_cache_disk` stays the off switch; the sealed-file
  envelope of `infr_core::kernel_cache` reused, no new dependency.
- **Not verifiable here:** NVIDIA, Intel and the Windows AMD driver (ask the
  Windows session before it is trusted there). Metal's binary archive is
  separate and out of scope.

**When:** after [serve-model-manager](../plan/serve-model-manager.md)'s T0 and
T1. T1 keeps a backend alive across test runs, which removes most repeated
pipeline creation within a process and so changes how much this is worth; and
before the float lineup's kernel slices
([float-lineup](../plan/float-lineup.md), S3 on), which edit shaders in every
slice.

Compiling ahead of the first request is planned in
[cold-start](../plan/cold-start.md).
