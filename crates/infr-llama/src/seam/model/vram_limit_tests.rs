//! Memory pressure on a device with room to spare: `kernels.vulkan.vram_limit` caps what the Vulkan
//! backend reports, so the context fit, the KV format rungs and the allocation guard decide against
//! a small device while the run itself uses a real GPU and a real model. Each test runs on the
//! device the test environment names (`INFR_DEV`), skips without a GPU or without its model in the
//! HF cache, and is ignored by default like every other model-gated GPU test.
//!
//! A limit is set as the memory already in use on the device plus the room a test wants, so what
//! other processes hold does not change what a test means.

// The settled reading of the device's memory in use, which the integration tests take too.
#[cfg(test)]
#[path = "../../../tests/support/vram_settle.rs"]
mod vram_settle;

// Each topic in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its per-run notices as test output.
#[cfg(test)]
mod clamp;
#[cfg(test)]
pub(super) mod harness;
#[cfg(test)]
mod load_checks;
#[cfg(test)]
mod spill;
#[cfg(test)]
mod streamed_tiers;
