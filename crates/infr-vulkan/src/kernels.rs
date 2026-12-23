//! The kernels the recorder and the eager paths load: the SPIR-V accessors the build script
//! generates (build/accessors.rs), and by family the name tables, variant choosers and tile shapes.

use std::sync::OnceLock;

mod attn;
mod gemm;
mod kv;
mod mmv;
mod sample;

pub(crate) use attn::*;
pub(crate) use gemm::*;
pub(crate) use kv::*;
pub use mmv::*;
pub use sample::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

// Generated `<stem>_spv()` accessors, one per entry of build/accessors.rs.
include!(concat!(env!("OUT_DIR"), "/spv_accessors.rs"));

#[cfg(test)]
#[path = "kernels/kernels_tests.rs"]
mod tests;
