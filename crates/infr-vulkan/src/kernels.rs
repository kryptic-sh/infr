//! The kernels the recorder and the eager paths load: the SPIR-V accessors the build script
//! generates (build/accessors.rs), and by family the name tables, variant choosers and tile shapes.

use std::sync::OnceLock;

mod attn;
mod embed;
mod gemm;
#[cfg(test)]
mod gemm_eager;
mod gemv;
mod gemv_id;
mod kq_gemv;
mod kv;
mod mmv;
mod sample;

pub use attn::*;
pub use embed::*;
pub use gemm::*;
pub use gemv::*;
pub use gemv_id::*;
pub use kq_gemv::*;
pub use kv::*;
pub use mmv::*;
pub use sample::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn spv_words(bytes: &[u8]) -> Vec<u32> {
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
