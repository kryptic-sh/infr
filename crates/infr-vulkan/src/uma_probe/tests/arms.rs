//! The probe's arms: the bytes they hold, where each keeps them and how each is filled.

use super::import::{AlignedBytes, HostImport};
use super::mapped;
use crate::{Backing, RING_SLOT_BYTES, VkBuffer, VulkanBackend, as_vk_buf, copy_to_mapped};
use crate::{UPLOAD_PAR_CHUNK, UPLOAD_PAR_MIN};
use ash::vk;
use infr_core::DType;
use infr_core::backend::Buffer;
use rayon::prelude::*;
use std::time::Instant;

/// One Qwen3-8B Q4_K_M layer's tensors in load order, in bytes: the attention norm, q, k, v
/// (Q6_K), o, the FFN norm, gate, up and down (Q6_K). The fill arms upload the buffer in
/// blocks of these sizes, as a model load would.
const LAYER_BLOCKS: [usize; 9] = [
    16_384, 9_437_184, 2_359_296, 3_440_640, 9_437_184, 16_384, 28_311_552, 28_311_552, 41_287_680,
];

/// `bytes` of pseudo-random words, with every Q4_K block's two f16 scales and every Q6_K
/// block's f16 scale set to small finite values, so any block-aligned slice is a valid weight
/// of either format. Where the two formats' scale bytes overlap the value is still a small
/// finite f16.
pub(super) fn content(bytes: usize) -> Vec<u32> {
    let mut words = vec![0u32; bytes / 4];
    words.par_iter_mut().enumerate().for_each(|(i, w)| {
        *w = rngr::splitmix64(i as u64) as u32;
    });
    let b: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
    for blk in b.chunks_exact_mut(infr_gguf::block_layout(DType::Q4K).1) {
        blk[0..4].copy_from_slice(&[0x00, 0x1C, 0x00, 0x1C]);
    }
    for blk in b.chunks_exact_mut(infr_gguf::block_layout(DType::Q6K).1) {
        blk[208..210].copy_from_slice(&[0x00, 0x1C]);
    }
    words
}

/// The upload blocks for `bytes`: [`LAYER_BLOCKS`] repeated, the last one cut to fit.
fn blocks(bytes: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut off = 0;
    for &n in LAYER_BLOCKS.iter().cycle() {
        if off == bytes {
            break;
        }
        let n = n.min(bytes - off);
        out.push((off, n));
        off += n;
    }
    out
}

pub(super) enum Store<'b> {
    /// A `Weights` buffer and, when the ring is not the backend's own, the memory type its
    /// slots are placed in.
    Staged(Box<dyn Buffer>, Option<u32>),
    Mapped(VkBuffer),
    ImportAnon(HostImport<'b, AlignedBytes>),
    ImportFileRo(HostImport<'b, memmap2::Mmap>),
    ImportFileCow(HostImport<'b, memmap2::MmapMut>),
}

impl Store<'_> {
    pub(super) fn buf(&self) -> &dyn Buffer {
        match self {
            Store::Staged(b, _) => b.as_ref(),
            Store::Mapped(b) => b,
            Store::ImportAnon(i) => &*i.buf,
            Store::ImportFileRo(i) => &*i.buf,
            Store::ImportFileCow(i) => &*i.buf,
        }
    }
}

pub(super) struct Arm<'b> {
    pub(super) name: String,
    pub(super) mem: String,
    pub(super) store: Store<'b>,
    pub(super) bytes: usize,
    /// Seconds per fill of `bytes` (the first is the arm's creation).
    pub(super) fill: Vec<f64>,
    /// What a fill broke down into, when it has parts worth naming.
    pub(super) fill_note: String,
    pub(super) scan_gbs: Vec<f64>,
    pub(super) scan_bad: usize,
    pub(super) gemv_us: Vec<Vec<f64>>,
    pub(super) gemv_ok: Vec<String>,
}

impl<'b> Arm<'b> {
    pub(super) fn new(
        name: impl Into<String>,
        mem: String,
        store: Store<'b>,
        bytes: usize,
    ) -> Self {
        Arm {
            name: name.into(),
            mem,
            store,
            bytes,
            fill: Vec::new(),
            fill_note: String::new(),
            scan_gbs: Vec::new(),
            scan_bad: 0,
            gemv_us: Vec::new(),
            gemv_ok: Vec::new(),
        }
    }

    /// Write `src` into the arm again, timed. `None` for an import, whose bytes are written
    /// once, before the import.
    pub(super) fn refill(&self, be: &VulkanBackend, src: &[u8]) -> Option<f64> {
        let room = self.store.buf().len_bytes();
        assert!(
            src.len() <= room,
            "{}: {} bytes do not fit the arm's {room}",
            self.name,
            src.len()
        );
        let t = Instant::now();
        match &self.store {
            Store::Staged(b, ring) => staged_fill(be, b.as_ref(), *ring, src),
            Store::Mapped(b) => {
                let ptr = b.mapped_ptr().expect("a mapped arm");
                for (off, n) in blocks(src.len()) {
                    // SAFETY: `off + n` is inside `src`, which fits the buffer mapped at `ptr`
                    // (asserted above); nothing else uses the arm while it is written.
                    unsafe {
                        copy_to_mapped(
                            &src[off..off + n],
                            ptr.add(off),
                            UPLOAD_PAR_MIN,
                            UPLOAD_PAR_CHUNK,
                        )
                    };
                }
            }
            _ => return None,
        }
        Some(t.elapsed().as_secs_f64())
    }
}

/// Fill `dst` from `src` the way a model load does: inside a weight-load scope, block by
/// block through the staging ring, drained when the scope ends. With `ring_ty` the ring's
/// slots are placed in that memory type instead of where the backend puts them.
fn staged_fill(be: &VulkanBackend, dst: &dyn Buffer, ring_ty: Option<u32>, src: &[u8]) {
    let scope = be.weight_progress_scope(Some(src.len() as u64));
    if let Some(ty) = ring_ty {
        let ring = be
            .staging_ring_with(|| mapped(be, RING_SLOT_BYTES, ty))
            .expect("system-memory staging ring");
        let mut slot = be.shared.staging_ring.lock().unwrap();
        assert!(
            slot.is_none(),
            "a staging ring outlived its weight-load scope"
        );
        *slot = Some(ring);
    }
    let vk_dst = as_vk_buf(dst).unwrap();
    for (off, n) in blocks(src.len()) {
        be.upload_staged_ring(
            vk_dst.buffer,
            (vk_dst.sub_offset + off) as u64,
            &src[off..off + n],
        )
        .expect("staged upload");
    }
    drop(scope);
}

/// The flags of the memory a `Weights` buffer landed in.
pub(super) fn weights_flags(b: &dyn Buffer) -> Option<vk::MemoryPropertyFlags> {
    match &as_vk_buf(b).ok()?.backing {
        Backing::BdaSub(block) => match &block.buf.backing {
            Backing::Pooled(a, _) => Some(block.buf.shared.pool.memory_flags(a)),
            _ => None,
        },
        _ => None,
    }
}
