#![cfg(not(target_os = "macos"))]
//! Bit-exact guard on the Q5_0 in-shader decode: `native_decode.glsl`'s `dqblk` (shared by every
//! Q5_0 GEMV/GEMM tier) must reproduce `infr_gguf::dequant::dequant_block`'s `f32` for every element
//! bit for bit.
//!
//! Readout: `linear_native_at` runs the streamed Q5_0 GEMV (`native_q5_0`) on one-hot activations —
//! with `x = e_c` every term but `k == c` is an exact `w * 0.0` and the tree reduction sums exact
//! zeros, so `y[o]` is BIT-EQUAL to the GPU's decoded `W[o*in_f + c]`. `rows = in_f` probes every
//! column in one dispatch.
//!
//! Block counts cover both parities: an ODD total puts the buffer's last block on an even index,
//! where `rw4`'s funnel tail reads two bytes past the block (inside the 4-byte-rounded arena size),
//! and every buffer's blocks cover both the `sh=0` (odd index) and `sh=16` (even index) rw4 arms.
//!
//! Run: `cargo test -p infr-vulkan --test q5_0_dequant_parity -- --ignored --nocapture`
use infr_core::DType;
use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;

/// Deterministic byte stream (`rngr::Lcg64`) so failures reproduce.
struct Rng(rngr::Lcg64);
impl Rng {
    fn byte(&mut self) -> u8 {
        (self.0.next_u64() >> 33) as u8
    }
}

/// `n_blocks` synthetic Q5_0 blocks: random qs/qh bytes with a set bit forced into each half of
/// the qh word (so every block exercises the fifth-bit masks on both element ranges) and a small
/// finite f16 scale. Every bit pattern here is a valid Q5_0 encoding.
fn synth_q5_0(n_blocks: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng(rngr::Lcg64::new(seed));
    let mut out = Vec::with_capacity(n_blocks * 22);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..22).map(|_| rng.byte()).collect();
        b[0..2].copy_from_slice(&half::f16::from_f32(0.02).to_le_bytes());
        b[2] |= 1;
        b[4] |= 1;
        out.extend_from_slice(&b);
    }
    out
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn q5_0_dqblk_copies_the_host_dequant_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    // (in_f, out_f): total blocks = out_f * in_f / 32. 96*3/32 = 9 is ODD, so its last block sits
    // at an even index (sh=16 funnel + tail overhang); 32*3/32 = 3 also covers a tiny buffer whose
    // 4-byte-rounding is exactly the two funnel-tail bytes; 256*3/32 = 24 is an even total.
    for (in_f, out_f) in [(32usize, 3usize), (96, 3), (256, 3)] {
        let n_blocks = out_f * (in_f / 32);
        let w = synth_q5_0(n_blocks, 0x950 ^ n_blocks as u64);
        let host = infr_gguf::dequant::dequant_block(DType::Q5_0, &w).unwrap();
        assert_eq!(host.len(), out_f * in_f);
        assert!(
            host.iter().any(|v| *v > 0.0) && host.iter().any(|v| *v < 0.0),
            "in_f={in_f} out_f={out_f}: reference has no sign split — a wrong 5th-bit mask could \
             still pass"
        );
        let qh = |b: &[u8]| u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let blocks = w.as_chunks::<22>().0;
        assert_eq!(blocks.len(), n_blocks);
        for (i, b) in blocks.iter().enumerate() {
            assert!(
                qh(b) & 0xFFFF != 0 && qh(b) >> 16 != 0,
                "in_f={in_f} out_f={out_f} block {i}: qh bits missing from a half of the block"
            );
        }

        let (arena, addr) = be.alloc_arena_bda(w.len()).unwrap();
        be.upload(arena.as_ref(), &w).unwrap();

        let rows = in_f;
        let mut x = vec![0f32; rows * in_f];
        for (r, row) in x.chunks_mut(in_f).enumerate() {
            row[r] = 1.0;
        }
        let x_buf = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(x_buf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
        let y_buf = be
            .alloc(rows * out_f * 4, BufferUsage::Activations)
            .unwrap();

        let rec = be.recorder().unwrap();
        rec.linear_native_at(
            DType::Q5_0,
            addr,
            0,
            x_buf.as_ref(),
            y_buf.as_ref(),
            rows,
            in_f,
            out_f,
        );
        rec.finish().unwrap();
        assert!(
            be.built_kernel_names().contains(&"native_q5_0"),
            "the streamed Q5_0 GEMV did not run: {:?}",
            be.built_kernel_names()
        );

        let mut out = vec![0u8; rows * out_f * 4];
        be.download(y_buf.as_ref(), &mut out).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&out);
        for o in 0..out_f {
            for c in 0..in_f {
                let g = got[c * out_f + o];
                let h = host[o * in_f + c];
                assert_eq!(
                    g.to_bits(),
                    h.to_bits(),
                    "in_f={in_f} out_f={out_f} ({n_blocks} blocks) W[{o}][{c}]: gpu {g} host {h}"
                );
            }
        }
        println!(
            "in_f={in_f} out_f={out_f} ({n_blocks} blocks): {} elements bit-identical",
            out_f * in_f
        );
    }
}
