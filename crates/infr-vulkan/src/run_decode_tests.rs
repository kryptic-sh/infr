//! GPU↔host parity of the fp4, ternary and 1-bit weight decode `native_decode.glsl` does a
//! 32-element run at a time (`dqblk`): every byte value at every byte position of a block that is
//! not a scale, and every run of a block, decoded to the f32 `infr_gguf::dequant::dequant_block`
//! gives. NVFP4 decodes through the per-element fallback and is held to the same bar.
//!
//! The probe is the expert GEMV (`linear_native_id`) on an identity activation: `y[r][o]` is then
//! element `r` of weight row `o`, a sum of one decoded value and zeros, so it is exact and needs no
//! tolerance. One block per weight row, so `o` walks the blocks and with them every alignment of a
//! block in its buffer. The test asserts that the pipeline it names is the one dispatched.
//!
//! What it does not cover: only the `native_id_*` kernels are run; the sign of a zero is not
//! compared (the zero terms of the sum do not keep it); and a change in how a kernel accumulates
//! is invisible to a sum with a single non-zero term.
//!
//! A red result at a subnormal `d` alone (see [`SCALES`]) may be the driver flushing f16
//! subnormals in `unpackHalf2x16`, which Vulkan allows, rather than a wrong decode.
//!
//! Run: `cargo test -p infr-vulkan --lib run_decode -- --ignored --nocapture`

use crate::VulkanBackend;
use crate::linear::pad_to_u32_align;
use crate::recorder::capture_test_grids;
use infr_core::DType;
use infr_core::backend::{Backend, BufferUsage};

/// Blocks per bank: byte `j` of block `i` is `(i + 7j) mod 256`, so each position takes every
/// value.
const BLOCKS: usize = 256;

/// The f16 `d` bit patterns the ternary and 1-bit formats are probed with: a plain and a
/// negative scale, both zeros, and subnormals of both signs.
const SCALES: [u16; 6] = [0x3C01, 0xB9A3, 0x0000, 0x8000, 0x0001, 0x8203];

/// The largest e8m0 scale byte whose product with the largest MXFP4 nibble value is finite.
const MXFP4_SCALE_MAX: usize = 252;

struct Format {
    dtype: DType,
    kernel: &'static str,
    block_elems: usize,
    block_bytes: usize,
    /// Byte offset of the f16 `d`; `None` for the fp4 formats, whose scales are their own
    /// bytes.
    d_at: Option<usize>,
}

const fn format(
    dtype: DType,
    kernel: &'static str,
    block_elems: usize,
    block_bytes: usize,
    d_at: Option<usize>,
) -> Format {
    Format {
        dtype,
        kernel,
        block_elems,
        block_bytes,
        d_at,
    }
}

const FORMATS: [Format; 7] = [
    format(DType::Q1_0, "native_id_q1_0", 128, 18, Some(0)),
    format(DType::Pq1_0, "native_id_pq1_0", 64, 10, Some(0)),
    format(DType::Tq1_0, "native_id_tq1_0", 256, 54, Some(52)),
    format(DType::Ptq1_0, "native_id_ptq1_0", 128, 28, Some(26)),
    format(DType::Tq2_0, "native_id_tq2_0", 256, 66, Some(64)),
    format(DType::Mxfp4, "native_id_mxfp4", 32, 17, None),
    format(DType::Nvfp4, "native_id_nvfp4", 64, 36, None),
];

fn bank(f: &Format, scale: u16) -> Vec<u8> {
    let mut out = Vec::with_capacity(BLOCKS * f.block_bytes);
    for i in 0..BLOCKS {
        let mut block: Vec<u8> = (0..f.block_bytes).map(|j| (i + 7 * j) as u8).collect();
        if let Some(at) = f.d_at {
            block[at..at + 2].copy_from_slice(&scale.to_le_bytes());
        }
        // e8m0 bytes 0 and 1 are f32 subnormals, which a driver may flush, and those past
        // `MXFP4_SCALE_MAX` overflow against a nibble value.
        if f.dtype == DType::Mxfp4 {
            block[0] = (2 + i % (MXFP4_SCALE_MAX - 1)) as u8;
        }
        out.extend(block);
    }
    out
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn run_decode_of_every_byte_matches_host_exactly() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    for f in &FORMATS {
        let (dt, k) = (f.dtype, f.block_elems);
        let scales: &[u16] = if f.d_at.is_some() { &SCALES } else { &[0] };
        let identity: Vec<f32> = (0..k * k)
            .map(|i| if i / k == i % k { 1.0 } else { 0.0 })
            .collect();
        let x = be.alloc(k * k * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&identity))
            .unwrap();
        let ids = be.alloc(4, BufferUsage::Activations).unwrap();
        be.upload(ids.as_ref(), &0u32.to_le_bytes()).unwrap();
        let y = be.alloc(k * BLOCKS * 4, BufferUsage::Activations).unwrap();
        for &scale in scales {
            let bytes = bank(f, scale);
            let want = infr_gguf::dequant::dequant_block(dt, &bytes).unwrap();
            assert_eq!(want.len(), k * BLOCKS);
            let padded = pad_to_u32_align(&bytes);
            let w = be.alloc(padded.len(), BufferUsage::Weights).unwrap();
            be.upload(w.as_ref(), &padded).unwrap();

            let ((), grids) = capture_test_grids(|| {
                let rec = be.recorder().unwrap();
                rec.linear_native_id(
                    dt,
                    w.as_ref(),
                    ids.as_ref(),
                    0,
                    k * BLOCKS,
                    x.as_ref(),
                    y.as_ref(),
                    k,
                    k,
                    BLOCKS,
                );
                rec.finish().unwrap();
            });
            assert!(
                !grids.is_empty() && grids.iter().all(|(name, _)| *name == f.kernel),
                "{dt:?}: expected {}, dispatched {grids:?}",
                f.kernel
            );
            let mut out = vec![0u8; k * BLOCKS * 4];
            be.download(y.as_ref(), &mut out).unwrap();
            let got: &[f32] = bytemuck::cast_slice(&out);

            let mut nonzero = 0usize;
            for element in 0..k {
                for block in 0..BLOCKS {
                    let g = got[element * BLOCKS + block];
                    let w = want[block * k + element];
                    assert!(
                        g.to_bits() == w.to_bits() || (g == 0.0 && w == 0.0),
                        "{dt:?} d=0x{scale:04x} block {block} element {element}: got {g:e} \
                         want {w:e} (at a subnormal d, check for f16 flush-to-zero first)"
                    );
                    nonzero += usize::from(w != 0.0);
                }
            }
            // A zero `d` makes every value zero; any other scale must give values to compare.
            assert!(
                f.d_at.is_some() && scale & 0x7FFF == 0 || nonzero > 0,
                "{dt:?} d=0x{scale:04x}: nothing but zeros to compare"
            );
        }
        println!("{dt:?}: run decode matches the host");
    }
}
