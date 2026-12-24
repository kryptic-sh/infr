//! The expert banks the batched MoE parity runs bind, resident or paged, and the host's reading of
//! the activations the GPU quantized for them.
use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::linear::pad_to_u32_align;
use infr_vulkan::pager::GpuPager;
use infr_vulkan::VulkanBackend;

/// Where the gate and down expert banks live for one run.
pub enum Banks {
    Paged {
        gate: Box<GpuPager>,
        down: Box<GpuPager>,
    },
    Resident {
        gate: Box<dyn infr_core::backend::Buffer>,
        down: Box<dyn infr_core::backend::Buffer>,
    },
}

/// The expert banks as the run binds them: resident and stacked, or paged, with the pagers warmed
/// on the first experts so that LRU eviction and slot reuse happen before the dispatch.
pub fn make_banks(
    be: &VulkanBackend,
    paged: Option<(usize, bool)>,
    counts_host: &[u32],
    gate_banks: &[Vec<u8>],
    down_banks: &[Vec<u8>],
) -> Banks {
    if let Some((slots, _)) = paged {
        let n_expert = gate_banks.len();
        let gate_sb = gate_banks[0].len();
        let down_sb = down_banks[0].len();
        let mut gp = GpuPager::new(be, n_expert, slots, gate_sb).unwrap();
        let mut dp = GpuPager::new(be, n_expert, slots, down_sb).unwrap();
        let staging = be
            .alloc_uninit(gate_sb.max(down_sb), BufferUsage::Staging)
            .unwrap();
        // Warm with experts 0..slots, then make ALL routed experts resident (evicts the LRU).
        for pre in 0..slots as u32 {
            gp.ensure_resident(be, staging.as_ref(), pre, &gate_banks[pre as usize])
                .unwrap();
            dp.ensure_resident(be, staging.as_ref(), pre, &down_banks[pre as usize])
                .unwrap();
        }
        for e in 0..n_expert as u32 {
            if counts_host[e as usize] > 0 {
                gp.ensure_resident(be, staging.as_ref(), e, &gate_banks[e as usize])
                    .unwrap();
                dp.ensure_resident(be, staging.as_ref(), e, &down_banks[e as usize])
                    .unwrap();
            }
        }
        gp.flush_lut(be).unwrap();
        dp.flush_lut(be).unwrap();
        Banks::Paged {
            gate: Box::new(gp),
            down: Box::new(dp),
        }
    } else {
        let cat = |banks: &[Vec<u8>]| {
            let flat: Vec<u8> = banks.concat();
            let padded = pad_to_u32_align(&flat);
            let b = be.alloc(padded.len(), BufferUsage::Weights).unwrap();
            be.upload(b.as_ref(), &padded).unwrap();
            b
        };
        Banks::Resident {
            gate: cat(gate_banks),
            down: cat(down_banks),
        }
    }
}

/// The first `n_pairs` rows of the GPU's quantized activations (`codes` and their per-32 f16
/// `scales`, `npad` rows allocated), dequantized on the host.
pub fn dequantize_downloaded(
    be: &VulkanBackend,
    codes: &dyn infr_core::backend::Buffer,
    scales: &dyn infr_core::backend::Buffer,
    width: usize,
    npad: usize,
    n_pairs: usize,
) -> Vec<f32> {
    let mut cb = vec![0u8; npad * width];
    be.download(codes, &mut cb).unwrap();
    let mut sb = vec![0u8; npad * (width / 32) * 2];
    be.download(scales, &mut sb).unwrap();
    (0..n_pairs * width)
        .map(|i| {
            let (r, c) = (i / width, i % width);
            let si = (r * (width / 32) + c / 32) * 2;
            let d = half::f16::from_le_bytes([sb[si], sb[si + 1]]).to_f32();
            (cb[r * width + c] as i8 as f32) * d
        })
        .collect()
}
