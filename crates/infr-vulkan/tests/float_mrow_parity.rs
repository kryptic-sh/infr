#![cfg(not(target_os = "macos"))]
//! Live Vulkan GPU parity for the f32 multi-row dequant GEMVs (`native_gemv_mrow.comp`,
//! `m = 2..=8` and `-DMRV=GEMV_MROW_M16_ROWS` `m = 9..=16`, plain and `-DUSE_RES` fused residual)
//! across all 28 quantized formats against the CPU dequant reference.
//!
//! Run:
//! `unset CARGO_TARGET_DIR && cargo test -p infr-vulkan --release --test float_mrow_parity -- --ignored --nocapture`

use infr_core::DType;
use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;
use infr_vulkan::linear::pad_to_u32_align;

struct Rng(rngr::Lcg64);

impl Rng {
    fn byte(&mut self) -> u8 {
        (self.0.next_u64() >> 33) as u8
    }

    fn f32_sym(&mut self) -> f32 {
        let u = (self.0.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        u * 2.0 - 1.0
    }
}

/// Deterministic valid raw GGUF weight bytes for any quantized `DType` decodable by
/// `infr_gguf::dequant::dequant_block`.
fn synth_weights(dt: DType, n_elems: usize, seed: u64) -> Vec<u8> {
    let (epb, bpb) = infr_gguf::block_layout(dt);
    assert_eq!(n_elems % epb, 0, "{dt:?}: {n_elems} % {epb} != 0");
    let mut rng = Rng(rngr::Lcg64::new(seed));
    let mut out = Vec::with_capacity((n_elems / epb) * bpb);
    for _ in 0..(n_elems / epb) {
        let mut b: Vec<u8> = (0..bpb).map(|_| rng.byte()).collect();
        let d16 = |r: &mut Rng| half::f16::from_f32(0.01 + (r.byte() as f32) * 2e-5).to_le_bytes();
        let m16 = |r: &mut Rng| half::f16::from_f32(0.005 + (r.byte() as f32) * 2e-5).to_le_bytes();
        match dt {
            DType::Q4_0
            | DType::Q5_0
            | DType::Q8_0
            | DType::Iq4Nl
            | DType::Q2_0
            | DType::Pq2_0
            | DType::Q1_0
            | DType::Pq1_0
            | DType::Iq4Xs
            | DType::Iq2Xxs
            | DType::Iq2Xs
            | DType::Iq2S
            | DType::Iq3Xxs
            | DType::Iq3S
            | DType::Iq1S => b[0..2].copy_from_slice(&d16(&mut rng)),
            DType::Q4_1 | DType::Q5_1 | DType::Q4K | DType::Q5K => {
                b[0..2].copy_from_slice(&d16(&mut rng));
                b[2..4].copy_from_slice(&m16(&mut rng));
            }
            DType::Q2K => {
                b[80..82].copy_from_slice(&d16(&mut rng));
                b[82..84].copy_from_slice(&m16(&mut rng));
            }
            DType::Q3K => b[108..110].copy_from_slice(&d16(&mut rng)),
            DType::Q6K => b[208..210].copy_from_slice(&d16(&mut rng)),
            DType::Tq1_0 => {
                // Leading qs + qh4, trailing f16 d at [52..54].
                b[52..54].copy_from_slice(&d16(&mut rng));
            }
            DType::Ptq1_0 => {
                // Trailing f16 d at [26..28].
                b[26..28].copy_from_slice(&d16(&mut rng));
            }
            DType::Tq2_0 => {
                // Trailing f16 d at [64..66].
                b[64..66].copy_from_slice(&d16(&mut rng));
            }
            DType::Iq1M => {
                // IQ1_M packs the 16-bit f16 d across the top nibbles of the four little-endian
                // u16 scales at bytes [48..56] (so each nibble lives in the high byte `48 + 2*i + 1`).
                let bits = half::f16::from_f32(0.01 + (rng.byte() as f32) * 2e-5).to_bits();
                for i in 0..4 {
                    let s = b[48 + 2 * i + 1] & 0x0F;
                    let nib = ((bits >> (4 * i)) & 0x0F) as u8;
                    b[48 + 2 * i + 1] = s | (nib << 4);
                }
            }
            DType::Mxfp4 => {
                b[0] = 122 + (rng.byte() & 3);
            }
            DType::Nvfp4 => {
                for s in b.iter_mut().take(4) {
                    *s = 0x18 + (rng.byte() & 0x1F);
                }
            }
            other => panic!("no synth generator for {other:?}"),
        }
        out.extend_from_slice(&b);
    }
    out
}

fn cpu_ref(
    dt: DType,
    raw_w: &[u8],
    x: &[f32],
    res: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let (epb, bpb) = infr_gguf::block_layout(dt);
    let mut w_f32 = Vec::with_capacity(n * k);
    for blk in 0..(n * k / epb) {
        w_f32.extend(
            infr_gguf::dequant::dequant_block(dt, &raw_w[blk * bpb..(blk + 1) * bpb]).unwrap(),
        );
    }
    let mut y = vec![0f32; m * n];
    for r in 0..m {
        for o in 0..n {
            let mut sum = 0.0f64;
            for i in 0..k {
                sum += (x[r * k + i] as f64) * (w_f32[o * k + i] as f64);
            }
            if let Some(rr) = res {
                sum += rr[r * n + o] as f64;
            }
            y[r * n + o] = sum as f32;
        }
    }
    y
}

const ALL_QUANT_FORMATS: &[DType] = &[
    DType::Q8_0,
    DType::Q4_0,
    DType::Q4_1,
    DType::Q5_0,
    DType::Q5_1,
    DType::Q2K,
    DType::Q3K,
    DType::Q4K,
    DType::Q5K,
    DType::Q6K,
    DType::Iq4Nl,
    DType::Iq4Xs,
    DType::Mxfp4,
    DType::Nvfp4,
    DType::Q2_0,
    DType::Pq2_0,
    DType::Q1_0,
    DType::Pq1_0,
    DType::Tq1_0,
    DType::Ptq1_0,
    DType::Tq2_0,
    DType::Iq2Xxs,
    DType::Iq2Xs,
    DType::Iq2S,
    DType::Iq3Xxs,
    DType::Iq3S,
    DType::Iq1S,
    DType::Iq1M,
];

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn every_quantized_float_mrow_and_m16_matches_cpu_reference() {
    let be = VulkanBackend::new().expect("vulkan backend");
    const K: usize = 512;
    const N: usize = 64;
    let mut rng = Rng(rngr::Lcg64::new(0x5EED_F10A_7006));
    let x_all: Vec<f32> = (0..16 * K).map(|_| rng.f32_sym()).collect();
    let r_all: Vec<f32> = (0..16 * N).map(|_| rng.f32_sym() * 0.5).collect();

    let x_buf = be.alloc(x_all.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(x_buf.as_ref(), bytemuck::cast_slice(&x_all))
        .unwrap();
    let r_buf = be.alloc(r_all.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(r_buf.as_ref(), bytemuck::cast_slice(&r_all))
        .unwrap();
    let y_buf = be.alloc(16 * N * 4, BufferUsage::Activations).unwrap();

    let mut cases = 0usize;
    let mut worst_rel = 0.0f32;

    for (idx, &dt) in ALL_QUANT_FORMATS.iter().enumerate() {
        let raw = synth_weights(dt, N * K, 0xA11C_0000 + idx as u64);
        let padded = pad_to_u32_align(&raw);
        let w_buf = be.alloc(padded.len(), BufferUsage::Weights).unwrap();
        be.upload(w_buf.as_ref(), &padded).unwrap();
        let w_addr = w_buf.device_addr().expect("weight BDA");

        for &m in &[2usize, 4, 8, 16] {
            for &use_res in &[false, true] {
                let res_slice = use_res.then_some(&r_all[..m * N]);
                let expected = cpu_ref(dt, &raw, &x_all[..m * K], res_slice, m, K, N);

                let rec = be.recorder().unwrap();
                rec.linear_native_mrow_at(
                    dt,
                    w_addr,
                    0,
                    x_buf.as_ref(),
                    use_res.then_some(r_buf.as_ref()),
                    y_buf.as_ref(),
                    m,
                    K,
                    N,
                );
                rec.finish().unwrap();

                let mut got = vec![0f32; m * N];
                be.download(y_buf.as_ref(), bytemuck::cast_slice_mut(&mut got))
                    .unwrap();

                let mut max_abs = 0.0f32;
                let mut max_ref = 0.0f32;
                for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                    assert!(
                        g.is_finite(),
                        "{dt:?} m={m} res={use_res} idx={i}: non-finite {g}"
                    );
                    max_abs = max_abs.max((g - e).abs());
                    max_ref = max_ref.max(e.abs());
                }
                let rel = max_abs / max_ref.max(1e-6);
                worst_rel = worst_rel.max(rel);
                assert!(
                    max_abs <= 1e-4 + 1e-4 * max_ref,
                    "{dt:?} m={m} res={use_res}: max_abs={max_abs:.3e} max_ref={max_ref:.3e} rel={rel:.3e}"
                );
                cases += 1;
            }
        }
    }
    eprintln!(
        "float_mrow_parity: {cases} cases ({} formats x [2,4,8,16] x [plain,res]) PASS, worst_rel={worst_rel:.3e}",
        ALL_QUANT_FORMATS.len()
    );
}
