//! The split-layout vocabulary head (`linear::split_blocks`) against the GGUF layout at Gemma
//! 4 26B-A4B's full size (262144 x 2816 Q8_0): the embedding gather and the decode GEMV must give
//! the same numbers from the same blocks.
//!
//!   cargo test -p infr-vulkan --release --test adreno_split_head -- --ignored --nocapture
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::DType;
use infr_vulkan::VulkanBackend;

const VOCAB: usize = 262144;
const NE: usize = 2816;

fn random_q8_0(n_blocks: usize) -> Vec<u8> {
    let mut s = 7u64;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut out = Vec::with_capacity(n_blocks * 34);
    for _ in 0..n_blocks {
        let scale: u16 = 0x2C00 | (next() & 0x3FF) as u16;
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend((0..32).map(|_| next() as u8));
    }
    out
}

fn read_f32(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; b.len_bytes()];
    be.download(b, &mut bytes).unwrap();
    bytemuck::cast_slice::<u8, f32>(&bytes)[..n].to_vec()
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn adreno_split_head() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    let aos = random_q8_0(VOCAB * NE / 32);
    let w_aos = be.alloc(aos.len(), BufferUsage::Weights).unwrap();
    be.upload(w_aos.as_ref(), &aos).unwrap();
    let w_split = be.alloc(aos.len(), BufferUsage::Weights).unwrap();
    be.upload(w_split.as_ref(), &infr_vulkan::linear::split_blocks(DType::Q8_0, &aos).unwrap()).unwrap();
    drop(aos);
    be.mark_split_weight(w_split.as_ref(), DType::Q8_0).unwrap();

    // Embedding gather: first, middle and last rows, and one past the end.
    let ids: Vec<i32> = vec![0, 1, 12345, 131071, 200000, (VOCAB - 1) as i32, VOCAB as i32];
    let idb = be.alloc(ids.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(idb.as_ref(), bytemuck::cast_slice(&ids)).unwrap();
    let g_aos = be.alloc(ids.len() * NE * 4, BufferUsage::Activations).unwrap();
    let g_split = be.alloc(ids.len() * NE * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    // sqrt(2816), Gemma's embedding scale: not a round number, so a reordered product would show.
    let scale = (NE as f32).sqrt();
    rec.embed_gather(DType::Q8_0, w_aos.as_ref(), idb.as_ref(), g_aos.as_ref(), ids.len(), NE, scale)
        .unwrap();
    rec.embed_gather(DType::Q8_0, w_split.as_ref(), idb.as_ref(), g_split.as_ref(), ids.len(), NE, scale)
        .unwrap();
    rec.finish().unwrap();
    let (a, b) = (read_f32(&be, g_split.as_ref(), ids.len() * NE), read_f32(&be, g_aos.as_ref(), ids.len() * NE));
    let gerr = max_rel(&a, &b);
    println!("embed_gather split vs gguf: max|d|/max|y| {gerr:.2e}");
    // Which rounding order each kernel follows, on the host: (d*q)*s, d*(q*s), q*(d*s), fma.
    let host = random_q8_0(VOCAB * NE / 32);
    let mut hits = [[0usize; 4]; 2];
    for (r, &id) in ids.iter().enumerate().filter(|(_, &id)| (id as usize) < VOCAB) {
        for e in 0..NE {
            let blk = &host[(id as usize * NE / 32 + e / 32) * 34..];
            let d = half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
            let q = blk[2 + e % 32] as i8 as f32;
            let cands = [(d * q) * scale, d * (q * scale), q * (d * scale), d.mul_add(q, 0.0) * scale];
            for (k, got) in [a[r * NE + e], b[r * NE + e]].into_iter().enumerate() {
                for (c, v) in cands.iter().enumerate() {
                    if v.to_bits() == got.to_bits() {
                        hits[k][c] += 1;
                    }
                }
            }
        }
    }
    println!("order matches (of {}): split {:?}  gguf {:?}", 6 * NE, hits[0], hits[1]);

    // Decode GEMV over the whole head.
    let xs: Vec<f32> = (0..NE).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.002).collect();
    let x = be.alloc(NE * 4, BufferUsage::Activations).unwrap();
    be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
    let y_aos = be.alloc(VOCAB * 4, BufferUsage::Activations).unwrap();
    let y_split = be.alloc(VOCAB * 4, BufferUsage::Activations).unwrap();
    let qa = w_split.device_addr().unwrap();
    let rec = be.recorder().unwrap();
    rec.mrow_gemv_at(DType::Q8_0, w_aos.device_addr().unwrap(), 0, x.as_ref(), y_aos.as_ref(), NE, VOCAB);
    rec.mrow_gemv_soa_at(DType::Q8_0, qa, qa + (VOCAB * NE) as u64, x.as_ref(), y_split.as_ref(), NE, VOCAB);
    rec.finish().unwrap();
    let (a, b) = (read_f32(&be, y_split.as_ref(), VOCAB), read_f32(&be, y_aos.as_ref(), VOCAB));
    let yerr = max_rel(&a, &b);
    let worst = a.iter().zip(&b).enumerate().fold((0, 0f32), |m, (i, (x, y))| {
        if (x - y).abs() > m.1 { (i, (x - y).abs()) } else { m }
    });
    println!("head gemv split vs gguf: max|d|/max|y| {yerr:.2e} (worst row {} : {} vs {})", worst.0, a[worst.0], b[worst.0]);
    assert!(gerr == 0.0, "embed_gather split differs");
    assert!(yerr == 0.0, "head gemv split differs");
}
