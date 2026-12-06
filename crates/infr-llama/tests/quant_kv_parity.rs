//! The GPU's KV-cache stores against the host quantizers the emulated reference stores with (plan
//! 23 S3b): `quant_kv` (`q4_0`, `q4_1`, `q5_0`, `q5_1`, `iq4_nl`) against
//! `infr_cpu::kvquant::quantize_row`, and `store_q8` against `quantize_q8_0_row`, each from an f32
//! source and from an f16 one (the roped K), whose values the host quantizes widened. Every byte
//! must match: the codes, the scales and the minimums.
//!
//! Run: `INFR_DEV=Vulkan0 cargo test -p infr-llama --test quant_kv_parity -- --ignored`

use half::f16;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::DType;
use infr_cpu::kvquant;
use infr_vulkan::VulkanBackend;

const BLOCK: usize = 32;

/// A seeded generator of values spread over several orders of magnitude.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = (self.0 >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
        let mag = 10f32.powf(u * 4.0 - 2.0);
        if self.0 & 1 == 0 {
            mag
        } else {
            -mag
        }
    }
}

/// The source the stores are checked on: special blocks (all zero, a negative extreme, a
/// constant, steps that land on halves of a code, a lone nonzero element), then seeded noise.
fn source() -> Vec<f32> {
    let block = |head: &[f32]| {
        let mut b = head.to_vec();
        b.resize(BLOCK, 0.0);
        b
    };
    let mut x = Vec::new();
    x.extend(vec![0.0; BLOCK]);
    x.extend(block(&[-8.0, 1.0, 3.5, -0.5, 7.0]));
    x.extend(vec![0.75; BLOCK]);
    x.extend((0..BLOCK).map(|i| i as f32 * 0.5 - 8.0));
    x.extend((0..BLOCK).map(|i| 127.0 - i as f32 * 2.5));
    x.extend(block(&[0.0, 0.0, -3.0]));
    let mut rng = Lcg(0x5EED);
    while x.len() < 64 * BLOCK {
        x.push(rng.next());
    }
    x
}

fn upload(be: &VulkanBackend, bytes: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
    let b = be.alloc(bytes.len(), usage).unwrap();
    be.upload(b.as_ref(), bytes).unwrap();
    b
}

fn download(be: &VulkanBackend, b: &dyn Buffer, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    be.download(b, &mut v).unwrap();
    v
}

/// The source as the store reads it: `(bytes, the f32 values the host quantizes)`.
fn as_read(x: &[f32], f16_src: bool) -> (Vec<u8>, Vec<f32>) {
    if f16_src {
        let h: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
        (
            h.iter().flat_map(|v| v.to_le_bytes()).collect(),
            h.iter().map(|v| v.to_f32()).collect(),
        )
    } else {
        (bytemuck::cast_slice(x).to_vec(), x.to_vec())
    }
}

/// The first blocks of `got` and `want` (`bb` bytes each) that differ.
fn differing(got: &[u8], want: &[u8], bb: usize) -> Vec<usize> {
    got.chunks(bb)
        .zip(want.chunks(bb))
        .enumerate()
        .filter(|(_, (g, w))| g != w)
        .map(|(b, _)| b)
        .take(8)
        .collect()
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_gpu_kv_stores_match_the_host_quantizers() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    eprintln!("device: {}", be.capabilities().name);
    let x = source();
    let n = x.len();
    let nblk = n / BLOCK;
    for f16_src in [false, true] {
        let (bytes, read) = as_read(&x, f16_src);
        let src = upload(&be, &bytes, BufferUsage::Activations);
        for dt in [
            DType::Q4_0,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Iq4Nl,
        ] {
            let bb = infr_gguf::nbytes(dt, BLOCK);
            let dst = upload(&be, &vec![0u8; nblk * bb], BufferUsage::KvCache);
            let rec = be.recorder().unwrap();
            rec.quant_kv(dt, src.as_ref(), dst.as_ref(), n, 0, f16_src);
            rec.finish().unwrap();
            let got = download(&be, dst.as_ref(), nblk * bb);
            let mut want = vec![0u8; nblk * bb];
            kvquant::quantize_row(dt, &read, &mut want);
            let bad = differing(&got, &want, bb);
            assert!(
                bad.is_empty(),
                "{dt:?} f16 source {f16_src}: blocks {bad:?}"
            );
        }
        // Q8_0, planar on the GPU: every code, then every scale.
        let dst = upload(&be, &vec![0u8; n + nblk * 2], BufferUsage::KvCache);
        let rec = be.recorder().unwrap();
        rec.store_q8(src.as_ref(), dst.as_ref(), n, 0, n, f16_src, 0);
        rec.finish().unwrap();
        let planar = download(&be, dst.as_ref(), n + nblk * 2);
        let got: Vec<u8> = (0..nblk)
            .flat_map(|b| {
                let d = &planar[n + b * 2..n + b * 2 + 2];
                let q = &planar[b * BLOCK..(b + 1) * BLOCK];
                d.iter().chain(q).copied().collect::<Vec<u8>>()
            })
            .collect();
        let mut want = vec![0u8; nblk * 34];
        kvquant::quantize_q8_0_row(&read, &mut want);
        let bad = differing(&got, &want, 34);
        assert!(bad.is_empty(), "Q8_0 f16 source {f16_src}: blocks {bad:?}");
    }
}
