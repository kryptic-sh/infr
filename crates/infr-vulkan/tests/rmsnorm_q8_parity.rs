//! GPU bit-identity parity for fused decode `rmsnorm_q8`, `rmsnorm_wide_q8`, `rmsnorm_gate_q8`,
//! `hadamard_s128_q8` and `hadamard_q8` against separate producer + `quant_q8` dispatches.

use std::sync::Arc;

use infr_core::backend::{Backend, BufferUsage};
use infr_core::config::Config;
use infr_vulkan::VulkanBackend;

/// Deterministic input row covering zeros (including an all-zero 32-element block), negatives,
/// half-way rounding ties, small values and outliers.
fn make_inputs(dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut x = Vec::with_capacity(dim);
    let mut w = Vec::with_capacity(dim);
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ (dim as u64);
    let mut next_u32 = || -> u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    for i in 0..dim {
        let blk = i / 32;
        let lane = i % 32;
        let xv = match blk {
            // All-zero block: amax == 0, inv == 0, d == 0, s == 0.
            0 => 0.0,
            // Exact ties and alternating signs.
            1 => {
                let s = if lane % 2 == 0 { 1.0 } else { -1.0 };
                s * ((lane as f32) + 0.5)
            }
            // Block with a large outlier alongside small values.
            2 => {
                if lane == 17 {
                    -127.0 * 3.5
                } else {
                    (lane as f32 - 15.5) * 0.01
                }
            }
            // Mixed pseudo-random magnitudes across signs.
            _ => {
                let u = (next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                (u * 4.0) as f32
            }
        };
        let wv = match blk {
            1 => 1.0,
            _ => {
                let u = (next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                (u * 1.5 + 0.25) as f32
            }
        };
        x.push(xv);
        w.push(wv);
    }
    (x, w)
}

fn check_dim(be: &VulkanBackend, dim: usize, label: &str) {
    let rows = 1usize;
    let nblk = dim / 32;
    let eps = 1e-6f32;
    let (x, w) = make_inputs(dim);

    let xbuf = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
    let wbuf = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
    be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be.upload(wbuf.as_ref(), bytemuck::cast_slice(&w)).unwrap();

    // Reference: separate `rmsnorm` + `quant_q8`.
    let y_ref = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(dim, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    // Fused: `rmsnorm_q8` (dispatches `rmsnorm_q8` or `rmsnorm_wide_q8`).
    let y_got = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
    let qa_got = be.alloc(dim, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.rmsnorm(xbuf.as_ref(), wbuf.as_ref(), y_ref.as_ref(), rows, dim, eps);
    rec.quant_q8(
        y_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        rows,
        dim,
    );
    rec.rmsnorm_q8(
        xbuf.as_ref(),
        wbuf.as_ref(),
        y_got.as_ref(),
        qa_got.as_ref(),
        d_got.as_ref(),
        s_got.as_ref(),
        rows,
        dim,
        eps,
    );
    rec.finish().unwrap();

    let mut y_ref_b = vec![0u8; dim * 4];
    let mut y_got_b = vec![0u8; dim * 4];
    let mut qa_ref_b = vec![0u8; dim];
    let mut qa_got_b = vec![0u8; dim];
    let mut d_ref_b = vec![0u8; nblk * 2];
    let mut d_got_b = vec![0u8; nblk * 2];
    let mut s_ref_b = vec![0u8; nblk * 2];
    let mut s_got_b = vec![0u8; nblk * 2];

    be.download(y_ref.as_ref(), &mut y_ref_b).unwrap();
    be.download(y_got.as_ref(), &mut y_got_b).unwrap();
    be.download(qa_ref.as_ref(), &mut qa_ref_b).unwrap();
    be.download(qa_got.as_ref(), &mut qa_got_b).unwrap();
    be.download(d_ref.as_ref(), &mut d_ref_b).unwrap();
    be.download(d_got.as_ref(), &mut d_got_b).unwrap();
    be.download(s_ref.as_ref(), &mut s_ref_b).unwrap();
    be.download(s_got.as_ref(), &mut s_got_b).unwrap();

    assert_eq!(y_got_b, y_ref_b, "{label} dim={dim}: y bits differ");
    assert_eq!(qa_got_b, qa_ref_b, "{label} dim={dim}: qa bits differ");
    assert_eq!(d_got_b, d_ref_b, "{label} dim={dim}: dact bits differ");
    assert_eq!(s_got_b, s_ref_b, "{label} dim={dim}: sact bits differ");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn rmsnorm_q8_matches_separate_rmsnorm_and_quant_q8_bit_for_bit() {
    let mut cfg_narrow = Config::default();
    cfg_narrow.kernels.vulkan.tune.pin("rmsnorm.wide", "false");
    let Some(be_narrow) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg_narrow)))
    else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    for dim in [1024usize, 2048, 4096] {
        check_dim(&be_narrow, dim, "rmsnorm_q8");
    }

    let mut cfg_wide = Config::default();
    cfg_wide.kernels.vulkan.tune.pin("rmsnorm.wide", "true");
    cfg_wide
        .kernels
        .vulkan
        .tune
        .pin("rmsnorm.wide_min_dim", "1024");
    let be_wide = VulkanBackend::new_with(Arc::new(cfg_wide)).unwrap();
    for dim in [1024usize, 2048, 4096] {
        check_dim(&be_wide, dim, "rmsnorm_wide_q8");
    }
    eprintln!(
        "rmsnorm_q8 / rmsnorm_wide_q8 bit-identical to rmsnorm + quant_q8 across 1024, 2048, 4096"
    );
}

fn check_gate_shape(be: &VulkanBackend, n_head: usize, head_dim: usize, in_place: bool) {
    let flat_dim = n_head * head_dim;
    let nblk = flat_dim / 32;
    let eps = 1e-6f32;
    let (x, z) = make_inputs(flat_dim);
    let (_, w) = make_inputs(head_dim);

    let xbuf = be.alloc(flat_dim * 4, BufferUsage::Activations).unwrap();
    let wbuf = be.alloc(head_dim * 4, BufferUsage::Activations).unwrap();
    let zbuf = be.alloc(flat_dim * 4, BufferUsage::Activations).unwrap();
    be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be.upload(wbuf.as_ref(), bytemuck::cast_slice(&w)).unwrap();
    be.upload(zbuf.as_ref(), bytemuck::cast_slice(&z)).unwrap();

    // Reference: separate `rmsnorm_gate` (n_head rows of head_dim) + `quant_q8` (1 row of flat_dim).
    let y_ref = be.alloc(flat_dim * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(flat_dim, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    // Fused: `rmsnorm_gate_q8` (either out-of-place or in-place x == y, matching DeltaNet).
    let y_got = be.alloc(flat_dim * 4, BufferUsage::Activations).unwrap();
    if in_place {
        be.upload(y_got.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    }
    let qa_got = be.alloc(flat_dim, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.rmsnorm_gate(
        xbuf.as_ref(),
        wbuf.as_ref(),
        zbuf.as_ref(),
        y_ref.as_ref(),
        n_head,
        head_dim,
        eps,
    );
    rec.quant_q8(
        y_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        1,
        flat_dim,
    );
    rec.rmsnorm_gate_q8(
        if in_place {
            y_got.as_ref()
        } else {
            xbuf.as_ref()
        },
        wbuf.as_ref(),
        zbuf.as_ref(),
        y_got.as_ref(),
        qa_got.as_ref(),
        d_got.as_ref(),
        s_got.as_ref(),
        n_head,
        head_dim,
        eps,
    );
    rec.finish().unwrap();

    let mut y_ref_b = vec![0u8; flat_dim * 4];
    let mut y_got_b = vec![0u8; flat_dim * 4];
    let mut qa_ref_b = vec![0u8; flat_dim];
    let mut qa_got_b = vec![0u8; flat_dim];
    let mut d_ref_b = vec![0u8; nblk * 2];
    let mut d_got_b = vec![0u8; nblk * 2];
    let mut s_ref_b = vec![0u8; nblk * 2];
    let mut s_got_b = vec![0u8; nblk * 2];

    be.download(y_ref.as_ref(), &mut y_ref_b).unwrap();
    be.download(y_got.as_ref(), &mut y_got_b).unwrap();
    be.download(qa_ref.as_ref(), &mut qa_ref_b).unwrap();
    be.download(qa_got.as_ref(), &mut qa_got_b).unwrap();
    be.download(d_ref.as_ref(), &mut d_ref_b).unwrap();
    be.download(d_got.as_ref(), &mut d_got_b).unwrap();
    be.download(s_ref.as_ref(), &mut s_ref_b).unwrap();
    be.download(s_got.as_ref(), &mut s_got_b).unwrap();

    let mode = if in_place { "in-place" } else { "out-of-place" };
    assert_eq!(
        y_got_b, y_ref_b,
        "rmsnorm_gate_q8 ({mode}) n_head={n_head} head_dim={head_dim}: y bits differ"
    );
    assert_eq!(
        qa_got_b, qa_ref_b,
        "rmsnorm_gate_q8 ({mode}) n_head={n_head} head_dim={head_dim}: qa bits differ"
    );
    assert_eq!(
        d_got_b, d_ref_b,
        "rmsnorm_gate_q8 ({mode}) n_head={n_head} head_dim={head_dim}: dact bits differ"
    );
    assert_eq!(
        s_got_b, s_ref_b,
        "rmsnorm_gate_q8 ({mode}) n_head={n_head} head_dim={head_dim}: sact bits differ"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn rmsnorm_gate_q8_matches_separate_rmsnorm_gate_and_quant_q8_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(Config::default())))
    else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    for (n_head, head_dim) in [(8usize, 64usize), (16, 128), (32, 128), (8, 512)] {
        check_gate_shape(&be, n_head, head_dim, false);
        check_gate_shape(&be, n_head, head_dim, true);
    }
    eprintln!(
        "rmsnorm_gate_q8 bit-identical to rmsnorm_gate + quant_q8 across (8,64), (16,128), (32,128), (8,512)"
    );
}

fn check_hadamard_shape(be: &VulkanBackend, n: usize, block: usize, inverse: bool, in_place: bool) {
    let nblk = n / 32;
    let (x, w) = make_inputs(n);
    let signs: Vec<f32> = w
        .iter()
        .map(|&v| if v >= 0.0 { 1.0 } else { -1.0 })
        .collect();

    let xbuf = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let sbuf = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be.upload(sbuf.as_ref(), bytemuck::cast_slice(&signs))
        .unwrap();

    // Reference: separate `hadamard` + `quant_q8`.
    let y_ref = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(n, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    // Fused: `hadamard_q8` (dispatches `hadamard_s128_q8` or `hadamard_q8`).
    let y_got = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    if in_place {
        be.upload(y_got.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    }
    let qa_got = be.alloc(n, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.hadamard(
        xbuf.as_ref(),
        sbuf.as_ref(),
        y_ref.as_ref(),
        1,
        n,
        block,
        inverse,
    )
    .unwrap();
    rec.quant_q8(
        y_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        1,
        n,
    );
    rec.hadamard_q8(
        if in_place {
            y_got.as_ref()
        } else {
            xbuf.as_ref()
        },
        sbuf.as_ref(),
        y_got.as_ref(),
        qa_got.as_ref(),
        d_got.as_ref(),
        s_got.as_ref(),
        1,
        n,
        block,
        inverse,
    )
    .unwrap();
    rec.finish().unwrap();

    let mut y_ref_b = vec![0u8; n * 4];
    let mut y_got_b = vec![0u8; n * 4];
    let mut qa_ref_b = vec![0u8; n];
    let mut qa_got_b = vec![0u8; n];
    let mut d_ref_b = vec![0u8; nblk * 2];
    let mut d_got_b = vec![0u8; nblk * 2];
    let mut s_ref_b = vec![0u8; nblk * 2];
    let mut s_got_b = vec![0u8; nblk * 2];

    be.download(y_ref.as_ref(), &mut y_ref_b).unwrap();
    be.download(y_got.as_ref(), &mut y_got_b).unwrap();
    be.download(qa_ref.as_ref(), &mut qa_ref_b).unwrap();
    be.download(qa_got.as_ref(), &mut qa_got_b).unwrap();
    be.download(d_ref.as_ref(), &mut d_ref_b).unwrap();
    be.download(d_got.as_ref(), &mut d_got_b).unwrap();
    be.download(s_ref.as_ref(), &mut s_ref_b).unwrap();
    be.download(s_got.as_ref(), &mut s_got_b).unwrap();

    let dir = if inverse { "inv" } else { "fwd" };
    let mode = if in_place { "in-place" } else { "out-of-place" };
    assert_eq!(
        y_got_b, y_ref_b,
        "hadamard_q8 ({dir}, {mode}) n={n} block={block}: y bits differ"
    );
    assert_eq!(
        qa_got_b, qa_ref_b,
        "hadamard_q8 ({dir}, {mode}) n={n} block={block}: qa bits differ"
    );
    assert_eq!(
        d_got_b, d_ref_b,
        "hadamard_q8 ({dir}, {mode}) n={n} block={block}: dact bits differ"
    );
    assert_eq!(
        s_got_b, s_ref_b,
        "hadamard_q8 ({dir}, {mode}) n={n} block={block}: sact bits differ"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn hadamard_q8_matches_separate_hadamard_and_quant_q8_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(Config::default())))
    else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    // Narrow build (`hadamard_s128_q8`, including tail chunks < 128) + wide single-tile
    // (`block=1024`) + wide multi-tile (`block=2048`, `block=4096`).
    for (n, block) in [
        (96usize, 32usize),
        (192, 64),
        (256, 128),
        (1024, 1024),
        (2048, 2048),
        (4096, 4096),
    ] {
        for inverse in [false, true] {
            for in_place in [false, true] {
                check_hadamard_shape(&be, n, block, inverse, in_place);
            }
        }
    }
    eprintln!(
        "hadamard_s128_q8 / hadamard_q8 bit-identical to hadamard + quant_q8 across (96,32), (192,64), (256,128), (1024,1024), (2048,2048), (4096,4096)"
    );
}
