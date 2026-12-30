#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for fused `rmsnorm_q8`, `rmsnorm_wide_q8`, `rmsnorm_gate_q8`,
//! `hadamard_s128_q8`, `hadamard_s512_q8`, `hadamard_s1024_q8` and `hadamard_q8` against separate producer + `quant_q8` dispatches across
//! single-row and multi-row shapes (`rows = 1, 2, 4, 8, 16, 64`).

use std::sync::Arc;

use infr_core::backend::{Backend, BufferUsage};
use infr_core::config::Config;
use infr_vulkan::VulkanBackend;

/// Deterministic input rows and weight covering zeros (including an all-zero 32-element block),
/// negatives, half-way rounding ties, small values and outliers across `rows` distinct rows.
/// `seed` varies the pseudo-random values.
fn make_inputs(rows: usize, dim: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut x = Vec::with_capacity(rows * dim);
    let mut w = Vec::with_capacity(dim);
    let mut state: u64 =
        0x9e37_79b9_7f4a_7c15 ^ ((rows as u64) << 32) ^ (dim as u64) ^ (seed << 16);
    let mut next_u32 = || -> u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    for i in 0..dim {
        let blk = i / 32;
        let wv = match blk {
            1 => 1.0,
            _ => {
                let u = (next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                (u * 1.5 + 0.25) as f32
            }
        };
        w.push(wv);
    }
    for r in 0..rows {
        for i in 0..dim {
            let blk = i / 32;
            let lane = i % 32;
            let xv = match (r, blk) {
                // All-zero block on row 0: amax == 0, inv == 0, d == 0, s == 0.
                (0, 0) => 0.0,
                // Exact ties and alternating signs.
                (_, 1) if r % 2 == 0 => {
                    let s = if lane % 2 == 0 { 1.0 } else { -1.0 };
                    s * ((lane as f32) + 0.5)
                }
                // Block with a large outlier alongside small values.
                (_, 2) => {
                    if lane == (17 + r) % 32 {
                        -127.0 * 3.5 * if r % 2 == 0 { 1.0 } else { -1.0 }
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
            x.push(xv);
        }
    }
    (x, w)
}

fn check_dim(
    be: &VulkanBackend,
    rows: usize,
    dim: usize,
    in_place: bool,
    wide_build: bool,
    seed: u64,
) {
    let total = rows * dim;
    let nblk = total / 32;
    let eps = 1e-6f32;
    let (x, w) = make_inputs(rows, dim, seed);

    let xbuf = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let wbuf = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
    be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be.upload(wbuf.as_ref(), bytemuck::cast_slice(&w)).unwrap();

    // A sharded wide launch (dim > 1024) falls back to the non-wide build when `x` and `y`
    // overlap, so its reference is the narrow build, forced here with two rows.
    let narrow_ref = in_place && wide_build && rows == 1 && dim > 1024;
    let ref_rows = if narrow_ref { 2 } else { rows };
    let ref_total = ref_rows * dim;
    let ref_nblk = ref_total / 32;
    let x_ref = be.alloc(ref_total * 4, BufferUsage::Activations).unwrap();
    be.upload(x_ref.as_ref(), bytemuck::cast_slice(&x)).unwrap();

    // Reference: separate `rmsnorm` + `quant_q8`.
    let y_ref = be.alloc(ref_total * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(ref_total, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(ref_nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(ref_nblk * 2, BufferUsage::Activations).unwrap();

    // Fused: `rmsnorm_q8` (dispatches `rmsnorm_q8` or `rmsnorm_wide_q8`).
    let y_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    if in_place {
        be.upload(y_got.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    }
    let qa_got = be.alloc(total, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.rmsnorm(
        x_ref.as_ref(),
        wbuf.as_ref(),
        y_ref.as_ref(),
        ref_rows,
        dim,
        eps,
    );
    rec.quant_q8(
        y_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        rows,
        dim,
    );
    rec.rmsnorm_q8(
        if in_place {
            y_got.as_ref()
        } else {
            xbuf.as_ref()
        },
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

    let mut y_ref_b = vec![0u8; ref_total * 4];
    let mut y_got_b = vec![0u8; total * 4];
    let mut qa_ref_b = vec![0u8; ref_total];
    let mut qa_got_b = vec![0u8; total];
    let mut d_ref_b = vec![0u8; ref_nblk * 2];
    let mut d_got_b = vec![0u8; nblk * 2];
    let mut s_ref_b = vec![0u8; ref_nblk * 2];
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
    let tag = format!("rmsnorm_q8 ({mode}) rows={rows} dim={dim} seed={seed}");
    assert_eq!(y_got_b, y_ref_b[..total * 4], "{tag}: y bits differ");
    assert_eq!(qa_got_b, qa_ref_b[..total], "{tag}: qa bits differ");
    assert_eq!(d_got_b, d_ref_b[..nblk * 2], "{tag}: dact bits differ");
    assert_eq!(s_got_b, s_ref_b[..nblk * 2], "{tag}: sact bits differ");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn rmsnorm_q8_matches_separate_rmsnorm_and_quant_q8_bit_for_bit() {
    let mut cfg_narrow = Config::default();
    cfg_narrow.kernels.vulkan.tune.pin("rmsnorm.wide", "false");
    let Some(be_narrow) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg_narrow)))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for rows in [1usize, 2, 4, 8, 16, 64] {
        for dim in [1024usize, 1536, 2048, 4096, 8192] {
            check_dim(&be_narrow, rows, dim, false, false, 0);
            check_dim(&be_narrow, rows, dim, true, false, 0);
        }
    }

    let mut cfg_wide = Config::default();
    cfg_wide.kernels.vulkan.tune.pin("rmsnorm.wide", "true");
    cfg_wide
        .kernels
        .vulkan
        .tune
        .pin("rmsnorm.wide_min_dim", "1024");
    let be_wide = VulkanBackend::new_with(Arc::new(cfg_wide)).unwrap();
    for dim in [1024usize, 1152, 1280, 1536, 2048, 3584, 4096, 5120, 8192] {
        // Several seeds: whether the two wide builds round the scale alike depends on the sum.
        for seed in 0..8u64 {
            check_dim(&be_wide, 1, dim, false, true, seed);
            check_dim(&be_wide, 1, dim, true, true, seed);
        }
    }
    eprintln!(
        "rmsnorm_q8 (rows 1, 2, 4, 8, 16, 64, out-of-place and in-place) / rmsnorm_wide_q8 \
         (rows 1, 8 seeds, out-of-place and in-place) bit-identical to rmsnorm + quant_q8 across \
         1024, 1152, 1280, 1536, 2048, 3584, 4096, 5120, 8192"
    );
}

fn check_gate_shape(
    be: &VulkanBackend,
    rows: usize,
    n_head: usize,
    head_dim: usize,
    in_place: bool,
) {
    let flat_dim = n_head * head_dim;
    let total = rows * flat_dim;
    let nblk = total / 32;
    let eps = 1e-6f32;
    let (x, _) = make_inputs(rows, flat_dim, 0);
    let (z, _) = make_inputs(rows, flat_dim, 0);
    let (_, w) = make_inputs(1, head_dim, 0);

    let xbuf = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let wbuf = be.alloc(head_dim * 4, BufferUsage::Activations).unwrap();
    let zbuf = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be.upload(wbuf.as_ref(), bytemuck::cast_slice(&w)).unwrap();
    be.upload(zbuf.as_ref(), bytemuck::cast_slice(&z)).unwrap();

    // Reference: separate `rmsnorm_gate` (`rows * n_head` rows of `head_dim`) + `quant_q8`
    // (`rows` rows of `flat_dim`).
    let y_ref = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(total, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    // Fused: `rmsnorm_gate_q8` (either out-of-place or in-place x == y, matching DeltaNet).
    let y_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    if in_place {
        be.upload(y_got.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    }
    let qa_got = be.alloc(total, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.rmsnorm_gate(
        xbuf.as_ref(),
        wbuf.as_ref(),
        zbuf.as_ref(),
        y_ref.as_ref(),
        rows * n_head,
        head_dim,
        eps,
    );
    rec.quant_q8(
        y_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        rows,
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
        rows * n_head,
        head_dim,
        eps,
    );
    rec.finish().unwrap();

    let mut y_ref_b = vec![0u8; total * 4];
    let mut y_got_b = vec![0u8; total * 4];
    let mut qa_ref_b = vec![0u8; total];
    let mut qa_got_b = vec![0u8; total];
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
        "rmsnorm_gate_q8 ({mode}) rows={rows} n_head={n_head} head_dim={head_dim}: y bits differ"
    );
    assert_eq!(
        qa_got_b, qa_ref_b,
        "rmsnorm_gate_q8 ({mode}) rows={rows} n_head={n_head} head_dim={head_dim}: qa bits differ"
    );
    assert_eq!(
        d_got_b, d_ref_b,
        "rmsnorm_gate_q8 ({mode}) rows={rows} n_head={n_head} head_dim={head_dim}: dact bits differ"
    );
    assert_eq!(
        s_got_b, s_ref_b,
        "rmsnorm_gate_q8 ({mode}) rows={rows} n_head={n_head} head_dim={head_dim}: sact bits differ"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn rmsnorm_gate_q8_matches_separate_rmsnorm_gate_and_quant_q8_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(Config::default())))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for rows in [1usize, 2, 4, 8, 16, 64] {
        for (n_head, head_dim) in [(8usize, 64usize), (16, 128), (32, 128), (8, 512)] {
            check_gate_shape(&be, rows, n_head, head_dim, false);
            check_gate_shape(&be, rows, n_head, head_dim, true);
        }
    }
    eprintln!(
        "rmsnorm_gate_q8 bit-identical to rmsnorm_gate + quant_q8 across rows 1, 2, 4, 8, 16, 64 \
         and (8,64), (16,128), (32,128), (8,512)"
    );
}

fn check_hadamard_shape(
    be: &VulkanBackend,
    rows: usize,
    n: usize,
    block: usize,
    inverse: bool,
    in_place: bool,
) {
    let total = rows * n;
    let nblk = total / 32;
    let (x, w) = make_inputs(rows, n, 0);
    let signs: Vec<f32> = w
        .iter()
        .map(|&v| if v >= 0.0 { 1.0 } else { -1.0 })
        .collect();

    let xbuf = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let sbuf = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be.upload(sbuf.as_ref(), bytemuck::cast_slice(&signs))
        .unwrap();

    // Reference: separate `hadamard` + `quant_q8`.
    let y_ref = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(total, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    // Fused: `hadamard_q8` (dispatches `hadamard_s128_q8`, `hadamard_s512_q8`, `hadamard_s1024_q8`
    // or `hadamard_q8`).
    let y_got = be.alloc(total * 4, BufferUsage::Activations).unwrap();
    if in_place {
        be.upload(y_got.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    }
    let qa_got = be.alloc(total, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.hadamard(
        xbuf.as_ref(),
        sbuf.as_ref(),
        y_ref.as_ref(),
        rows,
        n,
        block,
        inverse,
        None,
    )
    .unwrap();
    rec.quant_q8(
        y_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        rows,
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
        rows,
        n,
        block,
        inverse,
        None,
    )
    .unwrap();
    rec.finish().unwrap();

    let mut y_ref_b = vec![0u8; total * 4];
    let mut y_got_b = vec![0u8; total * 4];
    let mut qa_ref_b = vec![0u8; total];
    let mut qa_got_b = vec![0u8; total];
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
        "hadamard_q8 ({dir}, {mode}) rows={rows} n={n} block={block}: y bits differ"
    );
    assert_eq!(
        qa_got_b, qa_ref_b,
        "hadamard_q8 ({dir}, {mode}) rows={rows} n={n} block={block}: qa bits differ"
    );
    assert_eq!(
        d_got_b, d_ref_b,
        "hadamard_q8 ({dir}, {mode}) rows={rows} n={n} block={block}: dact bits differ"
    );
    assert_eq!(
        s_got_b, s_ref_b,
        "hadamard_q8 ({dir}, {mode}) rows={rows} n={n} block={block}: sact bits differ"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn hadamard_q8_matches_separate_hadamard_and_quant_q8_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(Config::default())))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    // Narrow build (`hadamard_s128_q8`, including tail chunks < 128) + the shuffle builds
    // (`block=512`, `block=1024`; the wide one in a single tile where the device does not run
    // them) + wide multi-tile (`block=2048`, `block=4096`).
    for rows in [1usize, 2, 4, 8, 16, 64] {
        for (n, block) in [
            (96usize, 32usize),
            (192, 64),
            (256, 128),
            (512, 512),
            (1024, 1024),
            (2048, 2048),
            (4096, 4096),
        ] {
            for inverse in [false, true] {
                for in_place in [false, true] {
                    check_hadamard_shape(&be, rows, n, block, inverse, in_place);
                }
            }
        }
    }
    eprintln!(
        "hadamard_s128_q8 / hadamard_s512_q8 / hadamard_s1024_q8 / hadamard_q8 bit-identical to \
         hadamard + quant_q8 across rows 1, 2, 4, 8, 16, 64 and (96,32), (192,64), (256,128), \
         (512,512), (1024,1024), (2048,2048), (4096,4096)"
    );
}

/// In-place `rmsnorm_q8` (`x == y`, as DeepSeek V4's in-place `q_a_norm` runs it) against the
/// same call with separate buffers, bit for bit, when `rmsnorm.wide_min_dim` is lowered to 288
/// at dims 288, 512, 768 and 1024. The wide build is used in place only up to `dim = 1024`
/// (`split == 1`); past that the recorder falls back to the non-wide single-workgroup build, so
/// this exercises the wide build in place across all unsharded widths.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn rmsnorm_q8_in_place_matches_out_of_place_bit_for_bit() {
    let mut cfg = Config::default();
    cfg.kernels.vulkan.tune.pin("rmsnorm.wide", "true");
    cfg.kernels.vulkan.tune.pin("rmsnorm.wide_min_dim", "288");
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg))) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for dim in [288usize, 512, 768, 1024] {
        let rows = 1usize;
        let total = rows * dim;
        let nblk = total / 32;
        let eps = 1e-6f32;
        let (x, w) = make_inputs(rows, dim, 0);
        let wbuf = be.alloc(dim * 4, BufferUsage::Activations).unwrap();
        be.upload(wbuf.as_ref(), bytemuck::cast_slice(&w)).unwrap();

        // Out-of-place: x -> y_sep.
        let xbuf = be.alloc(total * 4, BufferUsage::Activations).unwrap();
        be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
        let y_sep = be.alloc(total * 4, BufferUsage::Activations).unwrap();
        let qa_sep = be.alloc(total, BufferUsage::Activations).unwrap();
        let d_sep = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let s_sep = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

        // In-place: x_in is both input and output.
        let x_in = be.alloc(total * 4, BufferUsage::Activations).unwrap();
        be.upload(x_in.as_ref(), bytemuck::cast_slice(&x)).unwrap();
        let qa_in = be.alloc(total, BufferUsage::Activations).unwrap();
        let d_in = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let s_in = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

        let rec = be.recorder().unwrap();
        rec.rmsnorm_q8(
            xbuf.as_ref(),
            wbuf.as_ref(),
            y_sep.as_ref(),
            qa_sep.as_ref(),
            d_sep.as_ref(),
            s_sep.as_ref(),
            rows,
            dim,
            eps,
        );
        rec.rmsnorm_q8(
            x_in.as_ref(),
            wbuf.as_ref(),
            x_in.as_ref(),
            qa_in.as_ref(),
            d_in.as_ref(),
            s_in.as_ref(),
            rows,
            dim,
            eps,
        );
        rec.finish().unwrap();
        let built = be.built_kernel_names();
        if !built.contains(&"rmsnorm_wide_q8") {
            infr_testkit::note_skip(&format_args!(
                "device does not admit rmsnorm_wide_q8 (built: {built:?})"
            ));
            return;
        }
        assert!(
            !built.contains(&"rmsnorm_q8"),
            "rmsnorm_q8 in-place dim={dim}: the narrow build ran (built: {built:?})"
        );

        let mut y_sep_b = vec![0u8; total * 4];
        let mut y_in_b = vec![0u8; total * 4];
        let mut qa_sep_b = vec![0u8; total];
        let mut qa_in_b = vec![0u8; total];
        let mut d_sep_b = vec![0u8; nblk * 2];
        let mut d_in_b = vec![0u8; nblk * 2];
        let mut s_sep_b = vec![0u8; nblk * 2];
        let mut s_in_b = vec![0u8; nblk * 2];
        be.download(y_sep.as_ref(), &mut y_sep_b).unwrap();
        be.download(x_in.as_ref(), &mut y_in_b).unwrap();
        be.download(qa_sep.as_ref(), &mut qa_sep_b).unwrap();
        be.download(qa_in.as_ref(), &mut qa_in_b).unwrap();
        be.download(d_sep.as_ref(), &mut d_sep_b).unwrap();
        be.download(d_in.as_ref(), &mut d_in_b).unwrap();
        be.download(s_sep.as_ref(), &mut s_sep_b).unwrap();
        be.download(s_in.as_ref(), &mut s_in_b).unwrap();

        assert_eq!(
            y_in_b, y_sep_b,
            "rmsnorm_q8 in-place dim={dim}: y bits differ"
        );
        assert_eq!(
            qa_in_b, qa_sep_b,
            "rmsnorm_q8 in-place dim={dim}: qa bits differ"
        );
        assert_eq!(
            d_in_b, d_sep_b,
            "rmsnorm_q8 in-place dim={dim}: dact bits differ"
        );
        assert_eq!(
            s_in_b, s_sep_b,
            "rmsnorm_q8 in-place dim={dim}: sact bits differ"
        );
    }
    eprintln!("rmsnorm_q8 in-place == out-of-place bit for bit at dims 288, 512, 768, 1024");
}
