#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for fused `shortconv_q8` and `shortconv_batch_q8` against
//! `shortconv` / `shortconv_batch` followed by `quant_q8`, covering the token-serial and batch
//! paths over several row counts, channel counts and kernel widths.

use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;

fn make_values(len: usize, width: usize, seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut state = 0x9e37_79b9_7f4a_7c15 ^ seed ^ ((width as u64) << 32);
    let mut next_u32 = || -> u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    for i in 0..len {
        let r = i / width.max(1);
        let blk = (i % width.max(1)) / 32;
        let lane = i % 32;
        let v = match (r, blk) {
            (0, 0) => 0.0,
            (_, 1) if r % 2 == 0 => {
                let s = if lane % 2 == 0 { 1.0 } else { -1.0 };
                s * ((lane as f32) + 0.5)
            }
            (_, 2) => {
                if lane == (17 + r) % 32 {
                    127.0 * 3.5 * if r % 2 == 0 { 1.0 } else { -1.0 }
                } else {
                    (lane as f32 - 15.5) * 0.01
                }
            }
            _ => {
                let u = (next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                (u * 10.0) as f32
            }
        };
        out.push(v);
    }
    out
}

fn download_bytes(be: &VulkanBackend, buf: &dyn infr_core::backend::Buffer, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    be.download(buf, &mut out).unwrap();
    out
}

fn check(be: &VulkanBackend, rows: usize, cc: usize, kconv: usize) {
    let n = rows * cc;
    let nblk = n / 32;
    let bcx = make_values(rows * 3 * cc, cc, 0x1111 + rows as u64 + cc as u64);
    let w = make_values(cc * kconv, kconv, 0x2222 + cc as u64)
        .into_iter()
        .map(|v| (v * 0.05).clamp(-0.5, 0.5))
        .collect::<Vec<f32>>();
    let state0 = make_values((kconv - 1) * cc, cc, 0x3333 + rows as u64);

    let xbuf = be
        .alloc(rows * 3 * cc * 4, BufferUsage::Activations)
        .unwrap();
    be.upload(xbuf.as_ref(), bytemuck::cast_slice(&bcx))
        .unwrap();
    let wbuf = be.upload_weight(&w).unwrap();
    let state_ref = be
        .alloc((kconv - 1) * cc * 4, BufferUsage::Activations)
        .unwrap();
    be.upload(state_ref.as_ref(), bytemuck::cast_slice(&state0))
        .unwrap();
    let state_got = be
        .alloc((kconv - 1) * cc * 4, BufferUsage::Activations)
        .unwrap();
    be.upload(state_got.as_ref(), bytemuck::cast_slice(&state0))
        .unwrap();

    let y_ref = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(n, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let y_got = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let qa_got = be.alloc(n, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let batch = rows >= kconv.saturating_sub(1).max(2);
    let rec = be.recorder().unwrap();
    if batch {
        rec.shortconv_batch(
            xbuf.as_ref(),
            wbuf.as_ref(),
            state_ref.as_ref(),
            y_ref.as_ref(),
            rows,
            cc,
            kconv,
        );
    } else {
        rec.shortconv(
            xbuf.as_ref(),
            wbuf.as_ref(),
            state_ref.as_ref(),
            y_ref.as_ref(),
            rows,
            cc,
            kconv,
        );
    }
    rec.quant_q8(
        y_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        rows,
        cc,
    );
    if batch {
        rec.shortconv_batch_q8(
            xbuf.as_ref(),
            wbuf.as_ref(),
            state_got.as_ref(),
            y_got.as_ref(),
            qa_got.as_ref(),
            d_got.as_ref(),
            s_got.as_ref(),
            rows,
            cc,
            kconv,
        );
    } else {
        rec.shortconv_q8(
            xbuf.as_ref(),
            wbuf.as_ref(),
            state_got.as_ref(),
            y_got.as_ref(),
            qa_got.as_ref(),
            d_got.as_ref(),
            s_got.as_ref(),
            rows,
            cc,
            kconv,
        );
    }
    rec.finish().unwrap();

    let label = format!("rows={rows} cc={cc} kconv={kconv} batch={batch}");
    assert_eq!(
        download_bytes(be, y_got.as_ref(), n * 4),
        download_bytes(be, y_ref.as_ref(), n * 4),
        "{label}: y bits differ"
    );
    assert_eq!(
        download_bytes(be, qa_got.as_ref(), n),
        download_bytes(be, qa_ref.as_ref(), n),
        "{label}: qa bits differ"
    );
    assert_eq!(
        download_bytes(be, d_got.as_ref(), nblk * 2),
        download_bytes(be, d_ref.as_ref(), nblk * 2),
        "{label}: dact bits differ"
    );
    assert_eq!(
        download_bytes(be, s_got.as_ref(), nblk * 2),
        download_bytes(be, s_ref.as_ref(), nblk * 2),
        "{label}: sact bits differ"
    );
    assert_eq!(
        download_bytes(be, state_got.as_ref(), (kconv - 1) * cc * 4),
        download_bytes(be, state_ref.as_ref(), (kconv - 1) * cc * 4),
        "{label}: history bits differ"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn shortconv_q8_matches_shortconv_and_quant_q8_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for (cc, kconv) in [(64usize, 4usize), (256, 4), (320, 3)] {
        // Token-serial: below the batch threshold (rows < kconv - 1 or rows == 1).
        for rows in [1usize, 2] {
            if rows < kconv.saturating_sub(1).max(2) {
                check(&be, rows, cc, kconv);
            }
        }
        // Batch: rows >= kconv - 1.
        for rows in [3usize, 4, 8] {
            if rows >= kconv.saturating_sub(1).max(2) {
                check(&be, rows, cc, kconv);
            }
        }
    }
    eprintln!(
        "shortconv_q8 / shortconv_batch_q8 bit-identical to shortconv(_batch) + quant_q8 across \
         token-serial and batch paths, cc 64, 256, 320"
    );
}
