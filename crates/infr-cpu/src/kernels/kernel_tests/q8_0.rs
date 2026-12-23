//! `kernels/q8_0.rs`'s tests.

use super::*;

#[test]
fn q8_0_dot_matches_dequant_reference() {
    // Q8_0: 34 bytes / 32 elems. in_f must be a multiple of 256 (activation super-block size).
    let in_f = 512; // 2 super-blocks = 16 Q8_0 weight blocks
    let nb_w = in_f / 32;
    let mut w = det_bytes(nb_w * 34, 9);
    for k in 0..nb_w {
        put_f16(&mut w[k * 34..k * 34 + 2], 0.03); // d
    }
    let wref = dequant_block(DType::Q8_0, &w).unwrap();
    let q8 = quantize_q8(&det_x(in_f, 10));
    let got = vec_dot_q8_0::<false>(&w, &q8, in_f);
    let want = dot_scalar(&wref, &dequant_q8(&q8));
    assert!(rel_err(got, want) < 1e-3, "q8_0: got {got}, want {want}");
}

#[test]
fn q8_0_batch_bit_identical_to_single() {
    let in_f = 512; // 2 super-blocks = 16 Q8_0 weight blocks
    let nb_w = in_f / 32;
    let m = 6usize;
    let mut w = det_bytes(nb_w * 34, 22);
    for k in 0..nb_w {
        put_f16(&mut w[k * 34..k * 34 + 2], 0.03);
    }
    let q8s: Vec<Q8> = (0..m)
        .map(|r| quantize_q8(&det_x(in_f, 50 + r as u64)))
        .collect();
    let mut batch_out = vec![0f32; m];
    vec_dot_q8_0_batch::<false>(&w, &q8s, in_f, &mut batch_out);
    for r in 0..m {
        let want = vec_dot_q8_0::<false>(&w, &q8s[r], in_f);
        assert_eq!(
            batch_out[r].to_bits(),
            want.to_bits(),
            "q8_0 batch[{r}]: got {}, want {}",
            batch_out[r],
            want,
        );
    }
}

/// Dispatcher-level `#[should_panic]` tests proving short slices panic in release builds on
/// every architecture (SIMD guard on x86_64, slice bounds on NEON/scalar).
#[test]
#[should_panic]
fn vec_dot_q8_0_panics_on_short_activation_in_release() {
    let mut q8 = quantize_q8(&det_x(256, 710));
    q8.qs.pop();
    let w = det_bytes(8 * 34, 711);
    let _ = vec_dot_q8_0::<false>(&w, &q8, 256);
}
