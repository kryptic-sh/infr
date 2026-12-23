//! `kernels/q5k.rs`'s tests.

use super::*;

#[test]
fn q5k_dot_matches_dequant_reference() {
    // Q5_K: 176 bytes / 256 elems. in_f must be a multiple of 256.
    let in_f = 512; // 2 Q5K blocks = 2 super-blocks
    let nb = in_f / 256;
    let mut w = det_bytes(nb * 176, 11);
    for k in 0..nb {
        put_f16(&mut w[k * 176..k * 176 + 2], 0.05); // d
        put_f16(&mut w[k * 176 + 2..k * 176 + 4], 0.01); // dmin
    }
    let wref = dequant_block(DType::Q5K, &w).unwrap();
    let q8 = quantize_q8(&det_x(in_f, 12));
    let got = vec_dot_q5k::<false>(&w, &q8, in_f);
    let want = dot_scalar(&wref, &dequant_q8(&q8));
    assert!(rel_err(got, want) < 1e-3, "q5k: got {got}, want {want}");
}

#[test]
fn q5k_batch_bit_identical_to_single() {
    let in_f = 512;
    let nb = in_f / 256;
    let m = 4usize;
    let mut w = det_bytes(nb * 176, 23);
    for k in 0..nb {
        put_f16(&mut w[k * 176..k * 176 + 2], 0.05);
        put_f16(&mut w[k * 176 + 2..k * 176 + 4], 0.01);
    }
    let q8s: Vec<Q8> = (0..m)
        .map(|r| quantize_q8(&det_x(in_f, 60 + r as u64)))
        .collect();
    let mut batch_out = vec![0f32; m];
    vec_dot_q5k_batch::<false>(&w, &q8s, in_f, &mut batch_out);
    for r in 0..m {
        let want = vec_dot_q5k::<false>(&w, &q8s[r], in_f);
        assert_eq!(
            batch_out[r].to_bits(),
            want.to_bits(),
            "q5k batch[{r}]: got {}, want {}",
            batch_out[r],
            want,
        );
    }
}
