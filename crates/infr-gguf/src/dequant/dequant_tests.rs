use super::*;
use infr_core::DType;

/// The loader widens f16 and bf16 norm weights through `dequant_block`, relying on the result
/// being the same number. For every one of the 65536 bit patterns: an f16 widens to exactly
/// `half`'s own f32 for it (bit for bit), a bf16 is the top half of its f32, and a NaN stays a
/// NaN in both.
#[test]
fn half_widening_to_f32_is_exact_for_every_bit_pattern() {
    let bytes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let f16 = dequant_block(infr_core::DType::F16, &bytes).unwrap();
    let bf16 = dequant_block(infr_core::DType::Bf16, &bytes).unwrap();
    assert_eq!((f16.len(), bf16.len()), (65536, 65536));
    for bits in 0..=u16::MAX {
        let (h, b) = (f16[bits as usize], bf16[bits as usize]);
        let want = half::f16::from_bits(bits).to_f32();
        if want.is_nan() {
            assert!(h.is_nan(), "f16 {bits:#06x} is a NaN");
        } else {
            assert_eq!(h.to_bits(), want.to_bits(), "f16 {bits:#06x}");
        }
        let want = f32::from_bits(u32::from(bits) << 16);
        if want.is_nan() {
            assert!(b.is_nan(), "bf16 {bits:#06x} is a NaN");
        } else {
            assert_eq!(b.to_bits(), want.to_bits(), "bf16 {bits:#06x}");
        }
    }
}

/// B133: a tensor slice of the mapping is only as aligned as its offset, so the F32 arm must
/// decode a misaligned slice instead of panicking in a cast.
#[test]
fn f32_decodes_a_misaligned_slice() {
    let want = [1.5f32, -2.0, 3.25];
    let mut buf = vec![0u8; size_of_val(&want) + 4];
    let start = (1..4)
        .find(|&o| !(buf.as_ptr() as usize + o).is_multiple_of(4))
        .unwrap();
    for (i, v) in want.iter().enumerate() {
        buf[start + 4 * i..start + 4 * (i + 1)].copy_from_slice(&v.to_le_bytes());
    }
    let y = dequant_block(
        infr_core::DType::F32,
        &buf[start..start + size_of_val(&want)],
    );
    assert_eq!(y.unwrap(), want);
}

/// The refusal of a `len`-byte slice of `dtype`.
fn refusal(dtype: DType, len: usize) -> String {
    dequant_block(dtype, &vec![0; len])
        .expect_err("must be refused")
        .to_string()
}

#[test]
fn a_float_slice_ending_inside_an_element_is_refused() {
    assert_eq!(
        refusal(DType::F32, 6),
        "F32 slice of 6 bytes is not whole 4-byte elements"
    );
    assert_eq!(
        refusal(DType::F16, 5),
        "F16 slice of 5 bytes is not whole 2-byte elements"
    );
    assert_eq!(
        refusal(DType::Bf16, 3),
        "Bf16 slice of 3 bytes is not whole 2-byte elements"
    );
}

#[test]
fn an_affine_slice_ending_inside_a_block_is_refused() {
    assert_eq!(
        refusal(DType::Q4_0, 19),
        "Q4_0 slice of 19 bytes is not whole 18-byte blocks"
    );
}

#[test]
fn a_codebook_slice_ending_inside_a_block_is_refused() {
    assert_eq!(
        refusal(DType::Iq4Nl, 17),
        "Iq4Nl slice of 17 bytes is not whole 18-byte blocks"
    );
}

#[test]
fn a_factored_decode_of_a_cut_block_is_refused() {
    let e = dequant_factored(DType::Q4K, &[0; 145])
        .err()
        .expect("must be refused")
        .to_string();
    assert_eq!(e, "Q4K slice of 145 bytes is not whole 144-byte blocks");
}
