use super::*;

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
