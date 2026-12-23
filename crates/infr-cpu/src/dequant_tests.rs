use super::*;

/// B133: with `general.alignment` below 4 an F32 or I32 tensor can start at an address that is
/// not 4-aligned; reading it must decode, not panic in a cast.
#[test]
fn misaligned_tensor_bytes_decode() {
    let want = [1.5f32, -2.0, 3.25];
    let mut buf = vec![0u8; size_of_val(&want) + 4];
    let start = (1..4)
        .find(|&o| !(buf.as_ptr() as usize + o).is_multiple_of(4))
        .unwrap();
    let end = start + size_of_val(&want);
    for (i, v) in want.iter().enumerate() {
        buf[start + 4 * i..start + 4 * (i + 1)].copy_from_slice(&v.to_le_bytes());
    }
    assert_eq!(bytes_to_f32(&buf[start..end], DType::F32), want);
    assert_eq!(&*f32_row(&buf[start..end]), &want[..]);
    for (i, v) in [7i32, -1, 3].iter().enumerate() {
        buf[start + 4 * i..start + 4 * (i + 1)].copy_from_slice(&v.to_le_bytes());
    }
    assert_eq!(bytes_to_f32(&buf[start..end], DType::I32), [7.0, -1.0, 3.0]);
}
