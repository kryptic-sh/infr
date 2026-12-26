//! The layout probe of the 8x8 f32 cooperative-matrix accumulator `attn_flash_cm8` reads.

/// The subgroup the kernel and its probe pin.
pub const CM8_SUBGROUP: u32 = 8;
/// Elements of an 8x8 accumulator a lane holds at [`CM8_SUBGROUP`].
const ELEMS_PER_LANE: usize = 8;
/// Words before the accumulator elements: elements per lane, then the subgroup size.
const HEADER: usize = 2;
/// The `i32` words the probe's output holds: the header, then each lane's elements.
pub const CM8_PROBE_WORDS: usize = HEADER + CM8_SUBGROUP as usize * ELEMS_PER_LANE;

/// The probe's inputs as f16 bits: A, `[8, 16]` row-major, and B, `[16, 8]` column-major, whose
/// product is `C[r][c] = 8*r + c + 1`. Every element is distinct and non-zero, so a value names
/// its place and an element never written shows as the output's zero.
pub fn cm8_probe_inputs() -> (Vec<u16>, Vec<u16>) {
    let bits = |x: usize| half::f16::from_f32(x as f32).to_bits();
    let (mut a, mut b) = (vec![0u16; 8 * 16], vec![0u16; 8 * 16]);
    for i in 0..8 {
        a[i * 16] = bits(1);
        a[i * 16 + 1] = bits(i);
        b[i * 16] = bits(i + 1);
        b[i * 16 + 1] = bits(8);
    }
    (a, b)
}

/// Whether the probe's readback is the layout `attn_flash_cm8.comp` is written for: at a subgroup
/// of 8, element `e` of lane `l` is row `e`, column `l`. `KHR_cooperative_matrix` leaves the
/// mapping to the implementation, so any other answer refuses the kernel, with why.
pub fn check_cm8_layout(out: &[i32]) -> Result<(), String> {
    if out.len() < CM8_PROBE_WORDS {
        return Err(format!(
            "the probe returned {} words, not {CM8_PROBE_WORDS}",
            out.len()
        ));
    }
    if out[0] != ELEMS_PER_LANE as i32 || out[1] != CM8_SUBGROUP as i32 {
        return Err(format!(
            "an 8x8 f32 accumulator gives each lane {} elements at subgroup {}, not \
             {ELEMS_PER_LANE} at {CM8_SUBGROUP}",
            out[0], out[1]
        ));
    }
    for (i, &got) in out[HEADER..CM8_PROBE_WORDS].iter().enumerate() {
        let (lane, e) = (i / ELEMS_PER_LANE, i % ELEMS_PER_LANE);
        let want = (8 * e + lane + 1) as i32;
        if got != want {
            return Err(format!(
                "element {e} of lane {lane} read back as {got}, where row {e}, column {lane} \
                 holds {want}"
            ));
        }
    }
    Ok(())
}
