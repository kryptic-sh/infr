//! The layout probe of the int8 cooperative-matrix accumulator: its inputs and its verdict.

// ── int8 coopmat accumulator fragment layout ─────────────────────────────────────────────────────

/// Elements of a 16x16 accumulator each lane owns at subgroup size 32 (256 elements / 32 lanes).
/// `native_gemm_i8cm_q8_0.comp` unrolls its in-fragment epilogue over exactly this many.
pub(super) const FRAG_ELEMS_PER_LANE: i32 = 8;
/// The subgroup size the int8 coopmat kernel is pinned to (`kernel_sg(..., 32)`) and whose lane
/// numbering its `lane>>4` / `lane&15` mapping is written for.
pub(super) const FRAG_SUBGROUP: i32 = 32;
/// Header words the layout probe writes before the accumulator components: `[0]` elements per
/// lane, `[1]` subgroup size.
pub(crate) const FRAG_PROBE_HEADER: usize = 2;
/// Total i32 words the layout probe's output buffer holds: the header, then every lane's
/// components, lane-major.
pub(crate) const FRAG_PROBE_WORDS: usize =
    FRAG_PROBE_HEADER + (FRAG_SUBGROUP * FRAG_ELEMS_PER_LANE) as usize;

/// The known-answer inputs for the accumulator-layout probe: `(A row-major, B column-major)`, each
/// 16x16 int8, laid out exactly as `coopmat_i8_layout.comp` loads them.
///
/// `A[r][k] = [1, r, 0…]`, `B[k][c] = [c+1, 16, 0…]`, so the product is
/// `C[r][c] = 16*r + c + 1` — every element DISTINCT (so a component's value names the element it
/// holds) and every element NON-ZERO (a component the probe never writes stays at the output
/// buffer's zero-init and is therefore caught too).
pub(crate) fn frag_probe_inputs() -> (Vec<i8>, Vec<i8>) {
    let mut a = vec![0i8; 16 * 16];
    let mut b = vec![0i8; 16 * 16];
    for r in 0..16i8 {
        a[r as usize * 16] = 1; // A[r][0] = 1
        a[r as usize * 16 + 1] = r; // A[r][1] = r
    }
    for c in 0..16i8 {
        b[c as usize * 16] = c + 1; // B[0][c] = c+1 (column-major: b[c*16 + k])
        b[c as usize * 16 + 1] = 16; // B[1][c] = 16
    }
    (a, b)
}

/// The known product the probe must reproduce: `C[row][col]`.
pub(crate) fn frag_probe_expected(row: usize, col: usize) -> i32 {
    16 * row as i32 + col as i32 + 1
}

/// How a device lays out the 16x16 SINT32 accumulator fragment of an int8 cooperative matrix at
/// subgroup size 32: which matrix element accumulator component `csub[i]` of lane `lane` holds.
/// In both layouts the column is `lane & 15` and each half of the subgroup (`lane >> 4`) owns
/// eight rows; they differ in which eight.
///
/// The int8 coopmat GEMMs (`native_gemm_i8cm_q8_0.comp`, `native_gemm_i8cm_kq.comp`) have one
/// build per layout: the default one for [`Self::Rdna3Interleaved`] and the `-DI8CM_GFX12` one for
/// [`Self::Gfx12Blocked`]. The probe ([`check_i8_coopmat_layout`]) decides which a device gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum I8cmLayout {
    /// `row = 2*i + (lane >> 4)`: the two halves interleave row by row. RDNA3, under RADV and the
    /// AMD proprietary driver.
    Rdna3Interleaved,
    /// `row = 8*(lane >> 4) + i`: each half owns a contiguous block of eight rows. gfx12 (RDNA4),
    /// under RADV and the AMD proprietary driver.
    Gfx12Blocked,
}

impl I8cmLayout {
    /// Every layout a GEMM build exists for, in the order the probe tries them.
    pub(crate) const ALL: [I8cmLayout; 2] =
        [I8cmLayout::Rdna3Interleaved, I8cmLayout::Gfx12Blocked];

    /// The `(row, col)` of accumulator component `i` of `lane` under this layout.
    pub(crate) fn element(self, lane: usize, i: usize) -> (usize, usize) {
        let half = lane >> 4;
        let row = match self {
            I8cmLayout::Rdna3Interleaved => 2 * i + half,
            I8cmLayout::Gfx12Blocked => 8 * half + i,
        };
        (row, lane & 15)
    }

    /// A short name for log lines.
    pub(crate) fn name(self) -> &'static str {
        match self {
            I8cmLayout::Rdna3Interleaved => "RDNA3 interleaved (row = 2*i + (lane>>4))",
            I8cmLayout::Gfx12Blocked => "gfx12 blocked (row = 8*(lane>>4) + i)",
        }
    }
}

/// Classify a layout-probe readback: which [`I8cmLayout`] does this device lay its int8 coopmat
/// accumulator out in, if any?
///
/// The probe shader multiplies [`frag_probe_inputs`] and writes each lane's raw `csub[i]` to
/// word `FRAG_PROBE_HEADER + lane*8 + i`. Every product element is distinct and non-zero
/// ([`frag_probe_expected`]), so a value names the `(row, col)` it came from, and the readback is
/// the device's whole component-to-element map. `KHR_cooperative_matrix` fixes that map per
/// IMPLEMENTATION, not across implementations, so a map that matches no layout a GEMM build exists
/// for refuses the tier with the reason: the alternative is plausible wrong numbers on hardware
/// nobody here has tested.
pub(crate) fn check_i8_coopmat_layout(out: &[i32]) -> Result<I8cmLayout, String> {
    if out.len() < FRAG_PROBE_WORDS {
        return Err(format!(
            "layout probe returned {} words, expected {FRAG_PROBE_WORDS}",
            out.len()
        ));
    }
    if out[0] != FRAG_ELEMS_PER_LANE {
        return Err(format!(
            "this device's 16x16 int32 coopmat accumulator gives each lane {} elements, but the \
             kernel's in-fragment epilogue is written for {FRAG_ELEMS_PER_LANE}",
            out[0]
        ));
    }
    if out[1] != FRAG_SUBGROUP {
        return Err(format!(
            "the layout probe ran at subgroup size {}, not the {FRAG_SUBGROUP} the kernel pins — \
             its lane->(row,col) arithmetic does not hold at any other width",
            out[1]
        ));
    }
    // Decode every component to the element it holds.
    let lanes = FRAG_SUBGROUP as usize;
    let per_lane = FRAG_ELEMS_PER_LANE as usize;
    let mut held = Vec::with_capacity(lanes * per_lane);
    for lane in 0..lanes {
        for i in 0..per_lane {
            let v = out[FRAG_PROBE_HEADER + lane * per_lane + i];
            if !(1..=256).contains(&v) {
                return Err(format!(
                    "lane {lane} accumulator element {i} read back as {v}, which is no element of \
                     the probe's 16x16 product: this driver's int8 coopmat multiply is wrong or \
                     the element was never written"
                ));
            }
            let at = (v as usize - 1) / 16;
            held.push((at, (v as usize - 1) % 16));
        }
    }
    for layout in I8cmLayout::ALL {
        if (0..lanes * per_lane).all(|k| held[k] == layout.element(k / per_lane, k % per_lane)) {
            return Ok(layout);
        }
    }
    // Name the first component that departs from the layout closest to the readback.
    let mismatches = |l: I8cmLayout| {
        (0..lanes * per_lane)
            .filter(|&k| held[k] != l.element(k / per_lane, k % per_lane))
            .count()
    };
    let closest = I8cmLayout::ALL
        .into_iter()
        .min_by_key(|&l| mismatches(l))
        .expect("at least one layout");
    let k = (0..lanes * per_lane)
        .find(|&k| held[k] != closest.element(k / per_lane, k % per_lane))
        .expect("a mismatch, or the layout would have matched");
    let (lane, i) = (k / per_lane, k % per_lane);
    let (row, col) = held[k];
    let (want_row, want_col) = closest.element(lane, i);
    Err(format!(
        "lane {lane} accumulator element {i} holds C[{row}][{col}], where the closest known \
         layout, {}, puts C[{want_row}][{want_col}] ({} of {} elements differ) — this driver \
         lays a 16x16 SINT32 accumulator fragment out in a way no int8 coopmat GEMM build reads",
        closest.name(),
        mismatches(closest),
        lanes * per_lane,
    ))
}
