//! The exact-leaf inputs, on which only the accumulation rounds, and the measurement of each
//! order class over them.

use super::*;

/// The activation scale of the measurement's two large blocks: a block term of `127` times it
/// times the weight's largest code (and, for Q4_K, [`EXACT_Q4K_BIG_SCALE`]) is past 2^25, where an
/// f32's step is 4, so the small terms added to it round.
const EXACT_BIG_SCALE: f32 = 8192.0;

/// The two blocks of each row whose terms are large and of opposite sign.
const EXACT_BIG_BLOCKS: [usize; 2] = [0, 5];

/// The Q4_K sub-block scale of [`EXACT_BIG_BLOCKS`]: its codes reach only 15, so the large terms
/// need it to pass 2^25.
const EXACT_Q4K_BIG_SCALE: u8 = 4;

/// A Q6_K superblock with `d = 1` and every scale 1, holding the codes `q` (−32..=31).
fn encode_q6k(q: &[i8]) -> Vec<u8> {
    assert_eq!(q.len(), 256);
    let mut b = vec![0u8; 210];
    for h in 0..2 {
        for l in 0..32 {
            let v = |part: usize| (i32::from(q[128 * h + 32 * part + l]) + 32) as u8;
            let (v0, v1, v2, v3) = (v(0), v(1), v(2), v(3));
            b[64 * h + l] = (v0 & 0xF) | ((v2 & 0xF) << 4);
            b[64 * h + l + 32] = (v1 & 0xF) | ((v3 & 0xF) << 4);
            b[128 + 32 * h + l] =
                (v0 >> 4) | ((v1 >> 4) << 2) | ((v2 >> 4) << 4) | ((v3 >> 4) << 6);
        }
    }
    b[192..208].fill(1);
    b[208..210].copy_from_slice(&f16::ONE.to_le_bytes());
    b
}

/// A Q4_K superblock with `d = dmin = 1`, holding the codes `q` (0..=15) and, per sub-block, the
/// scale `sc` and minimum `mn` (each under 16, so every packed field holds it whole).
fn encode_q4k(q: &[i8], sc: &[u8], mn: &[u8]) -> Vec<u8> {
    assert_eq!((q.len(), sc.len(), mn.len()), (256, 8, 8));
    assert!(sc.iter().chain(mn).all(|&v| v < 16) && q.iter().all(|&c| (0..16).contains(&c)));
    let mut b = vec![0u8; 144];
    b[0..2].copy_from_slice(&f16::ONE.to_le_bytes());
    b[2..4].copy_from_slice(&f16::ONE.to_le_bytes());
    for j in 0..4 {
        b[4 + j] = sc[j];
        b[8 + j] = mn[j];
        b[12 + j] = sc[4 + j] | (mn[4 + j] << 4);
    }
    for j in 0..8 {
        for e in 0..BLOCK {
            b[16 + 32 * (j / 2) + e] |= (q[32 * j + e] as u8) << (4 * (j % 2));
        }
    }
    b
}

/// `q`, whole blocks of codes, as a weight of `dtype` whose every scale is exact: 1 for Q8_0 and
/// Q6_K; for Q4_K, `d = dmin = 1` and each block's `(sc, mn)` from `scale_min` (its index in `q`'s
/// blocks).
pub(super) fn encode_exact(
    dtype: DType,
    q: &[i8],
    scale_min: impl Fn(usize) -> (u8, u8),
) -> Vec<u8> {
    match dtype {
        DType::Q8_0 => q
            .chunks(BLOCK)
            .flat_map(|c| {
                f16::ONE
                    .to_le_bytes()
                    .into_iter()
                    .chain(c.iter().map(|&v| v as u8))
            })
            .collect(),
        DType::Q6K => q.chunks(256).flat_map(encode_q6k).collect(),
        DType::Q4K => q
            .chunks(256)
            .enumerate()
            .flat_map(|(sb, c)| {
                let (sc, mn): (Vec<u8>, Vec<u8>) = (0..8).map(|j| scale_min(8 * sb + j)).unzip();
                encode_q4k(c, &sc, &mn)
            })
            .collect(),
        other => panic!("no exact encoding of {other:?}"),
    }
}

/// Inputs whose every leaf is exact in f32 and whose sums round, so an output is determined by the
/// order its kernel adds in. Every activation block has a code of ±127 at element 0, against a
/// weight code of 0, which keeps it a fixed point of the quantizer. [`EXACT_BIG_BLOCKS`] take the
/// activation scale [`EXACT_BIG_SCALE`], the opposite code at element 1 against the weight's
/// largest code, and zeros elsewhere: two large terms of opposite sign, and a block sum of zero.
/// Every other block has scale 1 and small codes, so its dequantized sum is a small integer. Weight
/// scales are 1, but for Q4_K's large blocks ([`EXACT_Q4K_BIG_SCALE`]); Q4_K's minimums are 1 to 3,
/// so its minimum terms are small integers too. Returns the activations, the weight tensor's bytes
/// (the case's `w_off` of zero codes first) and the case's weight rows decoded.
pub(super) fn exact_int8_inputs(case: &Int8Case) -> (Vec<f32>, Vec<u8>, Vec<WBlock>) {
    let (m, k, n) = (case.m, case.k, case.n);
    let nb = k / BLOCK;
    let mut rng = Lcg::new(0x0dd8 ^ (m * 131 + k) as u64);
    let mut x = Vec::with_capacity(m * k);
    for _ in 0..m {
        for b in 0..nb {
            if let Some(i) = EXACT_BIG_BLOCKS.iter().position(|&big| big == b) {
                let c: i16 = if i == 0 { 127 } else { -127 };
                x.extend([c, -c].map(|c| f32::from(c) * EXACT_BIG_SCALE));
                x.extend([0.0; BLOCK - 2]);
            } else {
                x.push(127.0);
                x.extend((1..BLOCK).map(|_| f32::from((rng.bits() % 7) as i8 - 3)));
            }
        }
    }
    // The largest weight code, and the small ones: Q6_K's run −32..=31, Q4_K's 0..=15.
    let (big, small_lo) = match case.dtype {
        DType::Q6K => (31, -3),
        DType::Q4K => (15, 0),
        _ => (32, -3),
    };
    let mut q = Vec::with_capacity(n * k);
    for _ in 0..n {
        for b in 0..nb {
            for e in 0..BLOCK {
                q.push(match e {
                    0 => 0,
                    1 if EXACT_BIG_BLOCKS.contains(&b) => big,
                    _ => small_lo + (rng.bits() % 7) as i8,
                });
            }
        }
    }
    let scale_min = |b: usize| {
        let sc = if EXACT_BIG_BLOCKS.contains(&(b % nb)) {
            EXACT_Q4K_BIG_SCALE
        } else {
            1
        };
        (sc, 1 + (b % 3) as u8)
    };
    let rows = encode_exact(case.dtype, &q, scale_min);
    let prefix = encode_exact(case.dtype, &vec![0; case.w_off()], |_| (1, 1));
    (x, tensor_bytes(&prefix, &rows), decode(case.dtype, &rows))
}

/// One kernel per int8 reduction order class, with the case that dispatches it and the K lengths
/// it is measured at: `(class, case, ks)`. The four-output GEMV build is measured where it runs,
/// below [`MMV_O4_MAX_IN_F`] inputs, and the two-output one from there. The Q4_K GEMV classes take
/// only widths where a lane adds at least two blocks, the first of them large: with one block a
/// lane, the minimum term's two associations give the same sum, and a match says nothing.
pub(super) fn int8_order_classes() -> [(&'static str, Int8Case, &'static [usize]); 10] {
    let case = |family, dtype, m, n, no_coopmat, tune, stem| Int8Case {
        family,
        dtype,
        m,
        k: 512,
        n,
        no_coopmat,
        tune,
        stem,
        res: false,
    };
    [
        (
            "int8 lanes 16",
            case(
                "int8_mmv",
                DType::Q8_0,
                1,
                MMV_N,
                false,
                MMV_TUNE,
                "native_mmv_mrow_q8_0_o4_m4",
            ),
            &[512, 1024],
        ),
        (
            "int8 lanes 64",
            case(
                "int8_mmv",
                DType::Q8_0,
                1,
                MMV_N,
                false,
                MMV_TUNE,
                "native_mmv_mrow_q8_0_m4",
            ),
            &[MMV_O4_MAX_IN_F, LONG_K],
        ),
        (
            "int8 sequential",
            case(
                "int8_mmq",
                DType::Q8_0,
                64,
                N,
                true,
                MMQ_TUNE,
                "native_gemm_mmq_q8_0",
            ),
            &[512, LONG_K],
        ),
        (
            "int8 sequential, fma halves",
            case(
                "int8_dp4a",
                DType::Q6K,
                130,
                N,
                true,
                DP4A_TUNE,
                "native_gemm_dp4a_q6k",
            ),
            &[512, LONG_K],
        ),
        (
            "int8 sequential, fma (coopmat)",
            case(
                "int8_i8cm",
                DType::Q8_0,
                64,
                N,
                false,
                I8CM_TUNE,
                "native_gemm_i8cm_q8_0_m",
            ),
            &[512, LONG_K],
        ),
        (
            "int8 lanes 16, min",
            case(
                "int8_mmv",
                DType::Q4K,
                1,
                MMV_N,
                false,
                MMV_TUNE,
                "native_mmv_mrow_q4k_o4_m4_packed_meta",
            ),
            &[1024, 1536],
        ),
        (
            "int8 lanes 64, min",
            case(
                "int8_mmv",
                DType::Q4K,
                1,
                MMV_N,
                false,
                MMV_TUNE,
                "native_mmv_mrow_q4k_m4_packed_meta",
            ),
            &[LONG_K, 6144],
        ),
        (
            "int8 sequential, min",
            case(
                "int8_mmq",
                DType::Q4K,
                64,
                N,
                true,
                MMQ_TUNE,
                "native_gemm_mmq_q4k_streamed",
            ),
            &[512, LONG_K],
        ),
        (
            "int8 sequential, fma min",
            case(
                "int8_dp4a",
                DType::Q4K,
                130,
                N,
                true,
                DP4A_TUNE,
                "native_gemm_dp4a_q4k",
            ),
            &[512, LONG_K],
        ),
        (
            "int8 sequential, fma min (coopmat)",
            case(
                "int8_i8cm",
                DType::Q4K,
                64,
                N,
                false,
                I8CM_TUNE,
                "native_gemm_i8cm_q4k_m",
            ),
            &[512, LONG_K],
        ),
    ]
}

/// For a class whose kernel reassociates the minimum term ([`Term::ScaledThenMinusMin`] on a format
/// with a minimum), on activations `x` and weight rows `w` under the descriptor `prec`: on how
/// many outputs the written form ([`Form::Written`]) gives another sum, or an
/// error where it gives the same sum on every output, which would leave a match with the modelled
/// form saying nothing of which the kernel takes. `None` for every other class. It depends on the
/// inputs alone, so the measurement and
/// [`every_q4k_order_width_tells_the_two_associations_apart`] share it.
pub(super) fn written_form_differs(
    case: &Int8Case,
    prec: &Precision,
    x: &[f32],
    w: &[WBlock],
) -> Result<Option<usize>, String> {
    let order = int8_order_of(case.stem);
    if !(has_min(case.dtype) && order.term == Term::ScaledThenMinusMin) {
        return Ok(None);
    }
    let (rows, min) = quantize_rows(prec, x, case.k)?;
    let mut differ = 0;
    for q in &rows {
        for wr in w.chunks(case.k / BLOCK) {
            let terms = block_terms(q, wr, Some(min))?;
            let (modelled, as_written) = (
                int8_dot_in_order(order, &terms),
                int8_dot_in_form(order.lanes, Form::Written, &terms),
            );
            differ += usize::from(modelled.to_bits() != as_written.to_bits());
        }
    }
    if differ == 0 {
        return Err(format!(
            "`{}` k={}: the written and reassociated forms agree on every output, so a match \
             says nothing of which the kernel takes",
            case.stem, case.k
        ));
    }
    Ok(Some(differ))
}

/// Every output of `case` on the activations `x` and weight rows `w` under the descriptor `prec`,
/// in output order: its exact sum, and the host sum in the order the case's kernel is modelled in.
pub(super) fn order_sums(
    case: &Int8Case,
    prec: &Precision,
    x: &[f32],
    w: &[WBlock],
) -> Result<Vec<(f64, f32)>, String> {
    let (rows, min) = quantize_rows(prec, x, case.k)?;
    let order = int8_order_of(case.stem);
    let mut sums = Vec::with_capacity(case.m * case.n);
    for q in &rows {
        for wr in w.chunks(case.k / BLOCK) {
            let terms = block_terms(q, wr, has_min(case.dtype).then_some(min))?;
            let (exact, _) = exact_and_mag(&terms, halves(case.dtype));
            sums.push((exact, int8_dot_in_order(order, &terms)));
        }
    }
    Ok(sums)
}

/// Whether the output `got`, of exact sum `exact`, is further from it than `widest`'s output is
/// from its own (`widest` is `(exact, model, output)`). A NaN output is further than any other,
/// and stays so.
fn further_from_exact(got: f32, exact: f64, widest: (f64, f32, f32)) -> bool {
    let held = (f64::from(widest.2) - widest.0).abs();
    !held.is_nan() && (got.is_nan() || (f64::from(got) - exact).abs() > held)
}

#[test]
fn a_nan_output_is_the_furthest_from_the_exact_sum() {
    assert!(further_from_exact(f32::NAN, 1.0, (0.0, 0.0, 5.0)));
    assert!(!further_from_exact(9.0, 1.0, (0.0, 0.0, f32::NAN)));
}

/// MEASUREMENT, not a gate: `measure_reduction_orders`' int8 classes. For each, whether the GPU's
/// output equals the host's [`int8_dot_in_order`] in the class's modelled order bit for bit, on
/// [`exact_int8_inputs`], where every leaf is exact and only the accumulation rounds, and which of
/// the term's enumerated forms ([`candidates`]) it equals. On these inputs no product rounds, so a
/// form that differs from another only in what it fuses or how it associates a product gives the
/// same sum: the forms it matches say how the device associates the term's adds, not whether it
/// contracts. What it asserts: the inputs made most sums round, and every class ran or was
/// printed as skipped with why.
pub fn measure_int8_orders() {
    let classes = int8_order_classes();
    let (mut ran, mut skipped) = (0, 0);
    for (class, case, ks) in classes {
        for &k in ks {
            let case = Int8Case { k, ..case };
            let (x, w_bytes, w) = exact_int8_inputs(&case);
            let Some(r) = run_linear(&case.linear(), &x, &w_bytes) else {
                skipped += 1;
                infr_testkit::note_skip(&format_args!(
                    "order {class} (`{}` k={k}): no Vulkan device",
                    case.stem
                ));
                continue;
            };
            let unreachable = unreachable_reason(case.family, &r).map(str::to_string);
            let prec = match unreachable.map_or_else(|| check_dispatch(&r.tags, case.stem), Err) {
                Ok((prec, _)) => prec,
                Err(why) => {
                    skipped += 1;
                    infr_testkit::note_skip(&format_args!(
                        "order {class} (`{}` k={k}): {why}",
                        case.stem
                    ));
                    continue;
                }
            };
            let order = int8_order_of(case.stem);
            let written =
                written_form_differs(&case, &prec, &x, &w).unwrap_or_else(|e| panic!("{e}"));
            let sums = order_sums(&case, &prec, &x, &w).unwrap();
            assert_eq!(r.got.len(), sums.len());
            let (mut differ, mut widest) = (0, (0f64, 0f32, 0f32));
            for (&(exact, host), &got) in sums.iter().zip(&r.got) {
                differ += usize::from(host.to_bits() != got.to_bits());
                if further_from_exact(got, exact, widest) {
                    widest = (exact, host, got);
                }
            }
            let rounded = rounded_of(sums);
            ran += 1;
            let n = case.m * case.n;
            let forms = evaluate(&prec, order, case.dtype, &x, &w, (case.m, k, case.n)).unwrap();
            let figures = order_figures(&r.got, &forms.floors);
            let forms_note = forms_note(&figures);
            let verdict = if differ == 0 {
                "matches bit for bit".to_string()
            } else {
                let (exact, host, got) = widest;
                format!(
                    "{differ} of {n} outputs differ (furthest from exact: {got} where the model \
                     gives {host} and the exact sum is {exact})"
                )
            };
            let written_note = written.map_or(String::new(), |differ| {
                format!("; the written form gives another sum on {differ} of {n}")
            });
            say!(
                "order {class} (`{}` k={k}) on {}: {verdict}; {forms_note}; {rounded} of {n} sums \
                 round{written_note}",
                case.stem,
                r.device
            );
            assert_most_round(rounded, n, &format!("`{}` k={k}", case.stem));
        }
    }
    let measured: usize = classes.iter().map(|c| c.2.len()).sum();
    assert_eq!(
        ran + skipped,
        measured,
        "every int8 class ran or was listed as skipped"
    );
}
