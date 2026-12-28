//! What the attention order measurement ([`measure_attention_orders`]) compares, and the checks of
//! its classes that need no device, so that they hold in every run.

use super::*;

/// The query rows of `case` that the measurement compares: those that attend a power of two keys,
/// whose normalisation is exact.
fn compared_rows(case: &AttnCase) -> Vec<usize> {
    (0..case.rows)
        .filter(|row| (case.pos() + row + 1).is_power_of_two())
        .collect()
}

/// The values a head of `case` puts out.
fn head_width(case: &AttnCase) -> usize {
    if matches!(case.kind, Kind::Mla { .. }) {
        MLA_VHD
    } else {
        case.hd
    }
}

/// The indices of the outputs of `case` that the measurement compares: those of the
/// [`compared_rows`].
pub(super) fn compared_outputs(case: &AttnCase) -> Vec<usize> {
    let row_len = case.nh * head_width(case);
    compared_rows(case)
        .into_iter()
        .flat_map(|row| row * row_len..(row + 1) * row_len)
        .collect()
}

/// The families the tests below check the measurement's inputs of.
const CHECKED_FAMILIES: [&str; 6] = [
    "attn_decode",
    "attn_mrows",
    "attn_flash",
    "attn_nc_fa",
    "attn_mla",
    "attn_online",
];

/// Every class of the measurement is a case the families run, so the kernel it expects is one they
/// check is dispatched: the measurement holds no route of its own.
#[test]
fn every_attention_order_class_is_a_case_its_family_runs() {
    let cases = cases();
    for (class, case) in attn_order_classes() {
        assert!(
            cases.contains(&case),
            "{class}: `{}` {} is no case of `{}`, so only the measurement would check its route",
            case.stem,
            case.label(),
            case.family
        );
        assert!(CHECKED_FAMILIES.contains(&case.family), "{class}");
    }
}

/// Fails unless the inputs of every class of `family` make most of the compared sums round, for
/// every kernel a device may take for the class, on every coopmat unit its floor tells apart and
/// under every descriptor the kernel's row allows.
///
/// Q is zero in [`exact_inputs`], so the heads of one KV head put out the same values: one head
/// each is evaluated.
fn assert_attention_inputs_round(family: &str) {
    let mut checked = 0;
    for (class, case) in attn_order_classes() {
        if case.family != family {
            continue;
        }
        let case = AttnCase {
            nh: case.nkv,
            ..case
        };
        let inp = exact_inputs(&case);
        let rows = compared_rows(&case);
        let n = rows.len() * case.nh * head_width(&case);
        assert!(n > 0, "{class}: no output is compared");
        // A flash build's tile follows the device's shared memory: the smallest and the largest.
        let mut stems = vec![expected_stem(&case, 0, false)];
        let large = expected_stem(&case, u32::MAX, false);
        if !stems.contains(&large) {
            stems.push(large);
        }
        // Only the flash tiles run on the matrix unit, and RDNA4's is floored as an unmodelled one.
        let units: &[CoopmatUnit] = if family == "attn_flash" {
            &[CoopmatUnit::Unmodelled, CoopmatUnit::Rdna3]
        } else {
            &[CoopmatUnit::Unmodelled]
        };
        for stem in stems {
            let scale = scale_f32(case.hd);
            for &prec in row_of(TABLE, &stem).unwrap().allowed {
                for &unit in units {
                    let ran = Ran {
                        stem: &stem,
                        chunk: crate::attn_chunk::static_chunk(case.kv, decode_min_chunk()),
                        unit,
                        rows: Some(&rows),
                    };
                    let (reference, floor, _) =
                        reference_and_floor(&case, &inp, ran, &prec, scale, f64::from(scale))
                            .unwrap_or_else(|why| panic!("{class}: {why}"));
                    assert_eq!((reference.want.len(), floor.len()), (n, n), "{class}");
                    let rounded = rounded_of(reference.want.iter().copied().zip(floor));
                    assert_most_round(rounded, n, &format!("{class} (`{stem}`, {unit:?})"));
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 0, "no class of `{family}` was checked");
}

#[test]
fn the_inputs_of_every_measured_decode_order_make_most_sums_round() {
    assert_attention_inputs_round("attn_decode");
}

#[test]
fn the_inputs_of_every_measured_mrows_order_make_most_sums_round() {
    assert_attention_inputs_round("attn_mrows");
}

#[test]
fn the_inputs_of_every_measured_flash_order_make_most_sums_round() {
    assert_attention_inputs_round("attn_flash");
}

#[test]
fn the_inputs_of_every_measured_nc_fa_order_make_most_sums_round() {
    assert_attention_inputs_round("attn_nc_fa");
}

#[test]
fn the_inputs_of_every_measured_mla_order_make_most_sums_round() {
    assert_attention_inputs_round("attn_mla");
}

#[test]
fn the_inputs_of_every_measured_online_order_make_most_sums_round() {
    assert_attention_inputs_round("attn_online");
}

/// The chunk floor [`DECODE_TUNE`] pins, which the classes that read a chunk run with.
fn decode_min_chunk() -> usize {
    DECODE_TUNE[0].1.parse().expect("a chunk floor")
}
