//! Each int8 kernel's order, and the forms of its block term a driver may take.

use super::*;

/// The forms of Q4_K's one-scale term with its minimum, the adopted [`Form::MinAfter`] first.
const MIN_FORMS: [(&str, Form); 9] = [
    ("min after", Form::MinAfter),
    (WRITTEN, Form::Written),
    ("as written, dot fused", Form::WrittenDotFused),
    ("as written, min fused", Form::WrittenMinFused),
    ("min after, dot fused", Form::MinAfterDotFused),
    ("min after, min fused", Form::MinAfterMinFused),
    ("min after, both fused", Form::MinAfterBothFused),
    (
        "as written, dot product reassociated",
        Form::WrittenDotFirst,
    ),
    (
        "min after, dot product reassociated",
        Form::MinAfterDotFirst,
    ),
];

/// A symmetric format's one-scale term (`m = 0`): as written, its add contracted, or its product
/// reassociated.
const SCALED_FORMS: [(&str, Form); 3] = [
    (WRITTEN, Form::MinAfter),
    (FUSED, Form::MinAfterDotFused),
    ("dot product reassociated", Form::MinAfterDotFirst),
];

const HALVES_FORMS: [(&str, Form); 6] = [
    (
        WRITTEN,
        Form::Halves {
            inner: HalfFused::Neither,
            outer_fused: false,
        },
    ),
    (
        "first half fused",
        Form::Halves {
            inner: HalfFused::First,
            outer_fused: false,
        },
    ),
    (
        "second half fused",
        Form::Halves {
            inner: HalfFused::Second,
            outer_fused: false,
        },
    ),
    (
        "outer fused",
        Form::Halves {
            inner: HalfFused::Neither,
            outer_fused: true,
        },
    ),
    (
        "outer and first half fused",
        Form::Halves {
            inner: HalfFused::First,
            outer_fused: true,
        },
    ),
    (
        "outer and second half fused",
        Form::Halves {
            inner: HalfFused::Second,
            outer_fused: true,
        },
    ),
];

const fn each_added(fused: [bool; 2], dot_first: bool) -> Form {
    Form::EachAdded { fused, dot_first }
}

const EACH_ADDED_FORMS: [(&str, Form); 5] = [
    (WRITTEN, each_added([false; 2], false)),
    (FUSED, each_added([true; 2], false)),
    ("first half fused", each_added([true, false], false)),
    ("second half fused", each_added([false, true], false)),
    ("dot product reassociated", each_added([false; 2], true)),
];

const FMA_MIN_FORMS: [(&str, Form); 4] = [
    (
        WRITTEN,
        Form::FmaMin {
            dot_split: false,
            min_split: false,
        },
    ),
    (
        "dot fma split",
        Form::FmaMin {
            dot_split: true,
            min_split: false,
        },
    ),
    (
        "min fma split",
        Form::FmaMin {
            dot_split: false,
            min_split: true,
        },
    ),
    (
        "both fmas split",
        Form::FmaMin {
            dot_split: true,
            min_split: true,
        },
    ),
];

/// A symmetric format's fma term: its second fma adds zero, so only the first can round apart.
const FMA_SCALED_FORMS: [(&str, Form); 2] = [FMA_MIN_FORMS[0], FMA_MIN_FORMS[1]];

const FMA_HALVES_FORMS: [(&str, Form); 4] = [
    (
        WRITTEN,
        Form::FmaHalves {
            inner_split: false,
            outer_split: false,
        },
    ),
    (
        "inner fma split",
        Form::FmaHalves {
            inner_split: true,
            outer_split: false,
        },
    ),
    (
        "outer fma split",
        Form::FmaHalves {
            inner_split: false,
            outer_split: true,
        },
    ),
    (
        "both fmas split",
        Form::FmaHalves {
            inner_split: true,
            outer_split: true,
        },
    ),
];

/// The enumerated forms of `term` over a format with a minimum (`min`) or not ([`Form`] says
/// which reassociations are among them), by name, the adopted one ([`Term::form`]) first. The
/// lanes are not varied: a subgroup add's order is the driver's too, and the floor keeps RADV's
/// ([`Lanes`], docs/backlog/per-kernel-int8-cases.md).
pub fn candidates(term: Term, min: bool) -> &'static [(&'static str, Form)] {
    let forms: &[(&str, Form)] = match (term, min) {
        (Term::ScaledThenMinusMin, true) => &MIN_FORMS,
        (Term::ScaledThenMinusMin, false) => &SCALED_FORMS,
        (Term::HalvesThenScale, _) => &HALVES_FORMS,
        (Term::HalvesEachAdded, _) => &EACH_ADDED_FORMS,
        (Term::FmaScaledThenMin, true) => &FMA_MIN_FORMS,
        (Term::FmaScaledThenMin, false) => &FMA_SCALED_FORMS,
        (Term::FmaHalves, _) => &FMA_HALVES_FORMS,
    };
    debug_assert_eq!(forms[0].1, term.form(), "{term:?}: the adopted form leads");
    forms
}

/// The order of the int8 kernel `stem`, from its shader: the GEMVs' from the precision table's
/// [`Row::orders`](crate::precision_table::Row::orders), the GEMMs' from here. A stem with no
/// entry panics, so a case for a new kernel cannot run with a guessed class.
pub fn int8_order_of(stem: &str) -> Int8Order {
    if stem.starts_with("native_mmv_mrow_") {
        let stated = row_of(TABLE, stem).ok().and_then(|row| row.order_of(stem));
        let Some(order) = stated else {
            panic!("no int8 reduction order for `{stem}`: read its shader and add it to its row");
        };
        return order;
    }
    let order = |lanes, term| Int8Order { lanes, term };
    let seq = Lanes::Sequential;
    match stem {
        "native_gemm_mmq_q4_0" | "native_gemm_mmq_q8_0" | "native_gemm_mmq_q4k_streamed" => {
            order(seq, Term::ScaledThenMinusMin)
        }
        "native_gemm_mmq_q6k_streamed" => order(seq, Term::HalvesEachAdded),
        "native_gemm_dp4a_q4k"
        | "native_gemm_i8cm_q4_0_m"
        | "native_gemm_i8cm_q4_0_l"
        | "native_gemm_i8cm_q8_0_m"
        | "native_gemm_i8cm_q8_0_l"
        | "native_gemm_i8cm_q4k_m"
        | "native_gemm_i8cm_q4k_l" => order(seq, Term::FmaScaledThenMin),
        "native_gemm_dp4a_q6k" | "native_gemm_i8cm_q6k_m" | "native_gemm_i8cm_q6k_l" => {
            order(seq, Term::FmaHalves)
        }
        other => panic!("no int8 reduction order for `{other}`: read its shader and add it"),
    }
}
