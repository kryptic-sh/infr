//! The checks that hold the table to the built stems, the shader scan and a dispatch's tag.

use super::*;

/// Every way `table` fails to describe `stems`, each as one message that lists what is wrong.
/// Empty when the table is complete and consistent.
#[cfg(test)]
pub(super) fn check(table: &[Row], stems: &[&str]) -> Vec<String> {
    let mut problems = Vec::new();
    if stems.is_empty() {
        problems.push("no built stems: the check ran over nothing".to_string());
    }
    let mut unmatched = Vec::new();
    let mut doubled = Vec::new();
    let mut matcher_hit: Vec<Vec<bool>> =
        table.iter().map(|r| vec![false; r.stems.len()]).collect();
    for stem in stems {
        let hits: Vec<usize> = (0..table.len())
            .filter(|&i| table[i].matches(stem))
            .collect();
        for (row, hit) in table.iter().zip(&mut matcher_hit) {
            for (matcher, hit) in row.stems.iter().zip(hit) {
                *hit |= matcher.matches(stem);
            }
        }
        match hits.as_slice() {
            [] => unmatched.push(*stem),
            [_] => {}
            _ => doubled.push(format!(
                "{stem} (rows {})",
                hits.iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }
    if !unmatched.is_empty() {
        problems.push(format!(
            "built stems no row covers: {}",
            unmatched.join(", ")
        ));
    }
    if !doubled.is_empty() {
        problems.push(format!(
            "built stems more than one row covers: {}",
            doubled.join(", ")
        ));
    }
    let mut dead = Vec::new();
    for (i, (row, hit)) in table.iter().zip(&matcher_hit).enumerate() {
        for (matcher, _) in row.stems.iter().zip(hit).filter(|&(_, &hit)| !hit) {
            dead.push(format!("row {i} ({matcher:?})"));
        }
    }
    if !dead.is_empty() {
        problems.push(format!(
            "matchers that match no built stem: {}",
            dead.join(", ")
        ));
    }
    for (i, row) in table.iter().enumerate() {
        let name = row.name(i);
        match (row.case, row.reason) {
            (Some(_), Some(_)) => problems.push(format!("{name} has both a case and a reason")),
            (None, None) => problems.push(format!("{name} has neither a case nor a reason")),
            _ => {}
        }
        if !row.allowed.is_empty() && row.unit.is_none() {
            problems.push(format!(
                "{name} allows precisions but names no compute unit to run them on"
            ));
        }
        for (at, p) in row.allowed.iter().enumerate() {
            if row.allowed[..at].contains(p) {
                problems.push(format!("{name} lists the precision {p:?} twice"));
            }
        }
        for (at, s) in row.narrow.iter().enumerate() {
            if row.narrow[..at].contains(s) {
                problems.push(format!("{name} lists the store {s:?} twice"));
            }
        }
    }
    problems
}

/// Whether `unit` is one of the matrix or dot-product units, whose dispatches must declare the
/// precision they ran in.
#[cfg(test)]
fn is_matrix_unit(unit: ComputeUnit) -> bool {
    !matches!(unit, ComputeUnit::Fma | ComputeUnit::Scalar)
}

/// Whether a kernel of `unit` can run a dispatch declared `prec`, or why not. The unit decides
/// what the operands can be: a cooperative-matrix tile takes f16 or bf16 operands (an f32
/// activation would be rounded to f16 on its way in, which an `Act::F32` descriptor denies), an
/// integer unit takes int8 activations, and plain multiply-adds run f32 arithmetic. A kernel with
/// no unit or only [`ComputeUnit::Scalar`] arithmetic declares nothing.
#[cfg(test)]
pub(super) fn unit_admits(unit: Option<ComputeUnit>, prec: &Precision) -> Result<(), String> {
    use infr_core::precision::Math;
    let math = prec.math();
    let ok = match unit {
        None | Some(ComputeUnit::Scalar) => false,
        Some(ComputeUnit::Coopmat) => {
            matches!(math, Math::F16Operand | Math::Bf16Operand)
        }
        Some(ComputeUnit::CoopVec) => {
            matches!(
                math,
                Math::F16Operand | Math::Bf16Operand | Math::Int8(_) | Math::Fp8
            )
        }
        Some(ComputeUnit::Bf16Dot) => matches!(math, Math::Bf16Operand),
        Some(ComputeUnit::Int8Coopmat | ComputeUnit::Dp4a) => matches!(math, Math::Int8(_)),
        Some(ComputeUnit::Fp8Coopmat) => matches!(math, Math::Fp8),
        Some(ComputeUnit::Fma) => matches!(math, Math::F32),
    };
    if ok {
        Ok(())
    } else {
        Err(format!("a {unit:?} kernel cannot run {prec:?} ({math:?})"))
    }
}

/// Every row whose allowed descriptors its own compute unit cannot run, or whose `router` mark
/// breaks the router rule (a router-marked row must allow only f32 activations with f32 weights).
#[cfg(test)]
pub(super) fn rule_violations(table: &[Row]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, row) in table.iter().enumerate() {
        if row.router {
            if row.allowed.is_empty() {
                out.push(format!(
                    "{}: marked router but allows no precision (must allow only f32 activations with f32 weights)",
                    row.name(i)
                ));
            }
            for p in row.allowed {
                if !p.is_f32_linear() {
                    out.push(format!(
                        "{}: marked router but allows {p:?} (must allow only f32 activations with f32 weights)",
                        row.name(i)
                    ));
                }
            }
        }
        for p in row.allowed {
            if let Err(why) = unit_admits(row.unit, p) {
                out.push(format!("{}: {why}", row.name(i)));
            }
        }
    }
    out
}

/// `tag` against `table`: its kernel's row must list the descriptor the dispatch declared, state
/// the order it declared (none declared passes: an unmeasured device declares none), the
/// row's compute unit must be able to run it, its `router_row` flag must match the row, and a
/// router op or router row must not declare non-f32 arithmetic. A tag that carries no descriptor
/// passes only on a kernel with no matrix unit: it declared no matrix or attention arithmetic, and
/// says what it rounded instead.
#[cfg(test)]
pub(super) fn check_tag_in(
    table: &[Row],
    tag: &infr_core::precision::DispatchTag,
) -> Result<(), String> {
    use infr_core::precision::{Math, OpRole};
    let row = row_of(table, tag.kernel)?;
    if tag.router_row != row.is_f32_router() {
        return Err(format!(
            "`{}` tagged router_row={}, but its table row has is_f32_router={}",
            tag.kernel,
            tag.router_row,
            row.is_f32_router()
        ));
    }
    if let Some(ReduceOrder::Int8Lanes { order, .. }) = tag.order {
        let stated = row.order_of(tag.kernel);
        if stated != Some(order) {
            return Err(format!(
                "`{}` declared the order {order:?}, its table row states {stated:?}",
                tag.kernel
            ));
        }
    }
    let Some(prec) = tag.prec else {
        return match row.unit {
            Some(unit) if is_matrix_unit(unit) => Err(format!(
                "`{}` ran on {unit:?} and declared no precision",
                tag.kernel
            )),
            _ => Ok(()),
        };
    };
    if tag.role == OpRole::Router && prec.math() != Math::F32 {
        return Err(format!(
            "`{}` ran as router with non-f32 precision {prec:?}",
            tag.kernel
        ));
    }
    if row.router && !prec.is_f32_linear() {
        return Err(format!(
            "`{}` is a router row but declared {prec:?} (must be f32 activations with f32 weights)",
            tag.kernel
        ));
    }
    if !row.allowed.contains(&prec) {
        return Err(format!(
            "`{}` declared {prec:?}, which its row does not allow",
            tag.kernel
        ));
    }
    unit_admits(row.unit, &prec).map_err(|why| format!("`{}`: {why}", tag.kernel))
}

/// [`check_tag_in`] over [`TABLE`]; the per-kernel GPU harness holds every tag a run recorded
/// to it.
#[cfg(test)]
pub fn check_tag(tag: &infr_core::precision::DispatchTag) -> Result<(), String> {
    check_tag_in(TABLE, tag)
}

/// What the scan finds in a kernel of `unit`: the scan names the units it can tell apart, and
/// finds none in a kernel of [`ComputeUnit::Fma`], [`ComputeUnit::Scalar`] or no unit.
#[cfg(test)]
fn scan_of(unit: Option<ComputeUnit>) -> Vec<ComputeUnit> {
    match unit {
        None | Some(ComputeUnit::Fma | ComputeUnit::Scalar) => Vec::new(),
        Some(u) => vec![u],
    }
}

/// Every stem whose source, as scanned, uses units its row does not name, or cooperative matrices
/// of an f16 or bf16 element type its row's descriptors do not match. The scan has the element
/// type of `coopmat<T, ...>` only: a [`ComputeUnit::CoopVec`] or [`ComputeUnit::Bf16Dot`] row is
/// held to its unit, not to an operand type.
#[cfg(test)]
pub(super) fn scan_disagreements(
    table: &[Row],
    scans: &[(&str, crate::shader_scan::Scan)],
) -> Vec<String> {
    use infr_core::precision::Math;
    let mut out = Vec::new();
    for (stem, scan) in scans {
        let row = match row_of(table, stem) {
            Ok(row) => row,
            Err(why) => {
                out.push(why);
                continue;
            }
        };
        if scan.units != scan_of(row.unit) {
            out.push(format!(
                "{stem}: the source uses {:?}, its row says {:?}",
                scan.units, row.unit
            ));
        }
        if row.unit == Some(ComputeUnit::Coopmat) {
            for p in row.allowed {
                let needs = match p.math() {
                    Math::F16Operand => "float16_t",
                    Math::Bf16Operand => "bfloat16_t",
                    _ => continue,
                };
                if !scan.half_types.contains(&needs) {
                    out.push(format!(
                        "{stem}: its row allows {needs} operands, its matrices are {:?}",
                        scan.half_types
                    ));
                }
            }
        }
    }
    out
}
