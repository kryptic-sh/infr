//! The kernel-to-precision table, a second and independent statement of what each built kernel
//! computes in. Production keeps declaring at the dispatch site
//! ([`crate::recorder::Recorder::math`], [`crate::recorder::Recorder::math_in`],
//! [`crate::recorder::Recorder::rounds`]); when precision recording is enabled
//! (`VulkanBackend::record_precision`), [`crate::precision::PrecisionLog`] consults
//! [`is_f32_router_kernel`] for the router exemption, and the tests hold the dispatch
//! declarations against the table.
//!
//! A [`Row`] is a family of build output stems (the names the build script writes as `<stem>.spv`,
//! which are also what [`crate::VulkanBackend::built_kernel_names`] and a dispatch tag's kernel
//! name carry), the compute unit those kernels multiply on, the [`Precision`] descriptors a
//! dispatch of them may declare, the orders their stems sum in ([`Row::orders`]), and the narrow
//! stores they make. Each row has exactly one of a harness case (the test that holds the kernel
//! near its emulation) and a reason there is none yet. `every_built_kernel_has_a_row` keeps the
//! table complete: a kernel added to the build list fails it until it has a row.
//!
//! The stems come from the build script's own list (`BUILT_STEMS`), not from a scan of `OUT_DIR`,
//! which it never clears. Every matcher of every row must match a built stem, so a removed kernel
//! shows even inside a row that still covers others.
//!
//! A broad [`Stem::Prefix`] (`add`, `mla`, `native_q4k`) absorbs any new kernel that shares it, so
//! the new kernel inherits that row's unit and descriptors without anyone looking at it. Nothing
//! here catches a wrong unit on such a kernel; `every_rows_compute_unit_is_the_scans` does.

use crate::precision::{
    ATTN_F32, ATTN_F32_Q, ATTN_FLASH, ATTN_FLASH_CM8_HD128, ATTN_FLASH_CM8_HD256, ATTN_THREE_PASS,
    ATTN_THREE_PASS_S16, F32_LINEAR, F32_WEIGHT_LINEAR, FP8, INT8_FUSED, Q8_OUTLIER, Q8_PLAIN,
    Q8_ROW, Q8_TWO_CODE, attn_f32, attn_flash, int8,
};
#[cfg(test)]
use infr_core::emulate::order::ReduceOrder;
use infr_core::emulate::order::{Int8Order, Lanes, Term};
use infr_core::precision::{Acc, Act, KvRead, Precision, Weight};

#[cfg(test)]
mod checks;
mod row;
mod table;

#[cfg(test)]
pub use checks::check_tag;
#[cfg(test)]
use checks::{check, check_tag_in, rule_violations, scan_disagreements, unit_admits};
pub use row::{ComputeUnit, Row, Stem, Store};
pub use table::TABLE;
#[cfg(test)]
use table::{BF16_OPERAND, int8_lanes};

// Every output stem the build script was asked to write, from its `builds` list (the file it
// generates beside `shader_fingerprint.rs`), so a stale `.spv` left in `OUT_DIR` by a removed
// kernel cannot stand in for one.
#[cfg(test)]
include!(concat!(env!("OUT_DIR"), "/built_stems.rs"));
// `BUILT_ARGS`, from the same file, lists each stem with the `glslc` arguments it is built with,
// and `BUILT_FAMILIES` maps each stem to its `build/shaders/` family.

/// The row of `table` that covers `kernel`, or why there is not exactly one.
pub fn row_of<'a>(table: &'a [Row], kernel: &str) -> Result<&'a Row, String> {
    let mut hits = table.iter().filter(|r| r.matches(kernel));
    match (hits.next(), hits.next()) {
        (Some(row), None) => Ok(row),
        (None, _) => Err(format!("no row covers the kernel `{kernel}`")),
        (Some(_), Some(_)) => Err(format!("more than one row covers the kernel `{kernel}`")),
    }
}

/// Whether `kernel`'s row in [`TABLE`] marks it a router row whose allowed descriptors are
/// strictly f32 activations with f32 weights.
pub fn is_f32_router_kernel(kernel: &str) -> bool {
    row_of(TABLE, kernel).is_ok_and(Row::is_f32_router)
}

#[cfg(test)]
#[path = "precision_table/precision_table_tests.rs"]
mod tests;
