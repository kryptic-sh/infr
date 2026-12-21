use super::*;

/// `audit_table` flags a row entry that already matches the resolved default, while keeping an
/// entry that overrides a broader row back to the generic default (such as
/// `amd-proprietary-rdna4-i8cm-kq-off`) and respecting device-dependent defaults (`queue.family`).
#[test]
fn table_audit_flags_redundant_defaults_and_preserves_broader_overrides() {
    let fx = fixtures();
    let synthetic = rows(
        r#"
[[row]]
id = "noop-flash-row-own"
match = { vendor = "amd", arch = "AmdRdna3", driver = "AMD_PROPRIETARY", integrated = false }
params = { "attn_flash.row_own" = false }

[[row]]
id = "broad-i8cm-on"
match = { vendor = "amd", driver = "AMD_PROPRIETARY" }
params = { "gemm_i8cm_kq.enabled" = true }

[[row]]
id = "rdna4-i8cm-off"
match = { vendor = "amd", arch = "AmdRdna4", driver = "AMD_PROPRIETARY" }
params = { "gemm_i8cm_kq.enabled" = false }

[[row]]
id = "noop-discrete-queue-auto"
match = { vendor = "amd", driver = "AMD_PROPRIETARY", integrated = false }
params = { "queue.family" = "auto" }

[[row]]
id = "real-integrated-queue-auto"
match = { vendor = "amd", driver = "AMD_PROPRIETARY", integrated = true }
params = { "queue.family" = "auto" }
"#,
    );

    let audit = table::audit_table(&synthetic, &fx);
    assert_eq!(
        audit.redundant_defaults,
        vec![
            table::RedundantDefault {
                row_id: "noop-flash-row-own".into(),
                param: "attn_flash.row_own".into(),
                value: "false".into(),
            },
            table::RedundantDefault {
                row_id: "noop-discrete-queue-auto".into(),
                param: "queue.family".into(),
                value: "auto".into(),
            },
        ]
    );
    // `rdna4-i8cm-off` reverts to the generic default (`false`), so it is neither redundant nor a
    // default-promotion candidate; `real-integrated-queue-auto` has only one non-redundant row.
    assert!(audit.default_candidates.is_empty());
}

/// `audit_table` emits a `DefaultAuditCandidate` when two or more non-redundant rows set the same
/// non-default `(param, value)`, marks cross-tier (integrated + discrete) spans accurately, and
/// skips per-card measured facts (`device.llc_bytes`).
#[test]
fn table_audit_flags_multi_device_default_candidates_and_cross_tier() {
    let fx = fixtures();
    let synthetic = rows(
        r#"
[[row]]
id = "discrete-row-own"
match = { vendor = "amd", arch = "AmdRdna3", driver = "AMD_PROPRIETARY", integrated = false }
params = { "attn_flash.row_own" = true }

[[row]]
id = "igpu-row-own"
match = { vendor = "amd", arch = "AmdRdna2", driver = "AMD_PROPRIETARY", integrated = true }
params = { "attn_flash.row_own" = true }

[[row]]
id = "rdna3-sg-rows"
match = { vendor = "amd", arch = "AmdRdna3", driver = "AMD_PROPRIETARY", integrated = false }
params = { "attn_flash.sg_rows" = true }

[[row]]
id = "rdna4-sg-rows"
match = { vendor = "amd", arch = "AmdRdna4", driver = "MESA_RADV" }
params = { "attn_flash.sg_rows" = true }

[[row]]
id = "single-force-bm32"
match = { vendor = "amd", arch = "AmdRdna4", driver = "MESA_RADV" }
params = { "attn_flash.force_bm32" = true }

[[row]]
id = "amdwin-llc"
match = { vendor = "amd", driver = "AMD_PROPRIETARY", device_id = "0x744c", cu_min = 96 }
params = { "device.llc_bytes" = 100663296 }

[[row]]
id = "radv-llc"
match = { vendor = "amd", driver = "MESA_RADV", device_id = "0x744c", cu_min = 96 }
params = { "device.llc_bytes" = 100663296 }
"#,
    );

    let audit = table::audit_table(&synthetic, &fx);
    assert!(audit.redundant_defaults.is_empty());
    assert_eq!(
        audit.default_candidates,
        vec![
            table::DefaultAuditCandidate {
                param: "attn_flash.row_own".into(),
                value: "true".into(),
                default_value: "false".into(),
                row_ids: vec!["discrete-row-own".into(), "igpu-row-own".into()],
                spans_integrated_and_discrete: true,
            },
            table::DefaultAuditCandidate {
                param: "attn_flash.sg_rows".into(),
                value: "true".into(),
                default_value: "false".into(),
                row_ids: vec!["rdna3-sg-rows".into(), "rdna4-sg-rows".into()],
                spans_integrated_and_discrete: false,
            },
        ]
    );
    let formatted = audit.format();
    assert!(formatted.contains("[cross-tier: integrated + discrete]"));
    assert!(formatted.contains("attn_flash.row_own = true"));
    assert!(formatted.contains("attn_flash.sg_rows = true"));

    let clean = table::TableAudit::default();
    assert!(clean.is_clean());
    assert!(clean.format().contains("no warnings"));
}

/// The built-in `table.toml` must carry zero redundant defaults.
#[test]
fn builtin_table_has_no_redundant_defaults() {
    let audit = table::audit_builtin_table();
    assert!(
        audit.redundant_defaults.is_empty(),
        "built-in table.toml has redundant defaults:\n{}",
        audit.format()
    );
}

/// Rows matching no fixture in `fixtures.toml` are still audited cleanly: an unconstrained
/// `integrated` matcher probes both integrated and discrete so `queue.family = "auto"` is not
/// falsely flagged as redundant, and `spans_integrated_and_discrete` only counts tiers where the
/// entry actually differs from the generic default.
#[test]
fn table_audit_handles_rows_matching_no_fixture() {
    let fx = fixtures();
    let synthetic = rows(
        r#"
[[row]]
id = "xe2-anv-queue-auto"
match = { vendor = "intel", arch = "IntelXe2", driver = "INTEL_OPEN_SOURCE_MESA" }
params = { "queue.family" = "auto" }

[[row]]
id = "xe2-prop-queue-auto"
match = { vendor = "intel", arch = "IntelXe2", driver = "INTEL_PROPRIETARY_WINDOWS" }
params = { "queue.family" = "auto" }

[[row]]
id = "xe2-discrete-noop-queue-auto"
match = { vendor = "intel", arch = "IntelXe2", driver = "INTEL_OPEN_SOURCE_MESA", integrated = false }
params = { "queue.family" = "auto" }

[[row]]
id = "xe2-noop-row-own"
match = { vendor = "intel", arch = "IntelXe2", driver = "INTEL_OPEN_SOURCE_MESA" }
params = { "attn_flash.row_own" = false }
"#,
    );

    let audit = table::audit_table(&synthetic, &fx);
    assert_eq!(
        audit.redundant_defaults,
        vec![
            table::RedundantDefault {
                row_id: "xe2-discrete-noop-queue-auto".into(),
                param: "queue.family".into(),
                value: "auto".into(),
            },
            table::RedundantDefault {
                row_id: "xe2-noop-row-own".into(),
                param: "attn_flash.row_own".into(),
                value: "false".into(),
            },
        ]
    );
    // Both `xe2-*-queue-auto` rows differ from the default only on integrated (`graphics`), so
    // `spans_integrated_and_discrete` must be `false`.
    assert_eq!(
        audit.default_candidates,
        vec![table::DefaultAuditCandidate {
            param: "queue.family".into(),
            value: "auto".into(),
            default_value: "graphics".into(),
            row_ids: vec!["xe2-anv-queue-auto".into(), "xe2-prop-queue-auto".into()],
            spans_integrated_and_discrete: false,
        }]
    );
}
