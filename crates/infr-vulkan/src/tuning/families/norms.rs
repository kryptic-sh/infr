//! The norm and quantization parameters.

use super::types::{Axis, Kind, Param, Ty, USIZE, Value, fixed_set, uint};

pub(super) const PARAMS: &[Param] = &[
    Param {
        family: "rmsnorm",
        name: "wide",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "decode RMSNorm (one row) on the 1024-wide build, where the device's workgroup \
              limits hold it",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.rmsnorm_wide),
        set: |t, _, v| t.rmsnorm_wide = v.flag(),
    },
    Param {
        family: "rmsnorm",
        name: "wide_min_dim",
        kind: Kind::Variant,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "smallest row width the wide RMSNorm build takes",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(t.rmsnorm_wide_min_dim as u64),
        set: |t, _, v| t.rmsnorm_wide_min_dim = v.usize(),
    },
    Param {
        family: "rmsnorm",
        name: "fuse_q8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "fuse quant_q8 into RMSNorm when the next op consumes its int8 activations",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.rmsnorm_fuse_q8),
        set: |t, _, v| t.rmsnorm_fuse_q8 = v.flag(),
    },
    Param {
        family: "rmsnorm",
        name: "fuse_q8_max_dim",
        kind: Kind::Variant,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "largest row width that fuses quant_q8 into RMSNorm, below \
              rmsnorm.fuse_q8_wide_min_rows rows; wide Q8 shards pass 2 across 1024-element \
              workgroups",
        rule: "8192",
        default: |_, _| Value::Uint(8192),
        get: |t, _| Value::Uint(t.rmsnorm_fuse_q8_max_dim as u64),
        set: |t, _, v| t.rmsnorm_fuse_q8_max_dim = v.usize(),
    },
    Param {
        family: "rmsnorm",
        name: "fuse_q8_max_rows",
        kind: Kind::Variant,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "most rows that fuse quant_q8 into RMSNorm (max = no ceiling, 1 = single-row decode \
              only, 0 = off)",
        rule: "max (no ceiling); 1 on discrete RDNA3 under RADV where multi-row 256-thread \
               rmsnorm_q8 loses to separate rmsnorm + quant_q8",
        default: |_, _| Value::Uint(USIZE),
        get: |t, _| Value::Uint(t.rmsnorm_fuse_q8_max_rows as u64),
        set: |t, _, v| t.rmsnorm_fuse_q8_max_rows = v.usize(),
    },
    Param {
        family: "rmsnorm",
        name: "fuse_q8_wide_min_rows",
        kind: Kind::Variant,
        ty: uint(2, USIZE),
        axis: Axis::None,
        doc: "fewest rows at which a row wider than rmsnorm.fuse_q8_max_dim still fuses quant_q8",
        rule: "32",
        default: |_, _| Value::Uint(crate::tuning::DEFAULT_RMSNORM_FUSE_Q8_WIDE_MIN_ROWS as u64),
        get: |t, _| Value::Uint(t.rmsnorm_fuse_q8_wide_min_rows as u64),
        set: |t, _, v| t.rmsnorm_fuse_q8_wide_min_rows = v.usize(),
    },
    Param {
        family: "quant_q8",
        name: "blocks_per_wg",
        kind: Kind::Fixed,
        ty: uint(8, 8),
        axis: Axis::None,
        doc: "32-element blocks quant_q8 quantizes per workgroup (quant_q8.comp's \
              QUANT_Q8_BLOCKS_PER_WG)",
        rule: "8 (fixed: quant_q8.comp)",
        default: |_, _| Value::Uint(crate::recorder::QUANT_Q8_BLOCKS_PER_WG as u64),
        get: |_, _| Value::Uint(crate::recorder::QUANT_Q8_BLOCKS_PER_WG as u64),
        set: fixed_set,
    },
    Param {
        family: "quant_q8",
        name: "experts_hi",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the routed experts' batched Q4_K/Q6_K GEMMs on the outlier quantizer, which \
              carries a block's largest activation exactly when it stands far above the rest \
              (quant_q8.comp's -DHI build)",
        rule: "true on every device: plain int8 rounds a block's other activations to zero \
               beside a massive one, which puts a MoE model's first rows far from the CPU \
               reference (accuracy first)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.quant_q8_experts_hi),
        set: |t, _, v| t.quant_q8_experts_hi = v.flag(),
    },
];
