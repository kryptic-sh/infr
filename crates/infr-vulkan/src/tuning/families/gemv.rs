//! The decode GEMV parameters (the `gemv*.*` and `mmv*.*` families) and `decode_int8_default`.

use super::types::{Axis, Kind, Param, Ty, U32, USIZE, Value, uint};
use crate::tuning::{MMV_MW_DTYPES, Tuning, width};

/// The most token rows the int8 multi-row GEMV bands can be tuned to: what the widest
/// `native_mmv_mrow.comp` tier keeps slots for.
const MROW_ROWS_MAX: u64 = crate::recorder::MMV_MROW_M16_ROWS as u64;

/// The widest row of the `reg` decode GEMV that one subgroup of `lanes` lanes covers in one pass.
fn one_subgroup_in_f(lanes: u32) -> Value {
    Value::Uint(u64::from(lanes) * u64::from(crate::kernels::GEMV_RM_V2_SUBBLOCK_WEIGHTS))
}

/// `gemv.reg_single_max_in_f` left at its default follows the width `device.sg_pref` resolved to,
/// the width the kernel is dispatched with: the sibling of `width::follow` for a value counted in
/// weights rather than lanes. `tuning` and `resolved` hold `device.sg_pref` already, the `device`
/// family resolving first.
pub(in crate::tuning) fn follow_one_subgroup_width<'a>(
    p: &Param,
    source: &str,
    tuning: &Tuning,
    resolved: impl Fn(&str) -> Option<&'a str>,
) -> Option<(Value, String)> {
    if p.family != "gemv" || p.name != "reg_single_max_in_f" || source != "default" {
        return None;
    }
    let source = match resolved("device.sg_pref") {
        Some(from) if from != "default" => format!("follows device.sg_pref: {from}"),
        _ => source.to_string(),
    };
    Some((one_subgroup_in_f(tuning.sg_pref), source))
}

pub(super) const PARAMS: &[Param] = &[
    Param {
        family: "gemv",
        name: "variant",
        kind: Kind::Variant,
        ty: Ty::Names(crate::kernels::GEMV_RM_V2_VARIANTS),
        axis: Axis::None,
        doc: "multi-row decode GEMV build tried before the RM path (none: straight to the RM path)",
        rule: "reg",
        default: |_, _| Value::Text("reg".to_string()),
        get: |t, _| Value::Text(t.gemv_variant.clone().unwrap_or_else(|| "none".to_string())),
        set: |t, _, v| {
            t.gemv_variant = (v.text() != "none").then(|| v.text().to_string());
        },
    },
    Param {
        family: "gemv",
        name: "reg_single_max_in_f",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "weights per row (in_f): the widest row the gemv.variant = reg build runs with one \
              subgroup a workgroup; a wider row takes 64 invocations (0: no row takes one \
              subgroup, max: every row)",
        rule: "what one subgroup covers in one pass, a sub-block a lane at the width \
               device.sg_pref resolves to",
        default: |f, _| one_subgroup_in_f(width::sg_pref_default(f).u32()),
        get: |t, _| Value::Uint(t.gemv_reg_single_max_in_f as u64),
        set: |t, _, v| t.gemv_reg_single_max_in_f = v.usize(),
    },
    Param {
        family: "gemv",
        name: "kq_fma",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the fp32 decode GEMVs written for devices without an accelerated int8 dot: the \
              Q4_K/Q6_K GEMV on f32 activations (native_gemv_kq_fma, and its multi-row twin for \
              MTP verify batches), the multi-output f32 GEMV (native_gemv_f32_mo) and the bf16 \
              reduction GEMV for one-row bf16 weights",
        rule: "true where the driver does not report the packed int8 dot as accelerated, where \
               they were measured; else false (rows turn it on for integrated Intel Xe1 under \
               Mesa ANV and for the NVIDIA MX550)",
        default: |f, _| Value::Bool(!f.dot_accelerated),
        get: |t, _| Value::Bool(t.gemv_kq_fma),
        set: |t, _, v| t.gemv_kq_fma = v.flag(),
    },
    Param {
        family: "gemv",
        name: "kq_warp",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the 1-warp (32-lane), zero-barrier fp32 Q4_K/Q6_K decode GEMV \
              (native_gemv_kq_warp, and its bit-identical multi-row twin for MTP verify batches)",
        rule: "false (rows turn it on for integrated Intel Xe1 under Mesa ANV and for the NVIDIA \
               MX550)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemv_kq_warp),
        set: |t, _, v| t.gemv_kq_warp = v.flag(),
    },
    Param {
        family: "gemv",
        name: "kq_warp_rows",
        kind: Kind::Variant,
        ty: Ty::Set(&[2, 4]),
        axis: Axis::None,
        doc: "output rows per workgroup of native_gemv_kq_warp and its multi-row verify twin \
              (2 or 4)",
        rule: "2",
        default: |_, _| Value::Uint(2),
        get: |t, _| Value::Uint(t.gemv_kq_warp_rows as u64),
        set: |t, _, v| t.gemv_kq_warp_rows = v.usize(),
    },
    Param {
        family: "gemv",
        name: "kq_warp_act",
        kind: Kind::Variant,
        ty: Ty::Choice(crate::kernels::KqWarpAct::NAMES),
        axis: Axis::None,
        doc: "the activation format of native_gemv_kq_warp and its multi-row verify twin: f32, or \
              exp_int8 (EXPERIMENTAL: quant_q8's codes and block scales, dotted with dp4a on the \
              same lane geometry; needs an accelerated int8 dot, `kernels.vulkan.mmv`, \
              `mmv_mw.decode_int8` for the weight's format and no `mmv_mw.moe_float` graph, and \
              falls back to f32 without them). exp_int8 fails its accuracy checks and buys no \
              decode speed, so no device row selects it; the figures are in \
              docs/kernel-tuning.md",
        rule: "f32",
        default: |_, _| Value::Text(crate::kernels::KqWarpAct::F32.name().to_string()),
        get: |t, _| Value::Text(t.gemv_kq_warp_act.name().to_string()),
        set: |t, _, v| {
            t.gemv_kq_warp_act =
                crate::kernels::KqWarpAct::from_name(v.text()).expect("validated as a KqWarpAct");
        },
    },
    Param {
        family: "gemv_kq_fma",
        name: "rows",
        kind: Kind::Variant,
        ty: Ty::Choice(&["auto", "4", "8"]),
        axis: Axis::None,
        doc: "output rows per workgroup of the fp32 K-quant decode GEMV (native_gemv_kq_fma) and \
              its multi-row MTP-verify twin; auto takes 8 only where it fills the last pass of \
              k-items at least 10% better than 4 and leaves gemv_kq_fma.min_wg_per_cu \
              workgroups per compute unit",
        rule: "auto",
        default: |_, _| Value::Text("auto".to_string()),
        get: |t, _| {
            Value::Text(match t.gemv_kq_fma_rows {
                0 => "auto".to_string(),
                n => n.to_string(),
            })
        },
        set: |t, _, v| t.gemv_kq_fma_rows = v.text().parse().unwrap_or(0),
    },
    Param {
        family: "gemv_kq_fma",
        name: "min_wg_per_cu",
        kind: Kind::Host,
        ty: uint(0, 256),
        axis: Axis::None,
        doc: "fewest 8-row workgroups per compute unit gemv_kq_fma.rows = auto needs before it \
              takes 8 rows",
        rule: "4",
        default: |_, _| Value::Uint(4),
        get: |t, _| Value::Uint(t.gemv_kq_fma_min_wg_per_cu as u64),
        set: |t, _, v| t.gemv_kq_fma_min_wg_per_cu = v.usize(),
    },
    Param {
        family: "gemv_f32",
        name: "mo_tpo_log2",
        kind: Kind::Host,
        ty: Ty::Choice(&["auto", "0", "1", "2", "3", "4", "5", "6", "7", "8"]),
        axis: Axis::None,
        doc: "log2 of the threads per output of the one-row f32 GEMV (native_gemv_f32_mo, taken \
              under gemv.kq_fma); auto takes 6 (64 threads) where a row gives every thread two \
              vec4s (in_f / 4 >= 128), else 5",
        rule: "auto",
        default: |_, _| Value::Text("auto".to_string()),
        get: |t, _| {
            Value::Text(
                t.gemv_f32_mo_tpo_log2
                    .map_or_else(|| "auto".to_string(), |n| n.to_string()),
            )
        },
        set: |t, _, v| t.gemv_f32_mo_tpo_log2 = v.text().parse().ok(),
    },
    Param {
        family: "gemv_f32",
        name: "mrow",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the row-tiled builds (several rows per workgroup, native_gemv_f32_mrow*) of the \
              f32 GEMV when rows > 1; off keeps single-row dispatches",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemv_f32_mrow),
        set: |t, _, v| t.gemv_f32_mrow = v.flag(),
    },
    Param {
        family: "gemv_f32",
        name: "v4",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the vec4 K stream of the f32 GEMV (native_gemv_f32_mo, native_gemv_f32_v4, and \
              native_gemv_f32_mrow*_v4) when in_f is a multiple of 4; off falls back to scalar \
              K-reads",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemv_f32_v4),
        set: |t, _, v| t.gemv_f32_v4 = v.flag(),
    },
    Param {
        family: "gemv",
        name: "bf16_dot",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in native bfloat16 dot-product BF16 decode/mrow GEMV (native_bf16_dot*; \
              requires caps.f16 && caps.bf16 && caps.bf16_dot; takes precedence over \
              gemv.subgroup_rotate when both are enabled)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemv_bf16_dot),
        set: |t, _, v| t.gemv_bf16_dot = v.flag(),
    },
    Param {
        family: "gemv",
        name: "subgroup_rotate",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in subgroupRotate butterfly reduction for the BF16 decode/mrow GEMV \
              (native_bf16_sgrot*; requires caps.subgroup_rotate; overridden by gemv.bf16_dot \
              when both are enabled)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemv_subgroup_rotate),
        set: |t, _, v| t.gemv_subgroup_rotate = v.flag(),
    },
    Param {
        family: "gemv",
        name: "coopvec",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in VK_NV_cooperative_vector F16 decode (m=1) GEMV (native_f16_coopvec{,_res}; \
              requires caps.f16 && caps.coopvec_f16_f32, in_f % 32 == 0 && out_f % 16 == 0, \
              and 64-byte BDA alignment; activations are rounded to f16)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemv_coopvec),
        set: |t, _, v| t.gemv_coopvec = v.flag(),
    },
    Param {
        family: "gemv",
        name: "f16_rows",
        kind: Kind::Variant,
        ty: Ty::Choice(&["1", "2", "4"]),
        axis: Axis::None,
        doc: "output rows per workgroup of the F16 builds of the BF16 decode/mrow GEMV \
              (native_f16{,_rm2,_rm4}{,_res}, native_mrow_f16*) for F16 Linears at m=1..=8 \
              with in_f % 32 == 0",
        rule: "1",
        default: |_, _| Value::Text("1".to_string()),
        get: |t, _| Value::Text(t.gemv_f16_rows.to_string()),
        set: |t, _, v| t.gemv_f16_rows = v.text().parse().expect("a choice of gemv.f16_rows"),
    },
    Param {
        family: "gemv_rm",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "multi-output-row Q4_K/Q6_K decode GEMV (false: one row per workgroup)",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemv_rm_enabled),
        set: |t, _, v| t.gemv_rm_enabled = v.flag(),
    },
    Param {
        family: "gemv_rm",
        name: "rows",
        kind: Kind::Variant,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "output rows per workgroup of the RM GEMV; only 2 and 4 have builds, any other \
              value keeps one row per workgroup",
        rule: "2",
        default: |_, _| Value::Uint(2),
        get: |t, _| Value::Uint(u64::from(t.gemv_rm_rows)),
        set: |t, _, v| t.gemv_rm_rows = v.u32(),
    },
    Param {
        family: "gemv_rm",
        name: "min_out",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "smallest output width that takes the RM GEMV",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(t.gemv_rm_min_out as u64),
        set: |t, _, v| t.gemv_rm_min_out = v.usize(),
    },
    Param {
        family: "gemv_rm",
        name: "max_out",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "largest output width that takes the RM GEMV",
        rule: "max (no ceiling)",
        default: |_, _| Value::Uint(USIZE),
        get: |t, _| Value::Uint(t.gemv_rm_max_out as u64),
        set: |t, _, v| t.gemv_rm_max_out = v.usize(),
    },
    Param {
        family: "gemv_sg",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "subgroup decode GEMV for Q6_K projections in its band (false also turns off \
              gemv_id_sg)",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemv_sg_enabled),
        set: |t, _, v| t.gemv_sg_enabled = v.flag(),
    },
    Param {
        family: "gemv_sg",
        name: "rows",
        kind: Kind::Spec,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "output rows per workgroup of the dense subgroup GEMV (gemv_id_sg.rows sets the \
              expert one); 2, 4 or 8 are taken, any other value keeps the tree kernel",
        rule: "2",
        default: |_, _| Value::Uint(2),
        get: |t, _| Value::Uint(u64::from(t.gemv_sg_rows)),
        set: |t, _, v| t.gemv_sg_rows = v.u32(),
    },
    Param {
        family: "gemv_sg",
        name: "width",
        kind: Kind::Pin,
        ty: Ty::Set(&[4, 8, 16, 32, 64]),
        axis: Axis::None,
        doc: "lanes of the subgroup the dense subgroup GEMV's workgroup is pinned to and uses, \
              one build serving each; a width the device cannot pin is refused, and on native \
              wave64 only 64 is accepted. Widths add the sums in \
              different orders, so their outputs are not bit-identical",
        rule: "the width device.sg_pref resolves to; 64 on the wave64 path",
        default: |f, _| width::default_width(f),
        get: |t, _| Value::Uint(u64::from(t.gemv_sg_width)),
        set: |t, _, v| t.gemv_sg_width = v.u32(),
    },
    Param {
        family: "gemv_sg",
        name: "min_out",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "smallest output width the dense subgroup GEMV takes",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(t.gemv_sg_min_out as u64),
        set: |t, _, v| t.gemv_sg_min_out = v.usize(),
    },
    Param {
        family: "gemv_sg",
        name: "max_out",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "largest output width the dense subgroup GEMV takes",
        rule: "8192",
        default: |_, _| Value::Uint(8192),
        get: |t, _| Value::Uint(t.gemv_sg_max_out as u64),
        set: |t, _, v| t.gemv_sg_max_out = v.usize(),
    },
    Param {
        family: "gemv_id_sg",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "subgroup expert (id-indexed) decode GEMV for Q6_K/Q5_K/IQ3_S, in its own band \
              (gemv_id_sg.min_out..=max_out; gemv_sg.enabled = false also turns it off)",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemv_id_sg_enabled),
        set: |t, _, v| t.gemv_id_sg_enabled = v.flag(),
    },
    Param {
        family: "gemv_id_sg",
        name: "rows",
        kind: Kind::Variant,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "output rows per workgroup of the subgroup expert (id-indexed) decode GEMV; only \
              2, 4 and 8 have builds, any other value keeps the tree id kernel",
        rule: "2",
        default: |_, _| Value::Uint(2),
        get: |t, _| Value::Uint(u64::from(t.gemv_id_sg_rows)),
        set: |t, _, v| t.gemv_id_sg_rows = v.u32(),
    },
    Param {
        family: "gemv_id_sg",
        name: "min_out",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "smallest output width the subgroup expert (id-indexed) decode GEMV takes",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(t.gemv_id_sg_min_out as u64),
        set: |t, _, v| t.gemv_id_sg_min_out = v.usize(),
    },
    Param {
        family: "gemv_id_sg",
        name: "max_out",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "largest output width the subgroup expert (id-indexed) decode GEMV takes",
        rule: "8192",
        default: |_, _| Value::Uint(8192),
        get: |t, _| Value::Uint(t.gemv_id_sg_max_out as u64),
        set: |t, _, v| t.gemv_id_sg_max_out = v.usize(),
    },
    Param {
        family: "mmv_mw",
        name: "decode_int8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::Dtype,
        doc: "a one-row Linear of this weight format takes the int8 decode GEMV (activations \
              quantized to int8) on a device with an int8 dot, and an MTP verify batch the int8 \
              multi-row GEMV, so the two streams match; false keeps both on the dequantizing \
              float GEMVs",
        rule: "true for all 28 formats (q4_k, q6_k, q2_k, q3_k, q5_k, q8_0, q4_0, q5_0, q4_1, \
               q5_1, iq4_nl, iq4_xs, q2_0, pq2_0, q1_0, pq1_0, tq1_0, ptq1_0, mxfp4, nvfp4, \
               tq2_0, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq1_s and iq1_m); a row turns \
               q4_k off for AMD RDNA4 under RADV",
        default: |_, q| Value::Bool(decode_int8_default(dtype_of(q.expect("qualified")))),
        get: |t, q| Value::Bool(t.mmv_mw_decode_int8[q.expect("qualified")]),
        set: |t, q, v| t.mmv_mw_decode_int8[q.expect("qualified")] = v.flag(),
    },
    Param {
        family: "mmv_mw",
        name: "moe_float",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "on a graph with routed experts, every one-row Linear takes the dequantizing \
              GEMVs instead of the int8 ones, exactly as mmv_mw.decode_int8 = false does for \
              every format on every graph",
        rule: "true on every device: float activations keep a MoE model's routers closer to \
               the CPU reference, at some decode speed on some devices (accuracy first)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.mmv_mw_moe_float),
        set: |t, _, v| t.mmv_mw_moe_float = v.flag(),
    },
    Param {
        family: "mmv_mw",
        name: "min_elems",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest weight elements (in_f * out_f) that take the one-row int8 decode GEMV \
              (0 = no floor)",
        rule: "0 (promoted cross-tier win across integrated Intel Xe1 ANV, NVIDIA MX550, Raphael \
               iGPU RADV, and RX 7900 XTX RADV)",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(t.mmv_mw_min_elems as u64),
        set: |t, _, v| t.mmv_mw_min_elems = v.usize(),
    },
    Param {
        family: "mmv_mw",
        name: "fuse_quant",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the one-row int8 decode GEMV quantizes its activations inline (the _fuseq builds) \
              instead of a separate quant_q8 dispatch, for the formats that have a fused build",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.mmv_mw_fuse_quant),
        set: |t, _, v| t.mmv_mw_fuse_quant = v.flag(),
    },
    Param {
        family: "mmv_mw",
        name: "q2_warp",
        kind: Kind::Variant,
        ty: Ty::Choice(crate::kernels::Q2WarpMode::NAMES),
        axis: Axis::None,
        doc: "1-warp (32-lane) int8 dp4a Q2_0 / PQ2_0 / Q1_0 / PQ1_0 / TQ1_0 / PTQ1_0 decode GEMV \
              (native_mmv_q2_warp) and its bit-identical multi-row MTP-verify twin \
              (native_mmv_q2_warp_mrow): nr2 (32 K-lanes, 2 outputs/WG), k16_nr1 (2x16 K-lanes, \
              2 outputs/WG), or k16_nr2 (2x16 K-lanes, 4 outputs/WG); off keeps native_mmv_mrow",
        rule: "off (rows set nr2 on discrete RDNA3 under Mesa RADV via radv-rdna3-mmv-q2-warp and \
               integrated Intel Xe1 under Mesa ANV via intel-xe-lp-anv-integrated-mmv-q2-warp, \
               and k16_nr1 on the NVIDIA MX550 via nvidia-mx550-mmv-q2-warp)",
        default: |_, _| Value::Text(crate::kernels::Q2WarpMode::Off.name().to_string()),
        get: |t, _| Value::Text(t.mmv_q2_warp.name().to_string()),
        set: |t, _, v| {
            t.mmv_q2_warp =
                crate::kernels::Q2WarpMode::from_name(v.text()).expect("validated as a Q2WarpMode");
        },
    },
    Param {
        family: "mmv_mrow",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the int8 multi-row GEMV (MrowArm::Int8): linear_mmv_mrow_at for the 2..=8 row band and \
              its rows 9..=16 twin; off keeps those bands on the f32 dequantising multi-row GEMV \
              where its kernel exists, and the tiled GEMM where it does not",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.mmv_mrow_enabled),
        set: |t, _, v| t.mmv_mrow_enabled = v.flag(),
    },
    Param {
        family: "mmv_mrow",
        name: "min_elems",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest weight elements (in_f * out_f) that take the int8 multi-row GEMV \
              (0 = no floor)",
        rule: "0 (promoted cross-tier win across integrated Intel Xe1 ANV, NVIDIA MX550, Raphael \
               iGPU AMD_PROPRIETARY/RADV, and RX 7900 XTX RADV)",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(t.mmv_mrow_min_elems as u64),
        set: |t, _, v| t.mmv_mrow_min_elems = v.usize(),
    },
    Param {
        family: "mmv_mrow",
        name: "min_m",
        kind: Kind::Host,
        ty: uint(2, MROW_ROWS_MAX),
        axis: Axis::None,
        doc: "fewest token rows m that take the int8 multi-row GEMV (2..=16; shapes below it in \
              the 2..=8 band keep the f32 dequant multi-row GEMV, and 9..=16 fall through to \
              the tiled GEMM)",
        rule: "2 (promoted cross-tier win across integrated Intel Xe1 ANV, NVIDIA MX550, Raphael \
               iGPU AMD_PROPRIETARY/RADV, and RX 7900 XTX RADV)",
        default: |_, _| Value::Uint(2),
        get: |t, _| Value::Uint(t.mmv_mrow_min_m as u64),
        set: |t, _, v| t.mmv_mrow_min_m = v.usize(),
    },
    Param {
        family: "mmv_mrow",
        name: "narrow_max_m",
        kind: Kind::Host,
        ty: uint(1, MROW_ROWS_MAX),
        axis: Axis::None,
        doc: "max token rows m taking the narrow multi-row GEMV sub-band at any output width \
              before wide_out_f_max / m16_wide_out_f_max apply (1..=16)",
        rule: "4 (matches the MR=4 m4 build ceiling)",
        default: |_, _| Value::Uint(4),
        get: |t, _| Value::Uint(t.mmv_mrow_narrow_max_m as u64),
        set: |t, _, v| t.mmv_mrow_narrow_max_m = v.usize(),
    },
    Param {
        family: "mmv_mrow",
        name: "max_m",
        kind: Kind::Host,
        ty: uint(2, MROW_ROWS_MAX),
        axis: Axis::None,
        doc: "max token rows m admitted to the multi-row GEMV bands (2..=16; setting 8 disables \
              the 9..=16 two-slice int8 band)",
        rule: "16",
        default: |_, _| Value::Uint(16),
        get: |t, _| Value::Uint(t.mmv_mrow_max_m as u64),
        set: |t, _, v| t.mmv_mrow_max_m = v.usize(),
    },
    Param {
        family: "mmv_mrow",
        name: "max_out_f",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "the int8 multi-row GEMV takes weights strictly below this output width \
              (max = no ceiling, 0 = off)",
        rule: "65536 (keeps vocab-sized lm_head projections off the int8 multi-row GEMV)",
        default: |_, _| Value::Uint(65536),
        get: |t, _| Value::Uint(t.mmv_mrow_max_out_f as u64),
        set: |t, _, v| t.mmv_mrow_max_out_f = v.usize(),
    },
    Param {
        family: "mmv_mrow",
        name: "wide_out_f_max",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "multi-row GEMV output-width ceiling (out_f <= N) for 5..=8 rows (m = 2..=4 ignores \
              this ceiling; int8 still checks mmv_mrow.max_out_f)",
        rule: "65536 (promoted cross-tier win across RX 7900 XTX, integrated AMD RDNA2 under \
               AMD_PROPRIETARY, integrated Intel Xe1 under Mesa ANV, and NVIDIA MX550; keeps \
               fused gate+up projections on multi-row GEMV at pp8)",
        default: |_, _| Value::Uint(65536),
        get: |t, _| Value::Uint(t.mmv_mrow_wide_out_f_max as u64),
        set: |t, _, v| t.mmv_mrow_wide_out_f_max = v.usize(),
    },
    Param {
        family: "mmv_mrow",
        name: "m16_wide_out_f_max",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "int8 multi-row GEMV output-width ceiling (out_f <= N) for 9..=16 rows (int8 still \
              checks mmv_mrow.max_out_f)",
        rule: "65536 (promoted cross-tier win across RX 7900 XTX, integrated AMD RDNA2 under \
               AMD_PROPRIETARY, and integrated Intel Xe1 under Mesa ANV; \
               nvidia-mx550-mrow-wide-out-f keeps 8192 on the NVIDIA MX550 where 64x64 MMQ beats \
               m16 at out_f = 13824)",
        default: |_, _| Value::Uint(65536),
        get: |t, _| Value::Uint(t.mmv_mrow_m16_wide_out_f_max as u64),
        set: |t, _, v| t.mmv_mrow_m16_wide_out_f_max = v.usize(),
    },
    Param {
        family: "mmv_mrow",
        name: "prefill_int8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::Dtype,
        doc: "an ordinary (non-verify) batched forward of a Linear of this weight format may \
              take the int8 multi-row GEMV (its other gates still apply); false keeps it on the \
              dequantizing multi-row GEMV. MTP verify batches follow mmv_mw.decode_int8 instead",
        rule: "true for all 28 formats (every measured win)",
        default: |_, q| {
            Value::Bool(crate::adapter::mrow_int8_prefill_dtypes(dtype_of(
                q.expect("qualified"),
            )))
        },
        get: |t, q| Value::Bool(t.mmv_mrow_prefill_int8[q.expect("qualified")]),
        set: |t, q, v| t.mmv_mrow_prefill_int8[q.expect("qualified")] = v.flag(),
    },
    Param {
        family: "mmv_mrow",
        name: "o4_max_in_f",
        kind: Kind::Variant,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "the int8 multi-row GEMV takes its four-outputs-per-workgroup build below this \
              input width",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(t.mmv_o4_max_in_f as u64),
        set: |t, _, v| t.mmv_o4_max_in_f = v.usize(),
    },
    Param {
        family: "mmv_mrow",
        name: "o4_all_widths",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the four-outputs build at every input width",
        rule: "true on an integrated GPU, else false",
        default: |f, _| Value::Bool(f.integrated),
        get: |t, _| Value::Bool(t.mmv_o4_all_widths),
        set: |t, _, v| t.mmv_o4_all_widths = v.flag(),
    },
    Param {
        family: "mmv_mrow",
        name: "m4",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the four-row build (-DMRV=4) of the int8 multi-row GEMV for up to four rows; off \
              keeps the eight-row build",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.mmv_mrow_m4),
        set: |t, _, v| t.mmv_mrow_m4 = v.flag(),
    },
    Param {
        family: "mmv_mrow",
        name: "m16",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the 16-row build of the multi-row GEMV (both int8 and f32) for the 9..=16 row band",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.mmv_mrow_m16),
        set: |t, _, v| t.mmv_mrow_m16 = v.flag(),
    },
    Param {
        family: "mmv_mrow",
        name: "q4k_packed_meta",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the Q4_K and Q5_K multi-row builds read each super-block header with one 16-byte load \
              (the output is bit-identical)",
        rule: "true (bit-identical cross-tier win across AMD RDNA2 iGPU under AMD_PROPRIETARY and \
               MESA_RADV, integrated Intel Xe1 under Mesa ANV, and NVIDIA MX550; flat on discrete \
               RX 7900 XTX)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.mmv_q4k_packed_meta),
        set: |t, _, v| t.mmv_q4k_packed_meta = v.flag(),
    },
    Param {
        family: "mmv_mrow",
        name: "m1_decode",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "a one-row dispatch (decode) of a Q4_K or Q6_K weight takes a build compiled for one \
              row (native_mmv_mrow _m1) instead of the four-row one. Speculative decoding needs \
              one row and several rows to give the same bits, and with this on they come from \
              different builds: the output was the same on the one card tested (Arc A750, Mesa \
              ANV), elsewhere that is unproven. There Qwen3-0.6B, 1.7B and gemma-3-1b Q4_K_M \
              decode 1.01 to 1.07 times as fast (tg64, depth 0 to 32768). Other formats keep \
              the four-row build, mmv_mw.fuse_quant takes a one-row dispatch first, and with \
              mmv_mrow.m4 off every format keeps the eight-row one",
        rule: "false (its speed was measured, and its output compared with the four-row builds', on \
               one card only; a row turns it on for discrete Xe1 under Mesa ANV, that card's class)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.mmv_m1_decode),
        set: |t, _, v| t.mmv_m1_decode = v.flag(),
    },
    Param {
        family: "mmv_mrow",
        name: "untiled_int8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "a Linear past the multi-row bands (more rows than mmv_mrow.max_m) whose shape the \
              tiled GEMMs cannot take (out_f not a multiple of 64) runs the int8 multi-row GEMV \
              (Q8_0 in one dispatch, other formats in row chunks), so an int8 prefill has no \
              Linear on the f32 per-row GEMV; off keeps that GEMV. With gemm.mmq_lo on for Q8_0, \
              a Q8_0 one runs on two activation codes",
        rule: "false; true on Intel Xe1 under Mesa ANV (its two table.toml rows: integrated, \
               and discrete, measured on the Arc A750 and in part on the A770); the NVIDIA MX550 \
               row is held for an accuracy margin; off elsewhere: unmeasured on the other non-coopmat \
               devices (Raphael's RDNA2 iGPU among them), and on a cooperative-matrix device it \
               swaps an f32 Linear for an int8 one inside a phase that stays f16-operand mixed",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.mmv_mrow_untiled_int8),
        set: |t, _, v| t.mmv_mrow_untiled_int8 = v.flag(),
    },
    Param {
        family: "mmv_decode",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the legacy m=1 int8 decode GEMV (native_mmv_*.comp: linear_mmv_at, and linear_add_mmv \
              for a fused Linear+Add), where mmv_mw.decode_int8 does not take the one-row Linear; \
              off, a one-row Linear the legacy GEMV would have taken keeps the int8 multi-row GEMV's \
              rows=1 dispatch, or the scalar dequant GEMV",
        rule: "false (opt-in; ANDed with kernels.vulkan.mmv at call sites, since the scalar \
               dequant GEMV beats it on measured cards)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.mmv_decode_enabled),
        set: |t, _, v| t.mmv_decode_enabled = v.flag(),
    },
    Param {
        family: "mmv_decode",
        name: "min_elems",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest weight elements (in_f * out_f) that take the legacy m=1 int8 decode GEMV \
              (native_mmv_*.comp); below it the extra quant_q8 dispatch costs more than the \
              kernel saves (0 = no floor)",
        rule: "50331648 (48 Mi elements)",
        default: |_, _| Value::Uint(48 << 20),
        get: |t, _| Value::Uint(t.mmv_decode_min_elems as u64),
        set: |t, _, v| t.mmv_decode_min_elems = v.usize(),
    },
];

/// The `DType` a `mmv_mw` qualifier index stands for.
fn dtype_of(q: usize) -> infr_core::DType {
    MMV_MW_DTYPES[q].1
}

/// `mmv_mw.decode_int8`'s generic default for `dt` (its rule says why each format is on or off).
fn decode_int8_default(dt: infr_core::DType) -> bool {
    use infr_core::DType::{
        Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Nl, Iq4Xs, Mxfp4, Nvfp4, Pq1_0, Pq2_0,
        Ptq1_0, Q1_0, Q2_0, Q2K, Q3K, Q4_0, Q4_1, Q4K, Q5_0, Q5_1, Q5K, Q6K, Q8_0, Tq1_0, Tq2_0,
    };
    matches!(
        dt,
        Q2K | Q3K
            | Q4K
            | Q5K
            | Q6K
            | Q8_0
            | Q4_0
            | Q4_1
            | Q5_0
            | Q5_1
            | Iq4Nl
            | Iq4Xs
            | Mxfp4
            | Nvfp4
            | Q2_0
            | Pq2_0
            | Q1_0
            | Pq1_0
            | Tq1_0
            | Ptq1_0
            | Tq2_0
            | Iq2Xxs
            | Iq2Xs
            | Iq2S
            | Iq3Xxs
            | Iq3S
            | Iq1S
            | Iq1M
    )
}
