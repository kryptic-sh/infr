//! Every tunable parameter, one descriptor each: what it is, what values it takes, its generic
//! default as a function of the device's facts, and how it reaches the typed [`Tuning`] struct.
//!
//! S1 of `docs/plan/10-tunable-kernels.md`: every value here is a runtime choice that existed
//! before the table did, migrated VERBATIM — the generic defaults below reproduce exactly what the
//! code chose before, on every device. Moving a default is a later, separate step.

use super::ladder::Schedule;
use super::width;
use super::{DeviceFacts, Tuning, MMQ_DTYPES, MMV_MW_DTYPES, Q2_DTYPES};

/// How a parameter acts on the kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A number or word the host uses to choose a dispatch or size a budget: a threshold, a split
    /// count, a band, a queue family, a share of VRAM.
    Host,
    /// Selects which BUILD of a kernel runs (no new build appears; it picks among existing ones).
    Variant,
    /// A pinned subgroup width.
    Pin,
    /// A specialization constant of a kernel (`shaders/params.glsl`): one build serves every value.
    Spec,
    /// Must equal a literal compiled into a shader: reported, not settable, held by a drift test.
    Fixed,
}

impl Kind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Host => "host",
            Kind::Variant => "variant",
            Kind::Pin => "pin",
            Kind::Spec => "spec",
            Kind::Fixed => "fixed",
        }
    }
}

/// A boolean tuning value as every setting spells it: `true`/`false`, `1`/`0`, `yes`/`no`,
/// `on`/`off`. Public so a reader of a pinned value (the tolerance gate's known-defect scoping)
/// parses it the way the resolver does.
pub fn parse_bool(raw: &str) -> Result<bool, String> {
    match raw {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!("expected true or false (got {other:?})")),
    }
}

/// A parameter's type and declared range.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Ty {
    /// An unsigned integer in `min..=max`. `max` may be spelled `max`.
    Uint { min: u64, max: u64 },
    /// `true`/`false` (also `1`/`0`, `yes`/`no`, `on`/`off`).
    Bool,
    /// One of a fixed set of integers.
    Set(&'static [u64]),
    /// One of a fixed set of build names, or `none` for no build.
    Names(&'static [&'static str]),
    /// Exactly one of a fixed set of words.
    Choice(&'static [&'static str]),
    /// `auto`, a fixed number, or a ladder (`value@threshold;...`) whose step values are the set.
    Schedule(&'static [u64]),
}

impl Ty {
    /// The declared range in words, for `infr tune list`.
    pub(crate) fn describe(self) -> String {
        match self {
            Ty::Uint { min, max } => format!("{min}..={}", show_uint(max)),
            Ty::Bool => "true|false".to_string(),
            Ty::Set(v) => v.iter().map(u64::to_string).collect::<Vec<_>>().join("|"),
            Ty::Names(names) => format!("{}|none", names.join("|")),
            Ty::Choice(words) => words.join("|"),
            Ty::Schedule(values) => format!(
                "auto|{}|<value>@<threshold>[;<value>@<threshold>]",
                values
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join("|")
            ),
        }
    }

    /// Parse a value as typed by a user or a row, and check it is in range.
    pub(crate) fn parse(self, raw: &str) -> Result<Value, String> {
        let raw = raw.trim();
        match self {
            Ty::Uint { min, max } => {
                let v = if raw.eq_ignore_ascii_case("max") {
                    max
                } else {
                    raw.parse::<u64>()
                        .map_err(|_| format!("expected an unsigned integer (got {raw:?})"))?
                };
                if v < min || v > max {
                    return Err(format!(
                        "{} is out of range {min}..={}",
                        show_uint(v),
                        show_uint(max)
                    ));
                }
                Ok(Value::Uint(v))
            }
            Ty::Bool => parse_bool(raw).map(Value::Bool),
            Ty::Set(set) => {
                let v = raw
                    .parse::<u64>()
                    .map_err(|_| format!("expected an unsigned integer (got {raw:?})"))?;
                if set.contains(&v) {
                    Ok(Value::Uint(v))
                } else {
                    Err(match set {
                        [a, b] => format!("must be {a} or {b} (got {v})"),
                        _ => format!("must be one of {} (got {v})", self.describe()),
                    })
                }
            }
            Ty::Names(names) => {
                if raw == "none" || names.contains(&raw) {
                    Ok(Value::Text(raw.to_string()))
                } else {
                    Err(format!("must be one of {} (got {raw:?})", self.describe()))
                }
            }
            Ty::Choice(words) => {
                if words.contains(&raw) {
                    Ok(Value::Text(raw.to_string()))
                } else {
                    Err(format!("must be one of {} (got {raw:?})", self.describe()))
                }
            }
            Ty::Schedule(values) => {
                let schedule = Schedule::parse(raw)?;
                for v in schedule.values() {
                    if !values.contains(&v) {
                        return Err(format!(
                            "a step must be one of {} (got {v})",
                            self.describe()
                        ));
                    }
                }
                Ok(Value::Text(schedule.to_string()))
            }
        }
    }

    /// Whether `v` is a value of this type in range (what a resolved value must satisfy).
    pub(crate) fn admits(self, v: &Value) -> bool {
        match (self, v) {
            (Ty::Uint { min, max }, Value::Uint(x)) => (min..=max).contains(x),
            (Ty::Set(set), Value::Uint(x)) => set.contains(x),
            (Ty::Bool, Value::Bool(_)) => true,
            (Ty::Names(names), Value::Text(s)) => s == "none" || names.contains(&s.as_str()),
            (Ty::Choice(words), Value::Text(s)) => words.contains(&s.as_str()),
            (Ty::Schedule(_), Value::Text(s)) => self.parse(s).is_ok(),
            _ => false,
        }
    }
}

/// `u64::MAX` (and `usize::MAX`, the same on every target this builds for) prints as `max`.
fn show_uint(v: u64) -> String {
    if v == u64::MAX || v == usize::MAX as u64 {
        "max".to_string()
    } else {
        v.to_string()
    }
}

/// A parameter value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Value {
    Uint(u64),
    Bool(bool),
    Text(String),
}

impl Value {
    fn uint(&self) -> u64 {
        match self {
            Value::Uint(v) => *v,
            other => unreachable!("validated as an integer, got {other:?}"),
        }
    }
    fn flag(&self) -> bool {
        match self {
            Value::Bool(b) => *b,
            other => unreachable!("validated as a boolean, got {other:?}"),
        }
    }
    fn text(&self) -> &str {
        match self {
            Value::Text(s) => s,
            other => unreachable!("validated as text, got {other:?}"),
        }
    }
    pub(super) fn u32(&self) -> u32 {
        u32::try_from(self.uint()).expect("range-checked to fit u32")
    }
    fn usize(&self) -> usize {
        usize::try_from(self.uint()).expect("range-checked to fit usize")
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::Uint(v) => f.write_str(&show_uint(*v)),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Text(s) => f.write_str(s),
        }
    }
}

/// What a parameter is keyed on beyond the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Axis {
    /// One value per device.
    None,
    /// One value per quant format of [`MMV_MW_DTYPES`] (`family.param@q4_k`).
    Dtype,
    /// One value per quant format of [`MMQ_DTYPES`] (`gemm.mmq_lo@q2_0`).
    MmqDtype,
    /// One value per quant format of [`Q2_DTYPES`] (`gemm.q2_warp@q2_0`).
    Q2Dtype,
    /// A plain value and one per quant format of [`Q2_DTYPES`]
    /// (`gemm.coopmat_fresh_acc@q2_0`). A format nothing names follows the plain value, as an
    /// unqualified setting applies to every slot; every other format reads the plain one.
    PlainAndQ2Dtype,
}

impl Axis {
    /// The qualifier spellings, in storage order (empty for [`Axis::None`]).
    pub(crate) fn qualifiers(self) -> Vec<&'static str> {
        match self {
            Axis::None => Vec::new(),
            Axis::Dtype => MMV_MW_DTYPES.iter().map(|&(n, _)| n).collect(),
            Axis::MmqDtype => MMQ_DTYPES.iter().map(|&(n, _)| n).collect(),
            Axis::Q2Dtype | Axis::PlainAndQ2Dtype => Q2_DTYPES.iter().map(|&(n, _)| n).collect(),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Axis::None => "-",
            Axis::Dtype | Axis::MmqDtype | Axis::Q2Dtype | Axis::PlainAndQ2Dtype => "dtype",
        }
    }
}

/// The qualifier index a parameter's accessors take: `None` on an unqualified parameter, the
/// position in [`Axis::qualifiers`] otherwise.
pub(crate) type Qual = Option<usize>;

/// One tunable parameter.
pub(crate) struct Param {
    pub family: &'static str,
    pub name: &'static str,
    pub kind: Kind,
    pub ty: Ty,
    pub axis: Axis,
    /// What it controls, one line.
    pub doc: &'static str,
    /// The generic default's rule, in words.
    pub rule: &'static str,
    /// The generic default on a device.
    pub default: fn(&DeviceFacts, Qual) -> Value,
    /// Read it back out of the typed set (the report and the round-trip test use this).
    pub get: fn(&Tuning, Qual) -> Value,
    /// Write it into the typed set. Never called for a [`Kind::Fixed`] parameter.
    pub set: fn(&mut Tuning, Qual, &Value),
}

impl Param {
    /// `family.param`.
    pub(crate) fn key(&self) -> String {
        format!("{}.{}", self.family, self.name)
    }
}

const fn uint(min: u64, max: u64) -> Ty {
    Ty::Uint { min, max }
}

const U32: u64 = u32::MAX as u64;
const USIZE: u64 = usize::MAX as u64;

fn fixed_set(_: &mut Tuning, _: Qual, _: &Value) {
    unreachable!("a fixed parameter is never set")
}

/// The parameters whose default stands for a figure measured on the device rather than one the
/// facts decide (`device.llc_bytes`, see `crate::llc`). Their default is left out of the tuning
/// hash ([`super::TuningReport::hash`]), so a measurement's run-to-run noise never makes two
/// runs on the same card, driver and settings hash apart; a row or setting of them still counts.
pub(crate) const MEASURED: &[&str] = &["device.llc_bytes"];

/// Every parameter. `infr tune list` prints them in this order.
pub(crate) static PARAMS: &[Param] = &[
    // ── device ───────────────────────────────────────────────────────────────
    Param {
        family: "device",
        name: "sg_pref",
        kind: Kind::Pin,
        ty: Ty::Set(&[16, 32]),
        axis: Axis::None,
        doc: "subgroup width the decode GEMV/reduction kernels that take one are pinned to \
              (the dense subgroup GEMV has its own, gemv_sg.width, which follows this one)",
        rule: "16 (or the minimum, if above 16) when the device can pin 16 or less, else 32; a \
               16 the device cannot pin falls back to 32",
        default: |f, _| width::sg_pref_default(f),
        get: |t, _| Value::Uint(u64::from(t.sg_pref)),
        set: |t, _, v| t.sg_pref = v.u32(),
    },
    Param {
        family: "device",
        name: "llc_bytes",
        kind: Kind::Host,
        ty: uint(0, u64::MAX),
        axis: Axis::None,
        doc: "the GPU's last-level cache, in bytes, for the choices that size work by it; a \
              setting of 0 means not known and turns the measurement off",
        rule: "0 here, standing for the measured figure: a read-bandwidth sweep over growing \
               buffers, taking the size where the rate falls halfway from the cache's to the \
               memory's, run when the figure is first read (`infr tune show` reads it) and kept \
               per device and driver in the infr cache directory; a device row with the card's \
               published figure is used instead where one matches",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(t.llc_bytes),
        set: |t, _, v| t.llc_bytes = v.uint(),
    },
    // ── decode GEMV ──────────────────────────────────────────────────────────
    Param {
        family: "gemv",
        name: "variant",
        kind: Kind::Variant,
        ty: Ty::Names(crate::gemm::GEMV_RM_V2_VARIANTS),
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
        name: "kq_fma",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the fp32 decode GEMVs written for devices without an accelerated int8 dot: the \
              Q4_K/Q6_K GEMV on f32 activations (native_gemv_kq_fma, and its multi-row twin for \
              MTP verify batches), the multi-output f32 GEMV (linear_f32_mo) and the bf16 \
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
        ty: Ty::Choice(crate::gemm::KqWarpAct::NAMES),
        axis: Axis::None,
        doc: "the activation format of native_gemv_kq_warp and its multi-row verify twin: f32, or \
              exp_int8 (EXPERIMENTAL: quant_q8's codes and block scales, dotted with dp4a on the \
              same lane geometry; needs an accelerated int8 dot, `kernels.vulkan.mmv`, \
              `mmv_mw.decode_int8` for the weight's format and no `mmv_mw.moe_float` graph, and \
              falls back to f32 without them). exp_int8 fails its accuracy checks and buys no \
              decode speed, so no device row selects it; the figures are in \
              docs/kernel-tuning.md",
        rule: "f32",
        default: |_, _| Value::Text(crate::gemm::KqWarpAct::F32.name().to_string()),
        get: |t, _| Value::Text(t.gemv_kq_warp_act.name().to_string()),
        set: |t, _, v| {
            t.gemv_kq_warp_act = crate::gemm::KqWarpAct::from_name(v.text())
                .expect("validated as a KqWarpAct");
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
        doc: "log2 of the threads per output of the one-row f32 GEMV (linear_f32_mo, taken \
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
              (native_f16{,_rm2,_rm4}{,_res}, native_mrow_f16*). Model runs do not select \
              these builds yet, so this changes nothing there",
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
        ty: Ty::Set(&[8, 16, 32, 64]),
        axis: Axis::None,
        doc: "lanes of the subgroup the dense subgroup GEMV's workgroup is pinned to and uses, \
              one build serving each; a width the device cannot pin is refused, and on the wave64 \
              path 64 is native and 32 runs the wave64.glsl emulation. Widths add the sums in \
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
        rule: "true for all 14 formats (q4_k, q6_k, q2_k, q3_k, q5_k, q8_0, q4_0, q5_0, q4_1, \
               q5_1, iq4_nl, iq4_xs, q2_0 and pq2_0); a row turns q4_k off for AMD RDNA4 under \
               RADV",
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
        ty: Ty::Choice(crate::gemm::Q2WarpMode::NAMES),
        axis: Axis::None,
        doc: "1-warp (32-lane) int8 dp4a Q2_0 / PQ2_0 decode GEMV (native_mmv_q2_warp) and its \
              bit-identical multi-row MTP-verify twin (native_mmv_q2_warp_mrow): nr2 (32 \
              K-lanes, 2 outputs/WG), k16_nr1 (2x16 K-lanes, 2 outputs/WG), or k16_nr2 (2x16 \
              K-lanes, 4 outputs/WG); off keeps native_mmv_mrow",
        rule: "off (rows set nr2 on integrated Intel Xe1 under Mesa ANV via \
               intel-xe-lp-anv-integrated-mmv-q2-warp and k16_nr1 on the NVIDIA MX550 via \
               nvidia-mx550-mmv-q2-warp)",
        default: |_, _| Value::Text(crate::gemm::Q2WarpMode::Off.name().to_string()),
        get: |t, _| Value::Text(t.mmv_q2_warp.name().to_string()),
        set: |t, _, v| {
            t.mmv_q2_warp = crate::gemm::Q2WarpMode::from_name(v.text())
                .expect("validated as a Q2WarpMode");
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
        ty: uint(2, 16),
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
        ty: uint(1, 16),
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
        ty: uint(2, 16),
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
        rule: "true for all 14 formats (every measured win)",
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
        name: "q4k_packed_meta",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the Q4_K four-outputs builds read each super-block header with one 16-byte load \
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
        name: "untiled_int8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "a Linear past the multi-row bands (more rows than mmv_mrow.max_m) whose shape the \
              tiled GEMMs cannot take (out_f not a multiple of 64) runs the int8 multi-row GEMV \
              in row chunks, so an int8 prefill has no Linear on the f32 per-row GEMV; off keeps \
              that GEMV",
        rule: "false; true on integrated Intel Xe1 under Mesa ANV (its table.toml row), the \
               device class it was measured on; the NVIDIA MX550 row is held for an accuracy \
               margin; off elsewhere: unmeasured on the other non-coopmat devices (Raphael's \
               RDNA2 iGPU among them), and on a cooperative-matrix device it swaps an f32 \
               Linear for an int8 one inside a phase that stays f16-operand mixed",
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
        rule: "true (ANDed with kernels.vulkan.mmv_decode and kernels.vulkan.mmv; mmv_decode is off \
               by default, so the route stays off until a run opts in)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.mmv_decode_enabled),
        set: |t, _, v| t.mmv_decode_enabled = v.flag(),
    },
    // ── attention ────────────────────────────────────────────────────────────
    Param {
        family: "attn_flash",
        name: "min_rows",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest query rows that take flash attention (and the non-coopmat flash tier) at \
              attn_flash.min_kv_deep+ keys; 64+ rows always do",
        rule: "8",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(t.flash_min_rows as u64),
        set: |t, _, v| t.flash_min_rows = v.usize(),
    },
    Param {
        family: "attn_flash",
        name: "min_head_rows",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest query rows * KV heads tiles that take coopmat flash attention below 64 \
              rows (also the ceiling below which attn_mrows widens to 8 rows at hd=128)",
        rule: "64 (measured on RX 7900 XTX at 32k depth: 8 rows x 8 KV heads wins, 8 x 4 loses)",
        default: |_, _| Value::Uint(64),
        get: |t, _| Value::Uint(t.flash_min_head_rows as u64),
        set: |t, _, v| t.flash_min_head_rows = v.usize(),
    },
    Param {
        family: "attn_flash",
        name: "min_kv_deep",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest cached keys for the deep-kv small-m flash tier (coopmat flash, GQA fold, \
              and non-coopmat flash); 64+ query rows take flash at any depth",
        rule: "8192 (rows lower it to 1024 for integrated Intel Xe1 under Mesa ANV and integrated \
               AMD RDNA2 under AMD_PROPRIETARY)",
        default: |_, _| Value::Uint(8192),
        get: |t, _| Value::Uint(t.flash_min_kv_deep as u64),
        set: |t, _, v| t.flash_min_kv_deep = v.usize(),
    },
    Param {
        family: "attn_flash",
        name: "force_bm32",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "always take the 32-row flash tile (else 64 rows when shared memory allows and the \
              tile is full)",
        rule: "false (a row turns it on for AMD RDNA4 under RADV)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_force_bm32),
        set: |t, _, v| t.flash_force_bm32 = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "row_own",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the flash prefill keeps O in loop-carried cooperative-matrix accumulators instead \
              of a shared slab, through a per-subgroup rescale scratch (the output is \
              bit-identical)",
        rule: "false (a row turns it on where it was measured faster)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_row_own),
        set: |t, _, v| t.flash_row_own = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "sg_rows",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc:
            "the hd=128 flash prefill over a bound f16 cache takes attn_flash_sg, in which each \
              subgroup owns 16 query rows with O in registers and no workgroup barrier (the \
              output is bit-identical); other head dims, BDA, staged and dequant builds keep theirs",
        rule: "false (rows turn it on for AMD RDNA4 under RADV and discrete RDNA3 under AMD_PROPRIETARY)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_sg_rows),
        set: |t, _, v| t.flash_sg_rows = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "coopmat2",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in: the hd=128 flash prefill over a bound f16 cache takes attn_flash_cm2, \
              which keeps S/P/O as VK_NV_cooperative_matrix2 workgroup-scope matrices and does \
              the online softmax in-fragment (requires caps.coopmat2, the f16 coopmat tier and \
              attn_flash.warp; takes precedence over attn_flash.gqa_fold, sg_rows and \
              row_own; always the 64-row tile, whatever attn_flash.force_bm32 or the shared-memory \
              tile pick say; output bits move against the warp builds); unvalidated on hardware",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_coopmat2),
        set: |t, _, v| t.flash_coopmat2 = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "gqa_fold",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc:
            "the flash prefill folds the query-head group of a KV head into the tile's rows, so a \
              few tokens fill a 16/32/64-row tile, and raises the split count to refill the \
              shrunken grid (output bits may move, when the folded and unfolded partials \
              pick different split counts)",
        rule: "false (row turns it on for discrete RDNA3 under AMD_PROPRIETARY)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_gqa_fold),
        set: |t, _, v| t.flash_gqa_fold = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "splits",
        kind: Kind::Host,
        ty: uint(0, super::ATTN_PREFILL_MAX_SPLITS as u64),
        axis: Axis::None,
        doc: "flash-attention prefill split-K count, at most 8 (the partials scratch); 0 = the \
              policy below",
        rule: "0 (policy)",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(u64::from(t.flash.splits)),
        set: |t, _, v| t.flash.splits = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "full_wg",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: no split once the plain grid has this many workgroups",
        rule: "1024",
        default: |_, _| Value::Uint(1024),
        get: |t, _| Value::Uint(u64::from(t.flash.full_wg)),
        set: |t, _, v| t.flash.full_wg = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "target_wg",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: split to about this many workgroups",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(u64::from(t.flash.target_wg)),
        set: |t, _, v| t.flash.target_wg = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "max_splits",
        kind: Kind::Host,
        ty: uint(2, super::ATTN_PREFILL_MAX_SPLITS as u64),
        axis: Axis::None,
        doc: "policy: most splits (the partials scratch is sized for 8)",
        rule: "8",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(u64::from(t.flash.max_splits)),
        set: |t, _, v| t.flash.max_splits = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "min_kv",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: no split below this many keys",
        rule: "4096",
        default: |_, _| Value::Uint(4096),
        get: |t, _| Value::Uint(u64::from(t.flash.min_kv)),
        set: |t, _, v| t.flash.min_kv = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "kv_per_split",
        kind: Kind::Host,
        ty: uint(1, U32),
        axis: Axis::None,
        doc: "policy: at least this many keys per split",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(u64::from(t.flash.kv_per_split)),
        set: |t, _, v| t.flash.kv_per_split = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "fold_max_splits",
        kind: Kind::Host,
        ty: uint(2, 64),
        axis: Axis::None,
        doc: "most split-K partials the GQA-folded flash prefill (attn_flash.gqa_fold) raises to \
              as its folded grid shrinks (the partials scratch is sized for the count resolved)",
        rule: "32",
        default: |_, _| Value::Uint(u64::from(super::FLASH_FOLD_MAX_SPLITS)),
        get: |t, _| Value::Uint(u64::from(t.flash_fold_max_splits)),
        set: |t, _, v| t.flash_fold_max_splits = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "fold_kv_per_split",
        kind: Kind::Host,
        ty: uint(1, U32),
        axis: Axis::None,
        doc: "fewest keys a raised GQA-folded flash prefill split covers",
        rule: "256 (at the 8k-key flash floor a 4-KV-head model's single folded tile still \
               reaches one workgroup a compute unit on a 96-unit part)",
        default: |_, _| Value::Uint(u64::from(super::FLASH_FOLD_MIN_KV_PER_SPLIT)),
        get: |t, _| Value::Uint(u64::from(t.flash_fold_kv_per_split)),
        set: |t, _, v| t.flash_fold_kv_per_split = v.u32(),
    },
    Param {
        family: "attn_flash",
        name: "warp",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the hd=128 coopmat flash prefill over an f16 KV (bound or by device address) or \
              dequant-in-flash takes the register-tiled warp builds (attn_flash_warp*, and the \
              attn_flash_own / attn_flash_sg / GQA-fold builds that need them), else attn_flash \
              / attn_flash_partial",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.flash_warp),
        set: |t, _, v| t.flash_warp = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "kv_bda",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the coopmat flash prefill over an f16 KV cache reads K/V by 64-bit device address \
              (the _bda builds) instead of bound buffers",
        rule: "false (measured slower on RDNA3 under RADV)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_kv_bda),
        set: |t, _, v| t.flash_kv_bda = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "stage",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the coopmat flash prefill stages the f16 KV through shared memory \
              (attn_flash_partial's staged builds, split-K partial + combine always; \
              attn_flash.dequant wins)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_stage),
        set: |t, _, v| t.flash_stage = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "dequant",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the coopmat flash prefill over a Q4_0/Q4_1/Q5_0/Q5_1 KV cache (K and V alike) \
              decodes the blocks in-kernel instead of a dequant_kv_f16 prepass",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_dequant),
        set: |t, _, v| t.flash_dequant = v.flag(),
    },
    Param {
        family: "attn_flash",
        name: "fresh_acc",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the hd=128 coopmat flash prefill over a bound or BDA f16 cache takes the \
              fresh-accumulator twins (`_fa`) of attn_flash_sg, attn_flash_warp, attn_flash_own \
              and the GQA-fold builds: each KV block's P.V sums in a zeroed accumulator tile \
              that is then added into the running O in f32, so the matrix unit's accumulate \
              restarts each block, not once per split. It removes 86 to 99% of the one-signed bias \
              RDNA4's WMMA accumulate grows with the keys a split covers, though each block's \
              rounding still adds across blocks, at the cost of one f32 add per O fragment per \
              block. The staged and dequant-in-flash builds, attn_flash_cm2, the non-warp \
              attn_flash_partial (attn_flash.warp = false) and the other head dims keep the \
              plain accumulate",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.flash_fresh_acc),
        set: |t, _, v| t.flash_fresh_acc = v.flag(),
    },
    Param {
        family: "attn_pv",
        name: "splits",
        kind: Kind::Host,
        ty: uint(0, super::ATTN_PREFILL_MAX_SPLITS as u64),
        axis: Axis::None,
        doc: "non-flash coopmat attention P·V split-K count, at most 8 (the partials scratch); \
              0 = the policy below",
        rule: "0 (policy)",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(u64::from(t.pv.splits)),
        set: |t, _, v| t.pv.splits = v.u32(),
    },
    Param {
        family: "attn_pv",
        name: "full_wg",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: no split once the plain grid has this many workgroups",
        rule: "1024",
        default: |_, _| Value::Uint(1024),
        get: |t, _| Value::Uint(u64::from(t.pv.full_wg)),
        set: |t, _, v| t.pv.full_wg = v.u32(),
    },
    Param {
        family: "attn_pv",
        name: "target_wg",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: split to about this many workgroups",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(u64::from(t.pv.target_wg)),
        set: |t, _, v| t.pv.target_wg = v.u32(),
    },
    Param {
        family: "attn_pv",
        name: "max_splits",
        kind: Kind::Host,
        ty: uint(2, super::ATTN_PREFILL_MAX_SPLITS as u64),
        axis: Axis::None,
        doc: "policy: most splits (the partials scratch is sized for 8)",
        rule: "8",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(u64::from(t.pv.max_splits)),
        set: |t, _, v| t.pv.max_splits = v.u32(),
    },
    Param {
        family: "attn_pv",
        name: "min_kv",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "policy: no split below this many (padded) keys",
        rule: "4096",
        default: |_, _| Value::Uint(4096),
        get: |t, _| Value::Uint(u64::from(t.pv.min_kv)),
        set: |t, _, v| t.pv.min_kv = v.u32(),
    },
    Param {
        family: "attn_pv",
        name: "kv_per_split",
        kind: Kind::Host,
        ty: uint(1, U32),
        axis: Axis::None,
        doc: "policy: at least this many keys per split",
        rule: "2048",
        default: |_, _| Value::Uint(2048),
        get: |t, _| Value::Uint(u64::from(t.pv.kv_per_split)),
        set: |t, _, v| t.pv.kv_per_split = v.u32(),
    },
    Param {
        family: "attn_nonfa",
        name: "qk_warp",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the non-flash coopmat attention prefill's Q·Kᵀ stage takes the 8-warp BN=256 \
              attn_qk_warp, else the 4-warp attn_qk",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.nonfa_qk_warp),
        set: |t, _, v| t.nonfa_qk_warp = v.flag(),
    },
    Param {
        family: "attn_nonfa",
        name: "pv_warp",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the non-flash coopmat attention prefill's P·V stage takes the 8-warp BN=128 \
              attn_pv_warp where hd % 128 == 0, else the 4-warp attn_pv",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.nonfa_pv_warp),
        set: |t, _, v| t.nonfa_pv_warp = v.flag(),
    },
    Param {
        family: "attn_canvas",
        name: "chunks",
        kind: Kind::Host,
        ty: uint(1, USIZE),
        axis: Axis::None,
        doc: "the canvas-mask (DiffusionGemma) split-K cuts its span into about this many chunks",
        rule: "3",
        default: |_, _| Value::Uint(3),
        get: |t, _| Value::Uint(t.canvas_chunks as u64),
        set: |t, _, v| t.canvas_chunks = v.usize(),
    },
    Param {
        family: "attn_nc_fa",
        name: "pv_unroll8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the non-coopmat flash prefill attention (attn_nc_fa) unrolls its P·V loop \
              PV_UNROLL keys at a time, else its -DPV_FULL_UNROLL build leaves the loop whole \
              for the driver to unroll (the same sums in the same order either way)",
        rule: "true on every device (rows can turn it off where the full unroll is faster)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.attn_nc_fa_pv_unroll8),
        set: |t, _, v| t.attn_nc_fa_pv_unroll8 = v.flag(),
    },
    Param {
        family: "attn_nc_fa",
        name: "gqa_heads",
        kind: Kind::Variant,
        ty: Ty::Set(&[1, 2, 4]),
        axis: Axis::None,
        doc: "heads of one kv group a non-coopmat flash prefill (attn_nc_fa) workgroup takes, \
              so each staged K/V block serves that many heads' query rows (the _g2/_g4 builds, \
              bit-identical to 1); a layer whose heads per kv head it does not divide takes \
              the largest of 2 and 1 that does",
        rule: "2 (bit-identical cross-tier win across all measured non-coopmat hardware classes: \
               integrated Intel Xe1 under Mesa ANV, integrated AMD RDNA2 under AMD_PROPRIETARY, \
               and NVIDIA MX550)",
        default: |_, _| Value::Uint(2),
        get: |t, _| Value::Uint(t.attn_nc_fa_gqa_heads as u64),
        set: |t, _, v| t.attn_nc_fa_gqa_heads = v.usize(),
    },
    Param {
        family: "attn_nc_fa",
        name: "rows",
        kind: Kind::Variant,
        ty: Ty::Set(&[32, 64]),
        axis: Axis::None,
        doc: "query rows of a non-coopmat flash prefill (attn_nc_fa) workgroup: 32, or 64 so each \
              staged K/V block serves twice the rows (the _r64 builds, bit-identical to 32 for \
              finite inputs). 64 takes only a GQA tile (attn_nc_fa.gqa_heads 2 or 4 after \
              narrowing) of head dim 256 or less, and only where the device's shared memory \
              holds its tile; every other layer takes 32",
        rule: "32 on every device (rows can turn 64 on where it is measured faster)",
        default: |_, _| Value::Uint(32),
        get: |t, _| Value::Uint(t.attn_nc_fa_rows as u64),
        set: |t, _, v| t.attn_nc_fa_rows = v.usize(),
    },
    Param {
        family: "attn_nc_fa",
        name: "min_head_rows",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest query rows * KV heads tiles that take the non-coopmat flash prefill \
              (attn_nc_fa) below 64 rows at attn_flash.min_kv_deep+ keys; fewer stay on the \
              split-K tier, which spreads a short prompt's keys over many more workgroups (the \
              coopmat tiers' floor is attn_flash.min_head_rows); the unit is rows * KV heads, so a model \
              with more KV heads crosses it at fewer rows",
        rule: "24 (a row lowers it to 16 for integrated Intel Xe1 under Mesa ANV and raises it to 28 \
               for NVIDIA MX550)",
        default: |_, _| Value::Uint(24),
        get: |t, _| Value::Uint(t.attn_nc_fa_min_head_rows as u64),
        set: |t, _, v| t.attn_nc_fa_min_head_rows = v.usize(),
    },
    Param {
        family: "attn_split",
        name: "target_chunks",
        kind: Kind::Fixed,
        ty: uint(32, 32),
        axis: Axis::None,
        doc: "decode split-K attention: chunks per head (attn_live.comp computes the same policy)",
        rule: "32 (fixed: attn_live.comp)",
        default: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.target_chunks as u64),
        get: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.target_chunks as u64),
        set: fixed_set,
    },
    Param {
        family: "attn_split",
        name: "min_chunk",
        kind: Kind::Fixed,
        ty: uint(64, 64),
        axis: Axis::None,
        doc: "split-K attention of a batched forward's rows: fewest keys per chunk (decode rows \
              take attn_split.decode_min_chunk)",
        rule: "64 (fixed: the host policy the small-batch prefill tiers were measured with)",
        default: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.min_chunk as u64),
        get: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.min_chunk as u64),
        set: fixed_set,
    },
    Param {
        family: "attn_split",
        name: "decode_min_chunk",
        kind: Kind::Host,
        // Decode's own ceiling: the split-K chunk the decode path prices, not the prefill
        // policy's (which the kernel's stage bound sets).
        ty: uint(1, crate::attn_chunk::ATTN_DECODE_MAX_CHUNK as u64),
        axis: Axis::None,
        doc: "decode split-K attention: fewest keys per chunk, for a decode row and for the MTP \
              verify rows that must match it; it sets the chunk of every span under 32 times \
              its value",
        rule: "16 on a discrete device in the slow class (no matrix units and no accelerated \
               int8 dot, or wave64-only), where it was measured; else 64",
        default: |f, _| {
            Value::Uint(if !f.integrated && f.slow_class() {
                crate::attn_chunk::SLOW_CLASS_DECODE_MIN_CHUNK
            } else {
                crate::attn_chunk::DECODE_MIN_CHUNK
            } as u64)
        },
        get: |t, _| Value::Uint(t.attn_decode_min_chunk as u64),
        set: |t, _, v| t.attn_decode_min_chunk = v.usize(),
    },
    Param {
        family: "attn_split",
        name: "decode_gqa_heads",
        kind: Kind::Variant,
        ty: Ty::Schedule(&[1, 2, 4]),
        axis: Axis::None,
        doc: "query heads of one kv group a decode split-K workgroup (attn_decode) takes, so \
              each K/V row it loads serves that many heads (the _g2/_g4 builds, bit-identical \
              to 1; hd 128 without a window only); auto: a ladder over the layer's K/V bytes \
              against device.llc_bytes, 1@0;2@1;4@4 unless a row or setting supplies another; \
              a layer whose heads per kv head a step does not divide takes the largest of 2 and \
              1 that does",
        rule: "2 (cross-tier win across discrete AMD RDNA3, integrated AMD RDNA2, integrated \
               Intel Xe1 and NVIDIA MX550; `auto` selects the cache-aware ladder 1@0;2@1;4@4 \
               against device.llc_bytes)",
        default: |_, _| Value::Text("2".to_string()),
        get: |t, _| Value::Text(t.attn_decode_gqa_heads.to_string()),
        set: |t, _, v| {
            t.attn_decode_gqa_heads = Schedule::parse(v.text()).expect("validated as a schedule")
        },
    },
    Param {
        family: "attn_split",
        name: "rows_x",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "small-m (rows > 1) static split-K pass 1 uses the row-major grid (rows * group, \
              n_chunks, nkv) (-DROWS_X builds of attn_partial.comp, bit-identical to the default \
              grid) so every reader of one (kvh, chunk) K/V slice runs together for L2 reuse; \
              rows == 1 decode is untouched",
        rule: "false (rows turn it on for integrated AMD RDNA2 under Mesa RADV via \
               radv-rdna2-integrated-attn-split-rows-x and for the NVIDIA MX550 via \
               nvidia-mx550-attn-split-rows-x)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.attn_split_rows_x),
        set: |t, _, v| t.attn_split_rows_x = v.flag(),
    },
    Param {
        family: "attn_split",
        name: "max_chunk",
        kind: Kind::Fixed,
        ty: uint(64, crate::adapter::ATTN_PARTIAL_MAX_CHUNK as u64),
        axis: Axis::None,
        doc: "split-K attention: most keys per chunk (the partial kernel stages one chunk's \
              scores, so the ceiling is its own stage bound)",
        rule: "1024 (fixed: attn_partial.comp; decode split-K stays capped at 512 in attn_decode.comp/attn_live.comp)",
        default: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.max_chunk as u64),
        get: |_, _| Value::Uint(crate::adapter::ATTN_SPLIT.max_chunk as u64),
        set: fixed_set,
    },
    Param {
        family: "attn_decode",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the decode split-K pass 1 takes the decode-only attn_decode builds where one serves \
              the shape (bit-identical to the general attn_partial builds it replaces), else \
              attn_partial",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.attn_decode_enabled),
        set: |t, _, v| t.attn_decode_enabled = v.flag(),
    },
    Param {
        family: "attn_decode",
        name: "dsw",
        kind: Kind::Fixed,
        ty: Ty::Set(&[32]),
        axis: Axis::None,
        doc: "lanes that share one key's dot product in the decode split-K pass 1 \
              (attn_decode.comp): the whole pinned subgroup, reduced by a plain subgroupAdd",
        rule: "32 (fixed: attn_decode.comp)",
        default: |_, _| Value::Uint(u64::from(crate::gemm::ATTN_DECODE_DSW)),
        get: |_, _| Value::Uint(u64::from(crate::gemm::ATTN_DECODE_DSW)),
        set: fixed_set,
    },
    Param {
        family: "attn_decode",
        name: "wg",
        kind: Kind::Fixed,
        ty: Ty::Set(&[64]),
        axis: Axis::None,
        doc: "threads per workgroup of the decode split-K pass 1 (attn_decode.comp's \
              local_size_x)",
        rule: "64 (fixed: attn_decode.comp)",
        default: |_, _| Value::Uint(u64::from(crate::gemm::ATTN_DECODE_WG)),
        get: |_, _| Value::Uint(u64::from(crate::gemm::ATTN_DECODE_WG)),
        set: fixed_set,
    },
    Param {
        family: "attn_mrows",
        name: "mode",
        kind: Kind::Variant,
        ty: Ty::Choice(super::AttnMrowsMode::NAMES),
        axis: Axis::None,
        doc: "rows-batched split-K attention tier (attn_partial_mrows_c256) for small-m deep-kv \
              prefills. auto: where attn_mrows.min_rows / min_kv admit the shape. off: never. \
              force: wherever the kernel serves the shape, bypassing that heuristic",
        rule: "auto",
        default: |_, _| Value::Text(super::AttnMrowsMode::Auto.name().to_string()),
        get: |t, _| Value::Text(t.attn_mrows_mode.name().to_string()),
        set: |t, _, v| {
            t.attn_mrows_mode =
                super::AttnMrowsMode::from_name(v.text()).expect("validated as an attn_mrows mode");
        },
    },
    Param {
        family: "attn_mrows",
        name: "min_rows",
        kind: Kind::Host,
        ty: uint(2, 64),
        axis: Axis::None,
        doc: "fewest query rows that take the rows-batched split-K tier at attn_mrows.min_kv+ \
              keys (hd=128 shapes below attn_flash.min_head_rows also enter from 8 rows)",
        rule: "12 (rows lower it to 4 for integrated AMD RDNA2 under AMD_PROPRIETARY, and to 2 \
               for integrated Intel Xe1 under Mesa ANV and the NVIDIA MX550)",
        default: |_, _| Value::Uint(12),
        get: |t, _| Value::Uint(t.attn_mrows_min_rows as u64),
        set: |t, _, v| t.attn_mrows_min_rows = v.usize(),
    },
    Param {
        family: "attn_mrows",
        name: "min_kv",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "fewest cached keys that take the rows-batched split-K attention tier",
        rule: "8192 (rows lower it to 2048 for integrated Intel Xe1 under Mesa ANV and integrated \
               AMD RDNA2 under AMD_PROPRIETARY, and to 1024 for the NVIDIA MX550)",
        default: |_, _| Value::Uint(8192),
        get: |t, _| Value::Uint(t.attn_mrows_min_kv as u64),
        set: |t, _, v| t.attn_mrows_min_kv = v.usize(),
    },
    Param {
        family: "attn_mrows",
        name: "gqa_heads",
        kind: Kind::Variant,
        ty: Ty::Set(&[1, 2, 4]),
        axis: Axis::None,
        doc: "heads of one kv group a rows-batched split-K attention (attn_mrows) workgroup \
              takes, so each K/V element it loads serves that many heads (the _g2/_g4 builds, \
              bit-identical to 1); a layer whose heads per kv head it does not divide, or a \
              device whose shared memory does not hold the build, takes the largest of 2 and 1 \
              that does",
        rule: "1 on every device (rows can turn 2 or 4 on where it is measured faster)",
        default: |_, _| Value::Uint(1),
        get: |t, _| Value::Uint(t.attn_mrows_gqa_heads as u64),
        set: |t, _, v| t.attn_mrows_gqa_heads = v.usize(),
    },
    Param {
        family: "attn_mrows",
        name: "subgroup",
        kind: Kind::Variant,
        ty: Ty::Set(&[16, 32]),
        axis: Axis::None,
        doc: "lanes of the subgroup a rows-batched split-K attention (attn_mrows) workgroup is \
              pinned to: 32 the base builds, 16 the _sg16 builds, which give each lane two \
              vec4 of the head dim and add the keys' dots over 16 lanes (a different summation \
              order, so not bit-identical to 32). A device that cannot pin 16, or runs the wave64 \
              path, takes 32",
        rule: "32 on every device (rows can turn 16 on where it is measured faster)",
        default: |_, _| Value::Uint(32),
        get: |t, _| Value::Uint(u64::from(t.attn_mrows_subgroup)),
        set: |t, _, v| t.attn_mrows_subgroup = v.u32(),
    },
    Param {
        family: "mla",
        name: "sg_width",
        kind: Kind::Fixed,
        ty: Ty::Set(&[32]),
        axis: Axis::None,
        doc: "subgroup width the MLA subgroup tier pins (mla.comp's MLA_SG_WIDTH)",
        rule: "32 (fixed: mla.comp)",
        default: |_, _| Value::Uint(u64::from(crate::gemm::MLA_SG_WIDTH)),
        get: |_, _| Value::Uint(u64::from(crate::gemm::MLA_SG_WIDTH)),
        set: fixed_set,
    },
    Param {
        family: "mla",
        name: "sg_enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "MLA attention takes the subgroup single-pass tier (mla.comp's -DMLA_SG builds) \
              where the device can pin mla.sg_width, else the scalar two-pass builds; not \
              bit-identical (online softmax)",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.mla_sg_enabled),
        set: |t, _, v| t.mla_sg_enabled = v.flag(),
    },
    // ── MoE ──────────────────────────────────────────────────────────────────
    Param {
        family: "moe",
        name: "small_m",
        kind: Kind::Host,
        ty: uint(0, 64),
        axis: Axis::None,
        doc: "largest batch that takes the small-batch MoE path (per-row GEMVs); larger batches \
              take the batched expert GEMM. Capped at 64: past that one dispatch can outlast \
              the GPU hang watchdog",
        rule: "8",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(t.moe_small_m as u64),
        set: |t, _, v| t.moe_small_m = v.usize(),
    },
    Param {
        family: "moe",
        name: "int8_experts",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the routed experts' batched and paged int8 expert GEMMs \
              (matmul_mmq_experts and matmul_mmq_experts_paged) past moe.small_m; off, every MoE \
              prefill keeps the small-batch expert path at any row count, and the seam holds the \
              model's prefill chunk at MOE_SMALL_M_CHUNK_CAP (read through Backend::moe_experts_int8)",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.moe_int8_experts),
        set: |t, _, v| t.moe_int8_experts = v.flag(),
    },
    Param {
        family: "moe",
        name: "coopvec",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in VK_NV_cooperative_vector MoE expert GEMV over an F16 expert bank, decode and \
              the small-batch path (native_idm_f16_coopvec; requires caps.f16 && \
              caps.coopvec_f16_f32, in_f % 32 == 0 && out_f % 16 == 0, and a 64-byte aligned \
              arena base and per-expert stride; activations are rounded to f16); unvalidated on \
              hardware",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.moe_coopvec),
        set: |t, _, v| t.moe_coopvec = v.flag(),
    },
    Param {
        family: "moe_mmq",
        name: "bm32_max_avg_rows",
        kind: Kind::Host,
        ty: uint(0, 256),
        axis: Axis::None,
        doc: "max average rows per active expert (rows * n_used / n_expert) selecting the BM=32 \
              batched MoE expert tile over BM=64 (0 disables BM=32)",
        rule: "24",
        default: |_, _| Value::Uint(24),
        get: |t, _| Value::Uint(t.moe_mmq_bm32_max_avg_rows as u64),
        set: |t, _, v| t.moe_mmq_bm32_max_avg_rows = v.usize(),
    },
    Param {
        family: "moe_mmq",
        name: "wide_bn_max_k",
        kind: Kind::Host,
        ty: uint(0, 65536),
        axis: Axis::None,
        doc: "max input width k for the BM=64 batched MoE expert tile to take the wide BN=128 \
              kernel (_xp128) on Q4_K/Q6_K (0 disables BM=64 wide-N)",
        rule: "1024",
        default: |_, _| Value::Uint(1024),
        get: |t, _| Value::Uint(t.moe_mmq_wide_bn_max_k as u64),
        set: |t, _, v| t.moe_mmq_wide_bn_max_k = v.usize(),
    },
    Param {
        family: "moe_mmq",
        name: "wide_bn_small_tile",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "whether the BM=32 batched MoE expert tile is eligible for the wide BN=128 kernel \
              (_xp32w) on Q4_K/Q6_K",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.moe_mmq_wide_bn_small_tile),
        set: |t, _, v| t.moe_mmq_wide_bn_small_tile = v.flag(),
    },
    // ── queue ────────────────────────────────────────────────────────────────
    Param {
        family: "queue",
        name: "family",
        kind: Kind::Host,
        ty: Ty::Choice(super::QueueFamily::NAMES),
        axis: Axis::None,
        doc: "which queue family inference submits on. auto: a COMPUTE-only family when the \
              device has one that writes timestamps (amdgpu: the comp rings, scheduled beside \
              the ring the compositor renders on, so the desktop stays responsive), else the \
              universal family. compute: the same choice, with a warning that says why when it \
              falls back. graphics: always the universal (graphics and compute) family",
        rule: "auto on a discrete device; graphics on an integrated one, where the compute \
               ring's hang budget measured tighter under RADV (a measured driver's row sets auto)",
        default: |f, _| {
            let v = if f.integrated {
                super::QueueFamily::Graphics
            } else {
                super::QueueFamily::Auto
            };
            Value::Text(v.name().to_string())
        },
        get: |t, _| Value::Text(t.queue_family.name().to_string()),
        set: |t, _, v| {
            t.queue_family =
                super::QueueFamily::from_name(v.text()).expect("validated as a queue family");
        },
    },
    // ── memory ───────────────────────────────────────────────────────────────
    Param {
        family: "memory",
        name: "wddm_budget_pct",
        kind: Kind::Host,
        ty: uint(1, 100),
        axis: Axis::None,
        doc: "the share, in percent, of each device-local heap that a Windows discrete device's \
              memory budget is held at. The driver's idle `heapBudget` starts near 97% of the \
              heap and can contract once the weights are allocated, so placement, the context \
              fit and the pager are sized against this share instead; 100 turns the cap off. \
              Read only on Windows, on a discrete device that reports VK_EXT_memory_budget",
        rule: "85 (a driver's row sets another share where its budget was measured: 90 for \
               RDNA4 under the AMD Windows driver)",
        default: |_, _| Value::Uint(85),
        get: |t, _| Value::Uint(u64::from(t.wddm_budget_pct)),
        set: |t, _, v| t.wddm_budget_pct = v.u32(),
    },
    Param {
        family: "memory",
        name: "guard_headroom_mib",
        kind: Kind::Host,
        ty: uint(0, 4096),
        axis: Axis::None,
        doc: "the headroom, in MiB, below the true heap that the allocation guard and the \
              KV-first placement share, covering allocation slop and driver-internal memory \
              where the driver reports no live budget; each subtraction reads the one resolved \
              value",
        rule: "256, the fixed headroom the guard and the placement held back before this \
               parameter existed",
        default: |_, _| Value::Uint(crate::GENERIC_RESERVE >> 20),
        get: |t, _| Value::Uint(u64::from(t.guard_headroom_mib)),
        set: |t, _, v| t.guard_headroom_mib = v.u32(),
    },
    Param {
        family: "memory",
        name: "post_kv_reserve_mib",
        kind: Kind::Host,
        ty: uint(0, 4096),
        axis: Axis::None,
        doc: "the device memory, in MiB, a live session commits after its KV cache \
              (pipelines, descriptor pools, command buffers), held back from the re-clamp and \
              the placement budgets",
        rule: "256, the 181 MiB measured on the RX 7900 XTX rounded up and held since; a device \
               row sizes it where the driver's own later memory was measured there",
        default: |_, _| Value::Uint(crate::GENERIC_RESERVE >> 20),
        get: |t, _| Value::Uint(u64::from(t.post_kv_reserve_mib)),
        set: |t, _, v| t.post_kv_reserve_mib = v.u32(),
    },
    Param {
        family: "memory",
        name: "weight_overhead_bp",
        kind: Kind::Host,
        ty: uint(0, 10_000),
        axis: Axis::None,
        doc: "the share, in parts per ten thousand (200 = 2%), that a pre-load fit and every \
              placement that prices a weight load or a pager or streaming arena add to the \
              arena's committed bytes, for first-fit tails past the arena floor and the driver's \
              own memory during the load. The load commits at least the floor, so 0 prices \
              exactly the floor and a load whose commitment passes it is under-priced by the \
              difference",
        rule: "200 (the 0.8% of heapUsage measured on the RX 7900 XTX on a 17.28 GiB load, \
               rounded up to a margin that held on every model tried); a device row sets a \
               smaller share where its driver's overhead was measured to be smaller",
        default: |_, _| Value::Uint(u64::from(crate::GENERIC_WEIGHT_OVERHEAD_BP)),
        get: |t, _| Value::Uint(u64::from(t.weight_overhead_bp)),
        set: |t, _, v| t.weight_overhead_bp = v.u32(),
    },
    Param {
        family: "memory",
        name: "staging_ring",
        kind: Kind::Host,
        ty: Ty::Choice(super::StagingRing::NAMES),
        axis: Axis::None,
        doc: "which memory the weight-load upload staging ring lives in. auto: system memory \
              where the driver itself reports a small separate device-local host-visible heap's \
              budget (no ceiling applied) below its size, so that the ring costs the guard twice \
              its bytes (the NVIDIA MX550), the device-local heap elsewhere, where it fills \
              faster; the Windows budget cap alone does not move it. \
              bar: always the device-local host-visible heap (a ring that does not fit it falls \
              back to system memory). system: always host-visible system memory outside \
              device-local memory, priced at 0 in the context fit; a device with no such memory \
              type fails the load",
        rule: "auto",
        default: |_, _| Value::Text(super::StagingRing::Auto.name().to_string()),
        get: |t, _| Value::Text(t.staging_ring.name().to_string()),
        set: |t, _, v| {
            t.staging_ring =
                super::StagingRing::from_name(v.text()).expect("validated as a staging ring");
        },
    },
    Param {
        family: "memory",
        name: "block_min_mib",
        kind: Kind::Host,
        ty: uint(1, 4096),
        axis: Axis::None,
        doc: "the first shared block, in MiB, the Vulkan pool opens in a memory type that is not \
              host-visible; each further open block of the type doubles it (at most seven \
              times), up to memory.block_max_mib. A minimum above the maximum opens every block \
              at the maximum. Host-visible types keep their own 4 to 64 MiB schedule",
        rule: "4, the first block of the doubling schedule infr has run since aad0c0d6 \
               (gpu-allocator 0.28), which the heapr pool kept",
        default: |_, _| Value::Uint(crate::pool::MIN_DEVICE_BLOCK >> 20),
        get: |t, _| Value::Uint(u64::from(t.block_min_mib)),
        set: |t, _, v| t.block_min_mib = v.u32(),
    },
    Param {
        family: "memory",
        name: "block_max_mib",
        kind: Kind::Host,
        ty: uint(1, 4096),
        axis: Axis::None,
        doc: "the largest shared block, in MiB, a memory type that is not host-visible grows \
              to; a buffer below 32 MiB larger than the block its type would open next gets a \
              block of its own, while a pooled activation of 32 MiB or more \
              (memory.act_pool_max_mib) opens a shared block at least its own size. The \
              device's maxMemoryAllocationSize and the type's heap cap it further",
        rule: "256, gpu-allocator's former fixed device block, the cap of the doubling \
               schedule infr has run since aad0c0d6 (gpu-allocator 0.28)",
        default: |_, _| Value::Uint(crate::pool::MAX_DEVICE_BLOCK >> 20),
        get: |t, _| Value::Uint(u64::from(t.block_max_mib)),
        set: |t, _, v| t.block_max_mib = v.u32(),
    },
    Param {
        family: "memory",
        name: "retain_mib",
        kind: Kind::Host,
        ty: uint(0, 65_536),
        axis: Axis::None,
        doc: "the emptied shared blocks, in MiB per memory type that is device-local and not \
              host-visible, the Vulkan pool keeps open for the next forward instead of \
              destroying them: while a type has more than one block open, the budget caps its \
              empty bytes, the last block's included; a type with one block open keeps it \
              whatever this says. 0 keeps only that last block. Forced to 0 on a device \
              without VK_EXT_memory_budget, whose guard counts allocations by their own size \
              and would never see a kept block",
        rule: "0, gpu-allocator's keep-the-last-block rule, which the heapr pool kept",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(u64::from(t.retain_mib)),
        set: |t, _, v| t.retain_mib = v.u32(),
    },
    Param {
        family: "memory",
        name: "act_pool_max_mib",
        kind: Kind::Host,
        ty: uint(1, 4096),
        axis: Axis::None,
        doc: "the size, in MiB, from which an activation buffer gets a dedicated \
              VkDeviceMemory of its own; a smaller one is a range of the Vulkan pool's shared \
              blocks, kept for the next forward by the activation cache and memory.retain_mib. \
              A pooled activation of 32 MiB or more opens a shared block at least its own size. \
              KV cache, weight and arena buffers stay dedicated, and every other buffer is \
              pooled below 32 MiB, whatever this says",
        rule: "32, the size every buffer has been dedicated from since before the heapr pool \
               (DEDICATED_MIN)",
        default: |_, _| Value::Uint(crate::DEDICATED_MIN >> 20),
        get: |t, _| Value::Uint(u64::from(t.act_pool_max_mib)),
        set: |t, _, v| t.act_pool_max_mib = v.u32(),
    },
    // ── logits ───────────────────────────────────────────────────────────────
    Param {
        family: "logits",
        name: "decode_row",
        kind: Kind::Host,
        ty: Ty::Choice(super::LogitsDecodeRow::NAMES),
        axis: Axis::None,
        doc: "where the LM head writes a session's decode logits row. auto: a device-local \
              buffer copied to the host once per row the host reads, unless the host buffer is \
              itself mapped device-local memory (the Intel Xe1 iGPU; the Raphael iGPU's is not, \
              so it copies), which is written directly. \
              direct: always the host buffer, with no device copy and no device bytes priced in \
              the context fit",
        rule: "auto (a device row sets direct for the RX 7900 XTX under RADV, whose LM head \
               loses its overlap with the surrounding work when it writes VRAM)",
        default: |_, _| Value::Text(super::LogitsDecodeRow::Auto.name().to_string()),
        get: |t, _| Value::Text(t.logits_decode_row.name().to_string()),
        set: |t, _, v| {
            t.logits_decode_row = super::LogitsDecodeRow::from_name(v.text())
                .expect("validated as a logits decode row");
        },
    },
    // ── submit splitter ──────────────────────────────────────────────────────
    Param {
        family: "submit",
        name: "initial_dispatches",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "dispatches per submit before any forward has been measured (0 = never split); \
              protects the first forward from a driver's job timeout until the measured \
              splitter takes over. `device.submit_dispatches` overrides it",
        rule: "128 integrated; 64 on a discrete device without matrix units and accelerated \
               int8 dot, or wave64-only; else 0",
        default: |f, _| {
            Value::Uint(infr_core::initial_submit_dispatch_cap(f.integrated, f.slow_class()) as u64)
        },
        get: |t, _| Value::Uint(t.submit_initial_dispatches as u64),
        set: |t, _, v| t.submit_initial_dispatches = v.usize(),
    },
    Param {
        family: "submit",
        name: "budget_ms",
        kind: Kind::Host,
        ty: uint(0, 60_000),
        axis: Axis::None,
        doc: "estimated GPU time, in ms, past which a forward's work is cut: a prefill GEMM or \
              GEMV estimated above it is recorded as ranges of its grid, each in its own submit \
              (at most one range per workgroup along the cut dimension), and a submit is closed \
              at the next op boundary once its estimated work reaches it, so a submit can hold \
              up to about twice this (0 = no work bound; the dispatch-count splitter still \
              applies)",
        rule: "on an integrated or slow-class device, the dispatch-count splitter's target for \
               one submit (SUBMIT_BUDGET_NS); else the time from which that splitter treats a \
               forward as dangerous (SUBMIT_DANGER_NS) over the budgets one submit can hold",
        default: |f, _| Value::Uint(u64::from(crate::work::default_budget_ms(f.reset_prone()))),
        get: |t, _| Value::Uint(u64::from(t.submit_budget_ms)),
        set: |t, _, v| t.submit_budget_ms = v.u32(),
    },
    Param {
        family: "submit",
        name: "prior_gflops",
        kind: Kind::Host,
        ty: uint(1, U32),
        axis: Axis::None,
        doc: "throughput, in GFLOP/s for the whole device, the work estimate assumes for the \
              slowest prefill kernel family before this process has measured the kernel \
              (faster families scale it up; a timed dispatch or a segment's GPU time replaces \
              it, within a bounded gain)",
        rule: "8 per compute unit (2 units when the count is unknown)",
        default: |f, _| Value::Uint(crate::work::prior_gflops(f.compute_units) as u64),
        get: |t, _| Value::Uint(u64::from(t.submit_prior_gflops)),
        set: |t, _, v| t.submit_prior_gflops = v.u32(),
    },
    Param {
        family: "submit",
        name: "ubatch_rows",
        kind: Kind::Host,
        ty: uint(16, 4096),
        axis: Axis::None,
        doc: "default prefill chunk height (rows per forward) when device.ubatch / INFR_UBATCH / \
              --ubatch is unset; adaptive VRAM placement may still clamp lower",
        rule: "1024 on a discrete device; infr_core::integrated_ubatch_rows(compute_units) (128 \
               at <=2 CU or unknown) on an integrated device; row \
               intel-xe-lp-anv-integrated-submit-ubatch-rows raises integrated Intel Xe1 under \
               Mesa ANV to 256",
        default: |f, _| {
            Value::Uint(if f.integrated {
                infr_core::integrated_ubatch_rows(f.compute_units)
            } else {
                1024
            } as u64)
        },
        get: |t, _| Value::Uint(t.submit_ubatch_rows as u64),
        set: |t, _, v| t.submit_ubatch_rows = v.usize(),
    },
    // ── prefill GEMM ─────────────────────────────────────────────────────────
    Param {
        family: "gemm",
        name: "mmq",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the non-coopmat tier's dense dp4a prefill GEMM (the native_gemm_mmq_* tile), and the \
              coopmat tier's Q4_K matmul_mmq_q4k arm; off, a Linear the non-coopmat tier would \
              give that tile takes gemm.kq_fma where its plan covers the shape, else the fma \
              warptile or the scalar GEMV",
        rule: "true (kernels.vulkan.mmq_fallback turns the whole non-coopmat tier off)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_mmq),
        set: |t, _, v| t.gemm_mmq = v.flag(),
    },
    Param {
        family: "split_k",
        name: "fixed_grid",
        kind: Kind::Host,
        ty: uint(0, USIZE),
        axis: Axis::None,
        doc: "coopmat prefill GEMM: split K when the plain tile grid is under this many \
              workgroups (the window's floor)",
        rule: "128",
        default: |_, _| Value::Uint(128),
        get: |t, _| Value::Uint(t.split_k_fixed_grid as u64),
        set: |t, _, v| t.split_k_fixed_grid = v.usize(),
    },
    Param {
        family: "split_k",
        name: "fill_per_cu",
        kind: Kind::Host,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "workgroups per compute unit the window widens to when scale_by_cu is on",
        rule: "4",
        default: |_, _| Value::Uint(4),
        get: |t, _| Value::Uint(t.split_k_fill_per_cu as u64),
        set: |t, _, v| t.split_k_fill_per_cu = v.usize(),
    },
    Param {
        family: "split_k",
        name: "scale_by_cu",
        kind: Kind::Host,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "widen the split-K window with the compute-unit count",
        rule: "false (the measured driver's row turns it on)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.split_k_scale_by_cu),
        set: |t, _, v| t.split_k_scale_by_cu = v.flag(),
    },
    Param {
        family: "split_k",
        name: "min_k",
        kind: Kind::Host,
        ty: uint(128, 65536),
        axis: Axis::None,
        doc: "smallest input width k eligible for coopmat prefill GEMM split-K",
        rule: "1024",
        default: |_, _| Value::Uint(1024),
        get: |t, _| Value::Uint(t.split_k_min_k as u64),
        set: |t, _, v| t.split_k_min_k = v.usize(),
    },
    Param {
        family: "split_k",
        name: "max_splits",
        kind: Kind::Host,
        ty: uint(1, 32),
        axis: Axis::None,
        doc: "maximum K splits for the coopmat prefill GEMM (1 disables split-K)",
        rule: "8",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(t.split_k_max_splits as u64),
        set: |t, _, v| t.split_k_max_splits = v.usize(),
    },
    Param {
        family: "gemm_warp",
        name: "bm32_max_m",
        kind: Kind::Host,
        ty: uint(0, 256),
        axis: Axis::None,
        doc: "max token rows m selecting the BM=32 coopmat warp-GEMM tile over BM=64 (0 disables \
              BM=32)",
        rule: "24",
        default: |_, _| Value::Uint(24),
        get: |t, _| Value::Uint(t.gemm_warp_bm32_max_m as u64),
        set: |t, _, v| t.gemm_warp_bm32_max_m = v.usize(),
    },
    Param {
        family: "gemm_warp",
        name: "bm16_max_m",
        kind: Kind::Host,
        ty: uint(0, 256),
        axis: Axis::None,
        doc: "max token rows m selecting the BM=16 coopmat warp-GEMM tile over BM=32 within the \
              BM=32 band (0 disables BM=16)",
        rule: "16",
        default: |_, _| Value::Uint(16),
        get: |t, _| Value::Uint(t.gemm_warp_bm16_max_m as u64),
        set: |t, _, v| t.gemm_warp_bm16_max_m = v.usize(),
    },
    Param {
        family: "gemm_warp",
        name: "wide_min_grid",
        kind: Kind::Host,
        ty: uint(0, 65536),
        axis: Axis::None,
        doc: "minimum BN=256 tile grid count before taking the wide BN=256 warp-GEMM tile \
              instead of narrow BN=128",
        rule: "128",
        default: |_, _| Value::Uint(128),
        get: |t, _| Value::Uint(t.gemm_warp_wide_min_grid as u64),
        set: |t, _, v| t.gemm_warp_wide_min_grid = v.usize(),
    },
    Param {
        family: "gemm_warp",
        name: "wide_tile",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "enable the wide BN=256 A_GLOBAL coopmat warp-GEMM tile when its grid reaches \
              gemm_warp.wide_min_grid",
        rule: "false (BN=128 beats BN=256 on RDNA3)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_warp_wide_tile),
        set: |t, _, v| t.gemm_warp_wide_tile = v.flag(),
    },
    Param {
        family: "gemm_warp",
        name: "direct_a",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "fuse the store_f16 pass into the coopmat warp-GEMM by reading f32 activations \
              directly and casting to f16 in shared memory",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_warp_direct_a),
        set: |t, _, v| t.gemm_warp_direct_a = v.flag(),
    },
    Param {
        family: "gemm",
        name: "kq_fma",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the fp32 K-quant prefill GEMM for devices without an accelerated int8 dot: \
              Q4_0/Q4_K/Q6_K weights dequantized in-shader (native_gemm_kq_fma), where the \
              dp4a mmq tile emulates the int8 dot in ALU. Where it is chosen for a prefill the \
              int8 multi-row GEMV gives up its int8 arm for every Linear of that graph, \
              whatever the format (rows 3 to 8 take the f32 dequantizing multi-row GEMV, \
              rows 9 and up the tile); a graph where any Linear stays on an int8 arm after \
              that, or that is an MTP verify batch, keeps today's routes whole",
        rule: "false: where int8 arms run, a prefill with only its Q4_0/Q4_K/Q6_K Linears on \
               f32 measured further from the CPU reference than all-int8 (gemma-3, outside \
               its Int8 row); where none run, the plain tile passes the S7 whole-model shadow \
               gate but still reopens gemma-3's pre-plan-23 FloatNoCoopmat TABLE row until S9 \
               retires TABLE, so the default waits for that tier's prefill to be f32 throughout",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_kq_fma),
        set: |t, _, v| t.gemm_kq_fma = v.flag(),
    },
    Param {
        family: "gemm",
        name: "kq_fma_split_k",
        kind: Kind::Host,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "whether the fp32 K-quant prefill GEMM (gemm.kq_fma) may split its k range across \
              workgroups to fill the compute units, the slices summed by splitk_reduce; \
              off, every shape runs one slice",
        rule: "true on every device: the split fills a device whose tiles alone leave compute \
               units idle. One slice measured faster on the NVIDIA MX550 (docs/kernel-tuning.md), \
               which gets no row since gemm.kq_fma itself has none there",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_kq_fma_split_k),
        set: |t, _, v| t.gemm_kq_fma_split_k = v.flag(),
    },
    Param {
        family: "gemm",
        name: "dp4a_kq",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc:
            "the non-coopmat tier's K-quant prefill GEMMs (Q4_K/Q5_K/Q6_K, past \
              gemm.dp4a_kq_min_rows) on the register-blocked packed-int8-dot kernel \
              (native_gemm_dp4a_kq), where its shape contract holds; off, they take the per-dtype \
              native_gemm_mmq_* tile, on one code or two (gemm.mmq_lo) alike",
        rule: "true: it ran those GEMMs faster than the mmq tile on the integrated RDNA2 GPU it \
               was measured on; table rows turn it off where it is not (integrated Intel Xe1 \
               under Mesa ANV and the NVIDIA MX550)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_dp4a_kq),
        set: |t, _, v| t.gemm_dp4a_kq = v.flag(),
    },
    Param {
        family: "gemm",
        name: "dp4a_kq_min_rows",
        kind: Kind::Host,
        ty: uint(1, 4096),
        axis: Axis::None,
        doc: "rows at or below which gemm.dp4a_kq keeps the smaller native_gemm_mmq_* tile \
              (m > gemm.dp4a_kq_min_rows takes native_gemm_dp4a_kq)",
        rule: "64 (one half dp4a token tile)",
        default: |_, _| Value::Uint(64),
        get: |t, _| Value::Uint(t.gemm_dp4a_kq_min_rows as u64),
        set: |t, _, v| t.gemm_dp4a_kq_min_rows = v.usize(),
    },
    Param {
        family: "gemm_kq_fma",
        name: "wide_fill_per_cu",
        kind: Kind::Host,
        ty: uint(0, 64),
        axis: Axis::None,
        doc: "workgroups per compute unit the wide (BN=128) fp32 K-quant prefill tile's grid \
              must reach before it is taken over the narrow one; it is taken only where its \
              shared memory fits and out_f is a multiple of 128 (0: whenever those hold)",
        rule: "1",
        default: |_, _| Value::Uint(1),
        get: |t, _| Value::Uint(t.gemm_kq_fma_wide_fill_per_cu as u64),
        set: |t, _, v| t.gemm_kq_fma_wide_fill_per_cu = v.usize(),
    },
    Param {
        family: "gemm_kq_fma",
        name: "split_k_per_cu",
        kind: Kind::Host,
        ty: uint(0, 64),
        axis: Axis::None,
        doc: "workgroups per compute unit the fp32 K-quant prefill GEMM's split-K aims its grid \
              at (k slices are a power of two, capped by the kernel, each whole 256-element \
              blocks; one slice when the grid already reaches it, and always at 0)",
        rule: "8",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(t.gemm_kq_fma_split_k_per_cu as u64),
        set: |t, _, v| t.gemm_kq_fma_split_k_per_cu = v.usize(),
    },
    Param {
        family: "gemm_proj",
        name: "warp_min_m",
        kind: Kind::Host,
        ty: uint(1, USIZE),
        axis: Axis::None,
        doc: "fewest rows that take the 8-warp BN=256 f16 projection GEMM (gemm_proj_warp) over \
              the 64x64 gemm_proj, where out_f % 256 == 0",
        rule: "768",
        default: |_, _| Value::Uint(768),
        get: |t, _| Value::Uint(t.gemm_proj_warp_min_m as u64),
        set: |t, _, v| t.gemm_proj_warp_min_m = v.usize(),
    },
    Param {
        family: "gemm",
        name: "i8_coopmat_q8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the int8 cooperative-matrix Q8_0 prefill GEMM (native_gemm_i8cm_q8_0) where \
              caps.i8_coopmat holds and the accumulator-layout probe recognised the driver's \
              layout",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_i8_coopmat_q8),
        set: |t, _, v| t.gemm_i8_coopmat_q8 = v.flag(),
    },
    Param {
        family: "gemm",
        name: "float_coopmat",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the cooperative-matrix f16 and bf16 prefill GEMMs (gemm_proj, gemm_proj_warp, \
              native_gemm_warp_f16_sk, native_gemm_warp_bf16*) for float-weight Linears; off, \
              those Linears take the non-coopmat fma GEMM (native_gemm_fma_f16 / \
              native_gemm_fma_bf16). Attention, K-quant and int8 coopmat GEMMs are unaffected",
        rule: "true (table rows turn it off on RDNA3 under RADV and on RDNA4 under RADV and \
               AMD Windows)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_float_coopmat),
        set: |t, _, v| t.gemm_float_coopmat = v.flag(),
    },
    Param {
        family: "gemm",
        name: "quant_coopmat",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the cooperative-matrix f16 prefill GEMMs (native_gemm_warp*, and the int8 and fp8 \
              coopmat tiers beside them, among them gemm_i8cm_kq, on by default on AMD Windows \
              outside RDNA4) for quantized-weight Linears (K-quants, Q8_0 and \
              the other native block formats); off, those Linears take the non-coopmat tier a \
              device without f16 coopmat takes (the dp4a mmq GEMM, the fp32 K-quant tile under \
              gemm.kq_fma, else the scalar GEMV). Attention and float-weight Linears are \
              unaffected",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.gemm_quant_coopmat),
        set: |t, _, v| t.gemm_quant_coopmat = v.flag(),
    },
    Param {
        family: "gemm",
        name: "coopmat_fresh_acc",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::PlainAndQ2Dtype,
        doc: "the fresh-accumulator twins (`_fa`) of the cooperative-matrix f16 prefill GEMMs \
              float, K-quant, Q2_0 and PQ2_0 weights take (gemm_proj, gemm_proj_warp, \
              native_gemm_warp_f16_sk, native_gemm_warp_bf16*, the Q2_K to Q6_K \
              native_gemm_warp_* tiles and, under gemm.q2_warp, the Q2_0 and PQ2_0 ones): each BK \
              k-tile accumulates into zeroed accumulators that are then added into the running \
              ones in f32, so the matrix unit's accumulate runs over BK elements of K at a time \
              and not over the whole K range. It bounds the one-signed bias RDNA4's WMMA \
              accumulate grows with that run length, at the cost of a second accumulator set and \
              one f32 add per fragment per tile. @q2_0 and @pq2_0 set those formats alone; unset, \
              they follow the plain value. Other formats keep the plain accumulate",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, q| {
            Value::Bool(q.map_or(t.gemm_coopmat_fresh_acc, |i| t.gemm_coopmat_fresh_acc_q2[i]))
        },
        set: |t, q, v| match q {
            None => t.gemm_coopmat_fresh_acc = v.flag(),
            Some(i) => t.gemm_coopmat_fresh_acc_q2[i] = v.flag(),
        },
    },
    Param {
        family: "gemm",
        name: "q2_warp",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::Q2Dtype,
        doc: "per weight format (@q2_0, @pq2_0), the warp-tile cooperative-matrix prefill GEMMs \
              (native_gemm_warp_q2_0_* / native_gemm_warp_pq2_0_*: A_GLOBAL, narrow and split-K); \
              off keeps the 64x64 native_gemm_q2_0 / native_gemm_pq2_0 tile. It does nothing for \
              the shapes the int8 coopmat tier takes where that is on (gemm_i8cm_kq.enabled), \
              and by default prefill chunks of 2 to 16 rows take the int8 multi-row GEMV \
              (mmv_mrow.max_m), so the GEMM starts at 17 rows",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, q| Value::Bool(t.gemm_q2_warp[q.expect("qualified")]),
        set: |t, q, v| t.gemm_q2_warp[q.expect("qualified")] = v.flag(),
    },
    Param {
        family: "gemm",
        name: "cm8",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the 8x8x16 f16 cooperative-matrix tile and its native_gemm_warp _cm8 prefill GEMM \
              on a device whose only trusted f16 tile it is and that can pin a subgroup of 16 \
              (Intel Arc / ANV XMX); no effect where 16x16x16 is available. Every other \
              coopmat kernel stays on its non-coopmat fallback there",
        rule: "false everywhere: cooperative matrix on Intel pre-Xe2 is a documented regression \
               (llama.cpp); a table row turns it on for a class where the _cm8 tier is measured \
               to beat the non-coopmat GEMMs",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_cm8),
        set: |t, _, v| t.gemm_cm8 = v.flag(),
    },
    Param {
        family: "gemm",
        name: "mmq_lo",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::MmqDtype,
        doc: "per weight format (MMQ_DTYPES), whether the non-coopmat tier's int8 prefill GEMMs \
              (mmq tiles, dp4a K-quant GEMM) run on two int8 codes per activation: a second code \
              for what the first leaves (quant_q8.comp's -DLO), about 16-bit activation precision \
              for the cost of a second int8 dot",
        rule: "false everywhere: one code is faster; a table row turns it on for a class that \
               needs it, where one code was measured outside gemma-3's Int8 row \
               (intel-xe-lp-anv-integrated-mmq-lo turns it on for integrated Intel Xe1 under Mesa \
               ANV, and intel-xe-lp-anv-integrated-mmq-lo-q2-off disables @q2_0 and @pq2_0 there \
               where single-code passes tolerance and is +42% to +51% faster on pp512)",
        default: |_, _| Value::Bool(false),
        get: |t, q| Value::Bool(t.gemm_mmq_lo[q.expect("qualified")]),
        set: |t, q, v| t.gemm_mmq_lo[q.expect("qualified")] = v.flag(),
    },
    Param {
        family: "gemm",
        name: "mmq_wide",
        kind: Kind::Variant,
        ty: Ty::Choice(crate::gemm::MmqWideTile::NAMES),
        axis: Axis::None,
        doc: "wide, low-register, barrier-amortized non-coopmat dp4a prefill MMQ GEMM tile \
              (native_gemm_mmq_wide: Q4_K, Q6_K, Q5_0, Q8_0, Q2_0, PQ2_0, plain and two-code); \
              off keeps the 64x64 mmq tile",
        rule: "off (rows set 128x64 on integrated Intel Xe1 under Mesa ANV via \
               intel-xe-lp-anv-integrated-gemm-mmq-wide, on integrated AMD RDNA2 under \
               AMD_PROPRIETARY via amd-proprietary-rdna2-integrated-mmq-wide, and on the NVIDIA \
               MX550 via nvidia-mx550-gemm-mmq-wide)",
        default: |_, _| Value::Text(crate::gemm::MmqWideTile::Off.name().to_string()),
        get: |t, _| Value::Text(t.gemm_mmq_wide.name().to_string()),
        set: |t, _, v| {
            t.gemm_mmq_wide = crate::gemm::MmqWideTile::from_name(v.text())
                .expect("validated as an MmqWideTile");
        },
    },
    Param {
        family: "gemm",
        name: "mmq_wide_min_m",
        kind: Kind::Host,
        ty: uint(1, USIZE),
        axis: Axis::None,
        doc: "fewest rows m that take the wide mmq tile (gemm.mmq_wide); smaller batches stay on \
              the 64x64 mmq tile",
        rule: "65 (past one full 64-row mmq tile)",
        default: |_, _| Value::Uint(65),
        get: |t, _| Value::Uint(t.gemm_mmq_wide_min_m as u64),
        set: |t, _, v| t.gemm_mmq_wide_min_m = v.usize(),
    },
    Param {
        family: "gemm_i8cm_kq",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "int8 cooperative-matrix K-quant (Q2_K-Q6_K) / Q2_0 / PQ2_0 / IQ4_NL / IQ4_XS / \
              Q8_0 / Q4_0 / Q4_1 prefill GEMM (still needs int8 coopmat and the init-time layout \
              check)",
        rule: "false (the measured driver's row turns it on)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.i8cm_kq_enabled),
        set: |t, _, v| t.i8cm_kq_enabled = v.flag(),
    },
    Param {
        family: "gemm_i8cm_kq",
        name: "l_fill_per_cu",
        kind: Kind::Variant,
        ty: uint(0, U32),
        axis: Axis::None,
        doc: "the large tile once its grid has this many workgroups per compute unit",
        rule: "2",
        default: |_, _| Value::Uint(2),
        get: |t, _| Value::Uint(t.i8cm_kq_l_fill_per_cu as u64),
        set: |t, _, v| t.i8cm_kq_l_fill_per_cu = v.usize(),
    },
    Param {
        family: "gemm_bf16cm",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in native bfloat16 cooperative-matrix prefill GEMM (native_gemm_warp -DBF16CM; \
              requires caps.bf16_coopmat)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_bf16cm_enabled),
        set: |t, _, v| t.gemm_bf16cm_enabled = v.flag(),
    },
    Param {
        family: "gemm_f8cm",
        name: "enabled",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in experimental FP8 (E4M3) cooperative-matrix Q8_0 prefill GEMM \
              (native_gemm_f8cm_q8_0; requires caps.f8_coopmat)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_f8cm_enabled),
        set: |t, _, v| t.gemm_f8cm_enabled = v.flag(),
    },
    Param {
        family: "gemm_f8cm",
        name: "coopmat2",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in VK_NV_cooperative_matrix2 in-fragment descale epilogue for the FP8 \
              cooperative-matrix Q8_0 prefill GEMM (native_gemm_f8cm_cm2_q8_0{,_n128}; requires \
              caps.f8_coopmat && caps.coopmat2 && gemm_f8cm.enabled)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.gemm_f8cm_coopmat2),
        set: |t, _, v| t.gemm_f8cm_coopmat2 = v.flag(),
    },
    // ── DeltaNet ─────────────────────────────────────────────────────────────
    Param {
        family: "deltanet",
        name: "prefill_mode",
        kind: Kind::Variant,
        ty: Ty::Choice(super::DeltaNetPrefill::NAMES),
        axis: Axis::None,
        doc: "the DeltaNet kernels a batched (rows >= 2) forward takes, each falling back down \
              the list when it cannot serve the shape. seq: the token-serial scan with the state \
              in registers (deltanet_seq; head_k 128 and head_v a multiple of \
              deltanet_seq.ncol). chunked_split: the chunked delta rule with its prep pass split \
              out (needs f16 cooperative matrices). chunked: the monolithic chunked kernel. \
              serial: the one-token recurrence per row, as decode runs it",
        rule: "seq",
        default: |_, _| Value::Text(super::DeltaNetPrefill::Seq.name().to_string()),
        get: |t, _| Value::Text(t.deltanet_prefill.name().to_string()),
        set: |t, _, v| {
            t.deltanet_prefill = super::DeltaNetPrefill::from_name(v.text())
                .expect("validated as a DeltaNet prefill mode");
        },
    },
    Param {
        family: "deltanet_seq",
        name: "ncol",
        kind: Kind::Fixed,
        ty: Ty::Set(&[2]),
        axis: Axis::None,
        doc: "state columns one deltanet_seq workgroup owns (deltanet_seq.comp's NCOL); head_v \
              must be a multiple of it for deltanet.prefill_mode = seq to take that kernel",
        rule: "2 (fixed: deltanet_seq.comp)",
        default: |_, _| Value::Uint(crate::recorder::DN_SEQ_NCOL as u64),
        get: |_, _| Value::Uint(crate::recorder::DN_SEQ_NCOL as u64),
        set: fixed_set,
    },
    // ── norms and quantization ───────────────────────────────────────────────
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
    // ── EXL3 trellis kernels ─────────────────────────────────────────────────
    Param {
        family: "exl3",
        name: "native",
        kind: Kind::Host,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "an EXL3 model on its packed trellis (a trellis GEMV for decode, the trellis dequantized \
              into a scratch for the f16 GEMM at prefill, rotations as graph ops) instead of the \
              dense F16 weights dequantized at load; off keeps the 16 / bits times larger dense \
              weights, which a small card cannot hold",
        rule: "true on every device: it is what lets a 2 GiB card load a 3 bpw 0.6B model, and it \
               holds the tolerance rows measured for it (accuracy first)",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.exl3_native),
        set: |t, _, v| t.exl3_native = v.flag(),
    },
    Param {
        family: "exl3",
        name: "prefill_coopmat",
        kind: Kind::Host,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the native EXL3 multi-row linear's f16 GEMM on the f16 cooperative-matrix tier, \
              where the device has one: faster, but it rounds the activations to f16 after the \
              rotation, which spreads a first token's massive activation over every lane; off \
              takes the fma GEMM on f32 activations (the rotated weight is f16 either way)",
        rule: "false on every device: the coopmat GEMM puts a Qwen3 EXL3 first position past the \
               tolerance row on an RX 7900 XTX, and the fma GEMM holds it (accuracy first)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.exl3_prefill_coopmat),
        set: |t, _, v| t.exl3_prefill_coopmat = v.flag(),
    },
    Param {
        family: "exl3_dequant",
        name: "tiles",
        kind: Kind::Variant,
        ty: Ty::Set(&[2, 4, 8]),
        axis: Axis::None,
        doc: "16x16 trellis tiles per workgroup of the EXL3 dequantizer (exl3_dequant, one \
              32-lane fragment per tile: 2, 4 or 8 tiles are 64, 128 or 256 invocations)",
        rule: "4: no device has measured it yet, and the middle build is the safe one",
        default: |_, _| Value::Uint(4),
        get: |t, _| Value::Uint(t.exl3_dequant_tiles as u64),
        set: |t, _, v| t.exl3_dequant_tiles = v.usize(),
    },
    Param {
        family: "exl3_mmv",
        name: "warps",
        kind: Kind::Variant,
        ty: Ty::Set(&[1, 2, 4]),
        axis: Axis::None,
        doc: "16-column output strips per workgroup of the EXL3 decode GEMV (one 32-lane warp \
              per strip: 1, 2 or 4 warps are 16, 32 or 64 columns): the exl3_mmv_had_w* build \
              when exl3_mmv.fuse_had folds the rotations in, the exl3_mmv_w* build otherwise",
        rule: "2: no device has measured it yet, and the middle build is the safe one",
        default: |_, _| Value::Uint(2),
        get: |t, _| Value::Uint(t.exl3_mmv_warps as u64),
        set: |t, _, v| t.exl3_mmv_warps = v.usize(),
    },
    Param {
        family: "exl3_mmv",
        name: "split_k",
        kind: Kind::Host,
        ty: uint(1, 16),
        axis: Axis::None,
        doc: "the most k ranges the EXL3 decode GEMV cuts the input into (each range its own \
              workgroups); the count is clamped to the 16-row tiles of the input. A fused \
              projection's exl3_reduce_had sums the partial planes (one plane is the inverse \
              rotation alone); when exl3_mmv.fuse_had is off or the rotations cannot fold in, \
              splitk_reduce sums them and 1 writes the output directly with no reduce pass",
        rule: "4: a decode GEMV is one row, so a narrow output alone leaves compute units idle; \
               not measured on any device yet",
        default: |_, _| Value::Uint(4),
        get: |t, _| Value::Uint(t.exl3_mmv_split_k as u64),
        set: |t, _, v| t.exl3_mmv_split_k = v.usize(),
    },
    Param {
        family: "exl3_mmv",
        name: "fuse_had",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "fold a one-row EXL3 projection's forward and inverse Hadamard rotations into \
              exl3_mmv_had_w* and exl3_reduce_had (two dispatches instead of up to four, \
              bit-identical); off runs hadamard, exl3_mmv_w*, splitk_reduce (while split_k > 1) \
              and hadamard separately",
        rule: "false by default: loses 4 to 12% decode on measured integrated and entry-discrete \
               GPUs (Intel Xe1 ANV 0.931-0.941x, NVIDIA MX550 0.958x, AMD Raphael iGPU RADV \
               0.879-0.888x); enabled per measured discrete row where it wins (RX 7900 XTX RADV \
               1.046-1.061x)",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.exl3_mmv_fuse_had),
        set: |t, _, v| t.exl3_mmv_fuse_had = v.flag(),
    },
];

/// The parameter named `family.param`, if there is one.
pub(crate) fn find(key: &str) -> Option<&'static Param> {
    PARAMS.iter().find(|p| p.key() == key)
}

/// A setting's key split into its parameter and qualifier index.
pub(crate) fn lookup(key: &str) -> Result<(&'static Param, Qual), String> {
    let (name, qual) = infr_core::config::tune::split_key(key);
    let p = find(name).ok_or_else(|| {
        format!("`{name}` is not a tuning parameter (`infr tune list` names every one)")
    })?;
    let q = match (p.axis, qual) {
        (_, None) => None,
        (Axis::None, Some(q)) => {
            return Err(format!("`{name}` takes no qualifier (got `@{q}`)"));
        }
        (axis, Some(q)) => Some(axis.qualifiers().iter().position(|&n| n == q).ok_or_else(
            || {
                format!(
                    "`{name}` has no qualifier `@{q}` (one of: {})",
                    axis.qualifiers().join(", ")
                )
            },
        )?),
    };
    Ok((p, q))
}

/// The value a device can actually USE for `p` when the resolved value is `v`, if different, with
/// the reason: a 16-wide `device.sg_pref` or `attn_mrows.subgroup` on a device that cannot pin 16
/// runs at 32 (the rule the backend has always applied, now part of resolution so the report and
/// its hash show the width in use).
pub(crate) fn in_use(p: &Param, f: &DeviceFacts, v: &Value) -> Option<(Value, String)> {
    let is_16_pin = (p.family == "device" && p.name == "sg_pref")
        || (p.family == "attn_mrows" && p.name == "subgroup");
    if is_16_pin && *v == Value::Uint(16) {
        // The wave64 path pins 64 for every pipeline whatever a kernel asks for
        // (`ops::subgroup_pin`), which would run a 16-lane build wrong. It already reads [64, 64]
        // here, so the `wave64` test is defensive: it keeps 16 refused should that range change.
        let wave64 = f.wave64;
        if wave64 || f.subgroup_min > 16 || 16 > f.subgroup_max {
            let why = if wave64 {
                "16 requested, but this device runs the wave64 path, which cannot pin 16"
                    .to_string()
            } else {
                format!(
                    "16 requested, but this device's subgroup range [{}, {}] cannot pin 16",
                    f.subgroup_min, f.subgroup_max
                )
            };
            return Some((Value::Uint(32), why));
        }
    }
    None
}

/// The qualifier spelled for index `q` of `p`'s axis (`None` for an unqualified slot).
pub(crate) fn qual_name(p: &Param, q: Qual) -> Option<&'static str> {
    q.map(|i| p.axis.qualifiers()[i])
}

/// The slots a parameter resolves: one for an unqualified parameter, the plain one and then one
/// per qualifier for [`Axis::PlainAndQ2Dtype`], one per qualifier otherwise.
pub(crate) fn slots(p: &Param) -> Vec<Qual> {
    match p.axis {
        Axis::None => vec![None],
        Axis::PlainAndQ2Dtype => std::iter::once(None)
            .chain((0..p.axis.qualifiers().len()).map(Some))
            .collect(),
        axis => (0..axis.qualifiers().len()).map(Some).collect(),
    }
}

/// The `DType` a `mmv_mw` qualifier index stands for.
pub(crate) fn dtype_of(q: usize) -> infr_core::DType {
    MMV_MW_DTYPES[q].1
}

/// `mmv_mw.decode_int8`'s generic default for `dt` (its rule says why each format is on or off).
fn decode_int8_default(dt: infr_core::DType) -> bool {
    use infr_core::DType::{
        Iq4Nl, Iq4Xs, Pq2_0, Q2K, Q2_0, Q3K, Q4K, Q4_0, Q4_1, Q5K, Q5_0, Q5_1, Q6K, Q8_0,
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
            | Q2_0
            | Pq2_0
    )
}
