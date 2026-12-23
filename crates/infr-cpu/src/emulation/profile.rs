//! The canonical data-type profiles, each a uniform table and its KV storage.

use super::{ActEmu, AttnEmu, Emulation, LinearEmu};
use infr_core::precision::{
    Int8Block, Int8Quant, Int8Variant, MinSum, Part, QRound, Round, ScaleType,
};
use infr_core::DType;

/// The default GPU 32-element block plain int8 activation quantizer (`Q8_PLAIN`), with f16
/// scales and stored block sums, matching `quant_q8.comp`.
const PROFILE_Q8_PLAIN: Int8Quant = Int8Quant {
    block: Int8Block::B32,
    variant: Int8Variant::Plain,
    scale: ScaleType::F16,
    rounding: QRound::TiesEven,
};

/// Canonical, device-independent data-type profiles, one per compute and KV
/// precision class (excluding FP8 until `infr_core::emulate` emulates FP8). Each profile builds
/// a deterministic [`Emulation`] (reusing `infr_core::emulate` and
/// [`CpuBackend::reference_emulating`](crate::CpuBackend::reference_emulating)) and specifies any
/// KV cache storage override needed to measure its offset from the f32 CPU reference.
///
/// Every profile keeps [`Part::Router`] at [`LinearEmu::F32`], as the router precision contract
/// requires: a router computes in f32 (`infr_core::precision`). Profiles that use the default f16
/// KV cache leave `AttnEmu::k` and `v` as [`Round::None`] because the cache already stores f16
/// (matching `KvRead::Stored` in `infr-vulkan` and keeping in-place f16 KV reads fast); profiles
/// with a `q8_0` KV cache round K/V to f16 before quantizing (`kv_source = Round::F16`) and on
/// read (`AttnEmu::k/v = F16`), matching `quant_kv` and `KvRead::F16Inline` /
/// `Rounds::KvDequantF16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DataTypeProfile {
    /// Pure f32 reference anchor: no roundings beyond the CPU reference itself.
    F32,
    /// Cooperative-matrix float tier: f16 GEMM operands and f16 attention Q and P (on the default
    /// f16 KV cache), f32 accumulation.
    F16Operand,
    /// BFloat16 operand tier: bf16 GEMM operands and f16 attention Q (on the default f16 KV
    /// cache), f32 accumulation.
    Bf16Operand,
    /// Default GPU int8 tier: 32-element block plain int8 activations with f16 scales and stored
    /// block sums (`MinSum::Stored`), f32 router, f16 attention Q.
    Int8,
    /// 8-bit KV cache (`q8_0`) add-on over f32 compute: K and V rounded to f16 before `q8_0`
    /// quantization and read back rounded to f16, with f16 attention Q.
    Kv8,
}

impl DataTypeProfile {
    /// Every canonical profile, in stable report order.
    pub const ALL: [DataTypeProfile; 5] = [
        DataTypeProfile::F32,
        DataTypeProfile::F16Operand,
        DataTypeProfile::Bf16Operand,
        DataTypeProfile::Int8,
        DataTypeProfile::Kv8,
    ];

    /// The profile's stable kebab-case name, as written in generated offset reports.
    pub const fn name(self) -> &'static str {
        match self {
            DataTypeProfile::F32 => "f32",
            DataTypeProfile::F16Operand => "f16-operand",
            DataTypeProfile::Bf16Operand => "bf16-operand",
            DataTypeProfile::Int8 => "int8",
            DataTypeProfile::Kv8 => "kv8",
        }
    }

    /// Parse a profile from its canonical [`name`](Self::name).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == name)
    }

    /// The KV cache `(K, V)` storage dtype override for this profile, or `None` for the default
    /// f16 KV cache.
    pub const fn kv_dtype(self) -> Option<(DType, DType)> {
        match self {
            DataTypeProfile::Kv8 => Some((DType::Q8_0, DType::Q8_0)),
            DataTypeProfile::F32
            | DataTypeProfile::F16Operand
            | DataTypeProfile::Bf16Operand
            | DataTypeProfile::Int8 => None,
        }
    }

    /// The KV cache `(K, V)` format names as `kv_types` takes them, or `None` for the default
    /// f16 KV cache.
    pub const fn kv_names(self) -> Option<(&'static str, &'static str)> {
        match self {
            DataTypeProfile::Kv8 => Some(("q8_0", "q8_0")),
            DataTypeProfile::F32
            | DataTypeProfile::F16Operand
            | DataTypeProfile::Bf16Operand
            | DataTypeProfile::Int8 => None,
        }
    }

    /// Build the canonical [`Emulation`] table for this profile.
    pub fn emulation(self) -> Emulation {
        let round_linear = |r: Round| {
            move |part: Part| match part {
                Part::Whole => LinearEmu {
                    act: ActEmu::Round(r),
                    weight: r,
                    min: MinSum::None,
                },
                Part::Router => LinearEmu::F32,
                Part::ExpertsGateUp | Part::ExpertsDown => LinearEmu {
                    act: ActEmu::Round(r),
                    weight: Round::None,
                    min: MinSum::None,
                },
            }
        };
        let int8_linear = |part: Part| match part {
            Part::Router => LinearEmu::F32,
            Part::Whole | Part::ExpertsGateUp | Part::ExpertsDown => LinearEmu {
                act: ActEmu::Int8(PROFILE_Q8_PLAIN),
                weight: Round::None,
                min: MinSum::Stored,
            },
        };
        let attn_q_f16 = AttnEmu {
            q: Round::F16,
            ..AttnEmu::F32
        };
        let attn_f16_op = AttnEmu {
            q: Round::F16,
            p: Round::F16,
            ..AttnEmu::F32
        };
        let attn_kv8 = AttnEmu {
            q: Round::F16,
            k: Round::F16,
            v: Round::F16,
            ..AttnEmu::F32
        };
        match self {
            DataTypeProfile::F32 => Emulation::uniform_by_part(|_| LinearEmu::F32, Round::None)
                .with_attention(AttnEmu::F32),
            DataTypeProfile::F16Operand => {
                Emulation::uniform_by_part(round_linear(Round::F16), Round::None)
                    .with_attention(attn_f16_op)
            }
            DataTypeProfile::Bf16Operand => {
                Emulation::uniform_by_part(round_linear(Round::Bf16), Round::None)
                    .with_attention(attn_q_f16)
            }
            DataTypeProfile::Int8 => {
                Emulation::uniform_by_part(int8_linear, Round::None).with_attention(attn_q_f16)
            }
            DataTypeProfile::Kv8 => {
                Emulation::uniform_by_part(|_| LinearEmu::F32, Round::F16).with_attention(attn_kv8)
            }
        }
    }

    /// Deterministic, sorted, human-readable lines describing every rounding and KV storage
    /// override of this profile: any change to the profile's emulation or KV dtype changes these
    /// lines.
    pub fn spec_lines(self) -> Vec<String> {
        let mut lines: Vec<String> = self
            .emulation()
            .fingerprint()
            .lines()
            .map(str::to_string)
            .collect();
        let kv_line = match self.kv_names() {
            Some((k, v)) => format!("kv_cache {k}/{v}"),
            None => "kv_cache default".to_string(),
        };
        lines.push(kv_line);
        lines.sort();
        lines
    }

    /// [`Self::spec_lines`] joined with newlines, for hashing into a profile fingerprint.
    pub fn spec_fingerprint(self) -> String {
        self.spec_lines().join("\n")
    }
}

impl std::fmt::Display for DataTypeProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}
