//! EXL3 (ExLlamaV3) weights in a Hugging Face directory: what the directory declares, which
//! stored tensors make up each linear, and the refusals for everything this reader does not take.
//!
//! An EXL3 linear is three stored tensors under the HF module name: `<stem>.trellis` (int16,
//! `[in / 16, out / 16, 16 * K]`, the trellis codes of 16x16 tiles at `K` bits per weight) and the
//! float16 scale vectors `<stem>.suh` (`in` values) and `<stem>.svh` (`out` values). The codebook
//! that turns a code into a value is named by a marker tensor (`<stem>.mcg`, `<stem>.mul1`), and
//! the default one ("3inst") by the absence of both. This module only reads and validates that
//! layout; nothing here decodes a code (that is [`crate::exl3`]) or runs one (`infr-llama`'s
//! `seam/exl3.rs`).
//!
//! The weight is presented as one [`DType::Exl3`] tensor under the GGUF weight name, pointing at
//! the trellis bytes in the mapped file, with the two scale vectors as F16 tensors under the side
//! names [`SUH_SUFFIX`] and [`SVH_SUFFIX`] and an [`Exl3Weight`] in the model's side table.
//!
//! Everything is strict: a codebook, bit width, tensor suffix or `quantization_config` key this
//! file does not name is refused at open, never guessed.

use super::config::Arch;
use crate::{Error, Result, ShardParts, safetensors::StTensor};
use infr_core::{loader::TensorInfo, tensor::DType};
use serde_json::Value;
use std::collections::BTreeMap;

/// `quantization_config.quant_method` of an EXL3 model.
const QUANT_METHOD: &str = "exl3";
/// The one `quantization_config.version` this reader knows the layout of.
const SUPPORTED_VERSION: &str = "0.0.1";
pub(super) use super::layout::QUANTIZATION_CONFIG;
/// Suffix of the GGUF-side name of a weight's input scale vector (`suh`).
const SUH_SUFFIX: &str = ".exl3_suh";
/// Suffix of the GGUF-side name of a weight's output scale vector (`svh`).
const SVH_SUFFIX: &str = ".exl3_svh";

/// A trellis tile is 16x16 weights, and the Hadamard rotation works on blocks of 128.
const TILE: usize = 16;
const HADAMARD_BLOCK: usize = 128;
/// The bit widths ExLlamaV3 packs (`bits_from_K`); the half-integer widths between them are
/// refused.
const BITS: std::ops::RangeInclusive<usize> = 1..=8;
/// The fixed multipliers a codebook marker tensor must hold (`codebook_mcg_mult`,
/// `codebook_mul1_mult` in ExLlamaV3's `quantize.py`).
const MCG_MARKER: u32 = 0xCBAC_1FED;
const MUL1_MARKER: u32 = 0x83DC_D12D;
/// The keys of `quantization_config` this reader knows. `bits` and `head_bits` are the converter's
/// targets and informational: each tensor's own `K` is what counts.
const CONFIG_KEYS: [&str; 6] = [
    "quant_method",
    "version",
    "bits",
    "head_bits",
    "calibration",
    "out_scales",
];

/// One EXL3 linear, as the model's side table describes it (see `Gguf::exl3_weights`). The weight
/// itself is the tensor of this name, a [`DType::Exl3`] over the trellis bytes; its codebook is
/// 3inst, the only one a model is accepted with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3Weight {
    /// Input width: the weight's `ne[0]`, and the length of the `suh` vector.
    pub in_features: usize,
    /// Output width: the weight's `ne[1]`, and the length of the `svh` vector.
    pub out_features: usize,
    /// Bits per weight, within `BITS`.
    pub bits: u8,
    /// The GGUF name of the F16 input scale vector (`suh`).
    pub suh: String,
    /// The GGUF name of the F16 output scale vector (`svh`).
    pub svh: String,
}

/// The tensor suffixes that belong to an EXL3 linear.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Suffix {
    Trellis,
    Suh,
    Svh,
    Mcg,
    Mul1,
    Scale,
}

impl Suffix {
    const ALL: [(&'static str, Self); 6] = [
        (".trellis", Self::Trellis),
        (".suh", Self::Suh),
        (".svh", Self::Svh),
        (".mcg", Self::Mcg),
        (".mul1", Self::Mul1),
        (".scale", Self::Scale),
    ];

    /// The stem and suffix of an EXL3 tensor name, `None` for any other name.
    fn split(name: &str) -> Option<(&str, Self)> {
        Self::ALL
            .iter()
            .find_map(|&(s, kind)| name.strip_suffix(s).map(|stem| (stem, kind)))
    }
}

/// One stored tensor of a linear and the shard it is in.
type Part = (usize, StTensor);

/// The stored tensors of one linear, by suffix.
#[derive(Default)]
struct Group {
    trellis: Option<Part>,
    suh: Option<Part>,
    svh: Option<Part>,
    mcg: Option<Part>,
    mul1: Option<Part>,
    scale: Option<Part>,
}

/// What a stored tensor looks like in the header, for the `tensor_storage` cross-check.
struct Seen {
    dtype: DType,
    shape: Vec<usize>,
    nbytes: usize,
}

/// Collects a directory's EXL3 tensors while its shards are read, then validates them and adds the
/// weights to the shards' tensor lists ([`Collector::finish`]).
pub(super) struct Collector {
    declared: bool,
    groups: BTreeMap<String, Group>,
    seen: BTreeMap<String, Seen>,
}

/// Whether `config.json` declares an EXL3 model, with every key of its `quantization_config`
/// checked. A `quantization_config` of another method is not this module's: it returns `false`,
/// and the stored tensors are refused by name as before.
pub(super) fn declared(cfg: &Value) -> Result<bool> {
    let text = |what: String| format!("config.json: quantization_config {what}");
    let bad = |what: String| Error::malformed(text(what));
    let unread = |what: String| Error::unsupported(text(what));
    let Some(q) = cfg.get("quantization_config").filter(|v| !v.is_null()) else {
        return Ok(false);
    };
    let Some(q) = q.as_object() else {
        return Err(bad("is not an object".into()));
    };
    match q.get("quant_method").and_then(Value::as_str) {
        Some(QUANT_METHOD) => {}
        _ => return Ok(false),
    }
    if let Some(k) = q.keys().find(|k| !CONFIG_KEYS.contains(&k.as_str())) {
        return Err(unread(format!(
            "has the key {k:?}, which this reader does not know"
        )));
    }
    match q.get("version").and_then(Value::as_str) {
        Some(SUPPORTED_VERSION) => {}
        other => {
            return Err(unread(format!(
                "version is {other:?}, but only EXL3 version {SUPPORTED_VERSION:?} is read"
            )));
        }
    }
    // Targets only: a head may be stored unquantized (`head_bits` 16), and each tensor's own `K`,
    // checked against `BITS` per linear, is what counts.
    for key in ["bits", "head_bits"] {
        if !q.get(key).is_some_and(Value::is_number) {
            return Err(bad(format!("{key} is not a number")));
        }
    }
    if let Some(c) = q.get("calibration") {
        let ok = c.as_object().is_some_and(|c| {
            c.iter()
                .all(|(k, v)| matches!(k.as_str(), "rows" | "cols") && v.is_u64())
        });
        if !ok {
            return Err(bad("calibration is not an object of rows and cols".into()));
        }
    }
    if let Some(s) = q.get("out_scales")
        && !(s.is_string() || s.is_boolean())
    {
        return Err(bad("out_scales is not a string or a bool".into()));
    }
    Ok(true)
}

impl Collector {
    pub(super) fn new(declared: bool) -> Self {
        Self {
            declared,
            groups: BTreeMap::new(),
            seen: BTreeMap::new(),
        }
    }

    /// Take note of a tensor of shard `shard`. One of an EXL3 linear's is kept here and `None`
    /// returned; any other is handed back for the ordinary name mapping.
    pub(super) fn offer(&mut self, shard: usize, t: StTensor) -> Result<Option<StTensor>> {
        self.seen.insert(
            t.name.clone(),
            Seen {
                dtype: t.dtype,
                shape: t.shape.clone(),
                nbytes: t.end - t.begin,
            },
        );
        let Some((stem, kind)) = Suffix::split(&t.name) else {
            return Ok(Some(t));
        };
        if !self.declared {
            return Err(Error::unsupported(format!(
                "safetensors: tensor '{}' is an EXL3 tensor, but config.json has no \
                 quantization_config with quant_method \"{QUANT_METHOD}\"",
                t.name
            )));
        }
        let group = self.groups.entry(stem.to_string()).or_default();
        let slot = match kind {
            Suffix::Trellis => &mut group.trellis,
            Suffix::Suh => &mut group.suh,
            Suffix::Svh => &mut group.svh,
            Suffix::Mcg => &mut group.mcg,
            Suffix::Mul1 => &mut group.mul1,
            Suffix::Scale => &mut group.scale,
        };
        if slot.is_some() {
            return Err(Error::malformed(format!(
                "safetensors: tensor '{}' is stored twice",
                t.name
            )));
        }
        *slot = Some((shard, t));
        Ok(None)
    }

    /// Validate every linear and add its tensors to `parts`, returning the side table. Also checks
    /// the whole directory against `quantization_config.json`'s `tensor_storage` when `storage`
    /// holds that file.
    pub(super) fn finish(
        self,
        arch: Arch,
        storage: Option<&Value>,
        parts: &mut [ShardParts],
    ) -> Result<BTreeMap<String, Exl3Weight>> {
        let mut weights = BTreeMap::new();
        if !self.declared {
            return Ok(weights);
        }
        if self.groups.is_empty() {
            return Err(Error::malformed(
                "config.json declares an EXL3 quantization_config, but no tensor in the \
                 directory is an EXL3 linear (no .trellis)"
                    .into(),
            ));
        }
        for (stem, group) in &self.groups {
            let weight_name = arch
                .tensor_name(&format!("{stem}.weight"))?
                .ok_or_else(|| {
                    Error::unsupported(format!(
                        "safetensors: EXL3 linear '{stem}' is a weight the converter drops"
                    ))
                })?;
            if self.seen.contains_key(&format!("{stem}.bias")) {
                return Err(Error::unsupported(format!(
                    "EXL3 linear '{stem}' has a bias ('{stem}.bias'), which is not read yet: \
                     the EXL3 linear takes none until execution is implemented"
                )));
            }
            let w = linear(stem, group, parts)?;
            let base = weight_name
                .strip_suffix(".weight")
                .unwrap_or(&weight_name)
                .to_string();
            let (suh, svh) = (format!("{base}{SUH_SUFFIX}"), format!("{base}{SVH_SUFFIX}"));
            let weight = Exl3Weight {
                in_features: w.in_features,
                out_features: w.out_features,
                bits: w.bits,
                suh: suh.clone(),
                svh: svh.clone(),
            };
            // Each tensor goes into the shard it is stored in, under its GGUF name.
            let mut add = |part: &Part, name: String, dtype: DType, shape: Vec<usize>| {
                let shard = parts
                    .get_mut(part.0)
                    .expect("a tensor's shard is the index of the part it was read into");
                shard.tensors.push(TensorInfo {
                    name,
                    shape,
                    dtype,
                    offset: part.1.begin as u64,
                    nbytes: part.1.end - part.1.begin,
                });
            };
            let (trellis, suh_part, svh_part) = w.parts;
            add(
                trellis,
                weight_name.clone(),
                DType::Exl3,
                vec![weight.in_features, weight.out_features],
            );
            add(suh_part, suh, DType::F16, vec![weight.in_features]);
            add(svh_part, svh, DType::F16, vec![weight.out_features]);
            weights.insert(weight_name, weight);
        }
        if let Some(storage) = storage {
            self.check_storage(storage, &weights, arch)?;
        }
        Ok(weights)
    }

    /// `quantization_config.json`'s `tensor_storage` against the header: the same tensors, with
    /// the same shapes, dtypes and byte counts, and every linear it names as EXL3 is one, at the
    /// bit width it states.
    fn check_storage(
        &self,
        storage: &Value,
        weights: &BTreeMap<String, Exl3Weight>,
        arch: Arch,
    ) -> Result<()> {
        let bad = |what: String| {
            Error::malformed(format!("{QUANTIZATION_CONFIG}: tensor_storage {what}"))
        };
        let modules = storage
            .get("tensor_storage")
            .and_then(Value::as_object)
            .ok_or_else(|| bad("is missing or not an object".into()))?;
        let mut listed: BTreeMap<&str, ()> = BTreeMap::new();
        let mut exl3_modules: BTreeMap<&str, f64> = BTreeMap::new();
        for (module, entry) in modules {
            let entry = entry
                .as_object()
                .ok_or_else(|| bad(format!("entry '{module}' is not an object")))?;
            if let Some(k) = entry.keys().find(|k| {
                !matches!(
                    k.as_str(),
                    "stored_tensors" | "quant_format" | "bits_per_weight"
                )
            }) {
                return Err(bad(format!(
                    "entry '{module}' has the key {k:?}, which this reader does not know (a \
                     codebook multiplier means a codebook other than 3inst)"
                )));
            }
            match entry.get("quant_format").and_then(Value::as_str) {
                None => {}
                Some(QUANT_METHOD) => {
                    let bits = entry
                        .get("bits_per_weight")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| {
                            bad(format!("entry '{module}' has no numeric bits_per_weight"))
                        })?;
                    exl3_modules.insert(module, bits);
                }
                Some(other) => {
                    return Err(Error::unsupported(format!(
                        "{QUANTIZATION_CONFIG}: module '{module}' has quant_format {other:?}, \
                         which is not read"
                    )));
                }
            }
            let stored = entry
                .get("stored_tensors")
                .and_then(Value::as_object)
                .ok_or_else(|| bad(format!("entry '{module}' has no stored_tensors object")))?;
            for (name, t) in stored {
                let seen = self.seen.get(name).ok_or_else(|| {
                    bad(format!(
                        "lists '{name}', which the weight files do not hold"
                    ))
                })?;
                let shape: Option<Vec<usize>> =
                    t.get("shape").and_then(Value::as_array).and_then(|a| {
                        a.iter()
                            .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
                            .collect()
                    });
                let dtype = t.get("dtype").and_then(Value::as_str);
                let n_bytes = t.get("n_bytes").and_then(Value::as_u64);
                if shape.as_deref() != Some(&seen.shape)
                    || dtype != Some(torch_dtype(seen.dtype))
                    || n_bytes != Some(seen.nbytes as u64)
                {
                    return Err(bad(format!(
                        "entry for '{name}' (shape {shape:?}, dtype {dtype:?}, n_bytes \
                         {n_bytes:?}) disagrees with the header (shape {:?}, dtype {}, {} bytes)",
                        seen.shape,
                        torch_dtype(seen.dtype),
                        seen.nbytes
                    )));
                }
                listed.insert(name, ());
            }
        }
        if let Some(name) = self.seen.keys().find(|n| !listed.contains_key(n.as_str())) {
            return Err(bad(format!("does not list the stored tensor '{name}'")));
        }
        // The linears: the file's and the listing's must be the same set, at the same widths.
        for (module, bits) in &exl3_modules {
            let group_bits = self.groups.contains_key(*module).then(|| {
                let name = arch.tensor_name(&format!("{module}.weight"));
                name.ok()
                    .flatten()
                    .and_then(|n| weights.get(&n))
                    .map(|w| w.bits)
            });
            match group_bits.flatten() {
                Some(b) if f64::from(b) == *bits => {}
                Some(b) => {
                    return Err(bad(format!(
                        "says '{module}' is {bits} bits per weight, but its trellis is {b} bits"
                    )));
                }
                None => {
                    return Err(bad(format!(
                        "says '{module}' is an EXL3 linear, but the directory has no such \
                         linear"
                    )));
                }
            }
        }
        if let Some(stem) = self
            .groups
            .keys()
            .find(|s| !exl3_modules.contains_key(s.as_str()))
        {
            return Err(bad(format!("does not mark '{stem}' as an EXL3 linear")));
        }
        Ok(())
    }
}

/// The torch dtype name `tensor_storage` writes for a header dtype.
fn torch_dtype(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "torch.float32",
        DType::F16 => "torch.float16",
        DType::Bf16 => "torch.bfloat16",
        DType::I32 => "torch.int32",
        DType::Exl3 => "torch.int16",
        _ => "",
    }
}

/// A validated linear: its dimensions and the three tensors to map.
struct Linear<'a> {
    in_features: usize,
    out_features: usize,
    bits: u8,
    parts: (&'a Part, &'a Part, &'a Part),
}

/// Validate one linear's stored tensors.
fn linear<'a>(stem: &str, g: &'a Group, parts: &[ShardParts]) -> Result<Linear<'a>> {
    let bad = |what: String| Error::malformed(format!("safetensors: EXL3 linear '{stem}': {what}"));
    let (Some(trellis), Some(suh), Some(svh)) = (&g.trellis, &g.suh, &g.svh) else {
        let missing: Vec<&str> = [
            ("trellis", g.trellis.is_none()),
            ("suh", g.suh.is_none()),
            ("svh", g.svh.is_none()),
        ]
        .iter()
        .filter(|(_, gone)| *gone)
        .map(|(n, _)| *n)
        .collect();
        return Err(bad(format!(
            "incomplete: no {} (an EXL3 linear stores trellis, suh and svh)",
            missing.join(", ")
        )));
    };
    if let Some((_, t)) = &g.scale {
        return Err(Error::unsupported(format!(
            "safetensors: '{}' is a per-tensor scale, which ExLlamaV3 no longer writes and this \
             reader does not take",
            t.name
        )));
    }
    // The codebook: a marker names a codebook other than the default, and a marker that is not
    // exactly what ExLlamaV3 writes is a malformed file rather than a codebook.
    for (marker, expect, codebook) in [(&g.mcg, MCG_MARKER, "mcg"), (&g.mul1, MUL1_MARKER, "mul1")]
    {
        let Some((shard, t)) = marker else { continue };
        if t.dtype != DType::I32 || !t.shape.is_empty() {
            return Err(bad(format!(
                "codebook marker '{}' is {:?} {:?}, not an int32 scalar",
                t.name, t.dtype, t.shape
            )));
        }
        let p = parts
            .get(*shard)
            .expect("a tensor's shard is the index of the part it was read into");
        let value = p
            .data_region_start
            .checked_add(t.begin)
            .and_then(|at| p.mmap.get(at..)?.first_chunk())
            .map(|&b| u32::from_le_bytes(b))
            .ok_or_else(|| bad(format!("marker '{}' is outside the file", t.name)))?;
        if value != expect {
            return Err(bad(format!(
                "codebook marker '{}' holds {value:#x}, not {expect:#x}",
                t.name
            )));
        }
        return Err(Error::unsupported(format!(
            "safetensors: EXL3 linear '{stem}' uses the {codebook} codebook, which is not \
             implemented (only the default 3inst codebook is read)"
        )));
    }
    // Shapes and dtypes.
    let (tt, st, vt) = (&trellis.1, &suh.1, &svh.1);
    if tt.dtype != DType::Exl3 {
        return Err(bad(format!(
            "trellis '{}' has dtype {:?}, not I16",
            tt.name, tt.dtype
        )));
    }
    let [tk, tn, words] = tt.shape[..] else {
        return Err(bad(format!(
            "trellis has shape {:?}, not [in / 16, out / 16, 16 * K]",
            tt.shape
        )));
    };
    if words % TILE != 0 {
        let k = words as f64 / TILE as f64;
        return Err(Error::unsupported(format!(
            "safetensors: EXL3 linear '{stem}' has {k} bits per weight ({words} words per \
             tile), a half-integer width, which is not implemented (whole widths {}..={} only)",
            BITS.start(),
            BITS.end()
        )));
    }
    let bits = words / TILE;
    if !BITS.contains(&bits) {
        return Err(bad(format!(
            "{bits} bits per weight is outside {}..={}",
            BITS.start(),
            BITS.end()
        )));
    }
    // `words` is at least `TILE` here, and the header parser refuses a shape whose nonzero
    // dimensions multiply past `usize`.
    let width = |tiles: usize| {
        tiles
            .checked_mul(TILE)
            .expect("tiles * TILE is within the shape's nonzero product")
    };
    let (in_features, out_features) = (width(tk), width(tn));
    if in_features == 0
        || out_features == 0
        || in_features % HADAMARD_BLOCK != 0
        || out_features % HADAMARD_BLOCK != 0
    {
        return Err(bad(format!(
            "width {in_features} x {out_features} is not a nonzero multiple of {HADAMARD_BLOCK} \
             on both sides"
        )));
    }
    for (t, len, what) in [(st, in_features, "input"), (vt, out_features, "output")] {
        if t.dtype != DType::F16 || t.shape != [len] {
            return Err(bad(format!(
                "'{}' is {:?} {:?}, not the F16 vector of the {what} width {len}",
                t.name, t.dtype, t.shape
            )));
        }
    }
    Ok(Linear {
        in_features,
        out_features,
        bits: bits as u8,
        parts: (trellis, suh, svh),
    })
}
