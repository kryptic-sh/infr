//! Synthetic GGUF files for tests: a model described as data ([`SyntheticModel`]: metadata
//! values and tensors with deterministic contents) and written to a temp file ([`TempGguf`]), so a
//! test can drive the real loader and runner without a downloaded model.
//!
//! A tensor's pseudo-random fill is seeded by its NAME, not by its position in the file, so two
//! variants of a model that add or remove one tensor differ only in that tensor.

use crate::unique_path;
use infr_core::DType;
use std::path::{Path, PathBuf};

// ─── GGUF metadata values ────────────────────────────────────────────────────────

/// A GGUF metadata value, restricted to the type tags this harness writes. Tags are the ggml
/// `gguf_type` enum (see `infr-gguf`'s `read_meta_value_at_depth`).
#[derive(Clone, Debug, PartialEq)]
pub enum Meta {
    U32(u32),
    /// A UINT64 — e.g. testing out-of-range values above `u32::MAX`.
    U64(u64),
    /// An array of UINT32s — e.g. a per-layer `head_count_kv`.
    U32Arr(Vec<u32>),
    /// An array of UINT64s — e.g. `qwen4exp.ple.layer_multipliers`, `head_offsets`,
    /// `head_vocab_sizes`.
    U64Arr(Vec<u64>),
    /// An INT32 — what `gguf-py`'s `add_int32` writes, e.g. `general.sampling.top_k`.
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    /// An array of STRINGs — the vocab and merge lists.
    StrArr(Vec<String>),
    /// An array of INT32s. This is what `gguf-py`'s `add_array` writes for a Python `list[int]`
    /// (`GGUFValueType.get_type` maps every `int` to `INT32`), so it is the on-disk type of
    /// `deepseek4.attention.compress_ratios`.
    I32Arr(Vec<i32>),
    /// An array of FLOAT32s — `deepseek4.swiglu_clamp_exp` / `_shexp` in their per-layer form.
    F32Arr(Vec<f32>),
    /// An array of BOOLs — a per-block flag such as `qwen35.attention.recurrent_layers`.
    BoolArr(Vec<bool>),
}

fn push_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}

/// A GGUF string: u64 byte length, then the UTF-8 bytes (no NUL).
fn push_gguf_str(b: &mut Vec<u8>, s: &str) {
    push_u64(b, s.len() as u64);
    b.extend_from_slice(s.as_bytes());
}

impl Meta {
    fn write(&self, b: &mut Vec<u8>) {
        match self {
            Self::U32(v) => {
                push_u32(b, 4);
                push_u32(b, *v);
            }
            Self::U64(v) => {
                push_u32(b, 10);
                push_u64(b, *v);
            }
            Self::U32Arr(a) => {
                push_u32(b, 9);
                push_u32(b, 4); // element type: UINT32
                push_u64(b, a.len() as u64);
                for v in a {
                    push_u32(b, *v);
                }
            }
            Self::U64Arr(a) => {
                push_u32(b, 9);
                push_u32(b, 10); // element type: UINT64
                push_u64(b, a.len() as u64);
                for v in a {
                    push_u64(b, *v);
                }
            }
            Self::I32(v) => {
                push_u32(b, 5);
                b.extend_from_slice(&v.to_le_bytes());
            }
            Self::F32(v) => {
                push_u32(b, 6);
                b.extend_from_slice(&v.to_le_bytes());
            }
            Self::Bool(v) => {
                push_u32(b, 7);
                b.push(u8::from(*v));
            }
            Self::Str(s) => {
                push_u32(b, 8);
                push_gguf_str(b, s);
            }
            Self::StrArr(a) => {
                push_u32(b, 9);
                push_u32(b, 8); // element type: STRING
                push_u64(b, a.len() as u64);
                for s in a {
                    push_gguf_str(b, s);
                }
            }
            Self::I32Arr(a) => {
                push_u32(b, 9);
                push_u32(b, 5); // element type: INT32
                push_u64(b, a.len() as u64);
                for v in a {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::F32Arr(a) => {
                push_u32(b, 9);
                push_u32(b, 6); // element type: FLOAT32
                push_u64(b, a.len() as u64);
                for v in a {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::BoolArr(a) => {
                push_u32(b, 9);
                push_u32(b, 7); // element type: BOOL
                push_u64(b, a.len() as u64);
                b.extend(a.iter().map(|&v| u8::from(v)));
            }
        }
    }
}

// ─── deterministic tensor values ─────────────────────────────────────────────────

/// Stable FNV-1a-64 — the per-tensor RNG seed (over the tensor name), and a digest a test can
/// check in for a whole file's bytes. Not `DefaultHasher`, which is not stable across toolchains
/// and would make the "same file every run" promise a lie on the next compiler.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// SplitMix64 finalizer — the whole RNG. Stateless, so element `i` of a tensor depends only on
/// `(name, i)` and never on how many tensors came before it.
pub use rngr::splitmix64;

/// A deterministic value in `[-1, 1)` for element `i` of the tensor seeded by `seed`.
fn uniform(seed: u64, i: usize) -> f32 {
    let h = splitmix64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    // 24 bits → an exactly-representable f32 in [0, 1).
    ((h >> 40) as f32) / f32::from(1u16 << 12) / f32::from(1u16 << 12) * 2.0 - 1.0
}

/// How a tensor's values are produced.
#[derive(Clone, Debug)]
pub enum Fill {
    /// Pseudo-random in `[-amp, amp]`.
    Rand(f32),
    /// `1 + 0.1·u` — an RMSNorm gain, kept near 1 so activations stay in a sane range.
    Gain,
    /// Verbatim values, for a tensor whose exact numbers are the point (a router bias) or whose
    /// values the caller generates itself.
    Exact(Vec<f32>),
    /// [`Fill::Exact`] written as `GGML_TYPE_F16` — for a test that needs a half-precision tensor,
    /// such as an f16 embedding a device-side gather reads.
    ExactF16(Vec<f32>),
    /// [`Fill::Exact`] written as `GGML_TYPE_BF16` — the dtype of every `ffn_gate_inp` router in
    /// the shipped DeepSeek V4 conversion. Values not representable in bf16 are rounded to nearest.
    ExactBf16(Vec<f32>),
    /// Expert ids drawn from `0..n_expert`, written as a `GGML_TYPE_I32` tensor. The one fill in
    /// this harness that is not f32 on disk, because the one tensor that uses it —
    /// `deepseek4`'s `ffn_gate_tid2eid` hash-routing table — is i32 in the reference conversion
    /// (`ggml-org/DeepSeek-V4-Flash-0731-GGUF`). Writing it f32 like everything else is what let
    /// the loader's missing `GGML_TYPE_I32` arm go unnoticed until a real file was opened.
    ExpertIds(usize),
    /// [`Fill::Exact`]'s i32 twin — verbatim expert ids, written as `GGML_TYPE_I32`. What the
    /// hash-routing tests build a `ffn_gate_tid2eid` with when WHICH expert each token names is
    /// the thing under test.
    ExactIds(Vec<i32>),
    /// A quantized weight tensor in the given GGUF dtype, its bytes from [`crate::synth_weight`]
    /// seeded by the tensor's name, so every value is finite. Covers every per-block format in
    /// [`infr_core::decode_spec::WEIGHT_QUANTS`] (each row — `shape[0]` values — must be a whole
    /// number of blocks) and [`DType::I2S`] (total element count must be a multiple of
    /// [`infr_gguf::dequant::I2S_GROUP_ELEMS`]). Non-GGUF (`Exl3`), KV-cache-only (`Turbo2`..`4`),
    /// and scalar (`F32`/`F16`/`Bf16`/`I32`/`U32`) dtypes panic with an explicit message. For a
    /// test of what a quantized weight changes in the kernels that READ it (int8 activations, say),
    /// not of the dequantizers. [`TensorSpec::values`] is the host dequantization of those bytes.
    Quant(DType),
    /// These bytes, in this dtype: for a tensor made of other tensors' encoded bytes
    /// ([`SyntheticModel::merge_rows`]).
    Encoded(DType, Vec<u8>),
}

/// One tensor of the synthetic model. `shape` is in GGUF/ggml order — `ne0` (the fastest,
/// in-features dimension) FIRST, which is what a loader reads off `token_embd.weight`.
#[derive(Clone, Debug)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub fill: Fill,
}

impl TensorSpec {
    pub fn new(name: impl Into<String>, shape: Vec<usize>, fill: Fill) -> Self {
        Self {
            name: name.into(),
            shape,
            fill,
        }
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn values(&self) -> Vec<f32> {
        let seed = fnv1a64(self.name.as_bytes());
        match &self.fill {
            Fill::Rand(amp) => (0..self.numel()).map(|i| uniform(seed, i) * amp).collect(),
            Fill::Gain => (0..self.numel())
                .map(|i| 1.0 + 0.1 * uniform(seed, i))
                .collect(),
            Fill::Exact(v) | Fill::ExactF16(v) | Fill::ExactBf16(v) => {
                assert_eq!(v.len(), self.numel(), "{}: Exact fill length", self.name);
                v.clone()
            }
            // `uniform` is in [-1, 1); fold to [0, 1) before scaling so every id is in range.
            Fill::ExpertIds(n_expert) => (0..self.numel())
                .map(|i| ((uniform(seed, i) * 0.5 + 0.5) * *n_expert as f32).floor())
                .collect(),
            Fill::ExactIds(v) => {
                assert_eq!(v.len(), self.numel(), "{}: ExactIds fill length", self.name);
                v.iter().map(|&e| e as f32).collect()
            }
            Fill::Quant(dt) | Fill::Encoded(dt, _) => crate::dequant_oracle(*dt, &self.bytes()),
        }
    }

    /// The `ggml_type` this tensor is written as — `GGML_TYPE_I32` for the integer fills,
    /// `GGML_TYPE_F16` for [`Fill::ExactF16`], `GGML_TYPE_BF16` for [`Fill::ExactBf16`], the
    /// format's `GGML_TYPE_*` id (from `infr_gguf`'s `ggml_type_of`, the loader's own table) for
    /// [`Fill::Quant`], and `GGML_TYPE_F32` for every other.
    pub fn ggml_type(&self) -> u32 {
        let dtype = self.dtype();
        infr_gguf::ggml_type_of(dtype)
            .unwrap_or_else(|| panic!("{}: {dtype:?} has no GGUF GGML_TYPE tag", self.name))
    }

    /// The dtype [`Self::ggml_type`] names.
    fn dtype(&self) -> DType {
        match self.fill {
            Fill::ExpertIds(_) | Fill::ExactIds(_) => DType::I32,
            Fill::ExactF16(_) => DType::F16,
            Fill::ExactBf16(_) => DType::Bf16,
            Fill::Encoded(dt, _) => dt,
            Fill::Quant(dt) => match dt {
                // non-GGUF / KV-only / scalar formats
                DType::Exl3 => panic!(
                    "{}: DType::Exl3 is a safetensors-only trellis format with no GGUF GGML_TYPE tag",
                    self.name
                ),
                DType::Turbo2 | DType::Turbo3 | DType::Turbo4 => panic!(
                    "{}: {dt:?} is a KV-cache-only format with no GGUF GGML_TYPE tag",
                    self.name
                ),
                DType::F32 | DType::F16 | DType::Bf16 | DType::I32 | DType::U32 | DType::I64 => {
                    panic!(
                        "{}: {dt:?} is not a quantized weight format; use Fill::Rand/Exact/ExactF16/ExactBf16/ExactIds/Encoded instead of Fill::Quant",
                        self.name
                    )
                }
                _ => dt,
            },
            _ => DType::F32,
        }
    }

    /// The length of [`Self::bytes`], without generating them.
    pub fn byte_len(&self) -> usize {
        match self.fill {
            Fill::Encoded(_, ref bytes) => bytes.len(),
            Fill::ExactF16(_) | Fill::ExactBf16(_) => self.numel() * 2,
            Fill::Quant(dt) => {
                let _ = self.ggml_type();
                infr_gguf::nbytes(dt, self.numel())
            }
            _ => self.numel() * 4,
        }
    }

    /// The tensor's on-disk bytes: [`Self::values`] encoded in [`Self::ggml_type`]. The two are
    /// separate so the differential tests can compare LOGICAL values across variants without
    /// caring which encoding each tensor landed in.
    pub fn bytes(&self) -> Vec<u8> {
        if let Fill::Encoded(_, bytes) = &self.fill {
            return bytes.clone();
        }
        if let Fill::Quant(dt) = self.fill {
            let _ = self.ggml_type();
            if dt == DType::I2S {
                let group = infr_gguf::dequant::I2S_GROUP_ELEMS;
                assert!(
                    self.numel().is_multiple_of(group),
                    "{}: an I2S tensor of shape {:?} ({} elements) is not a multiple of {group}",
                    self.name,
                    self.shape,
                    self.numel()
                );
            } else {
                assert!(
                    self.shape.first().is_some_and(|&row| {
                        row.is_multiple_of(infr_core::decode_spec::block_spec(dt).block_elems)
                    }),
                    "{}: a {dt:?} row of {:?} is not a whole number of blocks",
                    self.name,
                    self.shape
                );
            }
            let seed = fnv1a64(self.name.as_bytes()) as u32;
            return crate::synth_weight(dt, self.numel(), seed);
        }
        let v = self.values();
        match &self.fill {
            // The ids themselves, not their `f32` values, which cannot hold every `i32`.
            Fill::ExactIds(ids) => ids.iter().flat_map(|e| e.to_le_bytes()).collect(),
            Fill::ExpertIds(_) => v.iter().flat_map(|x| (*x as i32).to_le_bytes()).collect(),
            Fill::ExactF16(_) => v
                .iter()
                .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
                .collect(),
            Fill::ExactBf16(_) => v
                .iter()
                .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                .collect(),
            _ => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }
}

// ─── the file ────────────────────────────────────────────────────────────────────

/// GGUF's default `general.alignment`, which this harness does not override.
const ALIGN: usize = 32;

/// A whole synthetic GGUF as data: the metadata KVs in write order, and the tensors.
pub struct SyntheticModel {
    pub meta: Vec<(String, Meta)>,
    pub tensors: Vec<TensorSpec>,
}

impl SyntheticModel {
    /// Replace the two 2-D tensors `parts` with `merged`: their rows end to end in the order
    /// given, in the place of the first, as llama.cpp's converter merges weights.
    pub fn merge_rows(&mut self, merged: &str, parts: [&str; 2]) {
        let at = parts.map(|name| {
            self.tensors
                .iter()
                .position(|t| t.name == name)
                .unwrap_or_else(|| panic!("no tensor {name}"))
        });
        let [a, b] = at.map(|i| &self.tensors[i]);
        assert_eq!(a.ggml_type(), b.ggml_type(), "{merged}: parts of one type");
        assert_eq!(a.shape[0], b.shape[0], "{merged}: parts of one row width");
        let dtype = a.dtype();
        let shape = vec![a.shape[0], a.shape[1] + b.shape[1]];
        let bytes = [a.bytes(), b.bytes()].concat();
        self.tensors[at[0]] = TensorSpec::new(merged, shape, Fill::Encoded(dtype, bytes));
        self.tensors.remove(at[1]);
    }

    /// Serialize to GGUF v3 bytes, each tensor in its [`TensorSpec::ggml_type`]. Nothing is
    /// quantized unless a tensor asks for it ([`Fill::Quant`]): a quantized fixture would test the
    /// dequantizers rather than whatever the model was built to test.
    pub fn to_gguf_bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        push_u32(&mut b, 0x4655_4747); // "GGUF"
        push_u32(&mut b, 3); // version
        push_u64(&mut b, self.tensors.len() as u64);
        push_u64(&mut b, self.meta.len() as u64);
        for (k, v) in &self.meta {
            push_gguf_str(&mut b, k);
            v.write(&mut b);
        }
        // Tensor directory. Offsets are relative to the data region and each is ALIGN-aligned.
        let mut offset = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            offsets.push(offset);
            offset += t.byte_len().div_ceil(ALIGN) * ALIGN;
        }
        for (t, off) in self.tensors.iter().zip(&offsets) {
            push_gguf_str(&mut b, &t.name);
            push_u32(&mut b, t.shape.len() as u32);
            for d in &t.shape {
                push_u64(&mut b, *d as u64);
            }
            push_u32(&mut b, t.ggml_type());
            push_u64(&mut b, *off as u64);
        }
        while !b.len().is_multiple_of(ALIGN) {
            b.push(0);
        }
        let data_start = b.len();
        b.resize(data_start + offset, 0);
        for (t, off) in self.tensors.iter().zip(&offsets) {
            let base = data_start + off;
            let bytes = t.bytes();
            assert_eq!(
                bytes.len(),
                t.byte_len(),
                "{}: bytes() and byte_len() disagree",
                t.name
            );
            b[base..base + bytes.len()].copy_from_slice(&bytes);
        }
        b
    }
}

/// A GGUF a test wrote (a synthetic model, or an edited copy of a real one), removed when the test
/// drops it. A plain file and an explicit unlink rather than a `tempfile` dependency.
///
/// Synthetic files live in a directory of the build output, not the system temporary directory: a
/// test process that is killed never drops its file, and one left on a RAM-backed `/tmp` holds
/// memory until reboot, where one left beside the binary is disk that `cargo clean` frees.
///
/// Known gap: nothing sweeps that directory, so files from killed runs stay until `cargo clean`. A
/// sweep of stale files was considered and not taken, because they no longer cost memory. The
/// fallback to the system temporary directory (see `synth_dir`) has no test of its own.
pub struct TempGguf(PathBuf);

/// The directory of synthetic GGUFs beside a test executable `exe`. Beside the binary rather than
/// in a fixed `target/<profile>` spot, because cargo puts a test binary in `deps/`, or under a
/// separate `build-dir` when one is configured, and both are removed by `cargo clean`.
fn synth_dir_beside(exe: &Path) -> Option<PathBuf> {
    Some(exe.parent()?.join("infr-synth"))
}

/// Where [`TempGguf::write`] puts its files: the directory beside the running test binary,
/// created on demand. When that is not possible (the executable path is unknown, or the directory
/// cannot be created, e.g. a read-only location) it falls back to the system temporary directory
/// and says so once per process on stderr, naming the reason.
fn synth_dir() -> PathBuf {
    static WARNED: std::sync::Once = std::sync::Once::new();
    let beside = std::env::current_exe()
        .map_err(|e| format!("the test executable path is unknown: {e}"))
        .and_then(|exe| {
            let dir = synth_dir_beside(&exe)
                .ok_or_else(|| format!("{} has no parent directory", exe.display()))?;
            std::fs::create_dir_all(&dir)
                .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
            Ok(dir)
        });
    beside.unwrap_or_else(|reason| {
        WARNED.call_once(|| {
            // print-ok: test harness diagnostic; no tracing subscriber runs under `cargo test`
            eprintln!("infr-testkit: synthetic GGUFs go to the system temp directory: {reason}")
        });
        std::env::temp_dir()
    })
}

/// Replace characters that are not ASCII alphanumeric, `'-'`, `'_'`, or `'.'` with `'-'` so tags
/// containing Windows-forbidden filename characters (e.g. `:`, `/`, `\`, `<`, `>`, `|`, `?`,
/// `*`, `"`) or whitespace produce valid paths across platforms.
fn sanitize_tag(tag: &str) -> String {
    tag.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect()
}

impl TempGguf {
    pub fn write(tag: &str, model: &SyntheticModel) -> Self {
        let path = unique_path(
            &synth_dir(),
            &format!("infr-synth-{}", sanitize_tag(tag)),
            ".gguf",
        );
        std::fs::write(&path, model.to_gguf_bytes()).expect("write synthetic GGUF");
        Self(path)
    }

    /// An edited copy of a model file, its whole `bytes`, written into `dir` — for a test that
    /// plants a bug in a real model, too large for a memory-backed temporary directory.
    pub fn write_copy(dir: &Path, tag: &str, bytes: &[u8]) -> Self {
        let path = unique_path(dir, &format!("infr-copy-{}", sanitize_tag(tag)), ".gguf");
        std::fs::write(&path, bytes).expect("write the edited GGUF copy");
        Self(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_synthetic_gguf_is_written_beside_the_test_binary_not_the_system_temp_directory() {
        let exe = std::env::current_exe().expect("test executable path");
        let expected = synth_dir_beside(&exe).expect("the test executable has a directory");
        let model = SyntheticModel {
            meta: Vec::new(),
            tensors: Vec::new(),
        };
        let tmp = TempGguf::write("where", &model);
        assert_eq!(tmp.path().parent(), Some(expected.as_path()));
        assert!(tmp.path().is_file());
        let path = tmp.path().to_path_buf();
        drop(tmp);
        assert!(!path.exists(), "dropping the file removes it");
    }

    #[test]
    fn temp_gguf_sanitizes_windows_forbidden_tag_characters() {
        let raw_tag = "a:b/c\\d<e>f|g?h*i\"j k";
        let sanitized = sanitize_tag(raw_tag);
        assert_eq!(sanitized, "a-b-c-d-e-f-g-h-i-j-k");
        assert_eq!(sanitize_tag("keep_09-ok.v1"), "keep_09-ok.v1");

        let model = SyntheticModel {
            meta: Vec::new(),
            tensors: Vec::new(),
        };
        let forbidden = [':', '/', '\\', '<', '>', '|', '?', '*', '"', ' '];

        let synth = TempGguf::write(raw_tag, &model);
        assert!(synth.path().is_file());
        let synth_name = synth
            .path()
            .file_name()
            .and_then(|n| n.to_str())
            .expect("UTF-8 file name");
        assert!(synth_name.starts_with(&format!("infr-synth-{sanitized}-")));
        assert!(!synth_name.chars().any(|c| forbidden.contains(&c)));

        let dir = synth.path().parent().expect("parent directory");
        let copy = TempGguf::write_copy(dir, raw_tag, b"gguf");
        assert!(copy.path().is_file());
        let copy_name = copy
            .path()
            .file_name()
            .and_then(|n| n.to_str())
            .expect("UTF-8 file name");
        assert!(copy_name.starts_with(&format!("infr-copy-{sanitized}-")));
        assert!(!copy_name.chars().any(|c| forbidden.contains(&c)));
    }

    #[test]
    fn the_synth_directory_is_named_beside_the_executable() {
        let exe = Path::new("build").join("deps").join("t");
        assert_eq!(
            synth_dir_beside(&exe),
            Some(Path::new("build").join("deps").join("infr-synth"))
        );
        assert_eq!(synth_dir_beside(Path::new("/")), None);
    }

    /// Every quantized GGUF weight dtype (`WEIGHT_QUANTS` plus BitNet `I2S`) must round-trip
    /// through `TempGguf::write` -> `infr_gguf::Gguf::open`: exact `DType`, exact `byte_len`,
    /// byte-identical stored payload, and finite non-zero `TensorSpec::values()` matching
    /// `dequant_oracle`. Placing `I2S` both before another tensor and at the tail also pins its
    /// 32-byte stored tail padding against `Gguf::open`'s layout check.
    #[test]
    fn fill_quant_round_trips_every_weight_quant_and_i2s_through_gguf_open() {
        use infr_core::WeightSource;
        use infr_core::decode_spec::WEIGHT_QUANTS;

        let mut specs: Vec<TensorSpec> = Vec::with_capacity(WEIGHT_QUANTS.len() + 2);
        // Leading I2S tensor (followed by more tensors, exercising offset advancement).
        specs.push(TensorSpec::new(
            "w.i2s.head",
            vec![256, 2],
            Fill::Quant(DType::I2S),
        ));
        for (idx, &dt) in WEIGHT_QUANTS.iter().enumerate() {
            specs.push(TensorSpec::new(
                format!("w.{idx}.{dt:?}"),
                vec![256, 2],
                Fill::Quant(dt),
            ));
        }
        // Trailing I2S tensor (last in the file, exercising EOF / stored-size check).
        specs.push(TensorSpec::new(
            "w.i2s.tail",
            vec![256, 2],
            Fill::Quant(DType::I2S),
        ));

        let model = SyntheticModel {
            meta: Vec::new(),
            tensors: specs.clone(),
        };
        let tmp = TempGguf::write("all-quants", &model);
        let gguf = infr_gguf::Gguf::open(tmp.path())
            .expect("Gguf::open must accept every WEIGHT_QUANTS dtype and I2S");

        assert_eq!(gguf.tensors().len(), specs.len());
        for (spec, info) in specs.iter().zip(gguf.tensors()) {
            let Fill::Quant(dt) = spec.fill else {
                unreachable!();
            };
            assert_eq!(info.name, spec.name);
            assert_eq!(
                info.dtype, dt,
                "{}: Gguf::open decoded wrong DType",
                spec.name
            );
            assert_eq!(info.shape, spec.shape, "{}: shape mismatch", spec.name);
            assert_eq!(
                info.nbytes,
                spec.byte_len(),
                "{}: stored nbytes disagrees with TensorSpec::byte_len()",
                spec.name
            );

            let raw = gguf
                .tensor_bytes(&spec.name)
                .unwrap_or_else(|e| panic!("{}: tensor_bytes failed: {e}", spec.name));
            assert_eq!(raw.len(), spec.byte_len(), "{}: raw slice len", spec.name);
            assert_eq!(
                raw,
                spec.bytes().as_slice(),
                "{}: raw bytes mismatch",
                spec.name
            );

            let decoded = crate::dequant_oracle(dt, raw);
            assert_eq!(decoded.len(), spec.numel(), "{}: decoded numel", spec.name);
            assert!(
                decoded.iter().all(|v| v.is_finite()),
                "{}: dequant_oracle produced a non-finite value",
                spec.name
            );
            assert!(
                decoded.iter().any(|&v| v != 0.0),
                "{}: dequant_oracle produced all zeros",
                spec.name
            );
            assert_eq!(
                spec.values(),
                decoded,
                "{}: TensorSpec::values() disagrees with dequant_oracle",
                spec.name
            );
        }
    }

    /// Non-GGUF (`Exl3`), KV-cache-only (`Turbo2`..`4`), and scalar (`F32`/`F16`/`Bf16`/`I32`/`U32`)
    /// dtypes have no `Fill::Quant` encoding and must panic explicitly rather than silently emit a
    /// bogus tag or unvalidated bytes.
    #[test]
    fn fill_quant_rejects_non_gguf_kv_only_and_scalar_dtypes() {
        use infr_core::decode_spec::{KV_ONLY_QUANTS, WEIGHT_QUANTS};

        let non_gguf = [
            (DType::Exl3, "safetensors-only"),
            (DType::Turbo2, "KV-cache-only"),
            (DType::Turbo3, "KV-cache-only"),
            (DType::Turbo4, "KV-cache-only"),
            (DType::F32, "not a quantized"),
            (DType::F16, "not a quantized"),
            (DType::Bf16, "not a quantized"),
            (DType::I32, "not a quantized"),
            (DType::U32, "not a quantized"),
        ];

        // Pin that KV_ONLY_QUANTS is covered and disjoint from WEIGHT_QUANTS.
        for &dt in KV_ONLY_QUANTS {
            assert!(
                non_gguf.iter().any(|&(d, _)| d == dt),
                "{dt:?} from KV_ONLY_QUANTS missing from rejection table"
            );
            assert!(!WEIGHT_QUANTS.contains(&dt));
        }

        for (dt, expected_substr) in non_gguf {
            let spec = TensorSpec::new(format!("bad.{dt:?}"), vec![256], Fill::Quant(dt));
            for (method, res) in [
                (
                    "ggml_type",
                    std::panic::catch_unwind(|| {
                        let _ = spec.ggml_type();
                    }),
                ),
                (
                    "byte_len",
                    std::panic::catch_unwind(|| {
                        let _ = spec.byte_len();
                    }),
                ),
                (
                    "bytes",
                    std::panic::catch_unwind(|| {
                        let _ = spec.bytes();
                    }),
                ),
            ] {
                let err = res.expect_err(&format!(
                    "{dt:?}: {method}() must panic for non-quant / non-GGUF Fill::Quant"
                ));
                let msg = err
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| err.downcast_ref::<&str>().copied())
                    .unwrap_or("");
                assert!(
                    msg.contains(expected_substr),
                    "{dt:?}: {method}() panic message {msg:?} did not contain {expected_substr:?}"
                );
            }
        }
    }
}
