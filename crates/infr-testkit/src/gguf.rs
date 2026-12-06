//! Synthetic GGUF files for tests: a model described as data ([`SyntheticModel`]: metadata
//! values and tensors with deterministic contents) and written to a temp file ([`TempGguf`]), so a
//! test can drive the real loader and runner without a downloaded model.
//!
//! A tensor's pseudo-random fill is seeded by its NAME, not by its position in the file, so two
//! variants of a model that add or remove one tensor differ only in that tensor.

use infr_core::DType;
use std::path::{Path, PathBuf};

// ─── GGUF metadata values ────────────────────────────────────────────────────────

/// A GGUF metadata value, restricted to the type tags this harness writes. Tags are the ggml
/// `gguf_type` enum (see `infr-gguf`'s `read_meta_value_at_depth`).
#[derive(Clone, Debug, PartialEq)]
pub enum Meta {
    U32(u32),
    /// An array of UINT32s — e.g. a per-layer `head_count_kv`.
    U32Arr(Vec<u32>),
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
            Meta::U32(v) => {
                push_u32(b, 4);
                push_u32(b, *v);
            }
            Meta::U32Arr(a) => {
                push_u32(b, 9);
                push_u32(b, 4); // element type: UINT32
                push_u64(b, a.len() as u64);
                for v in a {
                    push_u32(b, *v);
                }
            }
            Meta::I32(v) => {
                push_u32(b, 5);
                b.extend_from_slice(&v.to_le_bytes());
            }
            Meta::F32(v) => {
                push_u32(b, 6);
                b.extend_from_slice(&v.to_le_bytes());
            }
            Meta::Bool(v) => {
                push_u32(b, 7);
                b.push(u8::from(*v));
            }
            Meta::Str(s) => {
                push_u32(b, 8);
                push_gguf_str(b, s);
            }
            Meta::StrArr(a) => {
                push_u32(b, 9);
                push_u32(b, 8); // element type: STRING
                push_u64(b, a.len() as u64);
                for s in a {
                    push_gguf_str(b, s);
                }
            }
            Meta::I32Arr(a) => {
                push_u32(b, 9);
                push_u32(b, 5); // element type: INT32
                push_u64(b, a.len() as u64);
                for v in a {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
            Meta::F32Arr(a) => {
                push_u32(b, 9);
                push_u32(b, 6); // element type: FLOAT32
                push_u64(b, a.len() as u64);
                for v in a {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
            Meta::BoolArr(a) => {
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
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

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
    /// A block-quantized tensor in the given dtype, its blocks from [`crate::synth_weight`]
    /// seeded by the tensor's name, so every value is finite. For a test of what a quantized
    /// weight changes in the kernels that READ it (int8 activations, say), not of the
    /// dequantizers. [`TensorSpec::values`] is the host dequantization of those bytes. Each row
    /// (`shape[0]` values) must be a whole number of blocks.
    Quant(DType),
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
            Fill::Quant(dt) => crate::dequant_oracle(*dt, &self.bytes()),
        }
    }

    /// The `ggml_type` this tensor is written as — `GGML_TYPE_I32` for the integer fills,
    /// `GGML_TYPE_F16` for [`Fill::ExactF16`], `GGML_TYPE_BF16` for [`Fill::ExactBf16`],
    /// `GGML_TYPE_F32` for every other.
    pub fn ggml_type(&self) -> u32 {
        match self.fill {
            Fill::ExpertIds(_) | Fill::ExactIds(_) => 26,
            Fill::ExactF16(_) => 1,
            Fill::ExactBf16(_) => 30,
            // ggml's `GGML_TYPE_*` numbering.
            Fill::Quant(dt) => match dt {
                DType::Q5_0 => 6,
                DType::Q8_0 => 8,
                DType::Q2K => 10,
                DType::Q3K => 11,
                DType::Q4K => 12,
                DType::Q5K => 13,
                DType::Q6K => 14,
                _ => panic!("{}: no GGML_TYPE number for {dt:?} here", self.name),
            },
            _ => 0,
        }
    }

    /// The length of [`Self::bytes`], without generating them.
    pub fn byte_len(&self) -> usize {
        match self.fill {
            Fill::ExactF16(_) | Fill::ExactBf16(_) => self.numel() * 2,
            Fill::Quant(dt) => infr_gguf::nbytes(dt, self.numel()),
            _ => self.numel() * 4,
        }
    }

    /// The tensor's on-disk bytes: [`Self::values`] encoded in [`Self::ggml_type`]. The two are
    /// separate so the differential tests can compare LOGICAL values across variants without
    /// caring which encoding each tensor landed in.
    pub fn bytes(&self) -> Vec<u8> {
        if let Fill::Quant(dt) = self.fill {
            assert!(
                self.shape.first().is_some_and(|&row| {
                    row.is_multiple_of(infr_core::decode_spec::block_spec(dt).block_elems)
                }),
                "{}: a {dt:?} row of {:?} is not a whole number of blocks",
                self.name,
                self.shape
            );
            let seed = fnv1a64(self.name.as_bytes()) as u32;
            return crate::synth_weight(dt, self.numel(), seed);
        }
        let v = self.values();
        match self.fill {
            Fill::ExpertIds(_) | Fill::ExactIds(_) => {
                v.iter().flat_map(|x| (*x as i32).to_le_bytes()).collect()
            }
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
            b[base..base + bytes.len()].copy_from_slice(&bytes);
        }
        b
    }
}

/// A GGUF a test wrote (a synthetic model, or an edited copy of a real one), removed when the test
/// drops it. A plain file and an explicit unlink rather than a `tempfile` dependency.
pub struct TempGguf(PathBuf);

impl TempGguf {
    pub fn write(tag: &str, model: &SyntheticModel) -> Self {
        let path = Self::unique_path(&std::env::temp_dir(), "infr-synth", tag);
        std::fs::write(&path, model.to_gguf_bytes()).expect("write synthetic GGUF");
        Self(path)
    }

    /// An edited copy of a model file, its whole `bytes`, written into `dir` — for a test that
    /// plants a bug in a real model, too large for a memory-backed temporary directory.
    pub fn write_copy(dir: &Path, tag: &str, bytes: &[u8]) -> Self {
        let path = Self::unique_path(dir, "infr-copy", tag);
        std::fs::write(&path, bytes).expect("write the edited GGUF copy");
        Self(path)
    }

    /// A file name in `dir` no other test of this process uses: the counter keeps
    /// concurrently-running tests in one binary from colliding on a name.
    fn unique_path(dir: &Path, prefix: &str, tag: &str) -> PathBuf {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        dir.join(format!("{prefix}-{tag}-{}-{n}.gguf", std::process::id()))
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

// ─── model builders ──────────────────────────────────────────────────────────────

/// The shape of a synthetic `gemma4` model ([`gemma4`]).
pub struct Gemma4Shape {
    /// `attention.sliding_window_pattern`, one entry per layer: `true` for a window layer.
    pub swa: Vec<bool>,
    /// `attention.shared_kv_layers`: the last this many layers read an earlier layer's cache.
    pub shared: usize,
    pub ne: usize,
    pub n_head: usize,
    pub n_kv: usize,
    /// Full-attention head width (`attention.key_length`).
    pub hd: usize,
    /// Sliding-window head width (`attention.key_length_swa`).
    pub hd_swa: usize,
    pub nff: usize,
    pub vocab: usize,
    pub window: usize,
}

/// A `gemma4` model of `shape` with K/V tensors on every layer, shared or not, a byte-per-token
/// vocabulary starting at `!`, and proportional RoPE on the full layers (the first half of the
/// pairs rope, the rest stand still, as in the shipped files).
pub fn gemma4(shape: &Gemma4Shape) -> SyntheticModel {
    let s = shape;
    let k = |key: &str| format!("gemma4.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let token_text =
        |id: usize| char::from(b'!' + u8::try_from(id).expect("a byte-sized vocab id"));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("gemma4".to_string()),
        ),
        u("block_count", s.swa.len()),
        u("context_length", 64),
        u("embedding_length", s.ne),
        u("feed_forward_length", s.nff),
        u("attention.head_count", s.n_head),
        u("attention.head_count_kv", s.n_kv),
        u("attention.key_length", s.hd),
        u("attention.value_length", s.hd),
        u("attention.key_length_swa", s.hd_swa),
        u("attention.value_length_swa", s.hd_swa),
        u("rope.dimension_count", s.hd),
        u("rope.dimension_count_swa", s.hd_swa),
        (k("rope.freq_base"), Meta::F32(1.0e6)),
        (k("rope.freq_base_swa"), Meta::F32(1.0e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-6)),
        u("attention.sliding_window", s.window),
        (
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(s.swa.clone()),
        ),
        u("attention.shared_kv_layers", s.shared),
        (k("final_logit_softcapping"), Meta::F32(30.0)),
        // The minimum tokenizer `build_tokenizer` accepts; the tests hand token ids to the seam.
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr((0..s.vocab).map(|i| token_text(i).to_string()).collect()),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(2)),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            Meta::Bool(false),
        ),
    ];
    let rope_freqs: Vec<f32> = (0..s.hd / 2)
        .map(|p| if p < s.hd / 4 { 1.0 } else { 1.0e30 })
        .collect();
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![s.ne, s.vocab], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![s.ne], Fill::Gain),
        TensorSpec::new("rope_freqs.weight", vec![s.hd / 2], Fill::Exact(rope_freqs)),
    ];
    let w = |l: usize, name: &str, shape: Vec<usize>, fill: Fill| {
        TensorSpec::new(format!("blk.{l}.{name}.weight"), shape, fill)
    };
    for (l, &swa) in s.swa.iter().enumerate() {
        let hd = if swa { s.hd_swa } else { s.hd };
        for norm in [
            "attn_norm",
            "ffn_norm",
            "post_attention_norm",
            "post_ffw_norm",
        ] {
            tensors.push(w(l, norm, vec![s.ne], Fill::Gain));
        }
        tensors.push(w(l, "attn_q", vec![s.ne, s.n_head * hd], Fill::Rand(0.3)));
        tensors.push(w(l, "attn_k", vec![s.ne, s.n_kv * hd], Fill::Rand(0.3)));
        tensors.push(w(l, "attn_v", vec![s.ne, s.n_kv * hd], Fill::Rand(0.3)));
        tensors.push(w(l, "attn_q_norm", vec![hd], Fill::Gain));
        tensors.push(w(l, "attn_k_norm", vec![hd], Fill::Gain));
        tensors.push(w(
            l,
            "attn_output",
            vec![s.n_head * hd, s.ne],
            Fill::Rand(0.2),
        ));
        tensors.push(w(l, "ffn_gate", vec![s.ne, s.nff], Fill::Rand(0.2)));
        tensors.push(w(l, "ffn_up", vec![s.ne, s.nff], Fill::Rand(0.2)));
        tensors.push(w(l, "ffn_down", vec![s.nff, s.ne], Fill::Rand(0.2)));
        tensors.push(w(
            l,
            "layer_output_scale",
            vec![1],
            Fill::Exact(vec![0.5 + 0.1 * l as f32]),
        ));
    }
    SyntheticModel { meta, tensors }
}
