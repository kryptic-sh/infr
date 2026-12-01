//! `INFR_HEAD_Q4=1` end to end on the CPU reference: a small llama whose TIED `token_embd.weight`
//! is Q8_0, loaded through the real loader and seam with the switch on.
//!
//! The switch is read once per process, so this file holds ONE test and sets it before any load.
//! With it on, the table is re-quantized to Q4_0 at load and read as Q4_0 by both the output
//! projection and the embedding gather, so the logits must be those of a model whose table IS the
//! Q4_0 values (written as f32, which the switch leaves alone), and must differ from those of a
//! model holding the Q8_0 values.
//!
//! ```text
//! cargo test -p infr-llama --test head_q4 -- --nocapture
//! ```

use infr_core::DType;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

const NE: usize = 256;
const NFF: usize = 512;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = NE / N_HEAD;
const VOCAB: usize = 64;
const PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20];

/// A two-layer llama with no `output.weight` (the embedding table is the output projection) and
/// the given embedding table.
fn tied_llama(table: Fill) -> SyntheticModel {
    let u = |key: &str, v: usize| (format!("llama.{key}"), Meta::U32(v as u32));
    let s = |key: &str, v: Meta| (key.to_string(), v);
    let meta = vec![
        s("general.architecture", Meta::Str("llama".to_string())),
        u("block_count", 2),
        u("context_length", 512),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("rope.dimension_count", HD),
        ("llama.rope.freq_base".to_string(), Meta::F32(1.0e4)),
        (
            "llama.attention.layer_norm_rms_epsilon".to_string(),
            Meta::F32(1.0e-5),
        ),
        s("tokenizer.ggml.model", Meta::Str("gpt2".to_string())),
        s(
            "tokenizer.ggml.tokens",
            Meta::StrArr(
                (0..VOCAB)
                    .map(|i| char::from(b'!' + i as u8).to_string())
                    .collect(),
            ),
        ),
        s("tokenizer.ggml.merges", Meta::StrArr(Vec::new())),
        s("tokenizer.ggml.eos_token_id", Meta::U32(0)),
        s("tokenizer.ggml.add_bos_token", Meta::Bool(false)),
    ];
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], table),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
    ];
    for l in 0..2 {
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        let w = |name: String, shape: Vec<usize>, amp: f32| {
            TensorSpec::new(name, shape, Fill::Rand(amp))
        };
        tensors.push(TensorSpec::new(n("attn_norm"), vec![NE], Fill::Gain));
        tensors.push(TensorSpec::new(n("ffn_norm"), vec![NE], Fill::Gain));
        tensors.push(w(n("attn_q"), vec![NE, N_HEAD * HD], 0.3));
        tensors.push(w(n("attn_k"), vec![NE, N_KV * HD], 0.3));
        tensors.push(w(n("attn_v"), vec![NE, N_KV * HD], 0.3));
        tensors.push(w(n("attn_output"), vec![N_HEAD * HD, NE], 0.2));
        tensors.push(w(n("ffn_gate"), vec![NE, NFF], 0.2));
        tensors.push(w(n("ffn_up"), vec![NE, NFF], 0.2));
        tensors.push(w(n("ffn_down"), vec![NFF, NE], 0.1));
    }
    SyntheticModel { meta, tensors }
}

fn table_of(model: &SyntheticModel) -> &TensorSpec {
    model
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .expect("the table")
}

fn logits(tag: &str, model: &SyntheticModel) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    let cfg = std::sync::Arc::new(infr_testkit::env_device_config());
    infr_llama::SeamModel::load_with(tmp.path(), None, cfg)
        .expect("synthetic model load")
        .prefill_logits_cpu(PROMPT)
        .unwrap_or_else(|e| panic!("{tag}: cpu prefill: {e:#}"))
}

/// Root-mean-square of `a - b` over the root-mean-square of `b`.
fn rel_rms(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

#[test]
fn a_tied_q8_0_table_runs_as_q4_0() {
    // The only test in this binary, and set before the first load reads it.
    std::env::set_var("INFR_HEAD_Q4", "1");

    let q8 = tied_llama(Fill::Quant(DType::Q8_0));
    let q8_values = table_of(&q8).values();
    // What the load is expected to put on the device: the reference quantizer over the Q8_0
    // decode, then the Q4_0 decode of that.
    let mut q4_bytes = vec![0u8; infr_gguf::nbytes(DType::Q4_0, q8_values.len())];
    infr_cpu::kvquant::quantize_row(DType::Q4_0, &q8_values, &mut q4_bytes);
    let q4_values = infr_gguf::dequant::dequant_block(DType::Q4_0, &q4_bytes).unwrap();
    assert_ne!(q4_values, q8_values, "the fixture's table is already on a Q4_0 grid");

    // The accounting prices the table at its Q4_0 size: 16 bytes less per 32-value block.
    // The f32 twin differs from the Q8_0 file in that one tensor only.
    let as_f32 = tied_llama(Fill::Exact(q8_values.clone()));
    let dense = |tag: &str, model: &SyntheticModel| {
        let tmp = TempGguf::write(tag, model);
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open the synthetic GGUF");
        infr_llama::weight_footprint(&g).dense
    };
    assert_eq!(
        dense("head-q4-fp-f32", &as_f32) - dense("head-q4-fp-q8", &q8),
        (q8_values.len() * 4 - q4_bytes.len()) as u64,
        "the Q8_0 table is not priced at its Q4_0 size"
    );

    let switched = logits("head-q4-switched", &q8);
    let want_q4 = logits("head-q4-want", &tied_llama(Fill::Exact(q4_values)));
    let want_q8 = logits("head-q4-q8", &as_f32);
    assert!(switched.iter().all(|v| v.is_finite()));

    let (to_q4, to_q8) = (rel_rms(&switched, &want_q4), rel_rms(&switched, &want_q8));
    println!("relative rms of the switched logits: {to_q4:.5} to the Q4_0 table, {to_q8:.5} to the Q8_0 table");
    // The switched run reads the Q4_0 values through the quantized kernels (int8 activations on
    // this backend), the reference reads the same values as f32: close, not bit-equal.
    assert!(to_q4 < 0.02, "not the Q4_0 table's logits: {to_q4}");
    assert!(
        to_q8 > 2.0 * to_q4,
        "no nearer the Q4_0 table ({to_q4}) than the Q8_0 one ({to_q8})"
    );
}
