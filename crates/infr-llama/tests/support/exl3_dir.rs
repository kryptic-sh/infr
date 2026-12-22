//! A synthetic EXL3 checkout and its dense twin, for the tests that need one without a download.
//! Its users mount [`super::hf_dir`] beside it.

use super::hf_dir::{synthetic_config, synthetic_dir, StTensor};
use std::path::PathBuf;

/// A one-layer qwen3 checkout whose every linear is EXL3 at `bits` (the head at 6), with the
/// declared `nff` and `vocab` and the stored (padded) widths `nff_stored` and `vocab_stored`,
/// every sign vector's magnitude multiplied by `gain`;
/// and its twin, the same weights dequantized by hand into a checkout of `twin_dtype` (`"F16"`,
/// rounded once from the f32 weight, or `"F32"`, the f32 weight itself). Trellis bytes are
/// pseudo-random, which is a valid trellis. Returns `(exl3_dir, twin_dir)`.
pub fn exl3_dirs(
    tag: &str,
    twin_dtype: &'static str,
    [nff, nff_stored, vocab, vocab_stored]: [usize; 4],
    gain: f32,
) -> (PathBuf, PathBuf) {
    const HIDDEN: usize = 128;
    const HEAD_DIM: usize = 64;
    let mut rng = rngr::XorShift64::new(rngr::GOLDEN_GAMMA);
    let mut next = move || rng.next_u64();
    let (mut exl3, mut twin): (Vec<StTensor>, Vec<StTensor>) = (Vec::new(), Vec::new());
    let bf16 = |n: usize, v: f32| -> Vec<u8> {
        (0..n)
            .flat_map(|i| (((v + (i % 3) as f32 / 8.0).to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    };
    let l = "model.layers.0";
    let embed = (
        "model.embed_tokens.weight".to_string(),
        "BF16",
        vec![vocab, HIDDEN],
    );
    let mut both = |name: String, shape: Vec<usize>, v: f32| {
        let t = (name, "BF16", shape.clone(), bf16(shape.iter().product(), v));
        exl3.push(t.clone());
        twin.push(t);
    };
    both(embed.0, embed.2.clone(), 0.25);
    for norm in [
        "model.norm.weight".to_string(),
        format!("{l}.input_layernorm.weight"),
        format!("{l}.post_attention_layernorm.weight"),
    ] {
        both(norm, vec![HIDDEN], 1.0);
    }
    for norm in ["q_norm", "k_norm"] {
        both(format!("{l}.self_attn.{norm}.weight"), vec![HEAD_DIM], 1.0);
    }
    // `(stem, real in, real out, stored in, stored out, bits)`.
    let linears = [
        (
            format!("{l}.self_attn.q_proj"),
            HIDDEN,
            HIDDEN,
            HIDDEN,
            HIDDEN,
            3,
        ),
        (
            format!("{l}.self_attn.k_proj"),
            HIDDEN,
            HIDDEN,
            HIDDEN,
            HIDDEN,
            3,
        ),
        (
            format!("{l}.self_attn.v_proj"),
            HIDDEN,
            HIDDEN,
            HIDDEN,
            HIDDEN,
            3,
        ),
        (
            format!("{l}.self_attn.o_proj"),
            HIDDEN,
            HIDDEN,
            HIDDEN,
            HIDDEN,
            3,
        ),
        (
            format!("{l}.mlp.gate_proj"),
            HIDDEN,
            nff,
            HIDDEN,
            nff_stored,
            3,
        ),
        (
            format!("{l}.mlp.up_proj"),
            HIDDEN,
            nff,
            HIDDEN,
            nff_stored,
            3,
        ),
        (
            format!("{l}.mlp.down_proj"),
            nff,
            HIDDEN,
            nff_stored,
            HIDDEN,
            3,
        ),
        (
            "lm_head".to_string(),
            HIDDEN,
            vocab,
            HIDDEN,
            vocab_stored,
            6,
        ),
    ];
    for (index, (stem, real_in, real_out, stored_in, stored_out, bits)) in
        linears.into_iter().enumerate()
    {
        let trellis: Vec<u8> = (0..stored_in / 16 * (stored_out / 16) * 16 * bits * 2)
            .map(|_| next() as u8)
            .collect();
        // Each linear's sign vectors differ from every other's and carry both signs, so a
        // pairing of the wrong vectors (or a lost sign) changes the logits.
        let scale = |n: usize, seed: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    let magnitude = gain * (0.04 + 0.01 * ((i * 7 + seed) % 5) as f32);
                    let v = if (i * 5 + seed).is_multiple_of(3) {
                        -magnitude
                    } else {
                        magnitude
                    };
                    infr_gguf::dequant::f32_to_f16_sat(v).to_le_bytes()
                })
                .collect()
        };
        let (suh, svh) = (
            scale(stored_in, 1 + 2 * index),
            scale(stored_out, 2 + 2 * index),
        );
        let full = infr_gguf::exl3::dequant_exl3(&trellis, &suh, &svh, stored_in, stored_out, bits)
            .expect("dequant");
        // HF's `[out, in]` weight: the transpose of the dequantized `[in, out]`, padding cut.
        // A declared width past the stored one has no twin (the mis-sized case builds none).
        let fits = real_in <= stored_in && real_out <= stored_out;
        let dense: Vec<u8> = (0..real_out)
            .flat_map(|o| (0..real_in).map(move |i| (i, o)))
            .filter(|_| fits)
            .flat_map(|(i, o)| {
                let v = full[i * stored_out + o];
                match twin_dtype {
                    "F32" => v.to_le_bytes().to_vec(),
                    _ => infr_gguf::dequant::f32_to_f16_sat(v).to_le_bytes().to_vec(),
                }
            })
            .collect();
        exl3.push((
            format!("{stem}.trellis"),
            "I16",
            vec![stored_in / 16, stored_out / 16, 16 * bits],
            trellis,
        ));
        exl3.push((format!("{stem}.suh"), "F16", vec![stored_in], suh));
        exl3.push((format!("{stem}.svh"), "F16", vec![stored_out], svh));
        twin.push((
            format!("{stem}.weight"),
            twin_dtype,
            vec![real_out, real_in],
            dense,
        ));
    }
    let mut config = synthetic_config("Qwen3ForCausalLM", serde_json::Value::Null);
    for (k, v) in [
        ("hidden_size", HIDDEN),
        ("intermediate_size", nff),
        ("head_dim", HEAD_DIM),
        ("vocab_size", vocab),
    ] {
        config[k] = v.into();
    }
    config["tie_word_embeddings"] = false.into();
    let mut exl3_config = config.clone();
    exl3_config["quantization_config"] = serde_json::json!({
        "quant_method": "exl3", "version": "0.0.1", "bits": 3.0, "head_bits": 6,
        "calibration": {"rows": 100, "cols": 2048}, "out_scales": "auto",
    });
    (
        synthetic_dir(&format!("{tag}-exl3"), &exl3_config, &exl3),
        synthetic_dir(&format!("{tag}-twin"), &config, &twin),
    )
}
