//! Row-count identity across the cached models.

use super::*;

/// Row-count identity on the cached models (`support/row_identity.rs`): a chat prompt prefilled
/// in one chunk, in chunks of 7 and 3, and one row at a time gives the same 8 ids and the same
/// bits in every tensor the prompt's last position and the decode steps write. The families:
/// Qwen3 (Q4_K/Q6_K, QK-norm RoPE), gemma-3 (sliding window, Q5_0 on int8), Qwen3.5 (gated
/// DeltaNet and its convolution, gated attention), LFM3 (short convolution, head gates),
/// ERNIE-4.5 and SmolLM3, and the MoE models ERNIE-4.5-21B-A3B and Qwen3-30B-A3B, whose
/// `Op::MoeFfn` quantizes expert activations to int8 at every row count, each row on its own.
#[test]
#[ignore = "needs the CPU golden models in the HF cache"]
fn cpu_rows_give_the_same_bits_in_any_chunks() {
    let mut _tlk = test_serial_lock();
    let mut ran = 0;
    for (what, path) in [
        ("Qwen3-0.6B", qwen3_06b()),
        ("gemma-3-1b", gemma3_1b()),
        ("Qwen3.5-0.8B", qwen35_08b()),
        ("LFM3-1.7B", lfm3_17b()),
        ("ERNIE-4.5-0.3B", ernie4_5_03b()),
        ("SmolLM3-3B", smollm3_3b()),
        ("ERNIE-4.5-21B-A3B", ernie4_5_21b_a3b()),
        ("Qwen3-30B-A3B", qwen3moe_30b()),
    ] {
        let Some(path) = path else {
            println!("skip: {what} is not cached");
            continue;
        };
        let load = |cfg| infr_llama::SeamModel::load_with(&path, None, cfg).expect("model load");
        let base = env_cfg();
        let model = load(std::sync::Arc::new(base.clone()));
        let prompt = model
            .encode(
                &model
                    .render_chat("Name three rivers in Europe and one fact about each.")
                    .expect("render chat"),
            )
            .expect("encode");
        drop(model);
        row_identity::assert_row_count_identity(what, &load, &base, &prompt, 8, &[512, 7, 3, 1]);
        ran += 1;
    }
    assert!(ran > 0, "no model is cached; nothing was checked");
}
