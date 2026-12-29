use super::{Gguf, PerLayerEmbd, e2b_ipl_rows, qwen4_ple_rows};
use infr_core::WeightSource;

/// The host gather reads each id's row, scaled by √npl, and an id past the table's last row
/// is an error, not a panic.
#[test]
fn an_id_past_the_table_is_an_error() {
    let (npl, n_layer, rows) = (4, 2, 8);
    let tmp = crate::per_layer_table_gguf(npl * n_layer, rows);
    let g = Gguf::open(tmp.path()).expect("open GGUF fixture");
    let ple = PerLayerEmbd {
        npl,
        n_layer,
        tok_embd_dtype: infr_core::DType::F32,
        tok_embd_row_bytes: npl * n_layer * 4,
    };
    let out = e2b_ipl_rows(&g, &ple, &[0, rows as u32 - 1]).expect("ids in range");
    let scale = (npl as f32).sqrt();
    assert!(out[..npl * n_layer].iter().all(|&v| v == 0.0));
    assert!(
        out[npl * n_layer..]
            .iter()
            .all(|&v| v == (rows - 1) as f32 * scale)
    );
    let e = e2b_ipl_rows(&g, &ple, &[1, rows as u32]).unwrap_err();
    assert!(e.to_string().contains("past"), "{e}");
}

#[test]
fn qwen4_ple_hash_resets_across_eos_predecessors_and_applies_scale_and_quant() {
    use infr_core::DType;
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};

    let ple = crate::config::Qwen4PleConfig {
        layer: 1,
        ngram_size: 3,
        heads_per_ngram: 1,
        head_count: 2,
        head_dim: 32,
        conv_kernel: 4,
        eos_token_id: 2,
        image_token_id: 2,
        layer_multipliers: vec![
            0x9E37_79B9_7F4A_7C15,
            0xBF58_476D_1CE4_E5B9,
            0x94D0_49BB_1331_11EB,
        ],
        head_offsets: vec![3, 20],
        head_vocab_sizes: vec![13, 17],
    };
    let rows = 41usize;
    let tbl_tmp = crate::per_layer_table_gguf(ple.head_dim, rows);
    let g = Gguf::open(tbl_tmp.path()).expect("open table");
    let meta = crate::Qwen4PleMeta {
        dtype: DType::F32,
        row_bytes: ple.head_dim * 4,
        scale: Some(1.5),
    };

    // Predecessors before EOS (2) are reset to EOS; positions after EOS hash identically
    // regardless of earlier tokens.
    let seq_a = [10u32, 20, 2, 33, 41];
    let seq_b = [50u32, 60, 2, 33, 41];
    let post_a = qwen4_ple_rows(&g, &ple, meta, &seq_a, 3..5).expect("seq_a post-eos");
    let post_b = qwen4_ple_rows(&g, &ple, meta, &seq_b, 3..5).expect("seq_b post-eos");
    assert_eq!(
        post_a, post_b,
        "EOS predecessor must reset the n-gram window"
    );

    // Token at EOS itself still sees its own predecessors (does not reset its own window).
    let at_a = qwen4_ple_rows(&g, &ple, meta, &seq_a, 2..3).expect("at eos a");
    let at_b = qwen4_ple_rows(&g, &ple, meta, &seq_b, 2..3).expect("at eos b");
    assert_ne!(at_a, at_b, "EOS token itself must keep its predecessors");

    // Optional scale multiplies the gathered row values.
    let unscaled = crate::Qwen4PleMeta {
        scale: None,
        ..meta
    };
    let raw = qwen4_ple_rows(&g, &ple, unscaled, &seq_a, 0..2).expect("unscaled");
    for (&s, &u) in post_a.iter().zip(
        qwen4_ple_rows(&g, &ple, unscaled, &seq_a, 3..5)
            .expect("unscaled post")
            .iter(),
    ) {
        assert_eq!(s, u * 1.5);
    }
    assert_eq!(raw.len(), 2 * ple.head_count * ple.head_dim);

    // Quantized IQ4_NL table decodes via `dequant_block` without loading the table eagerly.
    let iq_model = SyntheticModel {
        meta: vec![],
        tensors: vec![TensorSpec::new(
            "per_layer_token_embd.weight",
            vec![ple.head_dim, rows],
            Fill::Quant(DType::Iq4Nl),
        )],
    };
    let iq_tmp = TempGguf::write("q4-ple-iq4nl", &iq_model);
    let iq_g = Gguf::open(iq_tmp.path()).expect("open iq4_nl table");
    let te = &iq_g.tensors()[0];
    let iq_meta = crate::Qwen4PleMeta {
        dtype: te.dtype,
        row_bytes: te.nbytes / rows,
        scale: Some(0.25),
    };
    let iq_out = qwen4_ple_rows(&iq_g, &ple, iq_meta, &seq_a, 0..5).expect("iq4_nl gather");
    assert_eq!(iq_out.len(), 5 * ple.head_count * ple.head_dim);
    assert!(iq_out.iter().all(|v| v.is_finite()));
}

#[test]
fn deepseek41_engram_hash_blocks_dead_tokens_and_handles_multiple_modules() {
    use super::dsv41_engram_rows;
    use infr_core::DType;

    let hd = 8usize;
    let engram = crate::config::Dsv41EngramConfig {
        layers: vec![0, 2],
        ngram_size: 3,
        heads_per_ngram: 1,
        head_count: 2,
        head_dim: hd,
        pad_token_id: 0,
        // token 0 = pad (canonical 100), token 2 = -1 (DEAD), token 1 = 11, token 3 = 13, token 4 = 17.
        token_map: vec![100, 11, -1, 13, 17],
        layer_multipliers: vec![
            3, 5, 7, // module 0
            11, 13, 17, // module 1
        ],
        head_offsets: vec![0, 10, 20, 30],
        head_vocab_sizes: vec![7, 7, 7, 7],
    };
    let tbl_tmp = crate::per_layer_table_gguf(hd, 40);
    let g = Gguf::open(tbl_tmp.path()).expect("open table");
    let meta = crate::Dsv41EngramMeta {
        dtype: DType::F32,
        row_bytes: hd * 4,
    };

    // Sequence where token 2 (DEAD) clears shifts at and past it; a sequence replacing token 1
    // before DEAD must hash identically at position 2 (DEAD itself) and position 3 (predecessor DEAD).
    let seq_a = [1u32, 3, 2, 4];
    let seq_b = [4u32, 4, 2, 4];
    let out_a = dsv41_engram_rows(&g, &engram, meta, &seq_a, 2..4).expect("engram a");
    let out_b = dsv41_engram_rows(&g, &engram, meta, &seq_b, 2..4).expect("engram b");
    assert_eq!(out_a.len(), 2 * 2 * engram.row_width());
    assert_eq!(
        out_a, out_b,
        "dead token (-1) must block shift 0 and all prior shifts across every module"
    );

    // Module 0 and module 1 write distinct offsets (`0..17` vs `20..37`), so their rows differ.
    let mod_elems = 2 * engram.row_width();
    assert_ne!(&out_a[..mod_elems], &out_a[mod_elems..]);
}
