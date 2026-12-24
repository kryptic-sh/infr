use super::{Gguf, PerLayerEmbd, e2b_ipl_rows};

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
