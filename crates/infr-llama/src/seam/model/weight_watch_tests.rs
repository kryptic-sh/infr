use super::{EngineConfig, SeamModel};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use std::sync::Arc;

fn minimal_llama_gguf(tag: &str) -> TempGguf {
    const NE: usize = 8;
    const VOCAB: usize = 8;
    const NFF: usize = 16;
    let u = |k: &str, v: u32| (format!("llama.{k}"), Meta::U32(v));
    let meta = vec![
        ("general.architecture".into(), Meta::Str("llama".into())),
        u("block_count", 1),
        u("context_length", 16),
        u("embedding_length", NE as u32),
        u("feed_forward_length", NFF as u32),
        u("attention.head_count", 2),
        u("attention.head_count_kv", 2),
        (
            "llama.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Meta::StrArr((0..VOCAB).map(|i| format!("t{i}")).collect()),
        ),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)),
        (
            "tokenizer.ggml.eos_token_id".into(),
            Meta::U32(VOCAB as u32 - 1),
        ),
    ];
    let t = |name: &str, shape: Vec<usize>| TensorSpec::new(name, shape, Fill::Rand(0.25));
    let tensors = vec![
        t("token_embd.weight", vec![NE, VOCAB]),
        t("output_norm.weight", vec![NE]),
        t("output.weight", vec![NE, VOCAB]),
        t("blk.0.attn_norm.weight", vec![NE]),
        t("blk.0.attn_q.weight", vec![NE, NE]),
        t("blk.0.attn_k.weight", vec![NE, NE]),
        t("blk.0.attn_v.weight", vec![NE, NE]),
        t("blk.0.attn_output.weight", vec![NE, NE]),
        t("blk.0.ffn_norm.weight", vec![NE]),
        t("blk.0.ffn_gate.weight", vec![NE, NFF]),
        t("blk.0.ffn_up.weight", vec![NE, NFF]),
        t("blk.0.ffn_down.weight", vec![NFF, NE]),
    ];
    TempGguf::write(tag, &SyntheticModel { meta, tensors })
}

/// [`SeamModel::weight_watch`] tracks the descriptors the loaded model actually mapped, not the
/// path: renaming the original file away (and even putting another file at that path and mutating
/// the new file) keeps the watch clean, while an in-place write to the moved original inode still
/// fires.
#[test]
fn seam_model_weight_watch_tracks_the_loaded_models_descriptors() {
    let tmp = minimal_llama_gguf("seam-weight-watch");
    let model = SeamModel::load_with(tmp.path(), None, Arc::new(EngineConfig::default()))
        .expect("load synthetic SeamModel");
    let watch = model.weight_watch().expect("build weight watch from model");
    watch
        .check()
        .expect("untouched loaded model must stay clean");

    #[cfg(not(windows))]
    {
        struct RemoveOnDrop(std::path::PathBuf);
        impl Drop for RemoveOnDrop {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let dir = tmp.path().parent().expect("temp gguf has a parent dir");
        let moved = infr_testkit::unique_path(dir, "infr-weight-watch-moved", ".gguf");
        let _cleanup_moved = RemoveOnDrop(moved.clone());
        std::fs::rename(tmp.path(), &moved).expect("rename loaded file away");

        // Replace the original path with an unrelated file and truncate that replacement; the
        // watch is bound to `model`'s inode, not the path, so neither affects it.
        std::fs::write(tmp.path(), vec![1u8; 4096]).expect("write replacement at old path");
        std::fs::OpenOptions::new()
            .write(true)
            .open(tmp.path())
            .expect("open replacement for truncate")
            .set_len(512)
            .expect("truncate replacement");
        watch
            .check()
            .expect("renaming away and mutating a replacement at the old path must stay clean");

        // Now truncate the moved original file in place: `watch` holds its descriptor and catches
        // the mutation even though the original path no longer names this inode.
        let orig_len = std::fs::metadata(&moved).expect("moved metadata").len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&moved)
            .expect("open moved original inode for truncate")
            .set_len(orig_len / 2)
            .expect("truncate moved original inode");

        let err = watch
            .check()
            .expect_err("in-place write to loaded inode must be detected after rename away");
        let msg = err.to_string();
        assert!(msg.contains("weight file changed while mapped"), "{msg}");
    }
}
