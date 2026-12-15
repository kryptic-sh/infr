//! Captures the real attention inputs of one layer at the deep gate's depth, for the flash-prefill
//! bias diagnosis in `infr-vulkan` (`attn_flash_capture_tests`, run second). CPU only: no GPU is
//! touched, so it can run while the device is busy.
//!
//! The deep gate's prompt ([`forced::deep_prompt`]) is prefilled on the CPU reference with a tap
//! on `Op::Attention` (`infr_cpu::op_tap::start_attention_capture`, behind `infr-cpu`'s `facap`
//! feature, which only this crate's dev-dependency turns on) that copies the prefill op's
//! query rows and its K and V cache rows for one layer. Those are the f32 values the CPU computed
//! (after RoPE and q-norm, the cache widened from its dtype), rounded to f16, which is how the
//! GPU's flash kernel consumes them: the GPU's own Q, K and V differ from the CPU's by the
//! accumulated GPU-versus-CPU rounding of the layers below, which is the same size as the
//! deviation the tolerance harness measures, and not the bias under diagnosis. The tap refuses a
//! model whose attention has sinks, a key bias, a compressed segment, a mask other than causal or
//! a chunk whose `pos + rows` is not its `kv_len`. The file lands in the cache directory
//! `infr_testkit::facap` names, never in the repository.
//!
//! The CPU reference prefills the prompt but its last token in chunks of its own height (the
//! default ubatch), and takes the last token as a one-row op, so the captured op is the last
//! multi-row chunk: its keys end at `prompt.len() - 1`, and its rows are what is left of those keys
//! after the full-height chunks. The GPU test's last rows therefore end one position before the
//! prompt's end, and a row count above the captured chunk's rows does not fit. The full-height
//! chunk that ends at the depth, which the deep gate's tail also scores, is not captured.
//!
//! The knobs, all optional: `INFR_FACAP_MODEL` (a `forced::MODELS` key, default
//! `infr_testkit::facap::DEFAULT_MODEL`), `INFR_FACAP_DEPTH` and `INFR_FACAP_LAYER` (their
//! defaults are there too) and `INFR_FACAP_RECAPTURE` (any value: capture again over an existing
//! file). A run that names any of the first three and cannot capture (the model is not
//! downloaded) fails; with none named it prints `skip:`.
//!
//! ```text
//! INFR_FACAP_MODEL=qwen3-1.7b cargo nextest run -p infr-llama --release --test facap_capture \
//!   --run-ignored all --no-capture
//! ```

#[allow(dead_code, unused_imports)]
#[path = "support/forced.rs"]
mod forced;

use infr_testkit::facap;

/// **Captures one layer's last-chunk attention inputs of the deep prompt on the CPU reference**,
/// in `infr_testkit::facap::Capture`'s format.
#[test]
#[ignore = "CPU forward of a deep prompt: minutes; writes the infr-facap cache directory"]
fn facap_captures_the_deep_gates_last_chunk_attention_inputs() {
    let knobs = facap::Knobs::parse(
        std::env::var("INFR_FACAP_MODEL").ok(),
        std::env::var("INFR_FACAP_DEPTH").ok(),
        std::env::var("INFR_FACAP_LAYER").ok(),
    );
    let facap::Knobs {
        model: key,
        depth,
        layer,
        explicit,
    } = knobs.clone();
    let Some(path) = forced::find_model(&key) else {
        assert!(
            !explicit,
            "{key} is not in the HF cache, and a FACAP knob names it"
        );
        eprintln!("skip: {key} not in the HF cache");
        return;
    };
    let file = knobs.file().expect("the home directory is unknown");
    if file.exists() && std::env::var_os("INFR_FACAP_RECAPTURE").is_none() {
        eprintln!("FACAP capture: {} exists, keeping it", file.display());
        return;
    }
    // The gate's CPU reference configuration, so the tensors are the reference's.
    let cfg = forced::reference_engine_config(forced::env_rope());
    let model = infr_llama::SeamModel::load_with(&path, None, std::sync::Arc::new(cfg))
        .expect("model load");
    let n_layer = model.config().n_layer;
    assert!(layer < n_layer, "layer {layer} of {n_layer}");
    let prompt = forced::deep_prompt(&model, depth);

    infr_cpu::op_tap::start_attention_capture(n_layer, layer, prompt.len() - 1);
    let t0 = std::time::Instant::now();
    let logits = model.prefill_logits_cpu(&prompt);
    let cap = infr_cpu::op_tap::take_attention_capture().unwrap_or_else(|e| panic!("{e}"));
    logits.expect("cpu prefill");
    let cap = cap.expect("no attention op over the whole prompt with several rows was seen");
    assert_eq!(
        cap.kv_len,
        prompt.len() - 1,
        "the CPU prefill's last multi-row op ends before the prompt's last token"
    );
    assert!(
        cap.q
            .iter()
            .chain(&cap.k)
            .chain(&cap.v)
            .all(|x| x.is_finite()),
        "a non-finite captured value"
    );
    let capture = facap::Capture {
        rows: cap.rows,
        kv_len: cap.kv_len,
        n_head: cap.n_head,
        n_kv: cap.n_kv,
        head_dim: cap.head_dim,
        n_layer,
        layer,
        scale: cap.scale,
        q: cap.q,
        k: cap.k,
        v: cap.v,
    };
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let mut out = std::io::BufWriter::new(std::fs::File::create(&file).unwrap());
    capture.write(&mut out).unwrap();
    std::io::Write::flush(&mut out).unwrap();
    eprintln!(
        "FACAP capture: {key} layer {layer}/{n_layer} rows {} kv {} nh {}/{} hd {} scale {} in \
         {:.0}s -> {}",
        capture.rows,
        capture.kv_len,
        capture.n_head,
        capture.n_kv,
        capture.head_dim,
        capture.scale,
        t0.elapsed().as_secs_f64(),
        file.display()
    );
}
