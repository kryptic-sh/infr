use super::*;

fn tiny_llama_model() -> infr_testkit::gguf::SyntheticModel {
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};
    const NE: usize = 64;
    const NFF: usize = 128;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 32;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("llama".to_string()),
        ),
        u("block_count", 1),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("rope.dimension_count", HD),
        (k("rope.freq_base"), Meta::F32(1.0e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr(
                (0..VOCAB)
                    .map(|i| char::from(b'!' + i as u8).to_string())
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(0)),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            Meta::Bool(false),
        ),
    ];
    let tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(1.0)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("blk.0.attn_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("blk.0.ffn_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new(
            "blk.0.attn_q.weight",
            vec![NE, N_HEAD * HD],
            Fill::Rand(0.3),
        ),
        TensorSpec::new("blk.0.attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
        TensorSpec::new("blk.0.attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
        TensorSpec::new(
            "blk.0.attn_output.weight",
            vec![N_HEAD * HD, NE],
            Fill::Rand(0.2),
        ),
        TensorSpec::new("blk.0.ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.2)),
        TensorSpec::new("blk.0.ffn_up.weight", vec![NE, NFF], Fill::Rand(0.2)),
        TensorSpec::new("blk.0.ffn_down.weight", vec![NFF, NE], Fill::Rand(0.1)),
    ];
    SyntheticModel { meta, tensors }
}

fn tiny_llama_gguf(tag: &str) -> infr_testkit::gguf::TempGguf {
    infr_testkit::gguf::TempGguf::write(tag, &tiny_llama_model())
}

/// B-BENCH-BANNER-KV-TYPE: `BenchPlacement` must report the K and V cache formats the session
/// actually built — including explicit `kv.type_k`/`kv.type_v`, an unset config (f16: the
/// precision is never lowered on its own) and a live session whose formats differ from it.
#[test]
fn bench_placement_reports_explicit_and_live_kv_formats() {
    let gguf = tiny_llama_gguf("bench-placement-kv");

    // 1. Explicit mixed K/V (q8_0 / f16) must report q8_0 and f16, not f16/f16.
    let mut mixed_cfg = crate::EngineConfig::default();
    mixed_cfg.kv.type_k = Some(DType::Q8_0);
    mixed_cfg.kv.type_k_specified = true;
    mixed_cfg.kv.type_v = Some(DType::F16);
    mixed_cfg.kv.type_v_specified = true;
    let mixed = SeamModel::load_with(gguf.path(), None, std::sync::Arc::new(mixed_cfg))
        .expect("load mixed");
    let mut live_state: Option<crate::seam::SeamKv> = None;
    mixed
        .with_cpu(|res| {
            crate::seam::generate_dense_cpu_session(
                res,
                &mixed.gguf,
                &mixed.cfg,
                &mixed.ecfg,
                mixed.embd(),
                mixed.per_layer_embd.as_ref(),
                &[1, 2, 3],
                1,
                None,
                None,
                |_| {},
                &mut live_state,
                32,
            )
        })
        .expect("cpu session");
    let live_kv = live_state.as_ref().expect("session populated");
    assert_eq!((live_kv.k_fmt, live_kv.v_fmt), (DType::Q8_0, DType::F16));
    let place_live = mixed.build_bench_placement(Some(live_kv), 0, 0);
    assert_eq!(
        (place_live.kv_k, place_live.kv_v),
        (DType::Q8_0, DType::F16)
    );
    let place_fallback = mixed.build_bench_placement(None, 0, 0);
    assert_eq!(
        (place_fallback.kv_k, place_fallback.kv_v),
        (DType::Q8_0, DType::F16)
    );

    // 2. Unset config: f16/f16, and a live session's actual dtypes take precedence.
    let default_model = SeamModel::load_with(
        gguf.path(),
        None,
        std::sync::Arc::new(crate::EngineConfig::default()),
    )
    .expect("load default");
    let place_f16 = default_model.build_bench_placement(None, 0, 0);
    assert_eq!((place_f16.kv_k, place_f16.kv_v), (DType::F16, DType::F16));
    let mut reclamped = live_state.expect("live kv");
    reclamped.k_fmt = DType::Q8_0;
    reclamped.v_fmt = DType::Q8_0;
    let place_reclamped = default_model.build_bench_placement(Some(&reclamped), 0, 0);
    assert_eq!(
        (place_reclamped.kv_k, place_reclamped.kv_v),
        (DType::Q8_0, DType::Q8_0)
    );
}

/// `SeamModel::render_chat` and `render_chat_messages` refuse a mistyped or overflowing
/// `tokenizer.ggml.bos_token_id` naming the key instead of silently dropping or wrapping it.
#[test]
fn seam_render_chat_refuses_bad_bos_token_id() {
    use infr_testkit::gguf::{Meta, TempGguf};
    let ecfg = std::sync::Arc::new(crate::EngineConfig::default());
    let write_with_bos = |tag: &str, bos: Meta| {
        let mut m = tiny_llama_model();
        m.meta.push((
            "tokenizer.chat_template".into(),
            Meta::Str("{{ bos_token }}{{ messages[0].content }}".into()),
        ));
        m.meta.push(("tokenizer.ggml.bos_token_id".into(), bos));
        TempGguf::write(tag, &m)
    };

    let ok_gguf = write_with_bos("seam-bos-ok", Meta::U32(1));
    let ok = SeamModel::load_with(ok_gguf.path(), None, ecfg.clone()).expect("load seam model");
    assert_eq!(ok.render_chat("hi").unwrap(), "\"hi");
    assert_eq!(ok.render_chat_messages(&[("user", "hi")]).unwrap(), "\"hi");

    let over = u64::from(u32::MAX) + 1;
    let over_gguf = write_with_bos("seam-bos-over", Meta::U64(over));
    let over_m =
        SeamModel::load_with(over_gguf.path(), None, ecfg.clone()).expect("load seam model");
    for err in [
        over_m.render_chat("hi").unwrap_err(),
        over_m.render_chat_messages(&[("user", "hi")]).unwrap_err(),
    ] {
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tokenizer.ggml.bos_token_id")
                && msg.contains(&over.to_string())
                && msg.contains("u32::MAX"),
            "{msg}"
        );
    }

    let bad_gguf = write_with_bos("seam-bos-str", Meta::Str("0".into()));
    let bad_m = SeamModel::load_with(bad_gguf.path(), None, ecfg).expect("load seam model");
    for err in [
        bad_m.render_chat("hi").unwrap_err(),
        bad_m.render_chat_messages(&[("user", "hi")]).unwrap_err(),
    ] {
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tokenizer.ggml.bos_token_id") && msg.contains("not a non-negative"),
            "{msg}"
        );
    }
}

/// A chat template that fails to render reaches the caller of `SeamModel::render_chat` and
/// `render_chat_messages` as its own error, not as a model without a template.
#[test]
fn seam_render_chat_reports_the_templates_own_error() {
    use infr_testkit::gguf::{Meta, TempGguf};
    let mut m = tiny_llama_model();
    m.meta.push((
        "tokenizer.chat_template".into(),
        Meta::Str("{{ raise_exception('roles must alternate') }}".into()),
    ));
    let gguf = TempGguf::write("seam-template-raises", &m);
    let ecfg = std::sync::Arc::new(crate::EngineConfig::default());
    let model = SeamModel::load_with(gguf.path(), None, ecfg).expect("load seam model");
    for err in [
        model.render_chat("hi").unwrap_err(),
        model.render_chat_messages(&[("user", "hi")]).unwrap_err(),
    ] {
        let msg = format!("{err:#}");
        assert!(msg.contains("roles must alternate"), "{msg}");
    }
}

/// `SlotPool::pick` must preserve `self.slots[best_i]` (and not drop it as `None`) when
/// `dst.seed_from` returns an error.
#[test]
fn slot_pool_pick_preserves_source_slot_on_seed_from_error() {
    use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
    use infr_core::graph::Graph;

    struct FailingSeedBackend {
        inner: CpuBackend,
    }
    impl Backend for FailingSeedBackend {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn capabilities(&self) -> Capabilities {
            self.inner.capabilities()
        }
        fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
            None
        }
        fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
            self.inner.alloc(bytes, usage)
        }
        fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
            self.inner.upload(dst, src)
        }
        fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
            self.inner.download(src, dst)
        }
        fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
            self.inner.compile(graph)
        }
        fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
            self.inner.execute(plan, bindings)
        }
        fn sync(&self) -> infr_core::Result<()> {
            self.inner.sync()
        }
        fn copy_kv_prefix(
            &self,
            _src: &dyn Buffer,
            _dst: &dyn Buffer,
            _dtype: DType,
            _elems: usize,
            _cap: usize,
        ) -> infr_core::Result<()> {
            Err(infr_core::Error::backend("injected seed_from failure"))
        }
    }

    let gguf = tiny_llama_gguf("slot-pool-pick-seed-err");
    let ec = std::sync::Arc::new(crate::EngineConfig::default());
    let model = SeamModel::load_with(gguf.path(), None, ec.clone()).expect("load model");
    let be = FailingSeedBackend {
        inner: CpuBackend::new(),
    };

    // Populate slot 0 with a 20-token prompt (>= MIN_SEED = 16).
    let shared_prefix: Vec<u32> = (1..=20).collect();
    let mut slot0 = None;
    crate::seam::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.inner),
        &model.gguf,
        &model.cfg,
        &ec,
        model.embd(),
        None,
        &shared_prefix,
        1,
        |_| {},
        &mut slot0,
        64,
        crate::seam::ForwardJob::default(),
    )
    .expect("populate slot 0");
    let slot0 = slot0.expect("slot 0 initialized");
    let slot0_cached = slot0.cached.clone();
    assert!(slot0_cached.len() >= 18);

    // Fork an empty slot 1 as target, then pick a prompt that shares 18 tokens with slot 0
    // (diverging at token 18, so it is NOT a continuation of slot 0 and triggers `seed_from`).
    let mut slot1 = slot0.fork(&be, &model.cfg).expect("fork slot 1");
    slot1.cached = vec![30, 31];
    slot1.written_end = 2;

    let mut pool = SlotPool::new();
    pool.slots = vec![Some(slot0), Some(slot1)];
    pool.last_used = vec![2, 1]; // slot 1 is LRU -> chosen as target
    pool.tenants = vec![None, None];
    pool.tick = 2;

    let mut new_prompt: Vec<u32> = shared_prefix[..18].to_vec();
    new_prompt.extend([25, 26]);
    let mut two_slot_ec = crate::EngineConfig::default();
    two_slot_ec.kv.slots = 2;

    let err = pool
        .pick(&be, &model.cfg, &two_slot_ec, &new_prompt, None)
        .expect_err("seed_from error must propagate");
    assert!(
        format!("{err:#}").contains("injected seed_from failure"),
        "{err:#}"
    );
    // Source slot (best_i = 0) must still be `Some` with its original cached tokens intact!
    let preserved = pool.slots[0]
        .as_ref()
        .expect("source slot must NOT be lost when seed_from fails");
    assert_eq!(preserved.cached, slot0_cached);
    // Target slot (target = 1) must be cleanly cleared by `seed_from`.
    let target = pool.slots[1].as_ref().expect("target slot remains Some");
    assert!(target.cached.is_empty());
    assert_eq!(target.written_end, 0);
}

/// `DenseSession::refresh_max_ctx` updates `session.max_ctx` from the slot's allocated `SeamKv`
/// even when the first generation fails after cold-init reclamp (e.g. prompt exceeds the
/// reclamped window).
#[test]
fn dense_session_refresh_max_ctx_updates_after_cold_init_reclamp_even_on_error() {
    let gguf = tiny_llama_gguf("refresh-max-ctx");
    let ec = std::sync::Arc::new(crate::EngineConfig::default());
    let model = SeamModel::load_with(gguf.path(), None, ec.clone()).expect("load model");
    let mut sess: DenseSession<CpuBackend> = DenseSession {
        be: CpuBackend::new(),
        pool: SlotPool::new(),
        max_ctx: 128,
        cfg: ec.clone(),
        ext: (),
    };
    let slot = sess
        .pool
        .pick(&sess.be, &model.cfg, &ec, &[1, 2, 3], None)
        .expect("pick slot");

    // Simulate a cold init that reclamped `want_ctx` (128 -> 32) and then failed on a prompt
    // longer than 32 tokens: `pool.slots[slot]` holds the reclamped `SeamKv`, and
    // `refresh_max_ctx` must update `sess.max_ctx` unconditionally before propagating the error.
    let mut cfg_capped = model.cfg.clone();
    cfg_capped.ctx_limit = Some(32);
    let too_long: Vec<u32> = (0..40).map(|i| (i % 16) as u32).collect();
    let res = crate::seam::generate_dense_backend(
        &sess.be,
        &crate::seam::cpu_upload_bind(&sess.be),
        &model.gguf,
        &cfg_capped,
        &ec,
        model.embd(),
        None,
        &too_long,
        4,
        |_| {},
        &mut sess.pool.slots[slot],
        sess.max_ctx,
        crate::seam::ForwardJob::default(),
    );
    sess.refresh_max_ctx(slot);
    let err = res.expect_err("prompt longer than reclamped window must return ContextOverflow");
    assert!(
        err.downcast_ref::<crate::ContextOverflow>().is_some(),
        "{err:#}"
    );
    assert_eq!(
        sess.max_ctx, 32,
        "session.max_ctx must refresh to the allocated slot's max_ctx even on error"
    );
}
