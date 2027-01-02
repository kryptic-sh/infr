//! Serve-layer embedding preparation and execution tests (`prepare_embeddings_for_server`,
//! `run_embeddings`).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use infr_core::config::Config;
use infr_llama::l2_normalize;
use infr_llama::sampling::{RequestCtx, RequestSampling};
use infr_server::{ContextLengthExceeded, EmbeddingInput, GenParams, ParamError};
use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};

use super::embeddings::{prepare_embeddings_for_server, run_embeddings};
use super::generator::{GenBackend, SeamGenerator};
use super::prepare::{prepare_completion_for_server, prepare_for_server};
use super::reply::run_completion;

struct MockEmbedBackend {
    gguf: TempGguf,
    renderer: infr_llama::chat::OaiRenderer,
    watch: infr_llama::WeightWatch,
    supports: bool,
    generates: bool,
    dim: Option<usize>,
    vocab: usize,
    max_prompt: Option<usize>,
}

impl MockEmbedBackend {
    fn open(add_eos: bool, supports: bool, max_prompt: Option<usize>) -> Self {
        let vocab_tokens = vec![
            "<bos>".to_string(),
            "<eos>".to_string(),
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
        ];
        let vocab = vocab_tokens.len();
        let model = SyntheticModel {
            meta: vec![
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                ("tokenizer.ggml.tokens".into(), Meta::StrArr(vocab_tokens)),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                ("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)),
                ("tokenizer.ggml.eos_token_id".into(), Meta::U32(1)),
                ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
                ("tokenizer.ggml.add_eos_token".into(), Meta::Bool(add_eos)),
            ],
            tensors: Vec::new(),
        };
        let gguf = TempGguf::write("serve-embed-mock", &model);
        let renderer =
            infr_llama::chat::OaiRenderer::open(gguf.path(), Arc::new(Config::default()))
                .expect("renderer");
        let watch = infr_llama::WeightWatch::open_model(gguf.path()).expect("watch");
        Self {
            gguf,
            renderer,
            watch,
            supports,
            generates: true,
            dim: Some(4),
            vocab,
            max_prompt,
        }
    }
}

impl GenBackend for MockEmbedBackend {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        &self.renderer
    }

    fn weights(&self) -> &infr_llama::WeightWatch {
        &self.watch
    }

    fn request_ctx(&self, sampling: RequestSampling) -> RequestCtx {
        RequestCtx::new(sampling)
    }

    fn can_constrain(&self) -> bool {
        false
    }

    fn max_prompt_tokens(&self) -> Option<usize> {
        self.max_prompt
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn generates(&self) -> bool {
        self.generates
    }

    fn supports_embeddings(&self) -> bool {
        self.supports
    }

    fn embedding_dim(&self) -> Option<usize> {
        self.dim
    }

    fn embed_ids_with_stats(
        &self,
        tokens: &[u32],
        _req: &RequestCtx,
    ) -> anyhow::Result<(Vec<f32>, usize)> {
        let _ = &self.gguf;
        let mut v = vec![tokens.len() as f32, 2.0, 3.0, 4.0];
        l2_normalize(&mut v);
        Ok((v, usize::from(tokens.len() > 1)))
    }

    fn generate(
        &self,
        _prompt: &str,
        _max_new: usize,
        _constraint: Option<&mut infr_llama::grammar::Constraint>,
        _req: &RequestCtx,
        _on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        unreachable!()
    }
}

#[test]
fn prepare_embeddings_tokenizes_batches_and_checks_per_sequence_window() {
    // `max_prompt = 4`: each sequence fits (`3` + `3` tokens), even though total sum `6 > 4`.
    let be = MockEmbedBackend::open(true, true, Some(4));
    let inputs = vec![
        EmbeddingInput::Text("ab".into()),
        EmbeddingInput::Tokens(vec![2, 3, 4]),
    ];
    let prepared = prepare_embeddings_for_server(&be, &inputs, Some(2)).expect("prepared");
    assert_eq!(prepared.prompt_tokens, 6);
    assert_eq!(prepared.context_length, None);

    let cancel = AtomicBool::new(false);
    let outcome = run_embeddings(
        &be,
        prepared.into_state(),
        &inputs,
        Some(2),
        &GenParams::default(),
        &Arc::new(cancel),
    )
    .expect("run");
    assert_eq!(outcome.vectors.len(), 2);
    assert_eq!(outcome.vectors[0].vector.len(), 2);
    assert_eq!(outcome.vectors[1].vector.len(), 2);
    assert_eq!(outcome.cached_tokens, 2);

    // A single sequence longer than `max_prompt = 4` is refused as ContextLengthExceeded.
    let err =
        prepare_embeddings_for_server(&be, &[EmbeddingInput::Tokens(vec![1, 2, 3, 4, 2])], None)
            .expect_err("sequence exceeding max_prompt must fail");
    assert!(
        err.downcast_ref::<ContextLengthExceeded>().is_some(),
        "{err}"
    );
}

#[test]
fn prepare_embeddings_refuses_out_of_vocab_tokens_and_unsupported_backends() {
    let be = MockEmbedBackend::open(false, true, Some(16));
    let bad_tok = prepare_embeddings_for_server(&be, &[EmbeddingInput::Tokens(vec![99])], None)
        .expect_err("out-of-vocab token must fail");
    assert_eq!(bad_tok.downcast_ref::<ParamError>().unwrap().param, "input");

    let bad_dim = prepare_embeddings_for_server(&be, &[EmbeddingInput::Tokens(vec![2])], Some(5))
        .expect_err("dimension > n_embd must fail");
    assert_eq!(
        bad_dim.downcast_ref::<ParamError>().unwrap().param,
        "dimensions"
    );

    let no_embed = MockEmbedBackend::open(false, false, Some(16));
    let unsupported =
        prepare_embeddings_for_server(&no_embed, &[EmbeddingInput::Tokens(vec![2])], None)
            .expect_err("unsupported backend must fail");
    assert_eq!(
        unsupported.downcast_ref::<ParamError>().unwrap().param,
        "model"
    );
}

/// Every generating route's preparation refuses an embedding-only model as the request's fault.
#[test]
fn chat_and_completion_on_an_embedding_only_model_name_the_model() {
    let mut be = MockEmbedBackend::open(false, true, None);
    be.generates = false;
    let messages = [infr_chat::ChatMessage {
        role: "user".into(),
        content: "a".into(),
        ..Default::default()
    }];
    let chat = prepare_for_server(&be, &messages, None, None, &GenParams::default())
        .expect_err("chat must be refused");
    let completion =
        prepare_completion_for_server(&be, "a").expect_err("completion must be refused");
    let cancel = Arc::new(AtomicBool::new(false));
    let unprepared = run_completion(&be, "a", &GenParams::default(), &cancel, &mut |_| {}, None)
        .expect_err("an unprepared completion must be refused");
    for err in [chat, completion, unprepared] {
        let p = err.downcast_ref::<ParamError>().expect("a 400");
        assert_eq!(p.param, "model");
        assert!(p.message.contains("/v1/embeddings"), "{}", p.message);
    }
}

/// A generator over a real embedding-only file takes from its config that it cannot generate.
#[test]
fn a_loaded_embedding_only_model_is_refused_chat_and_completion() {
    let tmp = crate::embed_fixture::llama_embed_gguf("serve-embed-real");
    let mut cfg = Config::default();
    cfg.device.dev = Some("cpu".into());
    let cfg = Arc::new(cfg);
    let model = infr_llama::SeamModel::load_with(tmp.path(), None, cfg.clone()).expect("load");
    let generator = SeamGenerator::new(
        tmp.path(),
        None,
        Box::new(infr_llama::chat::CpuDenseChat::new(model)),
        "cpu",
        cfg,
    )
    .expect("generator");
    let messages = [infr_chat::ChatMessage {
        role: "user".into(),
        content: "a".into(),
        ..Default::default()
    }];
    let chat = prepare_for_server(&generator, &messages, None, None, &GenParams::default())
        .expect_err("chat must be refused");
    let completion =
        prepare_completion_for_server(&generator, "a").expect_err("completion must be refused");
    for err in [chat, completion] {
        assert_eq!(
            err.downcast_ref::<ParamError>().expect("a 400").param,
            "model"
        );
    }
}
