//! Single-pass prompt tokenization and pre-tokenized ID handoff tests for served chat routes.

use super::tests::{http_post, params_with, user_hi};
use super::*;
use infr_server::ChatGenerator;
use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
use std::sync::atomic::{AtomicUsize, Ordering};

struct IdsOnlyChat {
    text_calls: Arc<AtomicUsize>,
    seen_ids: Arc<std::sync::Mutex<Vec<Vec<u32>>>>,
    seen_constrained_ids: Arc<std::sync::Mutex<Vec<Vec<u32>>>>,
}

impl infr_llama::chat::ChatModel for IdsOnlyChat {
    fn render(&self, _: &[(&str, &str)]) -> anyhow::Result<String> {
        Ok(String::new())
    }

    fn generate(
        &mut self,
        _: &str,
        _: usize,
        _: Option<&infr_llama::sampling::RequestCtx>,
        _: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        self.text_calls.fetch_add(1, Ordering::Relaxed);
        anyhow::bail!("text generate must not be called for a prepared chat")
    }

    fn generate_constrained(
        &mut self,
        _: &str,
        _: usize,
        _: &mut infr_llama::grammar::Constraint,
        _: Option<&infr_llama::sampling::RequestCtx>,
        _: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        self.text_calls.fetch_add(1, Ordering::Relaxed);
        anyhow::bail!("text generate_constrained must not be called for a prepared chat")
    }

    fn generate_ids(
        &mut self,
        prompt_tokens: &[u32],
        _: usize,
        req: Option<&infr_llama::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Option<anyhow::Result<infr_llama::GenStats>> {
        self.seen_ids.lock().unwrap().push(prompt_tokens.to_vec());
        if let Some(r) = req {
            r.token_generated(2);
        }
        on_piece("ok");
        Some(Ok(infr_llama::GenStats {
            n_prompt: prompt_tokens.len(),
            n_gen: 1,
            natural_stop: true,
            ..Default::default()
        }))
    }

    fn generate_ids_constrained(
        &mut self,
        prompt_tokens: &[u32],
        _: usize,
        _constraint: &mut infr_llama::grammar::Constraint,
        req: Option<&infr_llama::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Option<anyhow::Result<infr_llama::GenStats>> {
        self.seen_constrained_ids
            .lock()
            .unwrap()
            .push(prompt_tokens.to_vec());
        if let Some(r) = req {
            r.token_generated(2);
        }
        on_piece("{\"ok\":true}");
        Some(Ok(infr_llama::GenStats {
            n_prompt: prompt_tokens.len(),
            n_gen: 1,
            natural_stop: true,
            ..Default::default()
        }))
    }

    fn max_prompt_tokens(&self) -> Option<usize> {
        Some(1024)
    }
}

fn bos_chat_gguf() -> (TempGguf, u32) {
    let mut bytes: Vec<String> = (0u8..=255)
        .map(|b| {
            let c = match b {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
                _ => char::from_u32(256 + u32::from(b)).expect("a char"),
            };
            c.to_string()
        })
        .collect();
    bytes.sort_unstable();
    bytes.dedup();
    let mut types = vec![1i32; bytes.len()];
    let mut tokens = bytes;
    for (t, ty) in [
        ("<bos>", 3),
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<think>", 4),
        ("</think>", 4),
    ] {
        tokens.push(t.to_string());
        types.push(ty);
    }
    let bos = tokens.iter().position(|t| t == "<bos>").expect("bos") as u32;
    let eos = tokens.iter().position(|t| t == "<|im_end|>").expect("eos") as u32;
    let template = "{{ bos_token }}{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + \
         m.content + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ \
         '<|im_start|>assistant\\n' }}{% if enable_thinking is defined and \
         enable_thinking is false %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif \
         %}{% endif %}";
    let gguf = TempGguf::write(
        "chat-ids-bos",
        &SyntheticModel {
            meta: vec![
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                ("tokenizer.ggml.tokens".into(), Meta::StrArr(tokens)),
                ("tokenizer.ggml.token_type".into(), Meta::I32Arr(types)),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(true)),
                ("tokenizer.ggml.bos_token_id".into(), Meta::U32(bos)),
                ("tokenizer.ggml.eos_token_id".into(), Meta::U32(eos)),
                ("tokenizer.chat_template".into(), Meta::Str(template.into())),
            ],
            tensors: Vec::new(),
        },
    );
    (gguf, bos)
}

/// Prepared chat requests through [`SeamGenerator`] (unconstrained and constrained, and across
/// `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`) tokenize the rendered prompt once
/// during preparation and pass those exact token ids straight to `ChatModel::generate_ids` /
/// `ChatModel::generate_ids_constrained`, never calling `generate(&str)` or
/// `generate_constrained(&str)`, while preserving exact BOS and prompt-token counts.
#[tokio::test(flavor = "multi_thread")]
async fn a_served_chat_tokenizes_its_prompt_once_and_passes_ids_to_the_model() {
    let (gguf, bos) = bos_chat_gguf();

    let cfg = Arc::new(Config::default());
    let renderer = infr_llama::chat::OaiRenderer::open(gguf.path(), cfg.clone()).expect("renderer");
    let msgs = user_hi();
    let expected_free_prompt = renderer.render(&msgs, None).expect("render free");
    let expected_free_ids = renderer.encode_ids(&expected_free_prompt).expect("encode");
    assert_eq!(expected_free_ids[0], bos, "BOS must appear once at index 0");
    assert_ne!(
        expected_free_ids.get(1).copied(),
        Some(bos),
        "BOS must not be duplicated"
    );
    let expected_json_prompt = renderer.render_no_think(&msgs, None).expect("render json");
    let expected_json_ids = renderer.encode_ids(&expected_json_prompt).expect("encode");
    assert_eq!(expected_json_ids[0], bos, "BOS must appear once for JSON");
    assert_ne!(expected_json_ids.get(1).copied(), Some(bos));

    let text_calls = Arc::new(AtomicUsize::new(0));
    let seen_ids = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_constrained_ids = Arc::new(std::sync::Mutex::new(Vec::new()));
    let generator = Arc::new(SeamGenerator::from_parts(
        Box::new(IdsOnlyChat {
            text_calls: text_calls.clone(),
            seen_ids: seen_ids.clone(),
            seen_constrained_ids: seen_constrained_ids.clone(),
        }),
        renderer,
        infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
        "cpu",
        1024,
    ));

    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));

    // 1. Unconstrained chat_prepared
    let free_params = params_with(None);
    let prepared_free = generator
        .prepare(&msgs, None, None, &free_params)
        .expect("prepare")
        .expect("prepared request");
    assert_eq!(prepared_free.prompt_tokens, expected_free_ids.len() as u32);
    let mut free_text = String::new();
    let free_outcome = generator
        .chat_prepared(
            prepared_free,
            &msgs,
            None,
            None,
            &free_params,
            &cancel,
            &mut |d| {
                if let infr_chat::Delta::Content(t) = d {
                    free_text.push_str(&t);
                }
            },
        )
        .expect("chat_prepared free");
    assert_eq!(free_text, "ok");
    assert_eq!(free_outcome.prompt_tokens, expected_free_ids.len() as u32);

    // 2. Constrained chat_prepared (response_format: json_object)
    let json_params = params_with(Some(infr_server::ResponseFormat::JsonObject));
    let prepared_json = generator
        .prepare(&msgs, None, None, &json_params)
        .expect("prepare json")
        .expect("prepared json request");
    assert_eq!(prepared_json.prompt_tokens, expected_json_ids.len() as u32);
    let mut json_text = String::new();
    let json_outcome = generator
        .chat_prepared(
            prepared_json,
            &msgs,
            None,
            None,
            &json_params,
            &cancel,
            &mut |d| {
                if let infr_chat::Delta::Content(t) = d {
                    json_text.push_str(&t);
                }
            },
        )
        .expect("chat_prepared json");
    assert_eq!(json_text, "{\"ok\":true}");
    assert_eq!(json_outcome.prompt_tokens, expected_json_ids.len() as u32);
    assert_eq!(
        *seen_constrained_ids.lock().unwrap(),
        vec![expected_json_ids]
    );

    // 3. HTTP round-trip across /v1/chat/completions, /v1/messages, and /v1/responses
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("free port");
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(infr_server::serve_listener(
        generator,
        "m".into(),
        listener,
        1,
        cfg,
    ));
    let (st1, raw1) = http_post(
        port,
        "/v1/chat/completions",
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert_eq!(st1, 200, "{raw1}");
    let v1: serde_json::Value = serde_json::from_str(&raw1).unwrap();
    assert_eq!(v1["usage"]["prompt_tokens"], expected_free_ids.len());

    let (st2, raw2) = http_post(
        port,
        "/v1/messages",
        r#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert_eq!(st2, 200, "{raw2}");
    let v2: serde_json::Value = serde_json::from_str(&raw2).unwrap();
    assert_eq!(v2["usage"]["input_tokens"], expected_free_ids.len());

    let (st3, raw3) = http_post(port, "/v1/responses", r#"{"model":"m","input":"hi"}"#).await;
    assert_eq!(st3, 200, "{raw3}");
    let v3: serde_json::Value = serde_json::from_str(&raw3).unwrap();
    assert_eq!(v3["usage"]["input_tokens"], expected_free_ids.len());
    server.abort();

    assert_eq!(text_calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        *seen_ids.lock().unwrap(),
        vec![
            expected_free_ids.clone(),
            expected_free_ids.clone(),
            expected_free_ids.clone(),
            expected_free_ids,
        ]
    );
}
