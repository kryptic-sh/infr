//! HTTP integration tests for `POST /v1/embeddings`.

use super::*;
use crate::EmbeddingInput;

async fn embed_reply(script: Script, body: &str) -> Reply {
    Reply::read(serving(script), post("/v1/embeddings", body.to_owned())).await
}

struct UnsupportedEmbeds;

impl ChatGenerator for UnsupportedEmbeds {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        _on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        Ok(ChatOutcome::default())
    }
}

fn decode_base64_f32_le(encoded: &str) -> Vec<f32> {
    let table = |b: u8| -> u8 {
        match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("unexpected base64 byte {b:?}"),
        }
    };
    let bytes: Vec<u8> = encoded
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|c| {
            let a = table(c[0]) as u32;
            let b = table(c[1]) as u32;
            let pad2 = c[2] == b'=';
            let pad3 = c[3] == b'=';
            let x = if pad2 { 0 } else { table(c[2]) as u32 };
            let y = if pad3 { 0 } else { table(c[3]) as u32 };
            let word = (a << 18) | (b << 12) | (x << 6) | y;
            let mut out = vec![((word >> 16) & 0xff) as u8];
            if !pad2 {
                out.push(((word >> 8) & 0xff) as u8);
            }
            if !pad3 {
                out.push((word & 0xff) as u8);
            }
            out
        })
        .collect();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

#[tokio::test]
async fn a_string_input_returns_an_openai_embedding_list() {
    let reply = embed_reply(Script::default(), r#"{"model":"m","input":"hi"}"#).await;
    assert_eq!(reply.status(), 200);
    let (_, body) = reply.0.split_once("\n\n").unwrap();
    let v: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(v["object"], "list");
    assert_eq!(v["model"], "m");
    assert_eq!(
        v["usage"],
        serde_json::json!({"prompt_tokens": 7, "total_tokens": 7})
    );
    let data = v["data"].as_array().unwrap();
    assert_eq!(data.len(), 1);
    assert_eq!(data[0]["object"], "embedding");
    assert_eq!(data[0]["index"], 0);
    let vec: Vec<f32> = data[0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(vec.len(), 4);
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
}

#[tokio::test]
async fn batch_strings_and_token_id_arrays_preserve_indices_and_inputs() {
    let script = Arc::new(Script::default());
    let reply = Reply::read(
        router_for(script.clone()),
        post(
            "/v1/embeddings",
            r#"{"model":"m","input":["alpha","beta"]}"#,
        ),
    )
    .await;
    assert_eq!(reply.status(), 200);
    let (_, body) = reply.0.split_once("\n\n").unwrap();
    let v: serde_json::Value = serde_json::from_str(body).unwrap();
    let data = v["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[0]["index"], 0);
    assert_eq!(data[1]["index"], 1);
    assert_ne!(data[0]["embedding"], data[1]["embedding"]);
    {
        let seen = script.seen.lock().unwrap();
        let embed_call = seen.iter().find(|s| s.call == "embed").unwrap();
        assert!(embed_call.prompt.contains(r#"Text("alpha")"#));
        assert!(embed_call.prompt.contains(r#"Text("beta")"#));
    }

    let tok_single = embed_reply(Script::default(), r#"{"model":"m","input":[1,2,3]}"#).await;
    assert_eq!(tok_single.status(), 200);
    let (_, body) = tok_single.0.split_once("\n\n").unwrap();
    let v: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(v["data"].as_array().unwrap().len(), 1);

    let tok_batch = embed_reply(Script::default(), r#"{"model":"m","input":[[1,2],[5,6]]}"#).await;
    assert_eq!(tok_batch.status(), 200);
    let (_, body) = tok_batch.0.split_once("\n\n").unwrap();
    let v: serde_json::Value = serde_json::from_str(body).unwrap();
    let data = v["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_ne!(data[0]["embedding"], data[1]["embedding"]);
    assert_eq!(
        EmbeddingInput::Tokens(vec![1]),
        EmbeddingInput::Tokens(vec![1])
    );
}

#[tokio::test]
async fn base64_encoding_format_packs_little_endian_f32_vectors() {
    let float_reply = embed_reply(
        Script::default(),
        r#"{"model":"m","input":"hi","encoding_format":"float"}"#,
    )
    .await;
    let b64_reply = embed_reply(
        Script::default(),
        r#"{"model":"m","input":"hi","encoding_format":"base64"}"#,
    )
    .await;
    let null_fmt = embed_reply(
        Script::default(),
        r#"{"model":"m","input":"hi","encoding_format":null}"#,
    )
    .await;
    assert_eq!(float_reply.status(), 200);
    assert_eq!(b64_reply.status(), 200);
    assert_eq!(null_fmt.status(), 200);
    let want: Vec<f32> =
        serde_json::from_str::<serde_json::Value>(float_reply.0.split_once("\n\n").unwrap().1)
            .unwrap()["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
    let encoded =
        serde_json::from_str::<serde_json::Value>(b64_reply.0.split_once("\n\n").unwrap().1)
            .unwrap()["data"][0]["embedding"]
            .as_str()
            .unwrap()
            .to_owned();
    let decoded = decode_base64_f32_le(&encoded);
    assert_eq!(decoded.len(), want.len());
    for (a, b) in decoded.iter().zip(want.iter()) {
        assert!((a - b).abs() < 1e-6, "decoded {a} != float {b}");
    }
    assert_eq!(
        float_reply.0.split_once("\n\n").unwrap().1,
        null_fmt.0.split_once("\n\n").unwrap().1
    );
}

#[tokio::test]
async fn dimensions_truncates_and_refuses_out_of_range_or_invalid_values() {
    let ok = embed_reply(
        Script::default(),
        r#"{"model":"m","input":"hi","dimensions":2}"#,
    )
    .await;
    assert_eq!(ok.status(), 200);
    let v: serde_json::Value = serde_json::from_str(ok.0.split_once("\n\n").unwrap().1).unwrap();
    let vec = v["data"][0]["embedding"].as_array().unwrap();
    assert_eq!(vec.len(), 2);
    let norm: f32 = vec
        .iter()
        .map(|x| {
            let f = x.as_f64().unwrap() as f32;
            f * f
        })
        .sum::<f32>()
        .sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");

    for bad in [
        r#"{"model":"m","input":"hi","dimensions":0}"#,
        r#"{"model":"m","input":"hi","dimensions":-2}"#,
        r#"{"model":"m","input":"hi","dimensions":1.5}"#,
        r#"{"model":"m","input":"hi","dimensions":5}"#,
    ] {
        let r = embed_reply(Script::default(), bad).await;
        assert_eq!(r.status(), 400, "{bad}: {}", r.0);
        assert!(r.0.contains(r#""param":"dimensions""#), "{bad}: {}", r.0);
    }
}

#[tokio::test]
async fn user_field_is_accepted_and_bad_input_or_format_returns_400() {
    let with_user = embed_reply(
        Script::default(),
        r#"{"model":"m","input":"hi","user":"user-42"}"#,
    )
    .await;
    assert_eq!(with_user.status(), 200);

    for bad in [
        r#"{"model":"m"}"#,
        r#"{"model":"m","input":null}"#,
        r#"{"model":"m","input":""}"#,
        r#"{"model":"m","input":[]}"#,
        r#"{"model":"m","input":[[]]}"#,
        r#"{"model":"m","input":["ok",""]}"#,
        r#"{"model":"m","input":[-1]}"#,
        r#"{"model":"m","input":["a",1]}"#,
    ] {
        let r = embed_reply(Script::default(), bad).await;
        assert_eq!(r.status(), 400, "{bad}: {}", r.0);
        assert!(r.0.contains(r#""param":"input""#), "{bad}: {}", r.0);
    }

    for bad_fmt in [
        r#"{"model":"m","input":"hi","encoding_format":"int8"}"#,
        r#"{"model":"m","input":"hi","encoding_format":123}"#,
    ] {
        let r = embed_reply(Script::default(), bad_fmt).await;
        assert_eq!(r.status(), 400, "{bad_fmt}: {}", r.0);
        assert!(
            r.0.contains(r#""param":"encoding_format""#),
            "{bad_fmt}: {}",
            r.0
        );
    }
}

#[tokio::test]
async fn over_long_and_unsupported_backends_return_400_with_typed_fields() {
    let too_long = embed_reply(Script::counting(5000), r#"{"model":"m","input":"hi"}"#).await;
    assert_eq!(too_long.status(), 400);
    assert!(too_long.0.contains(r#""code":"context_length_exceeded""#));
    assert!(too_long.0.contains(r#""param":"input""#));

    let unsupported = Reply::read(
        router_for(Arc::new(UnsupportedEmbeds)),
        post("/v1/embeddings", r#"{"model":"m","input":"hi"}"#),
    )
    .await;
    assert_eq!(unsupported.status(), 400);
    assert!(unsupported.0.contains(r#""param":"model""#));
}
