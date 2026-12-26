//! `/v1/models`, `/health`, `/status` and `/metrics`.

use super::*;
use crate::tests::EchoGen;

fn two_models() -> AppState {
    let a: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
    let b: Arc<dyn ChatGenerator> = Arc::new(EchoGen("beta"));
    AppState::multi(
        vec![("alpha".into(), a, 2), ("beta".into(), b, 1)],
        Arc::new(Config::default()),
    )
}

/// A `created` no request's time can be mistaken for.
const CREATED: i64 = 1_700_000_000;

fn hosting(models: Vec<(String, Arc<dyn ChatGenerator>, usize)>) -> Router {
    let mut state = AppState::multi(models, Arc::new(Config::default()));
    state.created = CREATED;
    build_router(state)
}

fn echo(name: &'static str, slots: usize) -> (String, Arc<dyn ChatGenerator>, usize) {
    (name.into(), Arc::new(EchoGen(name)), slots)
}

async fn get_reply(router: &Router, path: &str) -> Reply {
    Reply::read(router.clone(), get_request(path)).await
}

fn model_card(id: &str, rest: &str) -> String {
    format!(r#"{{"id":"{id}","object":"model","owned_by":"local","created":{CREATED}{rest}}}"#)
}

/// A model with a known context, under an id with a slash and a colon.
fn sized() -> Router {
    let script: Arc<dyn ChatGenerator> = Arc::new(Script {
        context_length: Some(4095),
        ..Script::default()
    });
    hosting(vec![("org/repo:Q4_K_M".into(), script, 1)])
}

#[tokio::test]
async fn the_model_list_names_each_hosted_model() {
    let router = hosting(vec![echo("alpha", 2), echo("beta", 1)]);
    get_reply(&router, "/v1/models").await.is_json(
        200,
        &format!(
            r#"{{"object":"list","data":[{},{}]}}"#,
            model_card("alpha", ""),
            model_card("beta", "")
        ),
    );
}

#[tokio::test]
async fn a_model_card_reports_the_tokens_one_request_may_use() {
    let want = model_card("org/repo:Q4_K_M", r#","context_length":4095"#);
    get_reply(&sized(), "/v1/models")
        .await
        .is_json(200, &format!(r#"{{"object":"list","data":[{want}]}}"#));
}

#[tokio::test]
async fn a_model_is_fetched_by_an_id_with_a_slash_and_a_colon() {
    let want = model_card("org/repo:Q4_K_M", r#","context_length":4095"#);
    for path in [
        "/v1/models/org/repo:Q4_K_M",
        "/v1/models/org%2Frepo%3AQ4_K_M",
    ] {
        get_reply(&sized(), path).await.is_json(200, &want);
    }
}

#[tokio::test]
async fn an_unknown_model_is_a_404_in_openais_shape() {
    for (path, id) in [
        ("/v1/models/org/repo", "org/repo"),
        ("/v1/models/nothing", "nothing"),
        ("/v1/models/%FF", ""),
    ] {
        let message = format!("The model `{id}` does not exist");
        get_reply(&sized(), path).await.is_json(
            404,
            &invalid(&message, r#""model""#, r#""model_not_found""#),
        );
    }
}

#[test]
fn a_card_was_created_when_the_server_started() {
    let before = unix_ts();
    let state = two_models();
    assert!((before..=unix_ts()).contains(&state.created));
}

#[tokio::test]
async fn health_answers_200_with_no_body() {
    let reply = Reply::read(build_router(two_models()), get_request("/health")).await;
    assert_eq!(reply.0, "200\ncontent-length: 0\n\n");
}

/// The uptime is the one value that differs between runs.
#[tokio::test]
async fn status_reports_each_model_with_its_device_and_slots() {
    let reply = Reply::read(build_router(two_models()), get_request("/status"))
        .await
        .0;
    let marker = r#""uptime_seconds":"#;
    let uptime = values_after(&reply, marker, |c| {
        c.is_ascii_digit() || matches!(c, '.' | 'e' | '-')
    })[0];
    assert!(uptime.parse::<f64>().unwrap() >= 0.0);
    let reply = reply.replace(&format!("{marker}{uptime}"), &format!("{marker}0"));
    let model = |id: &str, total: usize| {
        format!(
            r#"{{"id":"{id}","slots":{{"total":{total},"busy":0}},"backend":"vulkan","device":"dev-{id}","ctx_per_slot":4096,"memory":{{"total_bytes":8589934592,"available_bytes":6442450944,"device_total_bytes":8589934592,"limit_bytes":null,"live":true,"unified":false}}}}"#
        )
    };
    assert_eq!(
        reply,
        format!(
            "200\ncontent-length: LEN\ncontent-type: application/json\n\n\
             {{\"version\":\"{}\",{marker}0,\"requests\":{{\"running\":0,\"waiting\":0}},\
             \"models\":[{},{}]}}",
            env!("CARGO_PKG_VERSION"),
            model("alpha", 2),
            model("beta", 1),
        )
    );
}

/// The counters and histograms have their own tests; a scraper relies on the headers.
#[tokio::test]
async fn metrics_are_served_as_the_text_exposition_format() {
    let reply = Reply::read(build_router(two_models()), get_request("/metrics"))
        .await
        .0;
    let head = reply.split_once("\n\n").unwrap().0;
    assert_eq!(
        head,
        "200\ncontent-length: LEN\ncontent-type: text/plain; version=0.0.4; charset=utf-8"
    );
}
