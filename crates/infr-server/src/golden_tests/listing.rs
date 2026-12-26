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

/// Known gap: the cards lack `created`.
#[tokio::test]
async fn the_model_list_names_each_hosted_model() {
    Reply::read(build_router(two_models()), get_request("/v1/models"))
        .await
        .is_json(
            200,
            r#"{"object":"list","data":[{"id":"alpha","object":"model","owned_by":"local"},{"id":"beta","object":"model","owned_by":"local"}]}"#,
        );
}

/// Known gap: `GET /v1/models/{id}` is an unknown route.
#[tokio::test]
async fn a_single_model_has_no_route_of_its_own() {
    let one = Reply::read(build_router(two_models()), get_request("/v1/models/alpha")).await;
    assert_eq!(one.0, "404\n\n", "the router's fallback sets no header");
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
