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
            r#"{{"id":"{id}","state":"resident","pinned":true,"share_bytes":null,"charged_bytes":0,"last_used_secs_ago":null,"loads":0,"last_load_seconds":null,"last_error":null,"slots":{{"total":{total},"busy":0}},"stats":{{"requests":{{"running":0,"waiting":0,"ok":0,"error":0,"cancelled":0}},"tokens":{{"prompt":0,"cached_prompt":0,"generation":0}},"prefill_seconds":0.0,"decode_seconds":0.0}},"backend":"vulkan","device":"dev-{id}","ctx_per_slot":4096,"memory":{{"total_bytes":8589934592,"available_bytes":6442450944,"device_total_bytes":8589934592,"limit_bytes":null,"live":true,"unified":false}}}}"#
        )
    };
    assert_eq!(
        reply,
        format!(
            "200\ncontent-length: LEN\ncontent-type: application/json\n\n\
             {{\"version\":\"{}\",{marker}0,\"requests\":{{\"running\":0,\"waiting\":0}},\
             \"devices\":{{\"default\":{{\"suspect\":false,\"budget_bytes\":null,\
             \"charged_bytes\":0,\"leaked_bytes\":0}}}},\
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

#[tokio::test]
async fn multi_model_metrics_and_status_track_concurrent_and_sequential_requests() {
    use std::sync::Mutex;
    use std::sync::mpsc;

    let (release_alpha, hold_alpha) = mpsc::channel();
    let (paused_alpha, generating_alpha) = mpsc::channel();
    let alpha_script: Arc<dyn ChatGenerator> = Arc::new(Script {
        steps: &[Say("Alpha")],
        hold: Some(Mutex::new(hold_alpha)),
        paused: Some(paused_alpha),
        ..Script::default()
    });
    let beta_script: Arc<dyn ChatGenerator> = Arc::new(Script {
        steps: &[Say("Beta1"), Say("Beta2")],
        prompt: Some(11),
        ..Script::default()
    });

    // Alpha has 1 slot so a second concurrent request queues while the first holds the slot;
    // beta has 2 slots and remains responsive while alpha is blocked.
    let state = AppState::multi(
        vec![
            ("alpha".into(), alpha_script, 1),
            ("be\"ta".into(), beta_script, 2),
        ],
        Arc::new(Config::default()),
    );
    let router = build_router(state.clone());

    // Start one held request on alpha, wait until it enters generation, then queue a second.
    let alpha_body = r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}]}"#;
    let req_alpha_1 = tokio::spawn(Reply::read(router.clone(), post(CHAT, alpha_body)));
    until("alpha 1 never entered generation", || {
        generating_alpha.try_recv().is_ok()
    })
    .await;

    let slots_alpha = &state.manager.models()[0].slots;
    let handles = Arc::strong_count(slots_alpha) + 2;
    let req_alpha_2 = tokio::spawn(Reply::read(router.clone(), post(CHAT, alpha_body)));
    until("alpha 2 never queued for slot", || {
        Arc::strong_count(slots_alpha) == handles
    })
    .await;

    // While alpha has 1 running + 1 waiting, beta serves sequential requests on /v1/completions
    // and /v1/chat/completions/input_tokens, plus a refused parameter on /v1/messages.
    let beta_ok = Reply::read(
        router.clone(),
        post(TEXT, r#"{"model":"be\"ta","prompt":"Once"}"#),
    )
    .await;
    assert_eq!(beta_ok.status(), 200);

    let beta_count = Reply::read(
        router.clone(),
        post(
            "/v1/chat/completions/input_tokens",
            r#"{"model":"be\"ta","messages":[{"role":"user","content":"hi"}]}"#,
        ),
    )
    .await;
    assert_eq!(beta_count.status(), 200);

    let beta_err = Reply::read(
        router.clone(),
        post(
            "/v1/messages",
            r#"{"model":"be\"ta","max_tokens":8,"temperature":9,"messages":[{"role":"user","content":"hi"}]}"#,
        ),
    )
    .await;
    assert_eq!(beta_err.status(), 400);

    // Unparseable JSON body increments only the aggregate error counter.
    let bad_json = Reply::read(router.clone(), post(CHAT, "{not-json")).await;
    assert_eq!(bad_json.status(), 400);

    // Inspect /metrics and /status mid-flight while alpha has 1 running + 1 waiting.
    let mid_metrics = Reply::read(router.clone(), get_request("/metrics")).await.0;
    let metric_val = |body: &str, series: &str| -> f64 {
        body.lines()
            .find_map(|l| l.strip_prefix(series)?.strip_prefix(' '))
            .unwrap_or_else(|| panic!("missing `{series}` in:\n{body}"))
            .parse()
            .unwrap()
    };
    assert_eq!(metric_val(&mid_metrics, "infr_requests_running"), 1.0);
    assert_eq!(metric_val(&mid_metrics, "infr_requests_waiting"), 1.0);
    assert_eq!(
        metric_val(
            &mid_metrics,
            r#"infr_model_requests_running{model="alpha"}"#
        ),
        1.0
    );
    assert_eq!(
        metric_val(
            &mid_metrics,
            r#"infr_model_requests_waiting{model="alpha"}"#
        ),
        1.0
    );
    assert_eq!(
        metric_val(
            &mid_metrics,
            r#"infr_model_requests_running{model="be\"ta"}"#
        ),
        0.0
    );
    assert_eq!(
        metric_val(
            &mid_metrics,
            r#"infr_model_requests_waiting{model="be\"ta"}"#
        ),
        0.0
    );
    assert_eq!(
        metric_val(&mid_metrics, r#"infr_slots_busy{model="alpha"}"#),
        1.0
    );

    let mid_status_raw = Reply::read(router.clone(), get_request("/status")).await.0;
    let mid_status: serde_json::Value =
        serde_json::from_str(mid_status_raw.split_once("\n\n").unwrap().1).unwrap();
    assert_eq!(mid_status["requests"]["running"], 1);
    assert_eq!(mid_status["requests"]["waiting"], 1);
    assert_eq!(mid_status["models"][0]["stats"]["requests"]["running"], 1);
    assert_eq!(mid_status["models"][0]["stats"]["requests"]["waiting"], 1);
    assert_eq!(mid_status["models"][1]["stats"]["requests"]["running"], 0);
    assert_eq!(mid_status["models"][1]["stats"]["requests"]["ok"], 2);
    assert_eq!(mid_status["models"][1]["stats"]["requests"]["error"], 1);

    // Release the held alpha generation and wait for both alpha requests to finish.
    release_alpha.send(()).unwrap();
    assert_eq!(req_alpha_1.await.unwrap().status(), 200);
    assert_eq!(req_alpha_2.await.unwrap().status(), 200);

    // Unknown model name routes to default (alpha).
    let default_ok = Reply::read(
        router.clone(),
        post(
            CHAT,
            r#"{"model":"does-not-exist","messages":[{"role":"user","content":"hi"}]}"#,
        ),
    )
    .await;
    assert_eq!(default_ok.status(), 200);

    // Verify final per-model and aggregate counts on /metrics and /status.
    let end_metrics = Reply::read(router.clone(), get_request("/metrics")).await.0;
    assert_eq!(metric_val(&end_metrics, "infr_requests_running"), 0.0);
    assert_eq!(metric_val(&end_metrics, "infr_requests_waiting"), 0.0);
    assert_eq!(
        metric_val(&end_metrics, r#"infr_requests_total{result="ok"}"#),
        5.0
    );
    assert_eq!(
        metric_val(&end_metrics, r#"infr_requests_total{result="error"}"#),
        2.0
    );
    assert_eq!(metric_val(&end_metrics, "infr_prompt_tokens_total"), 20.0);
    assert_eq!(
        metric_val(&end_metrics, "infr_prompt_tokens_cached_total"),
        8.0
    );
    assert_eq!(
        metric_val(&end_metrics, "infr_generation_tokens_total"),
        20.0
    );

    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_requests_total{model="alpha",result="ok"}"#
        ),
        3.0
    );
    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_requests_total{model="alpha",result="error"}"#
        ),
        0.0
    );
    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_prompt_tokens_total{model="alpha"}"#
        ),
        15.0
    );
    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_prompt_tokens_cached_total{model="alpha"}"#
        ),
        6.0
    );
    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_generation_tokens_total{model="alpha"}"#
        ),
        15.0
    );
    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_request_duration_seconds_count{model="alpha"}"#
        ),
        3.0
    );

    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_requests_total{model="be\"ta",result="ok"}"#
        ),
        2.0
    );
    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_requests_total{model="be\"ta",result="error"}"#
        ),
        1.0
    );
    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_prompt_tokens_total{model="be\"ta"}"#
        ),
        5.0
    );
    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_prompt_tokens_cached_total{model="be\"ta"}"#
        ),
        2.0
    );
    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_generation_tokens_total{model="be\"ta"}"#
        ),
        5.0
    );
    assert_eq!(
        metric_val(
            &end_metrics,
            r#"infr_model_request_duration_seconds_count{model="be\"ta"}"#
        ),
        1.0
    );

    let end_status_raw = Reply::read(router, get_request("/status")).await.0;
    let end_status: serde_json::Value =
        serde_json::from_str(end_status_raw.split_once("\n\n").unwrap().1).unwrap();
    assert_eq!(end_status["models"][0]["stats"]["requests"]["ok"], 3);
    assert_eq!(end_status["models"][0]["stats"]["tokens"]["prompt"], 15);
    assert_eq!(end_status["models"][0]["stats"]["tokens"]["generation"], 15);
    assert_eq!(end_status["models"][1]["stats"]["requests"]["ok"], 2);
    assert_eq!(end_status["models"][1]["stats"]["requests"]["error"], 1);
    assert_eq!(end_status["models"][1]["stats"]["tokens"]["prompt"], 5);
    assert_eq!(end_status["models"][1]["stats"]["tokens"]["generation"], 5);
}
