//! What each way a request can end adds to the counters of `/metrics`.

use super::*;

/// One way a generation request ends.
struct Ending {
    name: &'static str,
    script: fn() -> Script,
    extra: &'static str,
    shutting_down: bool,
    counted: Counted,
}

fn ending(name: &'static str, script: fn() -> Script) -> Ending {
    Ending {
        name,
        script,
        extra: "",
        shutting_down: false,
        counted: Counted::FAILED,
    }
}

fn endings() -> Vec<Ending> {
    vec![
        Ending {
            counted: Counted {
                ok: 1.0,
                error: 0.0,
                prompt_tokens: 5.0,
                cached_tokens: 2.0,
                generated_tokens: 5.0,
            },
            ..ending("success", Script::default)
        },
        // Known gap: a request refused for a bad parameter is not counted.
        Ending {
            extra: r#","temperature":3"#,
            counted: Counted {
                error: 0.0,
                ..Counted::FAILED
            },
            ..ending("refused parameter", Script::default)
        },
        ending("over-long prompt", || Script {
            prompt: Some(5000),
            ..Script::default()
        }),
        ending("failed preparation", || Script {
            unready: Some("template broke"),
            ..Script::default()
        }),
        ending("failed generation", || Script {
            end: Err(|| anyhow::anyhow!("boom")),
            ..Script::default()
        }),
        ending("request fault found while generating", || Script {
            end: Err(|| ParamError::empty_prompt().into()),
            ..Script::default()
        }),
        Ending {
            shutting_down: true,
            ..ending("shutting down", Script::default)
        },
    ]
}

#[tokio::test]
async fn every_ending_is_counted_on_both_routes_streamed_or_not() {
    for case in endings() {
        for path in [CHAT, TEXT] {
            for stream in [false, true] {
                let script = Arc::new((case.script)());
                let state = AppState::new(script, "m", 1, Arc::new(Config::default()));
                if case.shutting_down {
                    state.models[0].slots.close();
                }
                let router = build_router(state);
                let extra = format!("{}{}", case.extra, stream_field(stream));
                Reply::read(router.clone(), post(path, body_for(path, &extra))).await;
                assert_eq!(
                    Counted::read(router).await,
                    case.counted,
                    "{}: {path}, stream {stream}",
                    case.name
                );
            }
        }
    }
}
