//! What each way a request can end adds to the counters of `/metrics`, on every route that
//! generates, streamed or not. A `POST` route added to the router joins [`ROUTES`] or fails here.

use super::*;
use crate::routes_tests::post_routes;
use std::sync::{Mutex, mpsc};
use tokio::sync::Semaphore;

/// A route that generates, and its plain request for `model` with `extra` fields.
struct Route {
    path: &'static str,
    body: fn(&str, &str) -> String,
    /// A body extra rejected before generation (bad parameter type or value).
    bad_body: &'static str,
    /// A parameter rejected by the route's field validator, and the name it reports.
    bad_param: (&'static str, &'static str),
    /// Whether this route generates reply tokens (false for embeddings).
    generates: bool,
    /// Whether it takes `stream: true`.
    streams: bool,
    /// Whether its stream opens before the request has a slot, so that the wait for one ends in
    /// an event and not in a status.
    opens_early: bool,
    /// What a stream holds once its reply is finished.
    finished: &'static str,
    /// Its words for an over-long prompt and for a failure of the server's own.
    too_long: &'static str,
    internal: &'static str,
    /// What a reply cut by the deadline holds.
    cut: &'static str,
}

const ROUTES: &[Route] = &[
    Route {
        path: CHAT,
        body: |model, extra| {
            format!(r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#)
        },
        bad_body: r#","max_tokens":-5"#,
        bad_param: (r#","temperature":3"#, "temperature"),
        generates: true,
        streams: true,
        opens_early: false,
        finished: r#""finish_reason":"stop""#,
        too_long: "context_length_exceeded",
        internal: "server_error",
        cut: r#""finish_reason":"length""#,
    },
    Route {
        path: TEXT,
        body: |model, extra| format!(r#"{{"model":"{model}","prompt":"Once"{extra}}}"#),
        bad_body: r#","max_tokens":-5"#,
        bad_param: (r#","temperature":3"#, "temperature"),
        generates: true,
        streams: true,
        opens_early: false,
        finished: r#""finish_reason":"stop""#,
        too_long: "context_length_exceeded",
        internal: "server_error",
        cut: r#""finish_reason":"length""#,
    },
    Route {
        path: "/v1/messages",
        body: |model, extra| {
            format!(
                r#"{{"model":"{model}","max_tokens":16,"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#
            )
        },
        bad_body: r#","max_tokens":-5"#,
        bad_param: (r#","temperature":3"#, "temperature"),
        generates: true,
        streams: true,
        opens_early: true,
        finished: r#""type":"message_stop""#,
        too_long: "prompt is too long",
        internal: "api_error",
        cut: r#""stop_reason":"max_tokens""#,
    },
    Route {
        path: "/v1/responses",
        body: |model, extra| format!(r#"{{"model":"{model}","input":"hi"{extra}}}"#),
        bad_body: r#","max_output_tokens":-5"#,
        bad_param: (r#","temperature":3"#, "temperature"),
        generates: true,
        streams: true,
        opens_early: true,
        finished: r#""type":"response.completed""#,
        too_long: "context_length_exceeded",
        internal: "server_error",
        cut: r#""status":"incomplete""#,
    },
    Route {
        path: "/v1/embeddings",
        body: |model, extra| format!(r#"{{"model":"{model}","input":"hi"{extra}}}"#),
        bad_body: r#","dimensions":-5"#,
        bad_param: (r#","encoding_format":"bad""#, "encoding_format"),
        generates: false,
        streams: false,
        opens_early: false,
        finished: "",
        too_long: "context_length_exceeded",
        internal: "server_error",
        cut: "",
    },
];

/// Where a request waits before it generates.
#[derive(Clone, Copy)]
enum Queue {
    Prepare,
    Slot,
}

impl Queue {
    fn of(self, state: &AppState) -> Arc<Semaphore> {
        match self {
            Self::Prepare => state.manager.models()[0].prepares.clone(),
            Self::Slot => state.manager.models()[0].slots.clone(),
        }
    }
}

/// One way a generation request ends.
#[derive(Clone, Copy)]
enum Way {
    /// The client stays for a reply holding `says`. `use_bad_body` appends `route.bad_body`;
    /// `use_bad_param` appends `route.bad_param`.
    Replied {
        script: fn() -> Script,
        model: &'static str,
        extra: &'static str,
        use_bad_body: bool,
        use_bad_param: bool,
        says: &'static str,
    },
    /// The server hosts the model without a generator.
    NoEngine,
    ShuttingDown,
    TimesOut(Queue),
    /// The deadline passes while the reply is generated.
    CutByDeadline,
    LeavesQueued(Queue),
    LeavesPreparing,
    /// The client leaves while the script generates, before or after its first piece.
    LeavesGenerating(fn() -> Script),
    /// The client reads the finishing frame of a stream, or a whole reply, and leaves.
    LeavesAfterReply,
}

struct Ending {
    name: &'static str,
    way: Way,
    /// What is counted for a whole reply, and for a streamed one.
    counted: [Counted; 2],
    /// The one route this can happen on; `None` for every route.
    only: Option<&'static str>,
    /// Only run on routes that generate reply tokens.
    generating_only: bool,
}

fn replied(name: &'static str, script: fn() -> Script, says: &'static str) -> Ending {
    Ending {
        name,
        way: Way::Replied {
            script,
            model: "m",
            extra: "",
            use_bad_body: false,
            use_bad_param: false,
            says,
        },
        counted: [Counted::FAILED; 2],
        only: None,
        generating_only: false,
    }
}

fn refused(name: &'static str) -> Ending {
    Ending {
        name,
        way: Way::Replied {
            script: Script::default,
            model: "m",
            extra: "",
            use_bad_body: false,
            use_bad_param: true,
            says: "",
        },
        counted: [Counted::FAILED; 2],
        only: None,
        generating_only: false,
    }
}

fn counted(name: &'static str, way: Way, counted: [Counted; 2]) -> Ending {
    Ending {
        name,
        way,
        counted,
        only: None,
        generating_only: false,
    }
}

fn endings() -> Vec<Ending> {
    let answered = |name, model| {
        let way = Way::Replied {
            script: Script::default,
            model,
            extra: "",
            use_bad_body: false,
            use_bad_param: false,
            says: "Hello",
        };
        counted(name, way, [Counted::OK; 2])
    };
    vec![
        answered("answered", "m"),
        answered("unknown model", "nope"),
        refused("refused parameter"),
        Ending {
            name: "refused body",
            way: Way::Replied {
                script: Script::default,
                model: "m",
                extra: "",
                use_bad_body: true,
                use_bad_param: false,
                says: "invalid_request_error",
            },
            counted: [Counted::FAILED; 2],
            only: None,
            generating_only: false,
        },
        replied(
            "over-long prompt",
            || Script {
                prompt: Some(5000),
                ..Script::default()
            },
            "context_length_exceeded",
        ),
        replied(
            "failed preparation",
            || Script {
                unready: Some("template broke"),
                ..Script::default()
            },
            "server_error",
        ),
        replied(
            "panic in preparation",
            || Script {
                panics_preparing: Some("scripted panic"),
                ..Script::default()
            },
            "server_error",
        ),
        replied(
            "failed generation",
            || Script {
                end: Err(|| anyhow::anyhow!("boom")),
                ..Script::default()
            },
            "server_error",
        ),
        replied(
            "request fault found while generating",
            || Script {
                end: Err(|| ParamError::empty_prompt().into()),
                ..Script::default()
            },
            "prompt is empty",
        ),
        replied(
            "panic in generation",
            || Script {
                end: Err(|| panic!("scripted panic")),
                ..Script::default()
            },
            "server_error",
        ),
        Ending {
            only: Some(TEXT),
            ..replied(
                "zero-token prompt",
                || Script {
                    prompt: Some(0),
                    ..Script::default()
                },
                "prompt is empty",
            )
        },
        Ending {
            counted: [Counted::OK; 2],
            only: Some(CHAT),
            ..replied(
                "tool-call reply",
                || Script::playing(&[Call("weather", "{}")]),
                "tool_calls",
            )
        },
        counted("no engine", Way::NoEngine, [Counted::FAILED; 2]),
        Ending {
            generating_only: true,
            ..counted("cut by the deadline", Way::CutByDeadline, [Counted::OK; 2])
        },
        counted("shutting down", Way::ShuttingDown, [Counted::FAILED; 2]),
        counted(
            "times out waiting to prepare",
            Way::TimesOut(Queue::Prepare),
            [Counted::FAILED; 2],
        ),
        counted(
            "times out waiting for a slot",
            Way::TimesOut(Queue::Slot),
            [Counted::FAILED; 2],
        ),
        counted(
            "client gone waiting to prepare",
            Way::LeavesQueued(Queue::Prepare),
            [Counted::CANCELLED; 2],
        ),
        counted(
            "client gone waiting for a slot",
            Way::LeavesQueued(Queue::Slot),
            [Counted::CANCELLED; 2],
        ),
        counted(
            "client gone while preparing",
            Way::LeavesPreparing,
            [Counted::CANCELLED; 2],
        ),
        counted(
            "client gone while generating",
            Way::LeavesGenerating(Script::default),
            [Counted::CANCELLED; 2],
        ),
        // A backend cancelled before its first piece may fail or end.
        counted(
            "client gone during prefill",
            Way::LeavesGenerating(|| Script {
                steps: &[],
                end: Err(|| anyhow::anyhow!("aborted")),
                ..Script::default()
            }),
            [Counted::CANCELLED; 2],
        ),
        Ending {
            only: Some(CHAT),
            ..counted(
                "client gone during a forced tool call",
                Way::LeavesGenerating(|| Script {
                    steps: &[],
                    end: Ok(Finish::Length),
                    ..Script::default()
                }),
                [Counted::CANCELLED; 2],
            )
        },
        counted(
            "client gone after the reply",
            Way::LeavesAfterReply,
            [Counted::OK; 2],
        ),
    ]
}

/// End one request of `route` the `way` given, and return what the server then holds.
async fn end(route: &Route, way: Way, stream: bool) -> (AppState, Router) {
    let mut cfg = Config::default();
    if let Way::TimesOut(_) | Way::CutByDeadline = way {
        cfg.serve.request_timeout_secs = 2;
    }
    let (paused, generating) = mpsc::channel();
    let (preparing, prepares) = mpsc::channel();
    let (release, held_preparing) = mpsc::channel();
    let script = match way {
        Way::Replied { script, .. } => script(),
        Way::CutByDeadline => Script {
            until_cancelled: true,
            ..Script::default()
        },
        Way::LeavesPreparing => Script {
            hold_preparing: Some((preparing, Mutex::new(held_preparing))),
            ..Script::default()
        },
        Way::LeavesGenerating(script) => Script {
            until_cancelled: true,
            paused: Some(paused),
            ..script()
        },
        _ => Script::default(),
    };
    let state = match way {
        Way::NoEngine => AppState::headless("m", Arc::new(cfg)),
        _ => AppState::new(Arc::new(script), "m", 1, Arc::new(cfg)),
    };
    let router = build_router(state.clone());
    let (model, extra) = match way {
        Way::Replied {
            model,
            extra: _,
            use_bad_body: true,
            ..
        } => (model, route.bad_body),
        Way::Replied {
            model,
            extra: _,
            use_bad_param: true,
            ..
        } => (model, route.bad_param.0),
        Way::Replied { model, extra, .. } => (model, extra),
        _ => ("m", ""),
    };
    let extra = format!("{extra}{}", stream_field(stream));
    let request = post(route.path, (route.body)(model, &extra));
    match way {
        Way::Replied {
            says,
            use_bad_param,
            ..
        } => {
            let says = if use_bad_param {
                route.bad_param.1
            } else {
                match says {
                    "context_length_exceeded" => route.too_long,
                    "server_error" => route.internal,
                    "Hello" if !route.generates => r#""object":"embedding""#,
                    says => says,
                }
            };
            let reply = Reply::read(router.clone(), request).await.0;
            assert!(reply.contains(says), "{says:?} in {reply}");
        }
        Way::NoEngine => {
            let reply = Reply::read(router.clone(), request).await.0;
            assert!(reply.contains(route.internal), "{reply}");
        }
        Way::CutByDeadline => {
            let reply = Reply::read(router.clone(), request).await.0;
            assert!(reply.contains(route.cut), "{reply}");
        }
        Way::ShuttingDown => {
            state.manager.models()[0].slots.close();
            let want = if stream && route.opens_early {
                200
            } else {
                503
            };
            assert_eq!(Reply::read(router.clone(), request).await.status(), want);
        }
        Way::TimesOut(queue) => {
            let _held = queue.of(&state).acquire_owned().await.unwrap();
            let opened = stream && route.opens_early && matches!(queue, Queue::Slot);
            let reply = Reply::read(router.clone(), request).await;
            assert_eq!(
                reply.status(),
                if opened { 200 } else { 504 },
                "{}",
                reply.0
            );
        }
        Way::LeavesQueued(queue) => {
            let semaphore = queue.of(&state);
            let held = semaphore.clone().acquire_owned().await.unwrap();
            // A request that waits holds two handles on its queue: its routed entry's, and
            // that of the pending `acquire_owned`.
            let handles = Arc::strong_count(&semaphore) + 2;
            let client = tokio::spawn(router.clone().oneshot(request));
            until("never queued", || Arc::strong_count(&semaphore) == handles).await;
            if stream && route.opens_early && matches!(queue, Queue::Slot) {
                // The reply has started: what the client leaves is its body.
                drop(client.await.unwrap().unwrap());
                until("never left", || {
                    Arc::strong_count(&semaphore) == handles - 2
                })
                .await;
            } else {
                assert!(!client.is_finished(), "still waiting");
                client.abort();
                assert!(client.await.unwrap_err().is_cancelled());
            }
            drop(held);
        }
        Way::LeavesPreparing => {
            let client = tokio::spawn(router.clone().oneshot(request));
            until("never prepared", || prepares.try_recv().is_ok()).await;
            client.abort();
            assert!(client.await.unwrap_err().is_cancelled());
            release.send(()).unwrap();
            // The permit is returned when the abandoned preparation ends.
            let permits = &state.manager.models()[0].prepares;
            until("never finished", || permits.available_permits() == 1).await;
        }
        Way::LeavesGenerating(_) => {
            let client = tokio::spawn(router.clone().oneshot(request));
            until("never generated", || generating.try_recv().is_ok()).await;
            if stream {
                drop(client.await.unwrap().unwrap());
            } else {
                client.abort();
                assert!(client.await.unwrap_err().is_cancelled());
            }
            // The slot is freed after whatever the generation counts.
            let slots = &state.manager.models()[0].slots;
            until("never cancelled", || slots.available_permits() == 1).await;
        }
        Way::LeavesAfterReply if stream => {
            let response = router.clone().oneshot(request).await.unwrap();
            let mut body = response.into_body();
            let mut text = String::new();
            while !text.contains(route.finished) {
                let frame = tokio::time::timeout(LEFT_MAX, body.frame()).await;
                let data = frame.expect("no finish").unwrap().unwrap();
                text.push_str(std::str::from_utf8(data.data_ref().unwrap()).unwrap());
            }
            drop(body);
            let slots = &state.manager.models()[0].slots;
            until("never finished", || slots.available_permits() == 1).await;
        }
        Way::LeavesAfterReply => {
            assert_eq!(Reply::read(router.clone(), request).await.status(), 200);
        }
    }
    (state, router)
}

#[tokio::test]
async fn every_ending_is_counted_on_every_route_streamed_or_not() {
    let cases = endings().into_iter().flat_map(|ending| {
        let routes = ROUTES
            .iter()
            .filter(move |r| ending.only.is_none_or(|path| path == r.path))
            .filter(move |r| !ending.generating_only || r.generates);
        routes.flat_map(move |route| {
            let Ending {
                name, way, counted, ..
            } = ending;
            [(false, counted[0]), (true, counted[1])]
                .into_iter()
                .filter(|&(stream, _)| route.streams || !stream)
                .map(move |(stream, want)| {
                    let want = if !route.generates && want == Counted::OK {
                        Counted {
                            generated_tokens: 0.0,
                            ..want
                        }
                    } else {
                        want
                    };
                    (name, way, route, stream, want)
                })
        })
    });
    let checks = cases.map(|(name, way, route, stream, want)| async move {
        let case = format!("{name}: {}, stream {stream}", route.path);
        let (state, router) = end(route, way, stream).await;
        assert_eq!(Counted::read(router).await, want, "{case}");
        // The periodic line counts what `/metrics` does.
        let window = state.stats.drain(Duration::from_secs(1));
        assert_eq!(
            (window.completed, window.failed, window.cancelled),
            (
                (want.ok + want.error + want.cancelled) as u64,
                want.error as u64,
                want.cancelled as u64
            ),
            "{case}"
        );
    });
    futures_util::future::join_all(checks).await;
}

#[test]
fn every_route_that_generates_has_a_row_here() {
    let rows = ROUTES.iter().map(|r| r.path).collect();
    let mut generating = post_routes();
    // They only count: each route family tests its counting.
    generating.remove("/v1/messages/count_tokens");
    generating.remove("/v1/responses/input_tokens");
    generating.remove("/v1/chat/completions/input_tokens");
    assert_eq!(generating, rows);
}
