//! Unit tests for [`crate::manager`]: lifecycle state snapshots, pin policy, lock-free engine
//! access across `.await`, and replica-group routing.

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use http_body_util::BodyExt;
use tower::ServiceExt;

use super::{
    LoadedModel, ManagedModel, ModelManager, ModelPolicy, ModelState, ModelStateSnapshot,
    ParkReason, WaitModelError,
};
use crate::{AppState, ChatGenerator, Config, build_router, tests::EchoGen};

struct PoisonableTestGen {
    device: &'static str,
    poisoned: Arc<AtomicBool>,
}

impl ChatGenerator for PoisonableTestGen {
    fn status(&self) -> crate::GeneratorStatus {
        crate::GeneratorStatus {
            backend: "vulkan",
            device: Some(self.device.to_string()),
            ctx_per_slot: Some(4096),
            memory: None,
        }
    }

    fn poisoned(&self) -> bool {
        self.poisoned.load(Ordering::SeqCst)
    }

    fn vocab_size(&self) -> usize {
        32
    }

    fn chat(
        &self,
        _messages: &[crate::ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&crate::ToolChoice>,
        _params: &crate::GenParams,
        _cancel: &Arc<AtomicBool>,
        _on_delta: &mut dyn FnMut(crate::Delta),
    ) -> anyhow::Result<crate::ChatOutcome> {
        Ok(crate::ChatOutcome::default())
    }
}

#[test]
fn loaded_model_starts_resident_and_pinned() {
    let generator: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
    let model = ManagedModel::resident("alpha", generator, 3);

    assert_eq!(model.id(), "alpha");
    assert!(model.is_pinned());
    assert_eq!(model.slot_capacity(), 3);
    assert_eq!(model.busy(), 0);
    assert!(!model.working());
    assert!(!model.is_poisoned());
    assert_eq!(
        model.lifecycle_state(),
        ModelStateSnapshot {
            state: ModelState::Resident,
            pinned: true,
            has_engine: true,
        }
    );
    let engine = model
        .resident_engine()
        .expect("resident model must expose its engine");
    assert_eq!(engine.status().device.as_deref(), Some("dev-alpha"));
}

#[test]
fn headless_model_starts_parked_and_pinned_without_engine() {
    let manager = ModelManager::headless("headless-m");
    assert_eq!(manager.models().len(), 1);
    assert_eq!(manager.groups().len(), 1);

    let model = &manager.models()[0];
    assert_eq!(model.id(), "headless-m");
    assert!(model.is_pinned());
    assert_eq!(model.slot_capacity(), 1);
    assert!(model.resident_engine().is_none());
    assert!(!model.is_poisoned());
    assert_eq!(
        model.lifecycle_state(),
        ModelStateSnapshot {
            state: ModelState::Parked,
            pinned: true,
            has_engine: false,
        }
    );
}

#[test]
fn zero_parallel_floors_slot_capacity_at_one() {
    let generator: Arc<dyn ChatGenerator> = Arc::new(EchoGen("floor"));
    let model = ManagedModel::resident("floor", generator, 0);
    assert_eq!(model.slot_capacity(), 1);
    assert_eq!(model.slots().available_permits(), 1);
    assert_eq!(model.prepares().available_permits(), 1);
}

#[tokio::test]
async fn resident_engine_handle_is_cloned_without_holding_state_lock_across_await() {
    let generator: Arc<dyn ChatGenerator> = Arc::new(EchoGen("async-check"));
    let manager = ModelManager::single("m", generator, 2);
    let model = manager.route("m");

    // Take the engine handle, yield across `.await`, and inspect lifecycle state concurrently:
    // if `resident_engine()` held the state mutex, `lifecycle_state()` or a second
    // `resident_engine()` call would deadlock.
    let engine = model.resident_engine().expect("engine present");
    tokio::task::yield_now().await;

    let snap = model.lifecycle_state();
    assert_eq!(snap.state, ModelState::Resident);
    assert!(snap.pinned);
    assert!(snap.has_engine);
    let second = model.resident_engine().expect("second engine clone");
    assert_eq!(
        engine.status().device.as_deref(),
        second.status().device.as_deref()
    );
}

#[test]
fn model_manager_preserves_exact_id_routing_and_default_fallback() {
    let a: Arc<dyn ChatGenerator> = Arc::new(EchoGen("first"));
    let b: Arc<dyn ChatGenerator> = Arc::new(EchoGen("second"));
    let manager = ModelManager::multi(vec![("alpha".into(), a, 2), ("beta".into(), b, 1)]);

    assert_eq!(manager.route("alpha").id(), "alpha");
    assert_eq!(manager.route("beta").id(), "beta");
    // Unknown or empty model id falls back to the first group.
    assert_eq!(manager.route("unknown").id(), "alpha");
    assert_eq!(manager.route("").id(), "alpha");
    assert!(manager.group("beta").is_some());
    assert!(manager.group("missing").is_none());
}

#[tokio::test]
async fn replica_group_selects_round_robin_least_loaded_and_healthy_replicas() {
    let poisoned = Arc::new(AtomicBool::new(false));
    let r0: Arc<dyn ChatGenerator> = Arc::new(PoisonableTestGen {
        device: "gpu-0",
        poisoned: poisoned.clone(),
    });
    let r1: Arc<dyn ChatGenerator> = Arc::new(PoisonableTestGen {
        device: "gpu-1",
        poisoned: Arc::new(AtomicBool::new(false)),
    });
    let manager = ModelManager::multi(vec![("qwen".into(), r0, 2), ("qwen".into(), r1, 2)]);
    assert_eq!(manager.groups().len(), 1);
    assert_eq!(manager.groups()[0].replicas(), &[0, 1]);

    // Idle replicas alternate round-robin.
    let first = manager
        .route("qwen")
        .resident_engine()
        .unwrap()
        .status()
        .device;
    let second = manager
        .route("qwen")
        .resident_engine()
        .unwrap()
        .status()
        .device;
    assert_ne!(first, second);

    // Holding a slot on replica 0 routes traffic to replica 1.
    let held0 = manager.models()[0]
        .slots()
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    assert_eq!(manager.slot_occupancy(), (1, 4));
    for _ in 0..3 {
        let picked = manager.route("qwen");
        assert_eq!(
            picked.resident_engine().unwrap().status().device.as_deref(),
            Some("gpu-1")
        );
    }
    drop(held0);

    // Poisoning replica 0 routes traffic to replica 1 even when replica 1 is busier.
    poisoned.store(true, Ordering::SeqCst);
    assert!(manager.any_poisoned());
    let _held1 = manager.models()[1]
        .slots()
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    for _ in 0..4 {
        let picked = manager.route("qwen");
        assert!(!picked.is_poisoned());
        assert_eq!(
            picked.resident_engine().unwrap().status().device.as_deref(),
            Some("gpu-1")
        );
    }
}

#[test]
fn model_state_variants_are_distinct_and_comparable() {
    let states = [
        ModelState::Declared,
        ModelState::Parked,
        ModelState::Loading,
        ModelState::Resident,
        ModelState::Failed("oom".into()),
    ];
    for (i, a) in states.iter().enumerate() {
        for (j, b) in states.iter().enumerate() {
            assert_eq!(i == j, a == b);
        }
    }
}

struct ContextEchoGen {
    name: &'static str,
    context_length: usize,
}

impl ChatGenerator for ContextEchoGen {
    fn status(&self) -> crate::GeneratorStatus {
        crate::GeneratorStatus {
            backend: "vulkan",
            device: Some(format!("dev-{}", self.name)),
            ctx_per_slot: Some(self.context_length),
            memory: None,
        }
    }

    fn context_length(&self) -> Option<usize> {
        Some(self.context_length)
    }

    fn vocab_size(&self) -> usize {
        32
    }

    fn chat(
        &self,
        _messages: &[crate::ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&crate::ToolChoice>,
        _params: &crate::GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(crate::Delta),
    ) -> anyhow::Result<crate::ChatOutcome> {
        on_delta(crate::Delta::Content(format!("hello-from-{}", self.name)));
        Ok(crate::ChatOutcome {
            prompt_tokens: 4,
            completion_tokens: 1,
            ..Default::default()
        })
    }

    fn complete(
        &self,
        _prompt: &str,
        _params: &crate::GenParams,
        _cancel: &Arc<AtomicBool>,
        on_text: &mut dyn FnMut(&str),
    ) -> anyhow::Result<crate::ChatOutcome> {
        on_text(&format!("cmpl-from-{}", self.name));
        Ok(crate::ChatOutcome {
            prompt_tokens: 3,
            completion_tokens: 1,
            ..Default::default()
        })
    }
}

async fn http_json(
    router: &axum::Router,
    method: &str,
    uri: &str,
    body: Option<serde_json::Value>,
) -> (StatusCode, serde_json::Value) {
    let mut req = Request::builder().method(method).uri(uri);
    let body = match body {
        Some(v) => {
            req = req.header("content-type", "application/json");
            Body::from(v.to_string())
        }
        None => Body::empty(),
    };
    let resp = router
        .clone()
        .oneshot(req.body(body).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap())
}

async fn http_text(router: &axum::Router, uri: &str) -> (StatusCode, String) {
    let resp = router
        .clone()
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

fn chat_body(model: &str) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
    })
}

#[tokio::test]
async fn lazy_load_transitions_declared_to_resident_and_coalesces_concurrent_waiters() {
    let load_calls = Arc::new(AtomicUsize::new(0));
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let started_tx = Mutex::new(Some(started_tx));
    let release_rx = Mutex::new(release_rx);
    let calls_cl = load_calls.clone();

    let model = ManagedModel::declared(
        "lazy-a",
        2,
        ModelPolicy {
            pin: false,
            idle_timeout: None,
            share_bytes: Some(4 << 30),
            retry_backoff: Duration::ZERO,
            ..Default::default()
        },
        Arc::new(move || {
            calls_cl.fetch_add(1, Ordering::SeqCst);
            if let Some(tx) = started_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let _ = release_rx.lock().unwrap().recv();
            Ok(LoadedModel::new(Arc::new(ContextEchoGen {
                name: "lazy-a",
                context_length: 8192,
            }))
            .with_charged_bytes(2 << 30))
        }),
    );
    assert_eq!(model.lifecycle_state().state, ModelState::Declared);

    let manager = ModelManager::new(vec![model]);
    let state = AppState::from_manager(manager.clone(), Arc::new(Config::default()));
    let router = build_router(state);

    let r1 = router.clone();
    let r2 = router.clone();
    let h1 = tokio::spawn(async move {
        http_json(
            &r1,
            "POST",
            "/v1/chat/completions",
            Some(chat_body("lazy-a")),
        )
        .await
    });
    let h2 = tokio::spawn(async move {
        http_json(
            &r2,
            "POST",
            "/v1/chat/completions",
            Some(chat_body("lazy-a")),
        )
        .await
    });

    // Wait until the single loader invocation is actively running.
    tokio::task::spawn_blocking(move || started_rx.recv().unwrap())
        .await
        .unwrap();
    // Wait briefly until both waiters have registered in `waiting_model`.
    for _ in 0..50 {
        if manager.models()[0].waiting_model() == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Loading
    );
    assert_eq!(manager.models()[0].waiting_model(), 2);

    // `/metrics` must report `infr_requests_waiting_model{model="lazy-a"} 2` while loading.
    let (code, metrics_body) = http_text(&router, "/metrics").await;
    assert_eq!(code, StatusCode::OK);
    assert!(
        metrics_body.contains("infr_requests_waiting_model{model=\"lazy-a\"} 2\n"),
        "{metrics_body}"
    );

    release_tx.send(()).unwrap();
    let (s1, b1) = h1.await.unwrap();
    let (s2, b2) = h2.await.unwrap();
    assert_eq!(s1, StatusCode::OK, "{b1}");
    assert_eq!(s2, StatusCode::OK, "{b2}");
    assert_eq!(b1["choices"][0]["message"]["content"], "hello-from-lazy-a");
    assert_eq!(b2["choices"][0]["message"]["content"], "hello-from-lazy-a");

    assert_eq!(load_calls.load(Ordering::SeqCst), 1);
    let snap = manager.models()[0].residency_snapshot();
    assert_eq!(snap.state, ModelState::Resident);
    assert_eq!(snap.loads, 1);
    assert_eq!(snap.charged_bytes, 2 << 30);
    assert_eq!(snap.waiting_model, 0);
    assert!(snap.last_load_seconds.is_some());
    assert!(snap.last_used_secs_ago.is_some());
    assert!(snap.last_error.is_none());
}

#[tokio::test]
async fn cancelled_waiter_decrements_waiting_model_while_load_completes() {
    let load_calls = Arc::new(AtomicUsize::new(0));
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let started_tx = Mutex::new(Some(started_tx));
    let release_rx = Mutex::new(release_rx);
    let calls_cl = load_calls.clone();

    let model = ManagedModel::declared(
        "cancel-load",
        1,
        ModelPolicy::default(),
        Arc::new(move || {
            calls_cl.fetch_add(1, Ordering::SeqCst);
            if let Some(tx) = started_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let _ = release_rx.lock().unwrap().recv();
            Ok(LoadedModel::new(Arc::new(EchoGen("cancel-load"))))
        }),
    );
    let manager = ModelManager::new(vec![model]);
    let entry = manager.route("cancel-load");

    let waiter = tokio::spawn({
        let entry = entry.clone();
        async move { entry.wait_for_resident(None).await }
    });

    tokio::task::spawn_blocking(move || started_rx.recv().unwrap())
        .await
        .unwrap();
    assert_eq!(entry.waiting_model(), 1);
    assert_eq!(entry.lifecycle_state().state, ModelState::Loading);

    // Cancel the only waiter while the load is in flight.
    waiter.abort();
    let _ = waiter.await;
    assert_eq!(entry.waiting_model(), 0);

    // Let the load finish: it must complete anyway and land in `Resident`.
    release_tx.send(()).unwrap();
    for _ in 0..100 {
        if entry.lifecycle_state().state == ModelState::Resident {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(entry.lifecycle_state().state, ModelState::Resident);
    assert_eq!(entry.residency_snapshot().loads, 1);
    assert_eq!(load_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn load_failure_wakes_all_waiters_with_503_records_last_error_and_allows_retry() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let started_tx = Mutex::new(Some(started_tx));
    let release_rx = Mutex::new(release_rx);
    let attempts_cl = attempts.clone();

    let model = ManagedModel::declared(
        "flaky",
        1,
        ModelPolicy::default(),
        Arc::new(move || {
            let n = attempts_cl.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                if let Some(tx) = started_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let _ = release_rx.lock().unwrap().recv();
                anyhow::bail!("out of device memory");
            }
            Ok(LoadedModel::new(Arc::new(ContextEchoGen {
                name: "flaky",
                context_length: 2048,
            })))
        }),
    );

    let manager = ModelManager::new(vec![model]);
    let state = AppState::from_manager(manager.clone(), Arc::new(Config::default()));
    let router = build_router(state);

    let r1 = router.clone();
    let r2 = router.clone();
    let h1 = tokio::spawn(async move {
        http_json(
            &r1,
            "POST",
            "/v1/chat/completions",
            Some(chat_body("flaky")),
        )
        .await
    });
    let h2 = tokio::spawn(async move {
        http_json(
            &r2,
            "POST",
            "/v1/chat/completions",
            Some(chat_body("flaky")),
        )
        .await
    });

    tokio::task::spawn_blocking(move || started_rx.recv().unwrap())
        .await
        .unwrap();
    for _ in 0..50 {
        if manager.models()[0].waiting_model() == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    release_tx.send(()).unwrap();

    let (s1, b1) = h1.await.unwrap();
    let (s2, b2) = h2.await.unwrap();
    assert_eq!(s1, StatusCode::SERVICE_UNAVAILABLE, "{b1}");
    assert_eq!(s2, StatusCode::SERVICE_UNAVAILABLE, "{b2}");
    assert!(
        b1["error"]["message"]
            .as_str()
            .unwrap()
            .contains("out of device memory"),
        "{b1}"
    );
    assert!(
        b2["error"]["message"]
            .as_str()
            .unwrap()
            .contains("out of device memory"),
        "{b2}"
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 1);

    let snap = manager.models()[0].residency_snapshot();
    assert_eq!(
        snap.state,
        ModelState::Failed("out of device memory".into())
    );
    assert_eq!(snap.last_error.as_deref(), Some("out of device memory"));
    assert_eq!(snap.loads, 0);

    // `/status` exposes the failed state and `last_error`.
    let (code, status_json) = http_json(&router, "GET", "/status", None).await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(status_json["models"][0]["state"], "failed");
    assert_eq!(
        status_json["models"][0]["last_error"],
        "out of device memory"
    );

    // Subsequent request retries and succeeds, clearing `last_error`.
    let (s3, b3) = http_json(
        &router,
        "POST",
        "/v1/completions",
        Some(serde_json::json!({"model": "flaky", "prompt": "hi"})),
    )
    .await;
    assert_eq!(s3, StatusCode::OK, "{b3}");
    assert_eq!(b3["choices"][0]["text"], "cmpl-from-flaky");
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    let snap = manager.models()[0].residency_snapshot();
    assert_eq!(snap.state, ModelState::Resident);
    assert_eq!(snap.loads, 1);
    assert!(snap.last_error.is_none());
}

#[tokio::test]
async fn load_failure_respects_retry_backoff_before_retrying() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_cl = attempts.clone();
    let model = ManagedModel::declared(
        "backed-off",
        1,
        ModelPolicy {
            pin: false,
            idle_timeout: None,
            share_bytes: None,
            retry_backoff: Duration::from_secs(60),
            ..Default::default()
        },
        Arc::new(move || {
            attempts_cl.fetch_add(1, Ordering::SeqCst);
            anyhow::bail!("transient failure")
        }),
    );
    let manager = ModelManager::new(vec![model]);
    let entry = manager.route("backed-off");

    let e1 = entry.wait_for_resident(None).await;
    assert!(matches!(e1, Err(WaitModelError::LoadFailed(ref m)) if m == "transient failure"));
    let e2 = entry.wait_for_resident(None).await;
    assert!(matches!(e2, Err(WaitModelError::LoadFailed(ref m)) if m == "transient failure"));
    // Second call returned immediately during backoff without invoking the loader again.
    assert_eq!(attempts.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn park_invariant_waits_for_held_slot_then_parks_and_reloads_on_next_request() {
    let load_calls = Arc::new(AtomicUsize::new(0));
    let calls_cl = load_calls.clone();
    let model = ManagedModel::declared(
        "swappable",
        2,
        ModelPolicy {
            pin: false,
            idle_timeout: None,
            share_bytes: Some(3 << 30),
            retry_backoff: Duration::ZERO,
            ..Default::default()
        },
        Arc::new(move || {
            calls_cl.fetch_add(1, Ordering::SeqCst);
            Ok(LoadedModel::new(Arc::new(ContextEchoGen {
                name: "swappable",
                context_length: 4096,
            }))
            .with_charged_bytes(1 << 30))
        }),
    );
    let manager = ModelManager::new(vec![model]);
    let state = AppState::from_manager(manager.clone(), Arc::new(Config::default()));
    let router = build_router(state);

    // First request loads the model (`loads == 1`).
    let (status, _) = http_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(chat_body("swappable")),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(manager.models()[0].residency_snapshot().loads, 1);

    // Hold one slot permit to simulate an active generation lease.
    let held = manager.models()[0]
        .slots()
        .clone()
        .acquire_owned()
        .await
        .unwrap();

    // Start parking while the slot is held; park must wait until `held` is dropped.
    let mgr_cl = manager.clone();
    let park_task =
        tokio::spawn(async move { mgr_cl.park_model("swappable", ParkReason::Evict).await });

    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(
        !park_task.is_finished(),
        "park must not complete while a slot permit is held"
    );
    assert_eq!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Resident
    );

    // Release the slot permit: park now completes and transitions `Resident -> Parked`.
    drop(held);
    let parked = park_task.await.unwrap();
    assert!(parked);
    let snap = manager.models()[0].residency_snapshot();
    assert_eq!(snap.state, ModelState::Parked);
    assert!(!snap.has_engine);
    assert_eq!(snap.charged_bytes, 0);
    assert_eq!(snap.loads, 1);
    assert_eq!(snap.parks_evict, 1);
    assert_eq!(snap.parks_idle, 0);

    // Next request reloads (`Parked -> Loading -> Resident`, `loads == 2`, `parks_evict == 1`).
    let (status, body) = http_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(chat_body("swappable")),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "hello-from-swappable"
    );
    let snap = manager.models()[0].residency_snapshot();
    assert_eq!(snap.state, ModelState::Resident);
    assert_eq!(snap.loads, 2);
    assert_eq!(snap.parks_evict, 1);
    assert_eq!(load_calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn pinned_model_is_never_parked_and_idle_sweep_only_parks_unpinned_idle_unleased_models() {
    let make_loader = |name: &'static str| {
        Arc::new(move || {
            Ok(LoadedModel::new(Arc::new(ContextEchoGen {
                name,
                context_length: 4096,
            })))
        })
    };

    let pinned = ManagedModel::resident_with_loader(
        "pinned",
        LoadedModel::new(Arc::new(ContextEchoGen {
            name: "pinned",
            context_length: 4096,
        })),
        1,
        ModelPolicy {
            pin: true,
            idle_timeout: Some(Duration::from_secs(10)),
            share_bytes: None,
            retry_backoff: Duration::ZERO,
            ..Default::default()
        },
        make_loader("pinned"),
    );
    let idle_target = ManagedModel::resident_with_loader(
        "idle-target",
        LoadedModel::new(Arc::new(ContextEchoGen {
            name: "idle-target",
            context_length: 4096,
        })),
        1,
        ModelPolicy {
            pin: false,
            idle_timeout: Some(Duration::from_secs(10)),
            share_bytes: None,
            retry_backoff: Duration::ZERO,
            ..Default::default()
        },
        make_loader("idle-target"),
    );
    let leased = ManagedModel::resident_with_loader(
        "leased",
        LoadedModel::new(Arc::new(ContextEchoGen {
            name: "leased",
            context_length: 4096,
        })),
        1,
        ModelPolicy {
            pin: false,
            idle_timeout: Some(Duration::from_secs(10)),
            share_bytes: None,
            retry_backoff: Duration::ZERO,
            ..Default::default()
        },
        make_loader("leased"),
    );
    let fresh = ManagedModel::resident_with_loader(
        "fresh",
        LoadedModel::new(Arc::new(ContextEchoGen {
            name: "fresh",
            context_length: 4096,
        })),
        1,
        ModelPolicy {
            pin: false,
            idle_timeout: Some(Duration::from_secs(60)),
            share_bytes: None,
            retry_backoff: Duration::ZERO,
            ..Default::default()
        },
        make_loader("fresh"),
    );

    let manager = ModelManager::new(vec![pinned, idle_target, leased, fresh]);

    // Explicit park refuses pinned models.
    assert!(!manager.park_model("pinned", ParkReason::Evict).await);
    assert_eq!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Resident
    );

    // Hold a slot permit on `leased`.
    let _lease = manager.models()[2]
        .slots()
        .clone()
        .acquire_owned()
        .await
        .unwrap();

    // Sweep at `now + 15s`:
    // - `pinned` skipped (pinned)
    // - `idle-target` parked (timeout 10s <= 15s, unpinned, unleased)
    // - `leased` skipped (slot permit held)
    // - `fresh` skipped (timeout 60s > 15s)
    let parked = manager
        .park_idle_models(Instant::now() + Duration::from_secs(15))
        .await;
    assert_eq!(parked, 1);
    assert_eq!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Resident
    );
    assert_eq!(
        manager.models()[1].lifecycle_state().state,
        ModelState::Parked
    );
    assert_eq!(manager.models()[1].residency_snapshot().parks_idle, 1);
    assert_eq!(
        manager.models()[2].lifecycle_state().state,
        ModelState::Resident
    );
    assert_eq!(
        manager.models()[3].lifecycle_state().state,
        ModelState::Resident
    );
}

#[tokio::test]
async fn models_status_and_metrics_endpoints_reflect_declared_resident_and_parked_states() {
    let default_resident = ManagedModel::resident("default-a", Arc::new(EchoGen("default-a")), 1)
        .with_device_key("dev-a");
    let lazy_loads = Arc::new(AtomicUsize::new(0));
    let lazy_loads_cl = lazy_loads.clone();
    let lazy_b = ManagedModel::declared(
        "lazy-b",
        2,
        ModelPolicy {
            pin: false,
            idle_timeout: Some(Duration::from_secs(30)),
            share_bytes: Some(5 << 30),
            retry_backoff: Duration::ZERO,
            ..Default::default()
        },
        Arc::new(move || {
            lazy_loads_cl.fetch_add(1, Ordering::SeqCst);
            Ok(LoadedModel::new(Arc::new(ContextEchoGen {
                name: "lazy-b",
                context_length: 16384,
            }))
            .with_charged_bytes(3 << 30))
        }),
    )
    .with_device_key("dev-b");

    let manager = ModelManager::new(vec![default_resident, lazy_b]);
    let state = AppState::from_manager(manager.clone(), Arc::new(Config::default()));
    let router = build_router(state);

    // 1. Unknown model id falls back to `default-a` and NEVER triggers loading `lazy-b`.
    let (status, _) = http_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(chat_body("does-not-exist")),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(lazy_loads.load(Ordering::SeqCst), 0);
    assert_eq!(
        manager.models()[1].lifecycle_state().state,
        ModelState::Declared
    );

    // 2. `/v1/models` and `/v1/models/lazy-b` include `lazy-b` and omit `context_length` while
    //    `Declared`.
    let (code, list_json) = http_json(&router, "GET", "/v1/models", None).await;
    assert_eq!(code, StatusCode::OK);
    let data = list_json["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[1]["id"], "lazy-b");
    assert!(data[1].get("context_length").is_none(), "{data:?}");

    let (code, card_json) = http_json(&router, "GET", "/v1/models/lazy-b", None).await;
    assert_eq!(code, StatusCode::OK);
    assert!(card_json.get("context_length").is_none(), "{card_json}");

    // 3. `/status` and `/metrics` while `lazy-b` is `Declared`.
    let (code, status_json) = http_json(&router, "GET", "/status", None).await;
    assert_eq!(code, StatusCode::OK);
    let m1 = &status_json["models"][1];
    assert_eq!(m1["id"], "lazy-b");
    assert_eq!(m1["state"], "declared");
    assert_eq!(m1["pinned"], false);
    assert_eq!(m1["share_bytes"], 5u64 << 30);
    assert_eq!(m1["charged_bytes"], 0);
    assert!(m1["last_used_secs_ago"].is_null());
    assert_eq!(m1["loads"], 0);
    assert!(m1["last_load_seconds"].is_null());
    assert!(m1["last_error"].is_null());

    let (code, metrics_body) = http_text(&router, "/metrics").await;
    assert_eq!(code, StatusCode::OK);
    assert!(metrics_body.contains("infr_model_resident{model=\"lazy-b\"} 0\n"));
    assert!(metrics_body.contains("infr_model_loads_total{model=\"lazy-b\"} 0\n"));
    assert!(metrics_body.contains("infr_model_parks_total{model=\"lazy-b\",reason=\"idle\"} 0\n"));
    assert!(metrics_body.contains("infr_model_parks_total{model=\"lazy-b\",reason=\"evict\"} 0\n"));
    assert!(metrics_body.contains("infr_model_load_seconds_total{model=\"lazy-b\"} 0\n"));
    assert!(
        metrics_body.contains(&format!(
            "infr_model_share_bytes{{model=\"lazy-b\"}} {}\n",
            5u64 << 30
        )),
        "{metrics_body}"
    );
    assert!(metrics_body.contains("infr_requests_waiting_model{model=\"lazy-b\"} 0\n"));

    // 4. Request `lazy-b` -> becomes `Resident`, `/v1/models/lazy-b` now includes `context_length`.
    let (code, _) = http_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(chat_body("lazy-b")),
    )
    .await;
    assert_eq!(code, StatusCode::OK);

    let (code, card_json) = http_json(&router, "GET", "/v1/models/lazy-b", None).await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(card_json["context_length"], 16384);

    let (code, status_json) = http_json(&router, "GET", "/status", None).await;
    assert_eq!(code, StatusCode::OK);
    let m1 = &status_json["models"][1];
    assert_eq!(m1["state"], "resident");
    assert_eq!(m1["charged_bytes"], 3u64 << 30);
    assert_eq!(m1["loads"], 1);
    assert!(m1["last_load_seconds"].as_f64().is_some());
    assert!(m1["last_used_secs_ago"].as_f64().is_some());

    // 5. Park `lazy-b` -> `/v1/models/lazy-b` omits `context_length` again and `/metrics` updates.
    assert!(manager.park_model("lazy-b", ParkReason::Idle).await);
    let (code, card_json) = http_json(&router, "GET", "/v1/models/lazy-b", None).await;
    assert_eq!(code, StatusCode::OK);
    assert!(card_json.get("context_length").is_none(), "{card_json}");

    let (code, metrics_body) = http_text(&router, "/metrics").await;
    assert_eq!(code, StatusCode::OK);
    assert!(metrics_body.contains("infr_model_resident{model=\"lazy-b\"} 0\n"));
    assert!(metrics_body.contains("infr_model_loads_total{model=\"lazy-b\"} 1\n"));
    assert!(metrics_body.contains("infr_model_parks_total{model=\"lazy-b\",reason=\"idle\"} 1\n"));
    assert!(metrics_body.contains("infr_model_parks_total{model=\"lazy-b\",reason=\"evict\"} 0\n"));
}

#[tokio::test]
async fn loads_across_different_models_are_serialized_one_at_a_time() {
    let active_loads = Arc::new(AtomicUsize::new(0));
    let max_concurrent_loads = Arc::new(AtomicUsize::new(0));

    let make_model = |id: &'static str| {
        let active = active_loads.clone();
        let max_seen = max_concurrent_loads.clone();
        ManagedModel::declared(
            id,
            1,
            ModelPolicy::default(),
            Arc::new(move || {
                let now_active = active.fetch_add(1, Ordering::SeqCst) + 1;
                max_seen.fetch_max(now_active, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(25));
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(LoadedModel::new(Arc::new(EchoGen(id))))
            }),
        )
        .with_device_key(id)
    };

    let manager = ModelManager::new(vec![make_model("ser-a"), make_model("ser-b")]);
    let a = manager.route("ser-a");
    let b = manager.route("ser-b");

    let (ra, rb) = tokio::join!(a.wait_for_resident(None), b.wait_for_resident(None));
    assert!(ra.is_ok());
    assert!(rb.is_ok());
    assert_eq!(
        max_concurrent_loads.load(Ordering::SeqCst),
        1,
        "process-wide load gate must serialize loads across models"
    );
}

struct BlockingDropGen {
    drop_started: Mutex<Option<mpsc::Sender<()>>>,
    drop_release: Mutex<mpsc::Receiver<()>>,
}

impl Drop for BlockingDropGen {
    fn drop(&mut self) {
        if let Some(tx) = self.drop_started.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = self.drop_release.lock().unwrap().recv();
    }
}

impl ChatGenerator for BlockingDropGen {
    fn status(&self) -> crate::GeneratorStatus {
        crate::GeneratorStatus {
            backend: "vulkan",
            device: Some("dev-drop".into()),
            ctx_per_slot: Some(4096),
            memory: None,
        }
    }

    fn vocab_size(&self) -> usize {
        32
    }

    fn chat(
        &self,
        _messages: &[crate::ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&crate::ToolChoice>,
        _params: &crate::GenParams,
        _cancel: &Arc<AtomicBool>,
        _on_delta: &mut dyn FnMut(crate::Delta),
    ) -> anyhow::Result<crate::ChatOutcome> {
        Ok(crate::ChatOutcome::default())
    }
}

#[tokio::test]
async fn reload_waits_for_in_flight_engine_drop_before_invoking_loader() {
    let (drop_started_tx, drop_started_rx) = mpsc::channel::<()>();
    let (drop_release_tx, drop_release_rx) = mpsc::channel::<()>();
    let load_calls = Arc::new(AtomicUsize::new(0));
    let calls_cl = load_calls.clone();

    let initial: Arc<dyn ChatGenerator> = Arc::new(BlockingDropGen {
        drop_started: Mutex::new(Some(drop_started_tx)),
        drop_release: Mutex::new(drop_release_rx),
    });
    let model = ManagedModel::resident_with_loader(
        "drop-race",
        LoadedModel::new(initial),
        1,
        ModelPolicy {
            pin: false,
            idle_timeout: None,
            share_bytes: None,
            retry_backoff: Duration::ZERO,
            ..Default::default()
        },
        Arc::new(move || {
            calls_cl.fetch_add(1, Ordering::SeqCst);
            Ok(LoadedModel::new(Arc::new(EchoGen("drop-race"))))
        }),
    );

    let manager = ModelManager::new(vec![model]);
    let entry = manager.route("drop-race");

    // Start parking; wait until `BlockingDropGen::drop` is actively blocked on the blocking pool.
    let mgr_cl = manager.clone();
    let park_task =
        tokio::spawn(async move { mgr_cl.park_model("drop-race", ParkReason::Evict).await });
    tokio::task::spawn_blocking(move || drop_started_rx.recv().unwrap())
        .await
        .unwrap();

    // Start a reload request while teardown is still in flight.
    let entry_cl = entry.clone();
    let reload_task = tokio::spawn(async move { entry_cl.wait_for_resident(None).await });

    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(
        load_calls.load(Ordering::SeqCst),
        0,
        "loader must not be invoked while the old engine is still dropping"
    );
    assert!(!reload_task.is_finished());

    // Release the engine drop: park completes, then the waiting reload proceeds.
    drop_release_tx.send(()).unwrap();
    assert!(park_task.await.unwrap());
    let reloaded = reload_task.await.unwrap();
    assert!(reloaded.is_ok());
    assert_eq!(load_calls.load(Ordering::SeqCst), 1);
    assert_eq!(entry.lifecycle_state().state, ModelState::Resident);
}

struct SlowGen {
    delay: Duration,
}

impl ChatGenerator for SlowGen {
    fn status(&self) -> crate::GeneratorStatus {
        crate::GeneratorStatus {
            backend: "vulkan",
            device: Some("dev-slow".into()),
            ctx_per_slot: Some(4096),
            memory: None,
        }
    }

    fn vocab_size(&self) -> usize {
        32
    }

    fn chat(
        &self,
        _messages: &[crate::ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&crate::ToolChoice>,
        _params: &crate::GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(crate::Delta),
    ) -> anyhow::Result<crate::ChatOutcome> {
        std::thread::sleep(self.delay);
        on_delta(crate::Delta::Content("done".into()));
        Ok(crate::ChatOutcome {
            prompt_tokens: 2,
            completion_tokens: 1,
            ..Default::default()
        })
    }
}

#[tokio::test]
async fn idle_timeout_runs_from_generation_end_not_start() {
    let idle_timeout = Duration::from_millis(40);
    let model = ManagedModel::resident_with_loader(
        "slow-gen",
        LoadedModel::new(Arc::new(SlowGen {
            delay: Duration::from_millis(70),
        })),
        1,
        ModelPolicy {
            pin: false,
            idle_timeout: Some(idle_timeout),
            share_bytes: None,
            retry_backoff: Duration::ZERO,
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("slow-gen"))))),
    );
    let manager = ModelManager::new(vec![model]);
    let state = AppState::from_manager(manager.clone(), Arc::new(Config::default()));
    let router = build_router(state);

    // Run a generation that lasts longer than `idle_timeout`.
    let (status, body) = http_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(chat_body("slow-gen")),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    // Immediately after generation completes, `Slot::drop` must have refreshed `last_used`, so
    // an immediate sweep must NOT park the model.
    assert_eq!(manager.park_idle_models(Instant::now()).await, 0);
    assert_eq!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Resident
    );

    // Once `idle_timeout` elapses AFTER generation end, the sweep parks it.
    assert_eq!(
        manager
            .park_idle_models(Instant::now() + idle_timeout + Duration::from_millis(20))
            .await,
        1
    );
    assert_eq!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Parked
    );
}

#[tokio::test]
async fn wait_for_resident_timeout_returns_504_decrements_waiting_model_and_load_completes() {
    let load_calls = Arc::new(AtomicUsize::new(0));
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let started_tx = Mutex::new(Some(started_tx));
    let release_rx = Mutex::new(release_rx);
    let calls_cl = load_calls.clone();

    let model = ManagedModel::declared(
        "slow-load",
        1,
        ModelPolicy::default(),
        Arc::new(move || {
            calls_cl.fetch_add(1, Ordering::SeqCst);
            if let Some(tx) = started_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let _ = release_rx.lock().unwrap().recv();
            Ok(LoadedModel::new(Arc::new(EchoGen("slow-load"))))
        }),
    );

    let manager = ModelManager::new(vec![model]);
    let entry = manager.route("slow-load");

    // An already-expired deadline must return `Timeout` immediately without spawning a load.
    let expired = tokio::time::Instant::now() - Duration::from_millis(1);
    assert_eq!(
        entry.wait_for_resident(Some(expired)).await.err(),
        Some(WaitModelError::Timeout)
    );
    assert_eq!(load_calls.load(Ordering::SeqCst), 0);
    assert_eq!(entry.lifecycle_state().state, ModelState::Declared);

    // HTTP request with a 1s deadline while the loader is blocked must return 504, decrement
    // `waiting_model`, and let the background load finish to `Resident`.
    let mut cfg = Config::default();
    cfg.serve.request_timeout_secs = 1;
    let state = AppState::from_manager(manager.clone(), Arc::new(cfg));
    let router = build_router(state);

    let req_task = tokio::spawn(async move {
        http_json(
            &router,
            "POST",
            "/v1/chat/completions",
            Some(chat_body("slow-load")),
        )
        .await
    });

    tokio::task::spawn_blocking(move || started_rx.recv().unwrap())
        .await
        .unwrap();
    assert_eq!(entry.waiting_model(), 1);

    let (status, body) = req_task.await.unwrap();
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{body}");
    assert_eq!(entry.waiting_model(), 0);

    // Release the loader: the background load finishes cleanly even after the waiter timed out.
    release_tx.send(()).unwrap();
    for _ in 0..100 {
        if entry.lifecycle_state().state == ModelState::Resident {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(entry.lifecycle_state().state, ModelState::Resident);
    assert_eq!(load_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn panicking_loader_transitions_to_failed_and_wakes_waiters() {
    let model = ManagedModel::declared(
        "panic-load",
        1,
        ModelPolicy::default(),
        Arc::new(|| -> anyhow::Result<LoadedModel> { panic!("boom during load") }),
    );
    let manager = ModelManager::new(vec![model]);
    let entry = manager.route("panic-load");

    let err = entry
        .wait_for_resident(None)
        .await
        .err()
        .expect("panicking loader must fail");
    match err {
        WaitModelError::LoadFailed(msg) => {
            assert!(msg.contains("panicked"), "unexpected message: {msg}");
        }
        other => panic!("expected LoadFailed, got {other:?}"),
    }

    let snap = entry.residency_snapshot();
    assert!(
        matches!(snap.state, ModelState::Failed(ref m) if m.contains("panicked")),
        "{snap:?}"
    );
    assert!(
        snap.last_error
            .as_deref()
            .is_some_and(|m| m.contains("panicked"))
    );
    assert_eq!(snap.waiting_model, 0);
}
