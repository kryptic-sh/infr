//! Unit tests for per-device ledger, share-based eviction, placement fingerprinting, and
//! slice M3 failure paths.

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use http_body_util::BodyExt;
use tower::ServiceExt;

use crate::{
    AppState, ChatGenerator, Config, LoadedModel, ManagedModel, ManagerPolicy, ModelManager,
    ModelPolicy, ModelState, ParkReason, PlacementFingerprint, WaitModelError, build_router,
    tests::EchoGen,
};

const GIB: u64 = 1 << 30;

struct DropFlagGen {
    name: &'static str,
    dropped: Arc<AtomicBool>,
}

impl Drop for DropFlagGen {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
    }
}

impl ChatGenerator for DropFlagGen {
    fn status(&self) -> crate::GeneratorStatus {
        crate::GeneratorStatus {
            backend: "vulkan",
            device: Some(format!("dev-{}", self.name)),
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
        on_delta(crate::Delta::Content(format!("ok-{}", self.name)));
        Ok(crate::ChatOutcome {
            prompt_tokens: 2,
            completion_tokens: 1,
            ..Default::default()
        })
    }
}

struct BlockingDropGen {
    drop_started: Mutex<Option<mpsc::Sender<()>>>,
    drop_release: Mutex<mpsc::Receiver<()>>,
    drop_finished: Arc<AtomicBool>,
}

impl Drop for BlockingDropGen {
    fn drop(&mut self) {
        if let Some(tx) = self.drop_started.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = self.drop_release.lock().unwrap().recv();
        self.drop_finished.store(true, Ordering::SeqCst);
    }
}

impl ChatGenerator for BlockingDropGen {
    fn status(&self) -> crate::GeneratorStatus {
        crate::GeneratorStatus {
            backend: "vulkan",
            device: Some("dev-blocking".into()),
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

struct PoisonableGen {
    name: &'static str,
    poisoned: Arc<AtomicBool>,
}

impl ChatGenerator for PoisonableGen {
    fn status(&self) -> crate::GeneratorStatus {
        crate::GeneratorStatus {
            backend: "vulkan",
            device: Some(format!("dev-{}", self.name)),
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
        on_delta: &mut dyn FnMut(crate::Delta),
    ) -> anyhow::Result<crate::ChatOutcome> {
        on_delta(crate::Delta::Content(format!("ok-{}", self.name)));
        Ok(crate::ChatOutcome {
            prompt_tokens: 2,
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

#[tokio::test]
async fn co_resident_models_within_device_budget_stay_resident_together() {
    let a = ManagedModel::declared(
        "model-a",
        1,
        ModelPolicy {
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("model-a"))))),
    )
    .with_device_key("gpu-0");

    let b = ManagedModel::declared(
        "model-b",
        1,
        ModelPolicy {
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("model-b"))).with_charged_bytes(2 * GIB))),
    )
    .with_device_key("gpu-0");

    let manager = ModelManager::new(vec![a, b]).with_device_budget("gpu-0", Some(4 * GIB));
    let state = AppState::from_manager(manager.clone(), Arc::new(Config::default()));
    let router = build_router(state);

    manager
        .route("model-a")
        .wait_for_resident(None)
        .await
        .unwrap();
    manager
        .route("model-b")
        .wait_for_resident(None)
        .await
        .unwrap();

    // Both models fit within 4 GiB and stay Resident simultaneously.
    assert_eq!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Resident
    );
    assert_eq!(
        manager.models()[1].lifecycle_state().state,
        ModelState::Resident
    );
    // Unspecified charged_bytes defaults to share_bytes.
    assert_eq!(
        manager.models()[0].residency_snapshot().charged_bytes,
        2 * GIB
    );
    assert_eq!(
        manager.models()[1].residency_snapshot().charged_bytes,
        2 * GIB
    );
    assert_eq!(manager.models()[0].residency_snapshot().parks_evict, 0);

    let (code, status) = http_json(&router, "GET", "/status", None).await;
    assert_eq!(code, StatusCode::OK);
    let dev = &status["devices"]["gpu-0"];
    assert_eq!(dev["suspect"], false);
    assert_eq!(dev["budget_bytes"], 4 * GIB);
    assert_eq!(dev["charged_bytes"], 4 * GIB);
    assert_eq!(dev["leaked_bytes"], 0);
}

#[tokio::test]
async fn budget_eviction_parks_lru_unpinned_model_and_waits_for_teardown() {
    let (drop_started_tx, drop_started_rx) = mpsc::channel::<()>();
    let (drop_release_tx, drop_release_rx) = mpsc::channel::<()>();
    let a_drop_finished = Arc::new(AtomicBool::new(false));
    let c_saw_a_dropped = Arc::new(AtomicBool::new(false));

    let a_engine: Arc<dyn ChatGenerator> = Arc::new(BlockingDropGen {
        drop_started: Mutex::new(Some(drop_started_tx)),
        drop_release: Mutex::new(drop_release_rx),
        drop_finished: a_drop_finished.clone(),
    });
    let a = ManagedModel::resident_with_loader(
        "lru-a",
        LoadedModel::new(a_engine).with_charged_bytes(2 * GIB),
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("lru-a"))))),
    )
    .with_device_key("gpu-0");

    // Sleep briefly so `b` has a strictly newer `last_used` timestamp than `a`.
    tokio::time::sleep(Duration::from_millis(15)).await;

    let b = ManagedModel::resident_with_loader(
        "newer-b",
        LoadedModel::new(Arc::new(EchoGen("newer-b"))).with_charged_bytes(2 * GIB),
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("newer-b"))))),
    )
    .with_device_key("gpu-0");

    let a_drop_finished_cl = a_drop_finished.clone();
    let c_saw_a_dropped_cl = c_saw_a_dropped.clone();
    let c = ManagedModel::declared(
        "incoming-c",
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(move || {
            c_saw_a_dropped_cl.store(a_drop_finished_cl.load(Ordering::SeqCst), Ordering::SeqCst);
            Ok(LoadedModel::new(Arc::new(EchoGen("incoming-c"))).with_charged_bytes(2 * GIB))
        }),
    )
    .with_device_key("gpu-0");

    let manager = ModelManager::new(vec![a, b, c]).with_device_budget("gpu-0", Some(5 * GIB));
    let c_entry = manager.route("incoming-c");

    // Trigger C's load; it must evict LRU model A (2+2+2 > 5 GiB) and wait for A's drop.
    let load_task = tokio::spawn(async move { c_entry.wait_for_resident(None).await });

    tokio::task::spawn_blocking(move || drop_started_rx.recv().unwrap())
        .await
        .unwrap();
    // While A's drop is blocked, C must not have finished loading yet.
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!load_task.is_finished());

    // Release A's drop; C now finishes loading and must observe A's teardown already complete.
    drop_release_tx.send(()).unwrap();
    assert!(load_task.await.unwrap().is_ok());
    assert!(
        c_saw_a_dropped.load(Ordering::SeqCst),
        "incoming model loader must only run after evicted model's teardown completes"
    );

    assert_eq!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Parked
    );
    assert_eq!(manager.models()[0].residency_snapshot().parks_evict, 1);
    assert_eq!(
        manager.models()[1].lifecycle_state().state,
        ModelState::Resident
    );
    assert_eq!(
        manager.models()[2].lifecycle_state().state,
        ModelState::Resident
    );
}

#[tokio::test]
async fn exclusive_share_and_max_resident_evict_unpinned_and_refuse_when_only_pinned_remain() {
    // 1. Exclusive (`share_bytes: None`) evicts unpinned resident on same device.
    let a = ManagedModel::resident_with_loader(
        "excl-a",
        LoadedModel::new(Arc::new(EchoGen("excl-a"))),
        1,
        ModelPolicy {
            pin: false,
            share_bytes: None,
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("excl-a"))))),
    )
    .with_device_key("gpu-excl");

    let b = ManagedModel::declared(
        "shared-b",
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("shared-b"))))),
    )
    .with_device_key("gpu-excl");

    let mgr = ModelManager::new(vec![a, b]);
    mgr.route("shared-b").wait_for_resident(None).await.unwrap();
    assert_eq!(mgr.models()[0].lifecycle_state().state, ModelState::Parked);
    assert_eq!(
        mgr.models()[1].lifecycle_state().state,
        ModelState::Resident
    );

    // 2. `max_resident = Some(1)` evicts unpinned resident even when budget has room.
    let m1 = ManagedModel::resident_with_loader(
        "cap-1",
        LoadedModel::new(Arc::new(EchoGen("cap-1"))).with_charged_bytes(GIB),
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("cap-1"))))),
    )
    .with_device_key("gpu-cap");

    let m2 = ManagedModel::declared(
        "cap-2",
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("cap-2"))).with_charged_bytes(GIB))),
    )
    .with_device_key("gpu-cap");

    let cap_mgr = ModelManager::new(vec![m1, m2])
        .with_device_budget("gpu-cap", Some(16 * GIB))
        .with_policy(ManagerPolicy {
            max_resident: Some(1),
            ..Default::default()
        });
    cap_mgr
        .route("cap-2")
        .wait_for_resident(None)
        .await
        .unwrap();
    assert_eq!(
        cap_mgr.models()[0].lifecycle_state().state,
        ModelState::Parked
    );
    assert_eq!(
        cap_mgr.models()[1].lifecycle_state().state,
        ModelState::Resident
    );

    // 3. Refuses cleanly when only pinned residents remain and does not invoke incoming loader.
    let incoming_calls = Arc::new(AtomicUsize::new(0));
    let incoming_calls_cl = incoming_calls.clone();
    let pinned = ManagedModel::resident_with_loader(
        "pinned-holder",
        LoadedModel::new(Arc::new(EchoGen("pinned-holder"))).with_charged_bytes(3 * GIB),
        1,
        ModelPolicy {
            pin: true,
            share_bytes: Some(3 * GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("pinned-holder"))))),
    )
    .with_device_key("gpu-pinned");

    let blocked = ManagedModel::declared(
        "blocked-model",
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(move || {
            incoming_calls_cl.fetch_add(1, Ordering::SeqCst);
            Ok(LoadedModel::new(Arc::new(EchoGen("blocked-model"))))
        }),
    )
    .with_device_key("gpu-pinned");

    let pinned_mgr =
        ModelManager::new(vec![pinned, blocked]).with_device_budget("gpu-pinned", Some(4 * GIB));
    let err = pinned_mgr
        .route("blocked-model")
        .wait_for_resident(None)
        .await
        .err()
        .expect("must refuse when only pinned models occupy budget");
    match err {
        WaitModelError::LoadFailed(msg) => {
            assert!(
                msg.contains("pinned-holder"),
                "error should name blocker: {msg}"
            );
            assert!(msg.contains("pinned"), "error should state pinned: {msg}");
        }
        other => panic!("expected LoadFailed, got {other:?}"),
    }
    assert_eq!(incoming_calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        pinned_mgr.models()[0].lifecycle_state().state,
        ModelState::Resident
    );
}

#[tokio::test]
async fn load_failure_after_parking_a_leaves_a_parked_and_reloads_a_on_next_request() {
    let a_loads = Arc::new(AtomicUsize::new(0));
    let a_loads_cl = a_loads.clone();
    let a = ManagedModel::resident_with_loader(
        "model-a",
        LoadedModel::new(Arc::new(EchoGen("model-a"))).with_charged_bytes(3 * GIB),
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(3 * GIB),
            ..Default::default()
        },
        Arc::new(move || {
            a_loads_cl.fetch_add(1, Ordering::SeqCst);
            Ok(LoadedModel::new(Arc::new(EchoGen("model-a"))).with_charged_bytes(3 * GIB))
        }),
    )
    .with_device_key("gpu-0");

    let b = ManagedModel::declared(
        "model-b",
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(3 * GIB),
            ..Default::default()
        },
        Arc::new(|| anyhow::bail!("vulkan shader compile failed")),
    )
    .with_device_key("gpu-0");

    let manager = ModelManager::new(vec![a, b]).with_device_budget("gpu-0", Some(4 * GIB));
    let state = AppState::from_manager(manager.clone(), Arc::new(Config::default()));
    let router = build_router(state);

    // Request for B parks A to make room, then B's load fails -> 503.
    let (status, body) = http_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(serde_json::json!({
            "model": "model-b",
            "messages": [{"role": "user", "content": "hi"}],
        })),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("vulkan shader compile failed"),
        "{body}"
    );

    // B is Failed with last_error; A stays Parked (not auto-reloaded).
    assert_eq!(
        manager.models()[1].lifecycle_state().state,
        ModelState::Failed("vulkan shader compile failed".into())
    );
    assert_eq!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Parked
    );
    assert_eq!(manager.models()[0].residency_snapshot().parks_evict, 1);
    assert_eq!(a_loads.load(Ordering::SeqCst), 0);

    // Next request for A reloads A normally and succeeds.
    let (status, body) = http_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(serde_json::json!({
            "model": "model-a",
            "messages": [{"role": "user", "content": "hi"}],
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Resident
    );
    assert_eq!(a_loads.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn poisoned_resident_marks_device_suspect_leaks_charge_and_refuses_new_loads() {
    let poisoned_flag = Arc::new(AtomicBool::new(false));
    let b_loads = Arc::new(AtomicUsize::new(0));
    let b_loads_cl = b_loads.clone();

    let a = ManagedModel::resident_with_loader(
        "poison-a",
        LoadedModel::new(Arc::new(PoisonableGen {
            name: "poison-a",
            poisoned: poisoned_flag.clone(),
        }))
        .with_charged_bytes(3 * GIB),
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(3 * GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("poison-a"))))),
    )
    .with_device_key("gpu-0");

    let b = ManagedModel::declared(
        "victim-b",
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(move || {
            b_loads_cl.fetch_add(1, Ordering::SeqCst);
            Ok(LoadedModel::new(Arc::new(EchoGen("victim-b"))))
        }),
    )
    .with_device_key("gpu-0");

    let c = ManagedModel::declared(
        "healthy-c",
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("healthy-c"))))),
    )
    .with_device_key("gpu-1");

    let manager = ModelManager::new(vec![a, b, c])
        .with_device_budget("gpu-0", Some(8 * GIB))
        .with_device_budget("gpu-1", Some(8 * GIB));
    let state = AppState::from_manager(manager.clone(), Arc::new(Config::default()));
    let router = build_router(state);

    // Poison A's backend.
    poisoned_flag.store(true, Ordering::SeqCst);

    // Loading B on gpu-0 detects A's poison, marks gpu-0 suspect, leaks A's 3 GiB, and refuses B.
    let err = manager
        .route("victim-b")
        .wait_for_resident(None)
        .await
        .err()
        .expect("load on suspect device must be refused");
    match err {
        WaitModelError::LoadFailed(msg) => {
            assert!(msg.contains("suspect"), "expected suspect error: {msg}");
            assert!(msg.contains("gpu-0"), "expected device name: {msg}");
        }
        other => panic!("expected LoadFailed, got {other:?}"),
    }
    assert_eq!(b_loads.load(Ordering::SeqCst), 0);
    assert!(matches!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Failed(_)
    ));

    // `/status` reports gpu-0 as suspect with 3 GiB leaked & charged, and gpu-1 healthy.
    let (code, status) = http_json(&router, "GET", "/status", None).await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(status["devices"]["gpu-0"]["suspect"], true);
    assert_eq!(status["devices"]["gpu-0"]["leaked_bytes"], 3 * GIB);
    assert_eq!(status["devices"]["gpu-0"]["charged_bytes"], 3 * GIB);
    assert_eq!(status["devices"]["gpu-1"]["suspect"], false);

    // `/health` returns 503 once any backend is poisoned.
    let health = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::SERVICE_UNAVAILABLE);

    // Model C on unaffected gpu-1 still loads cleanly.
    manager
        .route("healthy-c")
        .wait_for_resident(None)
        .await
        .unwrap();
    assert_eq!(
        manager.models()[2].lifecycle_state().state,
        ModelState::Resident
    );

    // Explicit `mark_poisoned` on gpu-1 also marks gpu-1 suspect and leaks its charge.
    assert!(manager.mark_poisoned("healthy-c", "gpu wait timed out"));
    let devices = manager.device_status();
    assert!(devices["gpu-1"].suspect);
    assert_eq!(devices["gpu-1"].leaked_bytes, 2 * GIB);
    assert_eq!(devices["gpu-1"].charged_bytes, 2 * GIB);
}

#[tokio::test]
async fn placement_drift_on_reload_drops_new_engine_and_transitions_to_failed() {
    let attempt = Arc::new(AtomicUsize::new(0));
    let drifted_dropped = Arc::new(AtomicBool::new(false));
    let missing_dropped = Arc::new(AtomicBool::new(false));
    let attempt_cl = attempt.clone();
    let drifted_dropped_cl = drifted_dropped.clone();
    let missing_dropped_cl = missing_dropped.clone();

    let model = ManagedModel::declared(
        "pinned-placement",
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(move || {
            let n = attempt_cl.fetch_add(1, Ordering::SeqCst) + 1;
            match n {
                1 | 2 => Ok(LoadedModel::new(Arc::new(EchoGen("pinned-placement")))
                    .with_placement(Some(PlacementFingerprint {
                        max_ctx: 8192,
                        prefill_chunk: Some(256),
                        kv_format: Some("F16/F16".into()),
                    }))),
                3 => Ok(LoadedModel::new(Arc::new(DropFlagGen {
                    name: "drifted",
                    dropped: drifted_dropped_cl.clone(),
                }))
                .with_placement(Some(PlacementFingerprint {
                    max_ctx: 4096,
                    prefill_chunk: Some(128),
                    kv_format: Some("Q8_0/Q8_0".into()),
                }))),
                _ => Ok(LoadedModel::new(Arc::new(DropFlagGen {
                    name: "missing-fp",
                    dropped: missing_dropped_cl.clone(),
                }))),
            }
        }),
    )
    .with_device_key("gpu-0");

    let manager = ModelManager::new(vec![model]);
    let entry = manager.route("pinned-placement");

    // 1. Initial load records placement.
    entry.wait_for_resident(None).await.unwrap();
    assert!(
        manager
            .park_model("pinned-placement", ParkReason::Evict)
            .await
    );

    // 2. Matching reload succeeds.
    entry.wait_for_resident(None).await.unwrap();
    assert_eq!(entry.residency_snapshot().loads, 2);
    assert!(
        manager
            .park_model("pinned-placement", ParkReason::Evict)
            .await
    );

    // 3. Drifted reload is refused, drops the newly loaded engine, and transitions to Failed.
    let err = entry
        .wait_for_resident(None)
        .await
        .err()
        .expect("drifted reload must be refused");
    match err {
        WaitModelError::LoadFailed(msg) => {
            assert!(msg.contains("context length"), "{msg}");
            assert!(msg.contains("prefill chunk"), "{msg}");
            assert!(msg.contains("KV format"), "{msg}");
        }
        other => panic!("expected LoadFailed, got {other:?}"),
    }
    assert!(
        drifted_dropped.load(Ordering::SeqCst),
        "newly loaded engine must be dropped when placement drifts"
    );
    let snap = entry.residency_snapshot();
    assert!(matches!(snap.state, ModelState::Failed(_)));
    assert!(!snap.has_engine);
    assert!(
        snap.last_error
            .as_deref()
            .is_some_and(|m| m.contains("drifted"))
    );

    // 4. Reload returning `None` when a placement fingerprint was previously recorded is also
    //    refused, drops the newly loaded engine, and stays Failed.
    let err = entry
        .wait_for_resident(None)
        .await
        .err()
        .expect("reload without placement fingerprint must be refused");
    match err {
        WaitModelError::LoadFailed(msg) => {
            assert!(msg.contains("placement fingerprint"), "{msg}");
        }
        other => panic!("expected LoadFailed, got {other:?}"),
    }
    assert!(
        missing_dropped.load(Ordering::SeqCst),
        "newly loaded engine must be dropped when reload omits placement fingerprint"
    );
    assert!(matches!(
        entry.residency_snapshot().state,
        ModelState::Failed(_)
    ));
}

#[tokio::test]
async fn park_timeout_leaks_charge_and_marks_device_suspect() {
    let (drop_started_tx, drop_started_rx) = mpsc::channel::<()>();
    let (drop_release_tx, drop_release_rx) = mpsc::channel::<()>();
    let drop_finished = Arc::new(AtomicBool::new(false));

    let stuck_engine: Arc<dyn ChatGenerator> = Arc::new(BlockingDropGen {
        drop_started: Mutex::new(Some(drop_started_tx)),
        drop_release: Mutex::new(drop_release_rx),
        drop_finished,
    });
    let a = ManagedModel::resident_with_loader(
        "stuck-park",
        LoadedModel::new(stuck_engine).with_charged_bytes(2 * GIB),
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            park_timeout: Some(Duration::from_millis(40)),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("stuck-park"))))),
    )
    .with_device_key("gpu-hang");

    let b = ManagedModel::declared(
        "next-after-hang",
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("next-after-hang"))))),
    )
    .with_device_key("gpu-hang");

    let manager = ModelManager::new(vec![a, b]).with_device_budget("gpu-hang", Some(4 * GIB));

    // Park A: its drop hangs past 40ms -> returns false, leaks 2 GiB, marks gpu-hang suspect.
    let parked = manager.park_model("stuck-park", ParkReason::Evict).await;
    assert!(!parked);
    tokio::task::spawn_blocking(move || drop_started_rx.recv().unwrap())
        .await
        .unwrap();

    let devices = manager.device_status();
    assert!(devices["gpu-hang"].suspect);
    assert_eq!(devices["gpu-hang"].leaked_bytes, 2 * GIB);
    assert_eq!(devices["gpu-hang"].charged_bytes, 2 * GIB);
    assert_eq!(
        manager.models()[0].residency_snapshot().parks_evict,
        0,
        "timed-out park must not increment parks_evict"
    );
    assert!(matches!(
        manager.models()[0].lifecycle_state().state,
        ModelState::Failed(_)
    ));

    // Loading B on gpu-hang is now refused because the device is suspect.
    let err = manager
        .route("next-after-hang")
        .wait_for_resident(None)
        .await
        .err()
        .expect("load on suspect device must be refused");
    assert!(matches!(err, WaitModelError::LoadFailed(ref m) if m.contains("suspect")));

    // Release the blocked drop thread cleanly before the test exits.
    let _ = drop_release_tx.send(());
}

#[tokio::test]
async fn load_waits_for_in_flight_sibling_teardown_and_refuses_if_sibling_park_times_out() {
    // Part 1: Model B loads while Model A is mid-park on the same device -> B waits for A's
    // teardown to complete before invoking B's loader.
    let (drop_started_tx, drop_started_rx) = mpsc::channel::<()>();
    let (drop_release_tx, drop_release_rx) = mpsc::channel::<()>();
    let a_drop_finished = Arc::new(AtomicBool::new(false));
    let b_saw_a_dropped = Arc::new(AtomicBool::new(false));

    let a_engine: Arc<dyn ChatGenerator> = Arc::new(BlockingDropGen {
        drop_started: Mutex::new(Some(drop_started_tx)),
        drop_release: Mutex::new(drop_release_rx),
        drop_finished: a_drop_finished.clone(),
    });
    let a = ManagedModel::resident_with_loader(
        "mid-park-a",
        LoadedModel::new(a_engine).with_charged_bytes(2 * GIB),
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("mid-park-a"))))),
    )
    .with_device_key("gpu-race");

    let a_drop_finished_cl = a_drop_finished.clone();
    let b_saw_a_dropped_cl = b_saw_a_dropped.clone();
    let b = ManagedModel::declared(
        "incoming-b",
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(move || {
            b_saw_a_dropped_cl.store(a_drop_finished_cl.load(Ordering::SeqCst), Ordering::SeqCst);
            Ok(LoadedModel::new(Arc::new(EchoGen("incoming-b"))).with_charged_bytes(2 * GIB))
        }),
    )
    .with_device_key("gpu-race");

    let manager = ModelManager::new(vec![a, b]).with_device_budget("gpu-race", Some(4 * GIB));

    // Start parking A independently (without holding load_gate).
    let mgr_cl = manager.clone();
    let park_task =
        tokio::spawn(async move { mgr_cl.park_model("mid-park-a", ParkReason::Idle).await });
    tokio::task::spawn_blocking(move || drop_started_rx.recv().unwrap())
        .await
        .unwrap();

    // Start loading B on the same device while A is mid-teardown.
    let b_entry = manager.route("incoming-b");
    let load_task = tokio::spawn(async move { b_entry.wait_for_resident(None).await });

    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(
        !load_task.is_finished(),
        "B must wait for sibling A's in-flight teardown on the same device"
    );

    drop_release_tx.send(()).unwrap();
    assert!(park_task.await.unwrap());
    assert!(load_task.await.unwrap().is_ok());
    assert!(
        b_saw_a_dropped.load(Ordering::SeqCst),
        "B's loader must only run after sibling A finished dropping"
    );

    // Part 2: Sibling A is mid-park with `park_timeout`, hits the timeout while B waits ->
    // device becomes suspect and B's load is refused without invoking B's loader.
    let (hang_started_tx, hang_started_rx) = mpsc::channel::<()>();
    let (hang_release_tx, hang_release_rx) = mpsc::channel::<()>();
    let hang_finished = Arc::new(AtomicBool::new(false));
    let b2_loads = Arc::new(AtomicUsize::new(0));
    let b2_loads_cl = b2_loads.clone();

    let a2 = ManagedModel::resident_with_loader(
        "mid-park-hang",
        LoadedModel::new(Arc::new(BlockingDropGen {
            drop_started: Mutex::new(Some(hang_started_tx)),
            drop_release: Mutex::new(hang_release_rx),
            drop_finished: hang_finished,
        }))
        .with_charged_bytes(2 * GIB),
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            park_timeout: Some(Duration::from_millis(60)),
            ..Default::default()
        },
        Arc::new(|| Ok(LoadedModel::new(Arc::new(EchoGen("mid-park-hang"))))),
    )
    .with_device_key("gpu-race-hang");

    let b2 = ManagedModel::declared(
        "incoming-b2",
        1,
        ModelPolicy {
            pin: false,
            share_bytes: Some(2 * GIB),
            ..Default::default()
        },
        Arc::new(move || {
            b2_loads_cl.fetch_add(1, Ordering::SeqCst);
            Ok(LoadedModel::new(Arc::new(EchoGen("incoming-b2"))))
        }),
    )
    .with_device_key("gpu-race-hang");

    let hang_mgr =
        ModelManager::new(vec![a2, b2]).with_device_budget("gpu-race-hang", Some(4 * GIB));

    let hang_mgr_cl = hang_mgr.clone();
    let hang_park = tokio::spawn(async move {
        hang_mgr_cl
            .park_model("mid-park-hang", ParkReason::Idle)
            .await
    });
    tokio::task::spawn_blocking(move || hang_started_rx.recv().unwrap())
        .await
        .unwrap();

    // Load B2 while A2 is mid-park; A2 times out after 60ms and marks gpu-race-hang suspect.
    let err = hang_mgr
        .route("incoming-b2")
        .wait_for_resident(None)
        .await
        .err()
        .expect("B2 must be refused when sibling A2 hits park_timeout");
    assert!(!hang_park.await.unwrap());
    assert!(matches!(err, WaitModelError::LoadFailed(ref m) if m.contains("suspect")));
    assert_eq!(b2_loads.load(Ordering::SeqCst), 0);
    assert_eq!(hang_mgr.models()[0].residency_snapshot().parks_idle, 0);

    let _ = hang_release_tx.send(());
}
