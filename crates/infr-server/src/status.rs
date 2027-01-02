//! `GET /status`: one JSON snapshot of the running server — each hosted model's backend, device,
//! context window, slots and device memory, plus the request gauges. It answers what an OpenAI
//! client cannot ask: where is this model running, and how much room is left there.
//!
//! The request asks each generator for its figures as it arrives, and none waits for a
//! generation: a serialised model's device and context are the copies taken between generations.
//! Fields a backend cannot report are `null`, never a zero that would read as a measurement.

use axum::{
    Json,
    extract::State,
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use serde::Serialize;
use std::{collections::BTreeMap, sync::atomic::Ordering};

use crate::{AppState, DeviceStatusSnapshot, ServeStats, auth_gate, openai_response};

/// Where a generator runs and how much room it has there, as [`crate::ChatGenerator::status`]
/// reports it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GeneratorStatus {
    /// The backend serving the model: `"vulkan"`, `"cpu"` or `"metal"`.
    pub backend: &'static str,
    /// The physical device's name, when the backend binds one.
    pub device: Option<String>,
    /// The context window each slot holds, in tokens.
    pub ctx_per_slot: Option<usize>,
    /// The device's memory as this process sees it.
    pub memory: Option<DeviceMemory>,
}

/// A device memory snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DeviceMemory {
    /// Total bytes in the memory budget in force (the configured limit when `INFR_MAX_VRAM` /
    /// `kernels.vulkan.max_vram` lowers it below the device's real total, otherwise
    /// `device_total_bytes`). On Metal it is the recommended working set.
    pub total_bytes: u64,
    /// What this process could still allocate within the budget in force, by the driver's own
    /// budget or the host's free memory, which account for other processes' use. On Metal it is
    /// the budget less this process's own allocations. For a diffusion model on Vulkan it leaves
    /// out the empty blocks the backend's pool holds.
    pub available_bytes: u64,
    /// The device's real total memory in bytes, before any `INFR_MAX_VRAM` cap. On a Metal device
    /// with memory of its own, only the recommended working set is known.
    pub device_total_bytes: u64,
    /// The configured `INFR_MAX_VRAM` (`kernels.vulkan.max_vram`) resolved to bytes against
    /// `device_total_bytes`, or `None` (JSON `null`) when no limit is configured. Present even
    /// when it is at or above `device_total_bytes` and therefore does not cap `total_bytes`.
    pub limit_bytes: Option<u64>,
    /// `false` when the driver has no live budget to report, so `available_bytes` is only the
    /// heap size and does not move as memory is used.
    pub live: bool,
    /// The device shares system memory (an integrated GPU), so both figures cover that pool.
    pub unified: bool,
}

#[derive(Serialize)]
struct StatusResponse {
    version: &'static str,
    uptime_seconds: f64,
    requests: Requests,
    devices: BTreeMap<String, DeviceStatusSnapshot>,
    models: Vec<ModelStatus>,
}

#[derive(Serialize)]
struct Requests {
    running: u64,
    waiting: u64,
}

#[derive(Serialize)]
struct ModelStatus {
    id: String,
    state: &'static str,
    pinned: bool,
    share_bytes: Option<u64>,
    charged_bytes: u64,
    last_used_secs_ago: Option<f64>,
    loads: u64,
    last_load_seconds: Option<f64>,
    last_error: Option<String>,
    slots: Slots,
    /// Per-model request and token counters; omitted for a single-model server where the
    /// top-level figures already cover that model.
    #[serde(skip_serializing_if = "Option::is_none")]
    stats: Option<ModelStats>,
    /// Absent only for a state built without a generator (tests) or when not resident.
    #[serde(flatten)]
    generator: Option<GeneratorStatus>,
}

#[derive(Serialize)]
struct ModelStats {
    requests: ModelRequests,
    tokens: ModelTokens,
    prefill_seconds: f64,
    decode_seconds: f64,
}

#[derive(Serialize)]
struct ModelRequests {
    running: u64,
    waiting: u64,
    ok: u64,
    error: u64,
    cancelled: u64,
}

#[derive(Serialize)]
struct ModelTokens {
    prompt: u64,
    cached_prompt: u64,
    generation: u64,
}

impl ModelStats {
    fn from_serve_stats(stats: &ServeStats) -> Self {
        let snap = stats.lifetime.snapshot();
        Self {
            requests: ModelRequests {
                running: stats.active.load(Ordering::Relaxed),
                waiting: stats.queued.load(Ordering::Relaxed),
                ok: snap.ok,
                error: snap.failed,
                cancelled: snap.cancelled,
            },
            tokens: ModelTokens {
                prompt: snap.prompt_tokens,
                cached_prompt: snap.cached_prompt_tokens,
                generation: snap.gen_tokens,
            },
            prefill_seconds: snap.prefill_nanos as f64 / 1e9,
            decode_seconds: snap.decode_nanos as f64 / 1e9,
        }
    }
}

#[derive(Serialize)]
struct Slots {
    total: usize,
    busy: usize,
}

/// Gated by the API key like `/v1/models`: it names every model and the hardware under them.
pub async fn status_handler(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(denied) = auth_gate(&state.cfg, &headers) {
        return openai_response(&denied);
    }
    let devices = state.manager.device_status();
    let models = state.manager.models();
    let multi = models.len() > 1;
    Json(StatusResponse {
        version: env!("CARGO_PKG_VERSION"),
        uptime_seconds: state.started.elapsed().as_secs_f64(),
        requests: Requests {
            running: state.stats.active.load(Ordering::Relaxed),
            waiting: state.stats.queued.load(Ordering::Relaxed),
        },
        devices,
        models: models
            .iter()
            .map(|m| {
                let res = m.residency_snapshot();
                ModelStatus {
                    id: m.id.to_string(),
                    state: res.state.as_str(),
                    pinned: res.pinned,
                    share_bytes: res.share_bytes,
                    charged_bytes: res.charged_bytes,
                    last_used_secs_ago: res.last_used_secs_ago,
                    loads: res.loads,
                    last_load_seconds: res.last_load_seconds,
                    last_error: res.last_error,
                    slots: Slots {
                        total: m.slot_capacity(),
                        busy: m.busy(),
                    },
                    stats: multi.then(|| ModelStats::from_serve_stats(&m.stats)),
                    generator: m.resident_engine().map(|e| e.status()),
                }
            })
            .collect(),
    })
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::{DeviceMemory, GeneratorStatus};
    use crate::{AppState, ChatGenerator, Config, build_router};
    use axum::{body::Body, http::Request, http::StatusCode};
    use http_body_util::BodyExt;
    use std::sync::{Arc, atomic::AtomicBool};
    use tower::ServiceExt;

    async fn get_status(state: AppState, auth: Option<&str>) -> (StatusCode, serde_json::Value) {
        let mut b = Request::builder().uri("/status");
        if let Some(a) = auth {
            b = b.header("authorization", a);
        }
        let resp = build_router(state)
            .oneshot(b.body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    struct MemoryStatusGen {
        device: &'static str,
        memory: DeviceMemory,
    }

    impl ChatGenerator for MemoryStatusGen {
        fn status(&self) -> GeneratorStatus {
            GeneratorStatus {
                backend: "vulkan",
                device: Some(self.device.to_string()),
                ctx_per_slot: Some(4096),
                memory: Some(self.memory),
            }
        }

        fn vocab_size(&self) -> usize {
            16
        }

        fn chat(
            &self,
            _messages: &[infr_chat::ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&crate::ToolChoice>,
            _params: &crate::GenParams,
            _cancel: &Arc<AtomicBool>,
            _on_delta: &mut dyn FnMut(infr_chat::Delta),
        ) -> anyhow::Result<crate::ChatOutcome> {
            unreachable!("status-only test fixture")
        }
    }

    /// Each model carries its own generator's report and its live slot occupancy.
    #[tokio::test]
    async fn every_model_reports_its_generator_and_slots() {
        let a: Arc<dyn ChatGenerator> = Arc::new(crate::tests::EchoGen("alpha"));
        let b: Arc<dyn ChatGenerator> = Arc::new(crate::tests::EchoGen("beta"));
        let state = AppState::multi(
            vec![("alpha".into(), a, 2), ("beta".into(), b, 1)],
            Arc::new(Config::default()),
        );
        let _held = state.manager.models()[1]
            .slots
            .clone()
            .acquire_owned()
            .await
            .unwrap();

        let (code, v) = get_status(state, None).await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(v["version"], env!("CARGO_PKG_VERSION"));
        assert!(v["uptime_seconds"].as_f64().unwrap() >= 0.0);
        assert_eq!(v["requests"]["running"], 0);
        let models = v["models"].as_array().unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0]["id"], "alpha");
        assert_eq!(models[0]["device"], "dev-alpha");
        assert_eq!(models[0]["backend"], "vulkan");
        assert_eq!(models[0]["ctx_per_slot"], 4096);
        assert_eq!(models[0]["memory"]["total_bytes"], 8u64 << 30);
        assert_eq!(models[0]["memory"]["available_bytes"], 6u64 << 30);
        assert_eq!(models[0]["memory"]["device_total_bytes"], 8u64 << 30);
        assert!(models[0]["memory"]["limit_bytes"].is_null());
        assert_eq!(models[0]["memory"]["live"], true);
        assert_eq!(models[0]["memory"]["unified"], false);
        assert_eq!(models[0]["slots"]["total"], 2);
        assert_eq!(models[0]["slots"]["busy"], 0);
        assert_eq!(models[1]["device"], "dev-beta");
        assert_eq!(models[1]["slots"]["busy"], 1);
    }

    /// `/status` keeps `total_bytes` and `available_bytes` as the budget in force and exposes
    /// `device_total_bytes` and `limit_bytes` (`null` when unset, numeric when set — both when
    /// capping and when non-binding).
    #[tokio::test]
    async fn status_reports_device_total_and_configured_limit() {
        const GIB: u64 = 1 << 30;
        let unlimited: Arc<dyn ChatGenerator> = Arc::new(MemoryStatusGen {
            device: "dev-unlimited",
            memory: DeviceMemory {
                total_bytes: 24 * GIB,
                available_bytes: 20 * GIB,
                device_total_bytes: 24 * GIB,
                limit_bytes: None,
                live: true,
                unified: false,
            },
        });
        let capped: Arc<dyn ChatGenerator> = Arc::new(MemoryStatusGen {
            device: "dev-capped",
            memory: DeviceMemory {
                total_bytes: 6 * GIB,
                available_bytes: 2 * GIB,
                device_total_bytes: 24 * GIB,
                limit_bytes: Some(6 * GIB),
                live: true,
                unified: false,
            },
        });
        let non_binding: Arc<dyn ChatGenerator> = Arc::new(MemoryStatusGen {
            device: "dev-high-limit",
            memory: DeviceMemory {
                total_bytes: 16 * GIB,
                available_bytes: 16 * GIB,
                device_total_bytes: 16 * GIB,
                limit_bytes: Some(32 * GIB),
                live: false,
                unified: true,
            },
        });
        let state = AppState::multi(
            vec![
                ("unlimited".into(), unlimited, 1),
                ("capped".into(), capped, 1),
                ("high-limit".into(), non_binding, 1),
            ],
            Arc::new(Config::default()),
        );

        let (code, v) = get_status(state, None).await;
        assert_eq!(code, StatusCode::OK);
        let models = v["models"].as_array().unwrap();
        assert_eq!(models.len(), 3);

        let m0 = &models[0]["memory"];
        assert_eq!(m0["total_bytes"], 24 * GIB);
        assert_eq!(m0["available_bytes"], 20 * GIB);
        assert_eq!(m0["device_total_bytes"], 24 * GIB);
        assert!(m0["limit_bytes"].is_null());
        assert_eq!(m0["live"], true);
        assert_eq!(m0["unified"], false);

        let m1 = &models[1]["memory"];
        assert_eq!(m1["total_bytes"], 6 * GIB);
        assert_eq!(m1["available_bytes"], 2 * GIB);
        assert_eq!(m1["device_total_bytes"], 24 * GIB);
        assert_eq!(m1["limit_bytes"], 6 * GIB);
        assert_eq!(m1["live"], true);
        assert_eq!(m1["unified"], false);

        let m2 = &models[2]["memory"];
        assert_eq!(m2["total_bytes"], 16 * GIB);
        assert_eq!(m2["available_bytes"], 16 * GIB);
        assert_eq!(m2["device_total_bytes"], 16 * GIB);
        assert_eq!(m2["limit_bytes"], 32 * GIB);
        assert_eq!(m2["live"], false);
        assert_eq!(m2["unified"], true);
    }

    #[tokio::test]
    async fn status_needs_the_api_key_when_one_is_set() {
        let mut cfg = Config::default();
        cfg.serve.api_keys = Some(vec!["s3cret".into()]);
        let state = AppState::headless("hidden-model", Arc::new(cfg));

        let (code, v) = get_status(state.clone(), None).await;
        assert_eq!(code, StatusCode::UNAUTHORIZED);
        assert!(!v.to_string().contains("hidden-model"));

        let (code, v) = get_status(state, Some("Bearer s3cret")).await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(v["models"][0]["id"], "hidden-model");
    }

    #[tokio::test]
    async fn single_model_status_omits_per_model_stats() {
        let a: Arc<dyn ChatGenerator> = Arc::new(crate::tests::EchoGen("alpha"));
        let state = AppState::new(a, "alpha", 2, Arc::new(Config::default()));
        let (code, v) = get_status(state, None).await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(v["requests"]["running"], 0);
        assert_eq!(v["requests"]["waiting"], 0);
        assert!(v["models"][0].get("stats").is_none(), "{v}");
    }

    #[tokio::test]
    async fn multi_model_status_reports_per_model_stats_matching_counters() {
        let a: Arc<dyn ChatGenerator> = Arc::new(crate::tests::EchoGen("alpha"));
        let b: Arc<dyn ChatGenerator> = Arc::new(crate::tests::EchoGen("beta"));
        let state = AppState::multi(
            vec![("alpha".into(), a, 2), ("beta".into(), b, 1)],
            Arc::new(Config::default()),
        );

        let count_a = crate::RequestCount::with_model(
            1,
            "/v1/chat/completions",
            "alpha".into(),
            state.stats.clone(),
            state.manager.models()[0].stats.clone(),
        );
        let count_b = crate::RequestCount::with_model(
            2,
            "/v1/completions",
            "beta".into(),
            state.stats.clone(),
            state.manager.models()[1].stats.clone(),
        );
        let mut rec_a = crate::ReqTally::new().finish(
            crate::ChatOutcome {
                finish: crate::Finish::Stop,
                prompt_tokens: 30,
                cached_tokens: 10,
                completion_tokens: 7,
                ..Default::default()
            },
            crate::Finish::Stop,
        );
        rec_a.prefill = std::time::Duration::from_millis(120);
        rec_a.decode = std::time::Duration::from_millis(380);
        rec_a.total = std::time::Duration::from_millis(500);
        assert!(count_a.completed(&rec_a));

        let count_a_fail = crate::RequestCount::with_model(
            3,
            "/v1/chat/completions",
            "alpha".into(),
            state.stats.clone(),
            state.manager.models()[0].stats.clone(),
        );
        assert!(count_a_fail.failed());

        count_b.cancelled();

        let _active_a = crate::ActiveGuard::for_count(&count_a);
        let _queued_b = crate::QueuedGuard::for_count(&count_b);

        let (code, v) = get_status(state, None).await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(v["requests"]["running"], 1);
        assert_eq!(v["requests"]["waiting"], 1);

        let sa = &v["models"][0]["stats"];
        assert_eq!(sa["requests"]["running"], 1);
        assert_eq!(sa["requests"]["waiting"], 0);
        assert_eq!(sa["requests"]["ok"], 1);
        assert_eq!(sa["requests"]["error"], 1);
        assert_eq!(sa["requests"]["cancelled"], 0);
        assert_eq!(sa["tokens"]["prompt"], 20);
        assert_eq!(sa["tokens"]["cached_prompt"], 10);
        assert_eq!(sa["tokens"]["generation"], 7);
        assert!((sa["prefill_seconds"].as_f64().unwrap() - 0.12).abs() < 1e-9);
        assert!((sa["decode_seconds"].as_f64().unwrap() - 0.38).abs() < 1e-9);

        let sb = &v["models"][1]["stats"];
        assert_eq!(sb["requests"]["running"], 0);
        assert_eq!(sb["requests"]["waiting"], 1);
        assert_eq!(sb["requests"]["ok"], 0);
        assert_eq!(sb["requests"]["error"], 0);
        assert_eq!(sb["requests"]["cancelled"], 1);
        assert_eq!(sb["tokens"]["prompt"], 0);
        assert_eq!(sb["tokens"]["cached_prompt"], 0);
        assert_eq!(sb["tokens"]["generation"], 0);
    }
}
