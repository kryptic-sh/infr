//! Unit tests for [`crate::manager`]: lifecycle state snapshots, pin policy, lock-free engine
//! access across `.await`, and replica-group routing.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use super::{ManagedModel, ModelManager, ModelState, ModelStateSnapshot};
use crate::{ChatGenerator, tests::EchoGen};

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
