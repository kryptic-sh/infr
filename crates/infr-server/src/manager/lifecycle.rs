//! Lazy model loading, wait-for-model queue, park invariant, and idle-park sweeping.

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use super::{
    ManagedModel, ModelManager, ModelResidencySnapshot, ModelState, ParkReason, ResidentEngine,
    ledger,
};
use crate::ChatGenerator;

/// Why waiting for a model to become resident failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WaitModelError {
    /// The process shutdown latch was set before or during the load.
    ShuttingDown,
    /// The request's wall-clock deadline expired while waiting for the model to load.
    Timeout,
    /// Loading the model failed with this error message.
    LoadFailed(String),
    /// The model has no loader attached (headless test state).
    NoLoader,
}

/// RAII guard for [`ManagedModel::waiting_model`]: incremented when a request enters the
/// wait-for-model stage and decremented on drop, including cancellation or timeout.
struct WaitingModelGuard {
    counter: Arc<AtomicUsize>,
}

impl WaitingModelGuard {
    fn new(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self { counter }
    }
}

impl Drop for WaitingModelGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}

/// RAII guard for [`super::ManagedState::parking`]: clears `parking` and wakes waiters when the
/// detached engine finishes dropping (including on unwind or if the caller of `park` is aborted).
struct ParkingGuard {
    model: ManagedModel,
}

impl Drop for ParkingGuard {
    fn drop(&mut self) {
        let mut guard = self.model.lock_state();
        guard.parking = false;
        self.model
            .state_epoch
            .send_modify(|e| *e = e.wrapping_add(1));
    }
}

impl ManagedModel {
    /// Point-in-time residency snapshot for `/status`, `/metrics`, and tests.
    pub fn residency_snapshot(&self) -> ModelResidencySnapshot {
        self.residency_snapshot_at(Instant::now())
    }

    pub(crate) fn residency_snapshot_at(&self, now: Instant) -> ModelResidencySnapshot {
        self.sync_poisoned();
        let guard = self.lock_state();
        let last_used_secs_ago = guard
            .last_used
            .map(|t| now.saturating_duration_since(t).as_secs_f64());
        ModelResidencySnapshot {
            state: guard.lifecycle.clone(),
            pinned: self.pinned,
            has_engine: guard.resident.is_some(),
            share_bytes: self.share_bytes,
            charged_bytes: guard.charged_bytes,
            last_used_secs_ago,
            loads: guard.loads_total,
            parks_idle: guard.parks_idle,
            parks_evict: guard.parks_evict,
            load_seconds_total: guard.load_seconds_total,
            last_load_seconds: guard.last_load_seconds,
            last_error: guard.last_error.clone(),
            waiting_model: self.waiting_model(),
        }
    }

    /// Check whether this model's resident engine reports `poisoned() == true`, and if so
    /// transition it to [`ModelState::Failed`], leak its charged bytes in the device ledger, and
    /// mark its device `suspect`.
    pub(super) fn sync_poisoned(&self) -> bool {
        let engine_poisoned = {
            let guard = self.lock_state();
            if guard.poisoned {
                return true;
            }
            guard.resident.as_ref().map(ResidentEngine::clone_generator)
        };
        if engine_poisoned.is_some_and(|e| e.poisoned()) {
            self.mark_poisoned("resident backend is poisoned");
            return true;
        }
        false
    }

    /// Mark this model replica as poisoned: transition to [`ModelState::Failed`], retain its
    /// charged bytes as permanently leaked in its device ledger, and mark that device `suspect`.
    pub fn mark_poisoned(&self, reason: impl Into<String>) {
        let reason = reason.into();
        let (newly_poisoned, leaked, detached) = {
            let mut guard = self.lock_state();
            if guard.poisoned {
                return;
            }
            guard.poisoned = true;
            let leaked = if guard.charged_bytes > 0 {
                guard.charged_bytes
            } else if guard.resident.is_some() {
                self.share_bytes.unwrap_or(0)
            } else {
                0
            };
            let detached = guard.resident.take();
            guard.lifecycle = ModelState::Failed(reason.clone());
            guard.last_error = Some(reason.clone());
            guard.last_failed_at = Some(Instant::now());
            guard.max_ctx = None;
            guard.charged_bytes = 0;
            self.state_epoch.send_modify(|e| *e = e.wrapping_add(1));
            (true, leaked, detached)
        };
        if newly_poisoned {
            self.ctx.mark_device_suspect(self.device_key(), leaked);
            tracing::error!(
                model = &*self.id,
                device = self.device_key(),
                leaked_bytes = leaked,
                error = %reason,
                "resident model poisoned; leaking charge and marking device suspect"
            );
        }
        drop(detached);
    }

    /// Record that this model is being used right now (updates `last_used`).
    pub(crate) fn touch_last_used(&self) {
        self.lock_state().last_used = Some(Instant::now());
    }

    /// Wait until this model is `Resident`, triggering a serialized lazy load if it is currently
    /// `Declared`, `Parked`, or eligible to retry from `Failed`.
    ///
    /// Never holds the state mutex across `.await` or blocking work. Cancelling (dropping) the
    /// returned future decrements `waiting_model` immediately while any in-flight load completes
    /// in the background.
    ///
    /// # Errors
    ///
    /// Returns [`WaitModelError::ShuttingDown`], [`WaitModelError::Timeout`],
    /// [`WaitModelError::LoadFailed`], or [`WaitModelError::NoLoader`].
    pub async fn wait_for_resident(
        &self,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<Arc<dyn ChatGenerator>, WaitModelError> {
        self.wait_for_resident_holding(deadline, None).await
    }

    /// [`Self::wait_for_resident`] for a request holding the idle-exit lease `lease`: a load it
    /// starts keeps a clone until it ends, whether or not anyone still waits for it.
    pub(crate) async fn wait_for_resident_holding(
        &self,
        deadline: Option<tokio::time::Instant>,
        lease: Option<&crate::idle::Guard>,
    ) -> Result<Arc<dyn ChatGenerator>, WaitModelError> {
        // Fast path: already resident and healthy, avoid touching `waiting_model` or watch.
        if !self.sync_poisoned()
            && let Some(engine) = self.resident_engine()
        {
            self.touch_last_used();
            return Ok(engine);
        }

        let _waiting = WaitingModelGuard::new(self.waiting_model.clone());
        let mut rx = self.state_epoch.subscribe();
        let mut waited_for_load = false;

        loop {
            if deadline.is_some_and(|at| tokio::time::Instant::now() >= at) {
                return Err(WaitModelError::Timeout);
            }

            {
                let mut guard = self.lock_state();
                // Mark the current epoch as seen while holding the state lock so any subsequent
                // transition's `send_modify` (also under the state lock) cannot be missed.
                let _ = *rx.borrow_and_update();

                if guard.parking {
                    // Wait for the in-flight engine teardown to complete before starting a new
                    // load so two backends are never alive on the device at once.
                } else {
                    match &guard.lifecycle {
                        ModelState::Resident => {
                            guard.last_used = Some(Instant::now());
                            if let Some(resident) = &guard.resident {
                                return Ok(resident.clone_generator());
                            }
                            return Err(WaitModelError::NoLoader);
                        }
                        ModelState::Loading => {
                            waited_for_load = true;
                        }
                        ModelState::Failed(msg) => {
                            if guard.poisoned || waited_for_load {
                                return Err(WaitModelError::LoadFailed(msg.clone()));
                            }
                            if infr_core::shutdown::shutdown_requested() {
                                return Err(WaitModelError::ShuttingDown);
                            }
                            if guard
                                .last_failed_at
                                .is_some_and(|t| t.elapsed() < self.retry_backoff)
                            {
                                return Err(WaitModelError::LoadFailed(msg.clone()));
                            }
                            if self.loader.is_none() {
                                return Err(WaitModelError::NoLoader);
                            }
                            guard.lifecycle = ModelState::Loading;
                            self.spawn_load_task(lease.cloned());
                            waited_for_load = true;
                        }
                        ModelState::Declared | ModelState::Parked => {
                            if infr_core::shutdown::shutdown_requested() {
                                return Err(WaitModelError::ShuttingDown);
                            }
                            if self.loader.is_none() {
                                return Err(WaitModelError::NoLoader);
                            }
                            guard.lifecycle = ModelState::Loading;
                            self.spawn_load_task(lease.cloned());
                            waited_for_load = true;
                        }
                    }
                }
            }

            let changed = match deadline {
                None => rx.changed().await.map_err(|_| WaitModelError::ShuttingDown),
                Some(at) => match tokio::time::timeout_at(at, rx.changed()).await {
                    Ok(res) => res.map_err(|_| WaitModelError::ShuttingDown),
                    Err(_elapsed) => return Err(WaitModelError::Timeout),
                },
            };
            changed?;
        }
    }

    /// Spawn the detached load task so a load whose waiters all cancel still completes cleanly.
    fn spawn_load_task(&self, lease: Option<crate::idle::Guard>) {
        let model = self.clone();
        tokio::spawn(async move {
            // Dropped however the load ends: a loading server is not an idle one.
            let _lease = lease;
            let _gate = model.ctx.load_gate.lock().await;

            if infr_core::shutdown::shutdown_requested() {
                let mut guard = model.lock_state();
                if matches!(guard.lifecycle, ModelState::Loading) {
                    guard.lifecycle = ModelState::Parked;
                }
                model.state_epoch.send_modify(|e| *e = e.wrapping_add(1));
                return;
            }

            let Some(loader) = model.loader.clone() else {
                let mut guard = model.lock_state();
                if matches!(guard.lifecycle, ModelState::Loading) {
                    guard.lifecycle = ModelState::Parked;
                }
                model.state_epoch.send_modify(|e| *e = e.wrapping_add(1));
                return;
            };

            // Enforce device health, exclusive-device rules, `max_resident`, and `budget_bytes`,
            // evicting LRU unpinned idle siblings on the same device before invoking the loader.
            if let Err(msg) = ledger::prepare_device_for_load(&model).await {
                tracing::error!(
                    model = &*model.id,
                    device = model.device_key(),
                    error = %msg,
                    "refused model load before invoking loader"
                );
                let mut guard = model.lock_state();
                guard.lifecycle = ModelState::Failed(msg.clone());
                guard.resident = None;
                guard.max_ctx = None;
                guard.charged_bytes = 0;
                guard.last_error = Some(msg);
                guard.last_failed_at = Some(Instant::now());
                model.state_epoch.send_modify(|e| *e = e.wrapping_add(1));
                return;
            }

            let started = Instant::now();
            let result = tokio::task::spawn_blocking(move || loader.load()).await;
            let elapsed = started.elapsed().as_secs_f64();

            // Resolve metadata and error formatting outside the manager state mutex.
            let outcome = match result {
                Ok(Ok(loaded)) => {
                    let max_ctx = loaded.max_ctx.or_else(|| loaded.engine.context_length());
                    Ok((loaded, max_ctx))
                }
                Ok(Err(e)) => Err(format!("{e:#}")),
                Err(join_err) => Err(format!("model load task panicked: {join_err}")),
            };

            match outcome {
                Ok((loaded, max_ctx)) => {
                    // Reject reloads whose placement drifted from the first successful load (or
                    // failed to report a placement fingerprint when one was previously recorded),
                    // dropping the newly loaded engine outside the state mutex.
                    let expected_placement = model.lock_state().recorded_placement.clone();
                    let placement_drift =
                        match (expected_placement.as_ref(), loaded.placement.as_ref()) {
                            (Some(expected), Some(actual)) => expected.drift_reason(actual),
                            (Some(_), None) => {
                                Some("reload did not report a placement fingerprint".to_string())
                            }
                            (None, _) => None,
                        };
                    if let Some(diff) = placement_drift {
                        let msg = format!(
                            "refusing reload of `{}`: placement drifted ({diff})",
                            model.id
                        );
                        tracing::error!(
                            model = &*model.id,
                            device = model.device_key(),
                            error = %msg,
                            "refused reload after placement drift"
                        );
                        let _ = tokio::task::spawn_blocking(move || drop(loaded)).await;
                        let mut guard = model.lock_state();
                        guard.lifecycle = ModelState::Failed(msg.clone());
                        guard.resident = None;
                        guard.max_ctx = None;
                        guard.charged_bytes = 0;
                        guard.last_error = Some(msg);
                        guard.last_failed_at = Some(Instant::now());
                        model.state_epoch.send_modify(|e| *e = e.wrapping_add(1));
                        return;
                    }

                    let effective_charged = if loaded.charged_bytes > 0 {
                        loaded.charged_bytes
                    } else {
                        model.share_bytes.unwrap_or(0)
                    };
                    if let Some(share) = model.share_bytes
                        && effective_charged > share
                    {
                        tracing::warn!(
                            model = &*model.id,
                            device = model.device_key(),
                            charged_bytes = effective_charged,
                            share_bytes = share,
                            "loaded model exceeded its configured device memory share"
                        );
                    }

                    let mut guard = model.lock_state();
                    guard.lifecycle = ModelState::Resident;
                    guard.resident = Some(ResidentEngine::new(loaded.engine));
                    guard.max_ctx = max_ctx;
                    guard.charged_bytes = effective_charged;
                    if guard.recorded_placement.is_none() {
                        guard.recorded_placement = loaded.placement;
                    }
                    guard.loads_total += 1;
                    guard.load_seconds_total += elapsed;
                    guard.last_load_seconds = Some(elapsed);
                    guard.last_used = Some(Instant::now());
                    guard.last_error = None;
                    guard.last_failed_at = None;
                    tracing::info!(
                        model = &*model.id,
                        device = model.device_key(),
                        load_seconds = format_args!("{elapsed:.3}"),
                        loads = guard.loads_total,
                        charged_bytes = effective_charged,
                        "model loaded"
                    );
                }
                Err(msg) => {
                    tracing::error!(model = &*model.id, error = %msg, "model load failed");
                    let mut guard = model.lock_state();
                    guard.lifecycle = ModelState::Failed(msg.clone());
                    guard.resident = None;
                    guard.max_ctx = None;
                    guard.charged_bytes = 0;
                    guard.last_error = Some(msg);
                    guard.last_failed_at = Some(Instant::now());
                }
            }
            model.state_epoch.send_modify(|e| *e = e.wrapping_add(1));
        });
    }

    /// Park this model replica if it is unpinned, `Resident`, and has no waiting requests.
    ///
    /// Acquires **all** `slot_capacity` permits of `self.slots` before detaching and dropping the
    /// resident engine on `spawn_blocking`, upholding the park invariant: no generation runs while
    /// parking and none can start until the engine drop completes.
    ///
    /// Returns `true` if the model transitioned from `Resident` to `Parked`.
    pub async fn park(&self, reason: ParkReason) -> bool {
        if self.pinned || self.waiting_model() > 0 {
            return false;
        }
        if !matches!(self.lock_state().lifecycle, ModelState::Resident) {
            return false;
        }

        let capacity = u32::try_from(self.slot_capacity).expect("slot capacity fits in u32");
        let Ok(permits) = self.slots.clone().acquire_many_owned(capacity).await else {
            return false;
        };

        self.finish_park(permits, reason, None).await
    }

    /// Wait until any in-flight engine teardown (`parking == true`) on this model finishes.
    ///
    /// Never holds the state mutex across `.await`.
    pub(super) async fn wait_while_parking(&self) {
        let mut rx = self.state_epoch.subscribe();
        loop {
            {
                let guard = self.lock_state();
                let _ = *rx.borrow_and_update();
                if !guard.parking {
                    return;
                }
            }
            if rx.changed().await.is_err() {
                return;
            }
        }
    }

    /// Non-blocking eviction park used by the device ledger: never blocks on leased slots, and
    /// waits for the engine teardown (`ParkingGuard`) to complete before returning `true`.
    pub(super) async fn try_park_evict(&self) -> bool {
        if self.pinned || self.waiting_model() > 0 || self.busy() > 0 {
            return false;
        }
        if !matches!(self.lock_state().lifecycle, ModelState::Resident) {
            return false;
        }

        let capacity = u32::try_from(self.slot_capacity).expect("slot capacity fits in u32");
        let Ok(permits) = self.slots.clone().try_acquire_many_owned(capacity) else {
            return false;
        };

        self.finish_park(permits, ParkReason::Evict, None).await
    }

    /// Non-blocking idle park used by [`ModelManager::park_idle_models`]: never blocks on leased
    /// slots, and re-verifies idleness under the state lock after acquiring all permits.
    async fn try_park_idle(&self, now: Instant) -> bool {
        let Some(timeout) = self.idle_timeout else {
            return false;
        };
        if self.pinned || self.waiting_model() > 0 || self.busy() > 0 {
            return false;
        }
        if !self.is_idle_at(now, timeout) {
            return false;
        }

        let capacity = u32::try_from(self.slot_capacity).expect("slot capacity fits in u32");
        let Ok(permits) = self.slots.clone().try_acquire_many_owned(capacity) else {
            return false;
        };

        self.finish_park(permits, ParkReason::Idle, Some((now, timeout)))
            .await
    }

    fn is_idle_at(&self, now: Instant, timeout: Duration) -> bool {
        let guard = self.lock_state();
        matches!(guard.lifecycle, ModelState::Resident)
            && guard
                .last_used
                .is_some_and(|last| now.saturating_duration_since(last) >= timeout)
    }

    async fn finish_park(
        &self,
        permits: tokio::sync::OwnedSemaphorePermit,
        reason: ParkReason,
        idle_check: Option<(Instant, Duration)>,
    ) -> bool {
        let (engine, charged_before_park) = {
            let mut guard = self.lock_state();
            if self.pinned
                || self.waiting_model() > 0
                || guard.parking
                || !matches!(guard.lifecycle, ModelState::Resident)
            {
                return false;
            }
            if let Some((now, timeout)) = idle_check
                && !guard
                    .last_used
                    .is_some_and(|last| now.saturating_duration_since(last) >= timeout)
            {
                return false;
            }
            let charged_before_park = if guard.charged_bytes > 0 {
                guard.charged_bytes
            } else {
                self.share_bytes.unwrap_or(0)
            };
            let engine = guard.resident.take();
            if engine.is_some() {
                guard.parking = true;
            }
            guard.lifecycle = ModelState::Parked;
            guard.max_ctx = None;
            guard.charged_bytes = 0;
            self.state_epoch.send_modify(|e| *e = e.wrapping_add(1));
            (engine, charged_before_park)
        };

        // Drop the engine outside the manager mutex on the blocking pool so GPU teardown never
        // blocks the async runtime, while still holding every slot permit and keeping `parking`
        // latched until the drop completes (or `park_timeout` expires).
        if let Some(engine) = engine {
            let model_for_drop = self.clone();
            let drop_handle = tokio::task::spawn_blocking(move || {
                let _parking = ParkingGuard {
                    model: model_for_drop,
                };
                drop(engine);
            });
            let park_timeout = self.park_timeout.or_else(|| self.ctx.policy().park_timeout);
            match park_timeout {
                Some(timeout) => {
                    if tokio::time::timeout(timeout, drop_handle).await.is_err() {
                        let msg = format!(
                            "parking model `{}` timed out after {:.3}s; device `{}` marked suspect",
                            self.id,
                            timeout.as_secs_f64(),
                            self.device_key()
                        );
                        tracing::error!(
                            model = &*self.id,
                            device = self.device_key(),
                            timeout_secs = timeout.as_secs_f64(),
                            leaked_bytes = charged_before_park,
                            "model park timed out; leaking charge and marking device suspect"
                        );
                        self.ctx
                            .mark_device_suspect(self.device_key(), charged_before_park);
                        let mut guard = self.lock_state();
                        guard.parking = false;
                        guard.poisoned = true;
                        guard.lifecycle = ModelState::Failed(msg.clone());
                        guard.last_error = Some(msg);
                        guard.last_failed_at = Some(Instant::now());
                        self.state_epoch.send_modify(|e| *e = e.wrapping_add(1));
                        drop(permits);
                        return false;
                    }
                }
                None => {
                    let _ = drop_handle.await;
                }
            }
        }
        {
            let mut guard = self.lock_state();
            match reason {
                ParkReason::Idle => guard.parks_idle += 1,
                ParkReason::Evict => guard.parks_evict += 1,
            }
        }
        drop(permits);
        tracing::info!(model = &*self.id, reason = reason.as_str(), "model parked");
        true
    }
}

impl ModelManager {
    /// Park all eligible replicas of `id` (unpinned, `Resident`, no waiters) under the slot
    /// semaphore park invariant. Returns `true` if at least one replica was parked.
    pub async fn park_model(&self, id: &str, reason: ParkReason) -> bool {
        let Some(group) = self.group(id) else {
            return false;
        };
        let replicas: Vec<ManagedModel> = group
            .replicas
            .iter()
            .map(|&idx| self.models[idx].clone())
            .collect();
        let mut parked_any = false;
        for replica in replicas {
            if replica.park(reason).await {
                parked_any = true;
            }
        }
        parked_any
    }

    /// Sweep all managed models and park every unpinned `Resident` model whose `idle_timeout` has
    /// elapsed by `now` and that currently has no active leases or waiters. Returns the number of
    /// model replicas parked.
    pub async fn park_idle_models(&self, now: Instant) -> usize {
        let mut parked = 0usize;
        for model in self.models.iter() {
            if model.try_park_idle(now).await {
                parked += 1;
            }
        }
        parked
    }
}

/// Periodic background sweeper that parks idle unpinned models until the shutdown latch is set.
pub async fn idle_sweeper(manager: ModelManager, interval: Duration) {
    let poll = interval.max(Duration::from_millis(50));
    loop {
        tokio::time::sleep(poll).await;
        if infr_core::shutdown::shutdown_requested() {
            return;
        }
        manager.park_idle_models(Instant::now()).await;
    }
}
