//! The runner's tests, a module per part of the runner they exercise.

// What the modules below reach through `super::`.
use super::{
    check_decode_feed, empty_step_outcome, fuse_gu_decision, fuse_qkv_decision,
    generate_dense_backend, generate_dense_backend_bound, is_norm_weight, permute_neox_rows,
    refuse_rope_past_angle_limit, replay_plan_covers_every_step, reply_room, resident_after_gen,
    seed_step_uniform, validate_token_ids, BindWeight, Config, EngineConfig, ForwardJob, GatedPlan,
    Gguf, PrefillTap, SeamKv,
};

mod bound;
mod context;
mod decode;
mod deltanet;
mod denoise;
mod device_memory;
mod harness;
mod rope;
mod rules;
mod snapshot;
mod turns;
mod weights;

thread_local! {
    /// Read by `super::replay_mirror_bypassed`. Per thread, so a test that sets it cannot
    /// reach a generation another test runs at the same time.
    pub(super) static REPLAY_MIRROR_BYPASS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}
