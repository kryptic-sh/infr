//! The runner's tests, a module per part of the runner they exercise.

// What the modules below reach through `super::`.
#[cfg(vulkan_backend)]
use super::fuse_qkv_decision;
use super::{
    BindWeight, Config, EngineConfig, ForwardJob, GatedPlan, Gguf, PrefillTap, SeamKv,
    attn_temp_op, attn_temp_scalar, check_decode_feed, effective_prefill_ubatch,
    empty_step_outcome, fuse_gu_decision, generate_dense_backend, generate_dense_backend_bound,
    is_norm_weight, permute_neox_rows, refuse_rope_past_angle_limit, reply_room,
    resident_after_gen, seed_step_uniform, shexp_wgu_decision, validate_token_ids,
};

// A file a `#[path]` loads looks for its modules beside itself, so each names its own.
#[path = "runner_tests/arena_estimate.rs"]
mod arena_estimate;
#[path = "runner_tests/bench_depth.rs"]
mod bench_depth;
#[path = "runner_tests/bound.rs"]
mod bound;
#[path = "runner_tests/context.rs"]
mod context;
#[path = "runner_tests/cpu_session.rs"]
mod cpu_session;
#[path = "runner_tests/decode.rs"]
mod decode;
#[path = "runner_tests/deltanet.rs"]
mod deltanet;
#[path = "runner_tests/denoise.rs"]
mod denoise;
#[path = "runner_tests/denoise_emulated.rs"]
mod denoise_emulated;
#[cfg(vulkan_backend)]
#[path = "runner_tests/denoise_feed.rs"]
mod denoise_feed;
#[path = "runner_tests/device_memory.rs"]
mod device_memory;
#[path = "runner_tests/embed.rs"]
mod embed;
#[path = "runner_tests/harness.rs"]
mod harness;
#[path = "runner_tests/merged.rs"]
mod merged;
#[path = "runner_tests/rope.rs"]
mod rope;
#[path = "runner_tests/rules.rs"]
mod rules;
#[path = "runner_tests/shutdown.rs"]
mod shutdown;
#[path = "runner_tests/snapshot.rs"]
mod snapshot;
#[path = "runner_tests/turns.rs"]
mod turns;
#[cfg(vulkan_backend)]
#[path = "runner_tests/upload_order.rs"]
mod upload_order;
#[path = "runner_tests/verify.rs"]
mod verify;
#[path = "runner_tests/weight_scales.rs"]
mod weight_scales;
#[path = "runner_tests/weights.rs"]
mod weights;

thread_local! {
    /// Read by `super::replay_mirror_bypassed`. Per thread, so a test that sets it cannot
    /// reach a generation another test runs at the same time.
    pub(super) static REPLAY_MIRROR_BYPASS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}
