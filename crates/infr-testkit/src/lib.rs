//! `infr-testkit` — the **shared backend parity harness**.
//!
//! One place that knows how to (a) synthesize a valid block-quantized weight of ANY GGUF format,
//! (b) drive a one-op [`Graph`] through the agnostic [`Backend`] seam, and (c) score the result
//! against the host decode oracle (`infr_gguf::dequant::dequant_block`) plus a reference GEMV — so
//! cpu / vulkan / metal all get the same decode coverage from one source instead of each
//! maintaining its own `lcg_bytes` + `synth_q4k` + `ref_linear` + bind-run-download boilerplate.
//!
//! ## Why a crate and not a `cfg(test)` module in `infr-core`
//!
//! The oracle IS `infr_gguf::dequant_block`, and `infr-gguf` depends on `infr-core` — so an
//! infr-core module reaching for it would be a dependency cycle, cargo feature or not. A separate
//! crate also keeps the harness out of every production dependency graph by construction (it is a
//! `[dev-dependencies]` entry everywhere), which a `feature = "test-harness"` cannot guarantee
//! once workspace feature unification is in play.
//!
//! ## What it does NOT do
//!
//! It does not re-implement block decode. The spec ([`infr_core::decode_spec`]) says where a
//! block's scale fields are; `dequant_block` says what the bytes mean; the device kernels say what
//! the GPU computes. The harness only makes the three meet.
//!
//! ## Shape of a parity test
//!
//! ```ignore
//! use infr_testkit::{sweep_linear_on, weight_quant_cases};
//! let be = MyBackend::new().unwrap();
//! let cases = weight_quant_cases(2, 256, 8);           // every weight quant, m=2
//! sweep_linear_on("MyBackend Linear m=2", &be, &cases, |_| 2e-2).assert_ok();
//! ```
//!
//! Use [`sweep_linear`] instead when the backend keys a dequantized-weight cache by the weight
//! buffer's raw device ADDRESS — it takes a closure that mints a fresh backend per
//! case, so a recycled VRAM address cannot serve the previous format's rows out of a stale cache.
//!
//! Every device-side entry point takes `&dyn Backend`, so the harness needs no GPU-specific API
//! and a backend gets coverage the moment it implements the seam.

mod attn_temp;
pub mod bench;
pub mod bound;
pub mod console;
pub mod gguf;
pub mod gpu_env;
mod linear;
pub mod llama_cpp;
pub mod log_capture;
mod measure;
mod near_tie;
mod oracle;
pub mod own_process;
pub mod require_models;
pub mod settle;
mod synth;
mod temp_path;

pub use attn_temp::{AttnTempCase, attn_temp_cases, check_attn_temp};
pub use gpu_env::{
    env_config, env_device_config, env_settings_left_out, env_settings_left_out_line,
    gpu_devices_or_skip_noted, gpu_devices_or_skip_noted_in, gpu_or_skip, gpu_or_skip_in,
    gpu_or_skip_noted, gpu_or_skip_noted_in, honour_env, is_vulkan_unavailable,
    note_env_settings_left_out, note_skip,
};
pub use linear::{
    CaseReport, LinearCase, SweepReport, case_inputs, check_linear, run_linear, sweep_linear,
    sweep_linear_on, weight_quant_cases,
};
pub use measure::{measure_requested, measurement_only, named_for_measurement};
pub use near_tie::{NearTie, near_tie_block, near_ties};
pub use oracle::{dequant_oracle, ref_linear};
pub use require_models::{RequireModels, optional_model, required_model, test_name};
pub use synth::{f16_bytes, f32_bytes, gen_f32, lcg_bytes, synth_scales, synth_weight};
pub use temp_path::unique_path;

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::graph::Graph;
use infr_core::tensor::TensorId;

/// A boolean test knob, in the words every `INFR_*` switch takes; `None` when it is unset. The
/// caller reads the variable with its name spelled out, so the config layer's env-read guard
/// sees it.
///
/// # Panics
///
/// On a value that is none of those words.
pub fn switch(name: &str, raw: Option<std::ffi::OsString>) -> Option<bool> {
    raw.map(|v| {
        v.to_str()
            .and_then(infr_core::budget::parse_switch)
            .unwrap_or_else(|| {
                let words = infr_core::budget::SWITCH_WORDS;
                panic!("{name}: expected {words}, got {v:?}")
            })
    })
}

/// Bind raw byte buffers to graph handles, run `g` once on `be`, and download `out` as f32.
///
/// The bind-run-download boilerplate every backend's op-parity test re-spells by hand. `bound`
/// gives the raw bytes for each Input/Weight handle; every other declared handle is allocated
/// zeroed. Uses only [`Backend`] methods, so it works for any backend on the seam.
pub fn run_graph(
    be: &dyn Backend,
    g: &Graph,
    bound: &[(TensorId, Vec<u8>)],
    out: TensorId,
    out_n: usize,
) -> Vec<f32> {
    let plan = be.compile(g).expect("compile");
    let mut bufs = Vec::new();
    let mut binds = Bindings::new();
    for (id, bytes) in bound {
        let usage = match g.tensors[id.0 as usize].kind {
            infr_core::graph::TensorKind::Weight => BufferUsage::Weights,
            _ => BufferUsage::Activations,
        };
        let b = be.alloc(bytes.len().max(4), usage).expect("alloc input");
        be.upload(b.as_ref(), bytes).expect("upload");
        bufs.push((*id, b));
    }
    let ob = be
        .alloc(out_n * 4, BufferUsage::Readback)
        .expect("alloc output");
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    binds.bind(out, ob.as_ref());
    be.execute(plan.as_ref(), &binds).expect("execute");
    let mut o = vec![0f32; out_n];
    be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
        .expect("download");
    o
}

/// Report that a test did not run what it names on this device, and return early after it: the
/// line `not exercised on this device: <test>: <reason>` goes to stderr, which the libtest harness
/// shows under `--nocapture`. A test that returns early still counts as passed, so
/// `.github/workflows/metal.yml` fails a filtered run whose output has this line. Written with
/// `writeln!` to an explicit sink, like [`gpu_env`]'s skip line.
pub fn not_exercised(test: &str, reason: &str) {
    use std::io::Write;
    writeln!(
        std::io::stderr(),
        "not exercised on this device: {test}: {reason}"
    )
    .expect("stderr");
}

/// The larger of `a` and `b`, or NaN if either is NaN — the drop-in for `f32::max` wherever a
/// maximum decides a verdict (`.fold(0.0, nan_max)`, `err = nan_max(err, d)`). `f32::max` returns
/// its non-NaN operand, so folding it over the errors of an all-NaN output gives 0: a perfect
/// score.
pub fn nan_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

/// [`nan_max`] for `f64`.
pub fn nan_max64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// `v` with a NaN planted in its first, middle and last place, and then in every place: the
/// outputs that a score over `v` must not pass. `v` must hold at least three values, so that the
/// places differ.
pub fn nan_plants(v: &[f32]) -> [Vec<f32>; 4] {
    assert!(v.len() >= 3, "no distinct first, middle and last place");
    let at = |i: usize| {
        let mut planted = v.to_vec();
        planted[i] = f32::NAN;
        planted
    };
    [
        at(0),
        at(v.len() / 2),
        at(v.len() - 1),
        vec![f32::NAN; v.len()],
    ]
}

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
