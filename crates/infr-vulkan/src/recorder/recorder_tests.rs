//! The recorder's tests: GPU parity with host references, kernel and tile choice, grids and
//! refusals, one child module per concern. This file holds what the modules share.

use super::*;
use infr_core::{Backend, backend::BufferUsage};

/// This thread records hazard barriers as on a device without `synchronization2` until the guard
/// goes, a panicking test included.
struct NoSync2;

impl NoSync2 {
    fn set() -> Self {
        crate::TEST_NO_SYNC2.with(|t| t.set(true));
        Self
    }
}

impl Drop for NoSync2 {
    fn drop(&mut self) {
        crate::TEST_NO_SYNC2.with(|t| t.set(false));
    }
}

// A file a `#[path]` loads looks for its modules beside itself, so each names its own.
#[path = "recorder_tests/attention_cm8.rs"]
mod attention_cm8;
#[path = "recorder_tests/attention_flash.rs"]
mod attention_flash;
#[path = "recorder_tests/attention_kv.rs"]
mod attention_kv;
#[path = "recorder_tests/attention_nc_fa.rs"]
mod attention_nc_fa;
#[path = "recorder_tests/attention_nonfa.rs"]
mod attention_nonfa;
#[path = "recorder_tests/attention_split_kv.rs"]
mod attention_split_kv;
#[path = "recorder_tests/barriers.rs"]
mod barriers;
#[path = "recorder_tests/embed.rs"]
mod embed;
pub use embed::takes_shuffle_build;
#[path = "recorder_tests/grids.rs"]
mod grids;
#[path = "recorder_tests/lease.rs"]
mod lease;
#[path = "recorder_tests/linear.rs"]
mod linear;
#[path = "recorder_tests/matmul.rs"]
mod matmul;
#[path = "recorder_tests/mla.rs"]
mod mla;
#[path = "recorder_tests/moe.rs"]
mod moe;
#[path = "recorder_tests/norm_rope.rs"]
mod norm_rope;
#[path = "recorder_tests/precision_marks.rs"]
mod precision_marks;
#[path = "recorder_tests/shader_consts.rs"]
mod shader_consts;
#[path = "recorder_tests/transfer.rs"]
mod transfer;

thread_local! {
    /// Overrides `Recorder::split_point_x` on this test thread.
    pub(super) static WIDE_SPLIT_AT: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
    /// How many `dispatch_wide` calls on this test thread took the 2-D split.
    pub(super) static WIDE_SPLITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Overrides the `maxStorageBufferRange` `Recorder::vkb` holds a sub-tensor bind to.
    pub(super) static VKB_RANGE_MAX_BYTES: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

/// A backend built on an EXPLICIT Vulkan kernel-tier configuration.
///
/// This is what replaced `EnvGuard::with([("INFR_NO_FLASH_WARP", "1"), …])` in every test
/// below: the tier knobs are a VALUE handed to `VulkanBackend::new_with`, so nothing is
/// process-global, nothing has to be restored, and two backends with different tiers can be
/// live at once (R7). The cost is one device per configuration — these tests already built one
/// per case. The device is still the one `INFR_DEV` names (see `crate::test_config`).
fn be_with(f: impl FnOnce(&mut infr_core::config::VulkanCfg)) -> VulkanBackend {
    let mut cfg = crate::test_config();
    f(&mut cfg.kernels.vulkan);
    VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap()
}

/// `be_with` must bind the device `INFR_DEV` names, as `VulkanBackend::new` does. Only
/// observable with `INFR_DEV` naming a device other than the discrete default.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn be_with_honours_infr_dev() {
    let want = VulkanBackend::new().unwrap().capabilities().name;
    assert_eq!(be_with(|_| {}).capabilities().name, want);
}

/// A recorder entry, what its refusal says, and a call to it that is past a limit.
type Refusal<'a> = (&'static str, String, Box<dyn Fn() + 'a>);

/// Panic with the error `rec` kept, for an entry that refuses by failing the recording.
fn raise_recording_error(rec: &Recorder) {
    if let Err(e) = rec.take_failure() {
        panic!("{e}");
    }
}

/// Run each call of `entries` and hold it to panic with its refusal.
fn assert_each_refuses(entries: &[Refusal]) {
    for (entry, says, call) in entries {
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
            .expect_err(&format!("{entry}: dispatched past `{says}`"));
        let msg = err.downcast_ref::<String>().map_or_default(String::as_str);
        assert!(
            msg.contains(says.as_str()),
            "{entry}: panicked for another reason: {msg}"
        );
    }
}

/// Record `op` on `be` with `dispatch_wide`'s split point at `split` (`None` = the real one)
/// and return how many dispatches took the 2-D split and every grid recorded.
fn record_counting_grids(
    be: &VulkanBackend,
    split: Option<u32>,
    op: impl FnOnce(&Recorder),
) -> (u32, crate::recorder::TestGrids) {
    use std::cell::Cell;
    WIDE_SPLIT_AT.with(|c| c.set(split));
    WIDE_SPLITS.with(|c| c.set(0));
    let ((), grids) = crate::recorder::capture_test_grids(|| {
        let rec = be.recorder().unwrap();
        op(&rec);
        rec.finish().unwrap();
    });
    WIDE_SPLIT_AT.with(|c| c.set(None));
    (WIDE_SPLITS.with(Cell::get), grids)
}

/// The grid `dispatch_wide` records for `groups` workgroups at split point `split`.
fn wide_grid(groups: u32, split: Option<u32>) -> [u32; 3] {
    match split {
        Some(s) if groups > s => [s, groups.div_ceil(s), 1],
        _ => [groups, 1, 1],
    }
}

/// A buffer of `bytes` bytes of `usage` holding `0x7FC0` in every 16-bit word: an f16 NaN, and
/// two of them an f32 NaN, so an element no dispatch wrote fails any bound.
fn nan_buffer(be: &VulkanBackend, bytes: usize, usage: BufferUsage) -> Box<dyn Buffer> {
    const NAN16: [u8; 2] = 0x7FC0u16.to_ne_bytes();
    let b = be.alloc(bytes, usage).unwrap();
    let fill: Vec<u8> = NAN16.iter().copied().cycle().take(bytes).collect();
    be.upload(b.as_ref(), &fill).unwrap();
    b
}

fn download_f32(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<f32> {
    let mut v = vec![0u8; n * 4];
    be.download(b, &mut v).unwrap();
    v.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes(*c))
        .collect()
}

fn download_f16(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<f32> {
    let mut v = vec![0u8; n * 2];
    be.download(b, &mut v).unwrap();
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::f16::from_ne_bytes(*c).to_f32())
        .collect()
}

// round f32 → f16 → f32 (matches what the f16 q/k/v buffers store)
fn r16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect()
}

// upload f32 values as an f16 buffer
fn upf16(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
    let bits: Vec<u16> = v
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    let b = be.alloc(bits.len() * 2, BufferUsage::Staging).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(&bits)).unwrap();
    b
}

// Reference attention. `window`>0 = sliding-window lower bound (gemma SWA); `scale_in`>0 overrides
// the default 1/√hd (gemma4 = 1.0). Matches attn_kv.comp and attn_softmax.comp semantics.
#[expect(
    clippy::too_many_arguments,
    reason = "one test case's inputs and shape, each read on its own"
)]
fn attn_kv_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos_offset: usize,
    window: usize,
    scale_in: f32,
) -> Vec<f32> {
    let scale = if scale_in > 0.0 {
        scale_in
    } else {
        1.0 / (hd as f32).sqrt()
    };
    let mut o = vec![0f32; q_len * nh * hd];
    for ti in 0..q_len {
        let abs = pos_offset + ti;
        let lo = if window > 0 && abs + 1 > window {
            abs + 1 - window
        } else {
            0
        };
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            let qb = (ti * nh + h) * hd;
            let mut sc = vec![0f32; abs + 1 - lo]; // valid keys [lo, abs]
            let mut mx = f32::NEG_INFINITY;
            for (jj, scj) in sc.iter_mut().enumerate() {
                let kb = ((lo + jj) * nkv + kvh) * hd;
                let d: f32 = (0..hd).map(|x| q[qb + x] * k[kb + x]).sum();
                *scj = d * scale;
                mx = mx.max(*scj);
            }
            let mut l = 0f32;
            for s in &sc {
                l += (s - mx).exp();
            }
            let ob = (ti * nh + h) * hd;
            for (jj, s) in sc.iter().enumerate() {
                let p = (s - mx).exp() / l;
                let vb = ((lo + jj) * nkv + kvh) * hd;
                for x in 0..hd {
                    o[ob + x] += p * v[vb + x];
                }
            }
        }
    }
    o
}

// upload f32 values as an f32 buffer (qk_norm_rope reads x / nw / freq_factors as f32).
fn upf32(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
    let b = be.alloc(v.len() * 4, BufferUsage::Staging).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
    b
}

/// CPU reference for fused per-head QK-norm (RMSNorm over hd) + NEOX RoPE (optional freq_factors).
#[expect(
    clippy::too_many_arguments,
    reason = "one test case's inputs and shape, each read on its own"
)]
fn qk_norm_rope_cpu(
    x: &[f32],
    nw: &[f32],
    rows: usize,
    nheads: usize,
    hd: usize,
    rope_dim: usize,
    theta: f32,
    rope_pos: usize,
    out_base: usize,
    eps: f32,
    ff: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0f32; (out_base + rows) * nheads * hd];
    let hf = rope_dim / 2;
    for r in 0..rows {
        for h in 0..nheads {
            let ib = (r * nheads + h) * hd;
            let ss: f32 = (0..hd).map(|i| x[ib + i] * x[ib + i]).sum::<f32>() / hd as f32;
            let scale = 1.0 / (ss + eps).sqrt();
            let ob = ((out_base + r) * nheads + h) * hd;
            for p in 0..hf {
                let (i0, i1) = (p, p + hf);
                let a = x[ib + i0] * scale * nw[i0];
                let b = x[ib + i1] * scale * nw[i1];
                let freq = theta.powf(-2.0 * p as f32 / rope_dim as f32);
                let mut ang = (rope_pos + r) as f32 * freq;
                if let Some(ff) = ff {
                    ang /= ff[p];
                }
                let (s, c) = (ang.sin(), ang.cos());
                y[ob + i0] = a * c - b * s;
                y[ob + i1] = a * s + b * c;
            }
        }
    }
    y
}

/// The dispatched kernel names of one `attention_prefill_nonfa`: the f16-score builds
/// (`*_s16`) when `f16_scores` and the f32-score ones otherwise, never both.
fn assert_nonfa_score_kernels(
    be: &VulkanBackend,
    grids: &crate::recorder::TestGrids,
    f16_scores: bool,
    label: &str,
) {
    let (suffix, other) = if f16_scores {
        ("_s16", "")
    } else {
        ("", "_s16")
    };
    let qk = if nonfa_qk_warp(be.tuning()) {
        "attn_qk_warp"
    } else {
        "attn_qk"
    };
    let ran = |name: &str| grids.iter().any(|(k, _)| *k == name);
    for base in [qk, "attn_softmax"] {
        assert!(
            ran(&format!("{base}{suffix}")),
            "{label}: {base}{suffix} did not run"
        );
        assert!(
            !ran(&format!("{base}{other}")),
            "{label}: {base}{other} ran"
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "one run's inputs, shape and build, which the tests vary one at a time"
)]
fn run_attn_prefill_nonfa(
    be: &VulkanBackend,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    window: usize,
    scale: f32,
    f16_scores: bool,
) {
    let pos_offset = kv_len - q_len;
    let mpad = q_len.div_ceil(64) * 64;
    let kv_pad = kv_len.div_ceil(256) * 256; // recorder pads kv to 256 (8-warp attn_qk BN)
    let score_size = if f16_scores { 2 } else { 4 };
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let q = r16(&synth(q_len * nh * hd, 1));
    let k = r16(&synth(kv_len * nkv * hd, 2));
    let v = r16(&synth(kv_len * nkv * hd, 3));
    let mut qp = q.clone();
    qp.resize(mpad * nh * hd, 0.0);
    // K/V must cover the padded kv (the kernel reads padded rows; softmax masks them).
    let mut kp = k.clone();
    kp.resize((kv_pad + 64) * nkv * hd, 0.0);
    let mut vp = v.clone();
    vp.resize((kv_pad + 64) * nkv * hd, 0.0);
    let bq = upf16(be, &qp);
    let bk = upf16(be, &kp);
    let bv = upf16(be, &vp);
    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
    let bs = be
        .alloc(nh * mpad * kv_pad * score_size, BufferUsage::Activations)
        .unwrap();
    let bpv = be
        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    let ((), grids) = crate::recorder::capture_test_grids(|| {
        rec.attention_prefill_nonfa(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            bo.as_ref(),
            bs.as_ref(),
            bpv.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            window,
            scale,
            f16_scores,
        )
    });
    assert_nonfa_score_kernels(be, &grids, f16_scores, "attn_prefill_nonfa");
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, window, scale);
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let err = got[..q_len * nh * hd]
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!(
        "attn_prefill_nonfa q_len={q_len} kv_len={kv_len} f16_scores={f16_scores} \
         max_err={err:e}"
    );
    assert!(err < 5e-3, "attn_prefill_nonfa mismatch: {err}");
}

/// A row's per-head softmax in f64, for the fold's KL against the unfolded build.
fn softmax64(x: &[f32]) -> Vec<f64> {
    let max = x.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
    let e: Vec<f64> = x.iter().map(|&v| ((v as f64) - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

/// Upload f16 K/V into a `KvCache` buffer (device-addressed → `device_addr()` is `Some`), so the
/// coopmat flash-prefill `-DKV_COOPMAT_BDA` builds can read it by 64-bit pointer.
fn upf16_kv(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
    let bits: Vec<u16> = v
        .iter()
        .map(|&x| half::f16::from_f32(x).to_bits())
        .collect();
    let b = be.alloc(bits.len() * 2, BufferUsage::KvCache).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(&bits)).unwrap();
    b
}

/// One `attn_nc_fa` test shape: `(q_len, kv_len, nh, nkv, hd, window, scale, ring rows)`.
type NcFaShape = (usize, usize, usize, usize, usize, usize, f32, Option<usize>);

/// Sets every element of cache position `p` (all kv heads, all dims; `rw` = nkv·hd) to `x`.
fn plant_row(cache: &mut [f32], rw: usize, p: usize, x: f32) {
    cache[p * rw..(p + 1) * rw].fill(x);
}

/// Checks `got` against the host reference `want` per (row, head) slice of `hd`: a slice
/// whose reference is finite must be finite on the GPU and within `tol`; a slice for which
/// `skip(row)` holds is not compared. Returns how many slices were compared and how many
/// reference slices are non-finite (the planted values reach those rows legitimately).
fn finite_rows_match(
    label: &str,
    got: &[f32],
    want: &[f32],
    hd: usize,
    nh: usize,
    tol: f32,
    skip: impl Fn(usize) -> bool,
) -> (usize, usize) {
    let (mut compared, mut poisoned) = (0, 0);
    for (s, (g, w)) in got.chunks(hd).zip(want.chunks(hd)).enumerate() {
        if !w.iter().all(|x| x.is_finite()) {
            poisoned += 1;
            continue;
        }
        if skip(s / nh) {
            continue;
        }
        compared += 1;
        let err = g
            .iter()
            .zip(w)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        assert!(
            err < tol,
            "{label}: row {} head {}: max_err {err:e} (non-finite: {})",
            s / nh,
            s % nh,
            g.iter().any(|x| !x.is_finite())
        );
    }
    (compared, poisoned)
}

/// The logical (position-ordered) Q, K and V of one [`NcFaShape`], rounded to f16.
fn nc_fa_inputs((q_len, kv_len, nh, nkv, hd, ..): NcFaShape) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    (
        r16(&synth(q_len * nh * hd, 1)),
        r16(&synth(kv_len * nkv * hd, 2)),
        r16(&synth(kv_len * nkv * hd, 3)),
    )
}

/// Whether the `-DSTAGE` / `-DDEQUANT` flash builds fit `shared` bytes of shared memory. Each of
/// them needs the staged tile, the smallest one being `BM=32`; where it does not fit, prints a
/// skip line naming `test`'s `builds` and `left`, what of the test still runs. Unfit
/// `attn_flash.stage` would otherwise fall back to the unstaged build, and unfit
/// `attn_flash.dequant` is refused by the recorder.
fn staged_flash_builds_fit(test: &str, builds: &str, shared: u32, left: &str) -> bool {
    let fits = flash_tile_fits(shared, 32, true);
    if !fits {
        let need = flash_tile_shared_bytes(32, true);
        infr_testkit::note_skip(&format_args!(
            "{test} needs {need} B of shared memory for the BM=32 tile of {builds}, the \
             device has {shared}; {left}"
        ));
    }
    fits
}
