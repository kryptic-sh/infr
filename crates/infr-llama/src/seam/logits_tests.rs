//! The logits each host reader gets are the step's own, and the same bits whether the LM head
//! wrote the session's decode row directly or through a device-local buffer copied across. Every
//! GPU test runs both placements of the decode row on the test environment's device (`INFR_DEV`)
//! with Qwen3-0.6B, skips without the model, and counts the copies so a run shows which placement
//! it took. The prefill tap is always written directly; the forced-logits test guards it against
//! a stale row all the same.
//!
//! Run: `INFR_DEV=Vulkan1 cargo test -p infr-llama --release --lib seam::logits -- --ignored
//! --test-threads=1`

// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its per-run notices as test output.
#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::test_hooks::{COPIES, FORCE_DIRECT};
    use crate::seam::PrefillHead;
    use crate::SeamModel;

    /// A session's decode row counts its forks' rows while they live, and only theirs: the runner's
    /// activation check prices one row per live slot from it.
    #[test]
    fn a_rows_family_counts_its_live_forks() {
        let be = infr_cpu::CpuBackend::new();
        let cold = super::super::HostLogits::session_row(&be, 16).expect("cold row");
        let other = super::super::HostLogits::session_row(&be, 16).expect("another session's row");
        let fork = cold.fork_row(&be, 16).expect("fork row");
        let second = fork.fork_row(&be, 16).expect("fork of a fork");
        assert_eq!(cold.live_rows(), 3);
        assert_eq!(
            other.live_rows(),
            1,
            "another session is not this one's slot"
        );
        drop(second);
        assert_eq!(fork.live_rows(), 2);
        drop(fork);
        assert_eq!(cold.live_rows(), 1);
    }

    const PROMPT: &str = "The quick brown fox jumps over the lazy dog, and then it";

    /// Qwen3-0.6B under the test environment's device configuration, or `None` (said so) without
    /// it.
    fn model() -> Option<SeamModel> {
        let Some(path) = crate::util::test_qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B not in the HF cache");
            return None;
        };
        let cfg = Arc::new(infr_testkit::env_device_config());
        Some(SeamModel::load_with(&path, None, cfg).expect("model load"))
    }

    /// `f` with the session decode rows it allocates placed `direct` (or device-local), and the
    /// copies its reads made.
    fn placed<T>(direct: bool, f: impl FnOnce() -> T) -> (T, u64) {
        FORCE_DIRECT.with(|d| d.set(Some(direct)));
        COPIES.with(|c| c.set(0));
        let out = f();
        FORCE_DIRECT.with(|d| d.set(None));
        (out, COPIES.with(std::cell::Cell::get))
    }

    /// `f` with no forced placement (the tuning decides), and the copies its reads made.
    fn placed_by_tuning<T>(f: impl FnOnce() -> T) -> (T, u64) {
        FORCE_DIRECT.with(|d| d.set(None));
        COPIES.with(|c| c.set(0));
        let out = f();
        (out, COPIES.with(std::cell::Cell::get))
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn argmax(row: &[f32]) -> u32 {
        let mut best = 0;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        best as u32
    }

    /// The tolerance gate's reader (`forced_logits`): every prefill row the head writes (the
    /// prefill tap, written directly) and every decode step's row through `logits_out`, one step
    /// after another on the same session.
    #[test]
    #[ignore = "requires a Vulkan GPU and Qwen3-0.6B"]
    fn forced_logits_rows_are_each_steps_own_in_both_placements() {
        let Some(m) = model() else { return };
        let prompt = m.encode(PROMPT).unwrap();
        const STEPS: usize = 4;
        let run = |direct| {
            placed(direct, || {
                m.forced_logits(
                    crate::seam::ForcedOn::Vulkan,
                    |_| {},
                    &prompt,
                    STEPS,
                    PrefillHead::All,
                    None,
                    |_, row| argmax(row),
                )
                .unwrap()
            })
        };
        let (direct, direct_copies) = run(true);
        let (dev, dev_copies) = run(false);
        assert_eq!(direct_copies, 0, "the direct placement copied");
        assert!(direct.prefill_rows > 0, "no prefill rows were read");
        // The prefill tap is written directly; the decode row is copied once per step.
        assert_eq!(dev_copies, STEPS as u64, "not one copy per decode step");
        let v = direct.vocab;
        // Each position's row is its own: a read that returned an earlier row, or one never
        // written, repeats a row or is all zeros.
        for (r, row) in direct.logits.chunks(v).enumerate() {
            assert!(row.iter().any(|x| *x != 0.0), "row {r} is all zeros");
        }
        for (k, w) in direct
            .logits
            .chunks(v)
            .collect::<Vec<_>>()
            .windows(2)
            .enumerate()
        {
            assert_ne!(
                bits(w[0]),
                bits(w[1]),
                "rows {k} and {} are equal, so a stale row would go unseen",
                k + 1
            );
        }
        assert_eq!(direct.seq, dev.seq, "the forced tokens differ");
        for (r, (a, b)) in direct
            .logits
            .chunks(v)
            .zip(dev.logits.chunks(v))
            .enumerate()
        {
            assert_eq!(
                bits(a),
                bits(b),
                "row {r} (position {}) differs between the placements",
                direct.positions[r]
            );
        }
        println!(
            "forced: {} prefill + {STEPS} decode rows bit-identical, {dev_copies} copies",
            direct.prefill_rows
        );
    }

    /// The step after a device-sampled generation, whose rows the host never read: the first host
    /// read after them must be that step's logits, not an earlier one.
    #[test]
    #[ignore = "requires a Vulkan GPU and Qwen3-0.6B"]
    fn logits_after_device_greedy_steps_are_the_new_steps() {
        let Some(m) = model() else { return };
        let prompt = m.encode(PROMPT).unwrap();
        let run = |direct| placed(direct, || m.greedy_tail_vulkan(|_| {}, &prompt, 6).unwrap());
        let (direct, direct_copies) = run(true);
        let (dev, dev_copies) = run(false);
        assert_eq!(direct_copies, 0, "the direct placement copied");
        assert_eq!(
            dev_copies, 1,
            "device-sampled steps copied, or the step after them did not"
        );
        assert_eq!(direct.ids, dev.ids, "the generations differ");
        assert_eq!(
            bits(&direct.row),
            bits(&dev.row),
            "the step after the generation differs between the placements"
        );
        println!(
            "greedy tail: {} ids ({} chained), row bit-identical",
            dev.ids.len(),
            dev.chained
        );
    }

    /// Host sampling, greedy: every step samples the row the host read, so it must pick what the
    /// device's argmax picks, in both placements.
    #[test]
    #[ignore = "requires a Vulkan GPU and Qwen3-0.6B"]
    fn host_greedy_sampling_reads_each_steps_logits() {
        let Some(m) = model() else { return };
        let prompt = m.encode(PROMPT).unwrap();
        const N: usize = 8;
        let device = m.greedy_tail_vulkan(|_| {}, &prompt, N).unwrap();
        let host = |direct| {
            placed(direct, || {
                m.greedy_tail_vulkan(|ec| ec.spec.gpu_argmax = false, &prompt, N)
                    .unwrap()
            })
        };
        let (direct, direct_copies) = host(true);
        let (dev, dev_copies) = host(false);
        assert_eq!(direct_copies, 0, "the direct placement copied");
        assert_eq!(
            dev_copies,
            N as u64 + 1,
            "not one copy per host-sampled step and the step after"
        );
        assert_eq!(
            dev.ids, device.ids,
            "host sampling left the device's argmax"
        );
        assert_eq!(direct.ids, dev.ids, "the placements sampled differently");
        assert_eq!(bits(&direct.row), bits(&dev.row), "the step after differs");
        println!("host greedy: {N} ids match the device argmax, {dev_copies} copies");
    }

    /// Host sampling, stochastic (temperature, top-k, a fixed seed, the device sampler off): the
    /// same draws over the same rows pick the same tokens in both placements.
    #[test]
    #[ignore = "requires a Vulkan GPU and Qwen3-0.6B"]
    fn host_temperature_sampling_reads_each_steps_logits() {
        let Some(m) = model() else { return };
        let prompt = m.encode(PROMPT).unwrap();
        const N: usize = 12;
        let edit = |ec: &mut crate::EngineConfig| {
            ec.sampling.temp = 0.9;
            ec.sampling.top_k = 40;
            ec.sampling.seed = Some(7);
            ec.spec.gpu_sample = false;
        };
        let run = |direct| placed(direct, || m.greedy_tail_vulkan(edit, &prompt, N).unwrap());
        let (direct, direct_copies) = run(true);
        let (dev, dev_copies) = run(false);
        assert_eq!(direct_copies, 0, "the direct placement copied");
        assert_eq!(dev_copies, N as u64 + 1, "not one copy per sampled step");
        assert_eq!(direct.ids, dev.ids, "the placements sampled differently");
        assert_eq!(bits(&direct.row), bits(&dev.row), "the step after differs");
        println!("host temperature: {N} ids identical, {dev_copies} copies");
    }

    /// `logits.decode_row` picks the placement itself, with no test hook: `direct` never copies,
    /// `auto` copies once per decode step where the device's `Readback` memory is not mapped
    /// device-local, and the rows are the same bits either way.
    #[test]
    #[ignore = "requires a Vulkan GPU and Qwen3-0.6B"]
    fn the_decode_row_tuning_picks_the_placement_with_identical_rows() {
        use infr_core::backend::{Backend, BufferUsage};
        let Some(path) = crate::util::test_qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B not in the HF cache");
            return;
        };
        let be = infr_vulkan::VulkanBackend::new_with(Arc::new(infr_testkit::env_device_config()))
            .expect("vulkan");
        let rb = be.alloc(4096, BufferUsage::Readback).unwrap();
        let readback_local = infr_vulkan::mapped_device_local(rb.as_ref()) == Some(true);
        drop(rb);
        drop(be);
        const STEPS: usize = 4;
        let run = |value: &str| {
            let mut cfg = infr_testkit::env_device_config();
            cfg.kernels.vulkan.tune.pin("logits.decode_row", value);
            let m = SeamModel::load_with(&path, None, Arc::new(cfg)).expect("model load");
            let prompt = m.encode(PROMPT).unwrap();
            let (out, copies) = placed_by_tuning(|| {
                m.forced_logits(
                    crate::seam::ForcedOn::Vulkan,
                    |_| {},
                    &prompt,
                    STEPS,
                    PrefillHead::Off,
                    None,
                    |_, row| argmax(row),
                )
                .unwrap()
            });
            (out, copies)
        };
        let (direct, direct_copies) = run("direct");
        let (auto, auto_copies) = run("auto");
        assert_eq!(direct_copies, 0, "logits.decode_row = direct copied");
        let want = if readback_local { 0 } else { STEPS as u64 };
        assert_eq!(auto_copies, want, "logits.decode_row = auto");
        assert_eq!(direct.seq, auto.seq, "the forced tokens differ");
        assert_eq!(
            bits(&direct.logits),
            bits(&auto.logits),
            "the rows differ between the values"
        );
        println!("decode_row: direct 0 copies, auto {auto_copies} copies, rows bit-identical");
    }

    /// Which placement the device's own `Readback` memory picks, printed for the report; a
    /// placement the device does not pick is still exercised by the tests above.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn readback_placement_follows_the_memory_type() {
        use infr_core::backend::{Backend, BufferUsage};
        // `auto`: the rule that follows the memory type, whatever a device row sets.
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.vulkan.tune.pin("logits.decode_row", "auto");
        let be = infr_vulkan::VulkanBackend::new_with(Arc::new(cfg)).expect("vulkan");
        let rb = be.alloc(4096, BufferUsage::Readback).unwrap();
        let rb_local = infr_vulkan::mapped_device_local(rb.as_ref());
        assert!(
            rb_local.is_some(),
            "a Vulkan readback buffer was not recognised"
        );
        let out = super::super::HostLogits::session_row(&be, 4096).unwrap();
        assert_eq!(
            out.dev.is_none(),
            rb_local == Some(true),
            "the logits placement does not follow the readback memory type"
        );
        println!(
            "{}: readback mapped device-local = {rb_local:?}, LM head writes {}",
            be.name(),
            if out.dev.is_none() {
                "the host buffer"
            } else {
                "a device-local buffer"
            }
        );
    }
}
