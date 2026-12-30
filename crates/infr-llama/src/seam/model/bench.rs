//! What `infr bench` gives a model: the context it opens, and the tokens it feeds,
//! `llama-bench`'s random ids or real text.

use anyhow::{Result, anyhow};

use super::SeamModel;
#[cfg(any(test, not(target_os = "macos")))]
use crate::seam::bench_depth::BenchDepth;

/// Run `timed` once `pause` has passed with no GPU work and the thread busy, as llama-bench's is
/// while it restores its cache.
#[cfg(any(test, not(target_os = "macos")))]
pub(super) fn after_pause<T>(pause: std::time::Duration, timed: impl FnOnce() -> T) -> T {
    let start = std::time::Instant::now();
    while start.elapsed() < pause {
        std::hint::spin_loop();
    }
    timed()
}

/// The multiple `infr bench` rounds its Vulkan context up to. `llama-bench` measures in a context
/// padded to it (`GGML_PAD` of `n_ctx` in `llama-context.cpp`), and the coopmat attention kernels
/// read whole key tiles, the largest of which is this many rows: they are picked only where that
/// read fits the cache, so an unpadded context runs a chunk that ends off the tile grid on the
/// split-K kernels past 512 keys, and on the scalar `attn_kv` up to there.
const BENCH_CTX_PAD: usize = 256;

/// The context a bench cell of `want` tokens opens under a context limit of `limit`: `want`
/// rounded up to [`BENCH_CTX_PAD`], no further than `limit`, and never below `want`.
fn bench_ctx_rows(want: usize, limit: usize) -> usize {
    want.next_multiple_of(BENCH_CTX_PAD).min(limit).max(want)
}

impl SeamModel {
    /// The context `infr bench` opens on Vulkan for a cell that needs `want` tokens: `want`
    /// padded for the attention kernels' tile reads, the padding going no further than `--ctx`,
    /// or the trained context without one.
    pub fn bench_ctx(&self, want: usize) -> usize {
        bench_ctx_rows(want, crate::seam::one_shot_ctx(&self.cfg, &self.ecfg))
    }

    /// Shared pp/tg/pg + depth benchmark loop over any [`infr_core::backend::Backend`] — used by
    /// both single-device [`Self::bench_vulkan`] and multi-GPU [`Self::bench_vulkan_multi`], and
    /// directly testable on CPU with a synthetic model.
    #[cfg(any(test, not(target_os = "macos")))]
    #[expect(clippy::too_many_arguments, reason = "the shape of one bench")]
    pub(super) fn bench_backend_loop<F, W>(
        &self,
        be: &dyn infr_core::backend::Backend,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
        rep_pause: std::time::Duration,
        run_step: F,
        on_after_warmup: W,
    ) -> Result<(Vec<f64>, Option<crate::seam::SeamKv>)>
    where
        F: Fn(
            &[u32],
            usize,
            usize,
            Option<&crate::sampling::RequestCtx>,
            &mut Option<crate::seam::SeamKv>,
        ) -> Result<crate::GenStats>,
        W: FnOnce(&mut Option<crate::seam::SeamKv>),
    {
        let (p_eff, g_eff) = pg.unwrap_or((n_prompt, n_gen));
        // +16: the untimed warmup runs an 8-prompt + 2-gen turn through the SAME session, so the
        // KV must fit it even when the measured shape is tiny (pp2 with +8 sized the cache to 10
        // and the warmup itself overflowed it).
        let want = self.bench_ctx(depth + p_eff.max(1) + g_eff + 16);
        let vocab = self.cfg.vocab;
        let mut bench_depth = BenchDepth::new(&self.cfg, depth, pg);
        let mut state: Option<crate::seam::SeamKv> = None;
        let run = |prompt_len: usize,
                   gen_tokens: usize,
                   state: &mut Option<crate::seam::SeamKv>|
         -> Result<crate::GenStats> {
            let prompt = workload.prompt(prompt_len.max(1), vocab)?;
            let req = workload.decode_req(prompt.len(), gen_tokens, vocab);
            let stats = run_step(&prompt, gen_tokens, want, req.as_ref(), state)?;
            // A stop cuts a generation short, and its time over the tokens asked for is no rate.
            infr_core::shutdown::ensure_not_requested()?;
            Ok(stats)
        };
        let unprofiled = |prompt_len: usize,
                          gen_tokens: usize,
                          state: &mut Option<crate::seam::SeamKv>|
         -> Result<crate::GenStats> {
            crate::with_profiling_suppressed(|| run(prompt_len, gen_tokens, state))
        };
        let one_rep = |bench_depth: &mut BenchDepth,
                       state: &mut Option<crate::seam::SeamKv>|
         -> Result<f64> {
            bench_depth.back_to_depth(
                &self.cfg,
                &mut &*be,
                |be| *be,
                state,
                |_, state| unprofiled(depth + 1, 0, state).map(drop),
            )?;
            after_pause(rep_pause, || {
                if let Some((p, g)) = pg {
                    let s = run(depth + p, g, state)?;
                    Ok((p + g) as f64 / (s.prompt_secs + s.decode_secs).max(1e-9))
                } else if n_gen > 0 {
                    let s = run(depth + 1, n_gen, state)?;
                    Ok(n_gen as f64 / s.decode_secs.max(1e-9))
                } else {
                    let s = run(depth + n_prompt + 1, 0, state)?;
                    Ok(n_prompt as f64 / s.prompt_secs.max(1e-9))
                }
            })
        };
        // Untimed warmup: uploads the weights and compiles the pipelines a generic turn hits.
        unprofiled(8, 2, &mut state)?;
        // Untimed warm rep AT THE MEASURED SHAPE, discarded (docs/perf/benchmarking.md).
        crate::with_profiling_suppressed(|| one_rep(&mut bench_depth, &mut state))?;
        on_after_warmup(&mut state);
        infr_prof_rt::gpu_reset();
        let mut samples = Vec::with_capacity(reps);
        for _ in 0..reps.max(1) {
            samples.push(one_rep(&mut bench_depth, &mut state)?);
        }
        Ok((samples, state))
    }
}

/// The text `infr bench --workload text` feeds when no file is named: the frozen deep-context
/// prompt of the GPU tolerance gate (`docs/testing/gpu-tolerance.md`, "The prompt"), files of this
/// repository joined in a fixed order. Real prose and code with no repetition, as a coding
/// agent's context is, and frozen, so a figure measured on it stays comparable with a later one.
pub const BENCH_TEXT_BUILTIN: &str = include_str!("../../../tests/fixtures/deep_context.txt");

/// What one `infr bench` run feeds the model at every step it times or warms: the prefill, the
/// depth fill, and the decode.
///
/// The ids matter on a routed-expert model, where they choose the experts each token runs
/// through: a decode fed its own tokens and one fed random ids are different loads, and only the
/// second is what `llama-bench` measures.
#[derive(Clone, Debug)]
pub enum BenchWorkload {
    /// `llama-bench`'s workload: the prefill, the depth fill and every decode step feed ids from
    /// one seeded random stream (`bench_prompt_ids`), so no step's input depends on the
    /// model's output. A depth fill is a prefix of the prompt after it, and a decode feeds the
    /// stream's continuation.
    LlamaBench,
    /// A real-text workload: the prefill and the depth fill feed the text's tokens, from its
    /// start, and the decode feeds the model's own greedy tokens. Never repeated: a run that needs
    /// more tokens than the text holds is refused.
    Text {
        /// What the run is reported as ([`BenchWorkload::label`]).
        label: String,
        /// The text's token ids.
        ids: Vec<u32>,
    },
}

impl BenchWorkload {
    /// The name every bench result is reported under, so no figure is read without knowing
    /// which workload produced it.
    pub fn label(&self) -> &str {
        match self {
            Self::LlamaBench => "llama-bench",
            Self::Text { label, .. } => label,
        }
    }

    /// The `n` ids a prompt of `n` tokens feeds, for a model of `vocab` token ids. A shorter
    /// prompt is a prefix of a longer one, which the depth fill relies on: the timed run then
    /// prefills only the suffix after it.
    pub(crate) fn prompt(&self, n: usize, vocab: usize) -> Result<Vec<u32>> {
        match self {
            Self::LlamaBench => Ok(super::bench_prompt_ids(n, vocab)),
            Self::Text { label, ids } => ids.get(..n).map(<[u32]>::to_vec).ok_or_else(|| {
                anyhow!(
                    "the bench text ({label}) is {} tokens, fewer than the {n} one prompt of this \
                     run feeds (a warmup, a depth fill, or the timed prompt with the token the \
                     decode starts from); a text is never repeated, so give a longer one or ask \
                     for a shorter prompt or depth",
                    ids.len()
                )
            }),
        }
    }

    /// The request a decode of `n_gen` tokens after a `prompt_len`-token prompt runs under:
    /// `llama-bench`'s feeds the random stream's next `n_gen - 1` ids (the decode's first step
    /// feeds the prompt's last token)
    /// ([`RequestCtx::with_decode_feed`](crate::sampling::RequestCtx::with_decode_feed)); a
    /// text workload's decode feeds what it samples, so it runs under none.
    pub(crate) fn decode_req(
        &self,
        prompt_len: usize,
        n_gen: usize,
        vocab: usize,
    ) -> Option<crate::sampling::RequestCtx> {
        match self {
            Self::LlamaBench if n_gen > 0 => {
                let mut ids = super::bench_prompt_ids(prompt_len + n_gen - 1, vocab);
                let feed = ids.split_off(prompt_len);
                Some(crate::sampling::RequestCtx::new(Default::default()).with_decode_feed(feed))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::BenchWorkload;
    use super::bench_ctx_rows;

    /// `llama-bench`'s decode feeds the random stream's continuation past the prompt, whatever
    /// the prompt's length, so a decode's inputs are fixed before the model runs.
    #[test]
    fn the_llama_bench_decode_feeds_the_stream_past_the_prompt() {
        let vocab = 151_936;
        let w = BenchWorkload::LlamaBench;
        let stream = super::super::bench_prompt_ids(1024 + 64, vocab);
        for prompt_len in [1, 17, 1024] {
            assert_eq!(w.prompt(prompt_len, vocab).unwrap(), stream[..prompt_len]);
            let req = w.decode_req(prompt_len, 64, vocab).expect("a fed decode");
            assert_eq!(
                req.decode_feed().unwrap(),
                &stream[prompt_len..prompt_len + 63],
                "prompt {prompt_len}"
            );
        }
        assert!(w.decode_req(16, 0, vocab).is_none(), "no decode, no feed");
    }

    /// A text workload feeds the text's own tokens from its start, decodes what it samples, and
    /// refuses a prompt longer than the text rather than repeating it.
    #[test]
    fn a_text_workload_feeds_its_tokens_and_refuses_to_repeat_them() {
        let ids: Vec<u32> = (100..140).collect();
        let w = BenchWorkload::Text {
            label: "text:t.txt".to_string(),
            ids: ids.clone(),
        };
        assert_eq!(w.label(), "text:t.txt");
        assert_eq!(w.prompt(40, 1000).unwrap(), ids);
        assert_eq!(w.prompt(7, 1000).unwrap(), ids[..7]);
        assert!(
            w.decode_req(7, 64, 1000).is_none(),
            "the decode feeds its own tokens"
        );
        let err = w.prompt(41, 1000).unwrap_err().to_string();
        assert!(err.contains("is 40 tokens, fewer than the 41"), "{err}");
    }

    /// A context limit far past every cell below.
    const TRAINED: usize = 40_960;

    #[test]
    fn the_bench_context_covers_the_tile_read_at_the_cell_s_end() {
        // infr-vulkan's `NONFA_KV_TILE`, the longest tile of keys a kernel reads whole.
        const NONFA_KV_TILE: usize = 256;
        for end in [544usize, 992, 4128] {
            // What `bench_vulkan` asks for: the cell's end and its headroom.
            let rows = bench_ctx_rows(end + 16, TRAINED);
            assert!(
                rows >= end.next_multiple_of(NONFA_KV_TILE),
                "a cell ending at {end} got {rows} rows"
            );
        }
    }

    #[test]
    fn a_context_limit_stops_the_padding_and_never_cuts_the_cell() {
        assert_eq!(bench_ctx_rows(560, TRAINED), 768);
        assert_eq!(bench_ctx_rows(768, TRAINED), 768);
        assert_eq!(bench_ctx_rows(560, 700), 700, "padded up to the limit only");
        assert_eq!(bench_ctx_rows(560, 512), 560, "a cell past the limit stays");
    }

    #[test]
    fn bench_multi_from_cfg_resolves_modes_p2p_and_precedence() {
        use super::super::{BenchMulti, BenchMultiMode};

        let mut ec = crate::EngineConfig::default();
        assert_eq!(BenchMulti::from_cfg(&ec), None);

        // Expert parallel alone.
        ec.multi.expert_parallel = Some(vec![0, 1]);
        ec.multi.ep_p2p = false;
        let m = BenchMulti::from_cfg(&ec).expect("ep");
        assert_eq!(m.mode, BenchMultiMode::ExpertParallel);
        assert_eq!(m.devices, vec![0, 1]);
        assert!(!m.p2p);
        assert_eq!(m.bench_tag(), " [expert_parallel Vulkan0,Vulkan1, p2p=off]");

        // Tensor parallel beats expert parallel (matching `infr run`).
        ec.multi.tensor_parallel = Some(vec![1, 2]);
        ec.multi.tp_p2p = true;
        let m = BenchMulti::from_cfg(&ec).expect("tp");
        assert_eq!(m.mode, BenchMultiMode::TensorParallel);
        assert_eq!(m.devices, vec![1, 2]);
        assert!(m.p2p);
        assert_eq!(m.bench_tag(), " [tensor_parallel Vulkan1,Vulkan2]");

        // Pipeline beats tensor parallel (matching `infr run`).
        ec.multi.pipeline = Some(vec![0, 1, 2]);
        ec.multi.pipeline_p2p = false;
        let m = BenchMulti::from_cfg(&ec).expect("pipeline");
        assert_eq!(m.mode, BenchMultiMode::Pipeline);
        assert_eq!(m.devices, vec![0, 1, 2]);
        assert!(!m.p2p);
        assert_eq!(
            m.bench_tag(),
            " [pipeline Vulkan0,Vulkan1,Vulkan2, p2p=off]"
        );
    }

    #[test]
    fn bench_multi_resolve_validates_modes_and_device_counts() {
        use super::super::{BenchMulti, BenchMultiMode};

        // Unset -> None.
        let ec = crate::EngineConfig::default();
        assert_eq!(BenchMulti::resolve(&ec).unwrap(), None);

        // Valid pipeline (>= 2 devices).
        let mut ec = crate::EngineConfig::default();
        ec.multi.pipeline = Some(vec![0, 1]);
        let m = BenchMulti::resolve(&ec).unwrap().expect("pipeline");
        assert_eq!(m.mode, BenchMultiMode::Pipeline);
        assert_eq!(m.devices, vec![0, 1]);
        assert_eq!(m.summary(), "pipeline Vulkan0,Vulkan1");

        // Valid tensor_parallel (>= 2 devices).
        let mut ec = crate::EngineConfig::default();
        ec.multi.tensor_parallel = Some(vec![0, 1]);
        ec.multi.tp_p2p = false;
        let m = BenchMulti::resolve(&ec).unwrap().expect("tp");
        assert_eq!(m.mode, BenchMultiMode::TensorParallel);
        assert_eq!(m.summary(), "tensor_parallel Vulkan0,Vulkan1, p2p=off");

        // Valid expert_parallel (>= 1 device).
        let mut ec = crate::EngineConfig::default();
        ec.multi.expert_parallel = Some(vec![0]);
        let m = BenchMulti::resolve(&ec).unwrap().expect("ep");
        assert_eq!(m.mode, BenchMultiMode::ExpertParallel);
        assert_eq!(m.devices, vec![0]);

        // Too few devices for pipeline.
        let mut ec = crate::EngineConfig::default();
        ec.multi.pipeline = Some(vec![0]);
        let err = BenchMulti::resolve(&ec).unwrap_err();
        assert!(err.to_string().contains("at least 2 devices"), "{err:#}");

        // Too few devices for tensor_parallel.
        let mut ec = crate::EngineConfig::default();
        ec.multi.tensor_parallel = Some(vec![0]);
        let err = BenchMulti::resolve(&ec).unwrap_err();
        assert!(err.to_string().contains("at least 2 devices"), "{err:#}");

        // Too few devices for expert_parallel.
        let mut ec = crate::EngineConfig::default();
        ec.multi.expert_parallel = Some(vec![]);
        let err = BenchMulti::resolve(&ec).unwrap_err();
        assert!(err.to_string().contains("at least 1 device"), "{err:#}");

        // Conflicting modes: pipeline + tensor_parallel.
        let mut ec = crate::EngineConfig::default();
        ec.multi.pipeline = Some(vec![0, 1]);
        ec.multi.tensor_parallel = Some(vec![0, 1]);
        let err = BenchMulti::resolve(&ec).unwrap_err();
        assert!(
            err.to_string().contains("cannot combine multiple [multi]"),
            "{err:#}"
        );

        // Conflicting modes: tensor_parallel + expert_parallel.
        let mut ec = crate::EngineConfig::default();
        ec.multi.tensor_parallel = Some(vec![0, 1]);
        ec.multi.expert_parallel = Some(vec![0, 1]);
        let err = BenchMulti::resolve(&ec).unwrap_err();
        assert!(
            err.to_string().contains("cannot combine multiple [multi]"),
            "{err:#}"
        );
    }

    /// The shared `bench_backend_loop` (used by both single-device and multi-GPU Vulkan benches)
    /// must bind weights once on the cold warmup and reuse the session across `pp`, `tg`, `pg`,
    /// and `depth > 0` reps without re-binding.
    #[test]
    fn bench_backend_loop_runs_pp_tg_pg_and_depth_binding_weights_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let gguf = super::super::bench_placement_tests::tiny_llama_gguf("bench-loop");
        let model = super::SeamModel::load_with(
            gguf.path(),
            None,
            std::sync::Arc::new(crate::EngineConfig::default()),
        )
        .expect("load tiny model");
        let cpu = infr_cpu::CpuBackend::new();
        for (name, n_prompt, n_gen, depth, pg) in [
            ("pp", 4, 0, 0, None),
            ("tg", 0, 3, 0, None),
            ("pg", 0, 0, 0, Some((4, 2))),
            ("pp_depth", 4, 0, 4, None),
        ] {
            let cold_calls = AtomicUsize::new(0);
            let bind = crate::seam::cpu_bind_with(&cpu, None, None);
            let warm: Box<crate::seam::BindWeight<'_>> = Box::new(|w, _tb, _dt, _n| {
                Err(anyhow::anyhow!("warm bench rep must not re-bind {w}"))
            });
            let (samples, state) = model
                .bench_backend_loop(
                    &cpu,
                    &BenchWorkload::LlamaBench,
                    n_prompt,
                    n_gen,
                    depth,
                    pg,
                    2,
                    std::time::Duration::ZERO,
                    |prompt, gen_tokens, want, req, state| {
                        let binder: &crate::seam::BindWeight<'_> = if state.is_some() {
                            &*warm
                        } else {
                            cold_calls.fetch_add(1, Ordering::Relaxed);
                            &*bind
                        };
                        let (_, stats) = crate::seam::generate_dense_backend(
                            &cpu,
                            binder,
                            &model.gguf,
                            &model.cfg,
                            &model.ecfg,
                            model.embd(),
                            model.per_layer_embd.as_ref(),
                            prompt,
                            gen_tokens,
                            |_| {},
                            state,
                            want,
                            crate::seam::ForwardJob {
                                req,
                                ..Default::default()
                            },
                        )?;
                        Ok(stats)
                    },
                    |_| {},
                )
                .unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert_eq!(samples.len(), 2, "{name}");
            assert!(
                samples.iter().all(|s| s.is_finite() && *s > 0.0),
                "{name}: {samples:?}"
            );
            assert!(state.is_some(), "{name}: session populated");
            assert_eq!(
                cold_calls.load(Ordering::Relaxed),
                1,
                "{name}: weights bound once"
            );
        }
    }
}
