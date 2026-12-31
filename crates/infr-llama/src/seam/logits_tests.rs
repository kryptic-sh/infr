//! The logits each host reader gets are the step's own, and the same bits whether the LM head
//! wrote the session's decode row directly or through a device-local buffer copied across (inside
//! the forward command buffer via `Op::Copy` on host-sampled steps, or via `HostLogits::read`
//! otherwise). Every GPU test runs both placements of the decode row on the test environment's
//! device (`INFR_DEV`) with Qwen3-0.6B, skips without the model, and counts standalone and
//! in-graph copies separately so a run shows which path it took. The prefill tap is always written
//! directly; the forced-logits test guards it against a stale row all the same.
//!
//! Run: `INFR_DEV=Vulkan1 cargo test -p infr-llama --release --lib seam::logits -- --ignored
//! --test-threads=1`

// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its per-run notices as test output.
#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex, OnceLock};

    use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
    use infr_core::graph::{Graph, Op, TensorKind};
    use infr_gguf::Gguf;
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

    use super::super::test_hooks::{COPIES, FORCE_DIRECT, IN_GRAPH_COPIES};
    use crate::SeamModel;
    use crate::seam::PrefillHead;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct CopyCounts {
        /// Standalone `be.copy_buffer` (`one_shot`) copies performed by `HostLogits::read`.
        one_shot: u64,
        /// In-graph `Op::Copy` transfers downloaded via `HostLogits::read_copied`.
        in_graph: u64,
    }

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

    struct SpyCpu {
        inner: infr_cpu::CpuBackend,
        replay: bool,
        graphs: Mutex<Vec<Graph>>,
    }
    impl Backend for SpyCpu {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn eb_sample_stats(&self) -> bool {
            self.inner.eb_sample_stats()
        }
        fn capabilities(&self) -> Capabilities {
            let mut caps = self.inner.capabilities();
            caps.decode_replay = self.replay;
            caps
        }
        fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
            None
        }
        fn decode_replay_ready(&self, _plan: &dyn Plan, _bindings: &Bindings) -> bool {
            self.replay
        }
        fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
            self.inner.alloc(bytes, usage)
        }
        fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
            self.inner.upload(dst, src)
        }
        fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
            self.inner.download(src, dst)
        }
        fn copy_buffer(
            &self,
            src: &dyn Buffer,
            dst: &dyn Buffer,
            bytes: usize,
        ) -> infr_core::Result<()> {
            self.inner.copy_buffer(src, dst, bytes)
        }
        fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
            self.graphs.lock().unwrap().push(graph.clone());
            if self.replay && graph.replay_only {
                // CpuBackend rejects `replay_only` graphs on execute; this test only executes a
                // single pos=0 step where the baked position matches the live position.
                let mut g = graph.clone();
                g.replay_only = false;
                self.inner.compile(&g)
            } else {
                self.inner.compile(graph)
            }
        }
        fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
            self.inner.execute(plan, bindings)
        }
        fn sync(&self) -> infr_core::Result<()> {
            self.inner.sync()
        }
    }

    const NE: usize = 32;
    const NFF: usize = 64;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 32;

    /// A one-layer llama of random weights, small enough to run on the CPU backend.
    fn tiny_llama() -> SyntheticModel {
        let u = |key: &str, v: usize| (format!("llama.{key}"), Meta::U32(v as u32));
        SyntheticModel {
            meta: vec![
                (
                    "general.architecture".to_string(),
                    Meta::Str("llama".to_string()),
                ),
                u("block_count", 1),
                u("context_length", 64),
                u("embedding_length", NE),
                u("feed_forward_length", NFF),
                u("attention.head_count", N_HEAD),
                u("attention.head_count_kv", N_KV),
                u("rope.dimension_count", HD),
                ("llama.rope.freq_base".to_string(), Meta::F32(1.0e4)),
                (
                    "llama.attention.layer_norm_rms_epsilon".to_string(),
                    Meta::F32(1.0e-5),
                ),
            ],
            tensors: vec![
                TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
                TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
                TensorSpec::new("blk.0.attn_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new("blk.0.ffn_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new(
                    "blk.0.attn_q.weight",
                    vec![NE, N_HEAD * HD],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new("blk.0.attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                TensorSpec::new("blk.0.attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                TensorSpec::new(
                    "blk.0.attn_output.weight",
                    vec![N_HEAD * HD, NE],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new("blk.0.ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.2)),
                TensorSpec::new("blk.0.ffn_up.weight", vec![NE, NFF], Fill::Rand(0.2)),
                TensorSpec::new("blk.0.ffn_down.weight", vec![NFF, NE], Fill::Rand(0.2)),
            ],
        }
    }

    fn has_trailing_logits_copy(graph: &Graph) -> bool {
        let n = graph.ops.len();
        if n < 2 {
            return false;
        }
        match (&graph.ops[n - 2], &graph.ops[n - 1]) {
            (
                Op::Linear {
                    dst: lm_dst, out_f, ..
                },
                Op::Copy {
                    src,
                    src_off: 0,
                    dst: host_dst,
                    dst_off: 0,
                    n: copy_n,
                },
            ) => {
                *out_f == VOCAB as u32
                    && *src == *lm_dst
                    && *copy_n == VOCAB as u32
                    && matches!(graph.tensors[host_dst.0 as usize].kind, TensorKind::Output)
            }
            _ => false,
        }
    }

    fn has_trailing_softcap_logits_copy(graph: &Graph, want_cap: f32) -> bool {
        let n = graph.ops.len();
        if n < 3 {
            return false;
        }
        match (&graph.ops[n - 3], &graph.ops[n - 2], &graph.ops[n - 1]) {
            (
                Op::Linear {
                    dst: lm_dst, out_f, ..
                },
                Op::Softcap {
                    x: sc_x,
                    dst: sc_dst,
                    cap,
                    n: sc_n,
                },
                Op::Copy {
                    src,
                    src_off: 0,
                    dst: host_dst,
                    dst_off: 0,
                    n: copy_n,
                },
            ) => {
                *out_f == VOCAB as u32
                    && *sc_x == *lm_dst
                    && *sc_dst == *lm_dst
                    && *cap == want_cap
                    && *sc_n == VOCAB as u32
                    && *src == *lm_dst
                    && *copy_n == VOCAB as u32
                    && matches!(graph.tensors[host_dst.0 as usize].kind, TensorKind::Output)
            }
            _ => false,
        }
    }

    struct RunOut {
        ids: Vec<u32>,
        /// First frontier step's logits captured via `logits_out` (populated on host-sampled runs,
        /// directly from `read_copied` when staged or `read` when direct).
        first_row: Option<Vec<f32>>,
        /// Last step's logits read directly via `HostLogits::read_copied` BEFORE `read()`
        /// (populated on staged host-sampled runs).
        copied_row: Option<Vec<f32>>,
        /// Last step's logits read via standalone `HostLogits::read`.
        tail_row: Vec<f32>,
        graphs: Vec<Graph>,
        counts: CopyCounts,
        tail_counts: CopyCounts,
    }

    /// The synthetic model opened, and what every run over it shares.
    struct Rig {
        g: Gguf,
        cfg: crate::Config,
        embd: OnceLock<Vec<f32>>,
    }

    impl Rig {
        fn run(
            &self,
            run_cfg: &crate::Config,
            replay: bool,
            direct: bool,
            gpu_argmax: bool,
            prompt: &[u32],
            steps: usize,
        ) -> RunOut {
            let spy = SpyCpu {
                inner: infr_cpu::CpuBackend::new(),
                replay,
                graphs: Mutex::new(Vec::new()),
            };
            let mut ec = crate::EngineConfig::default();
            ec.spec.gpu_argmax = gpu_argmax;
            ec.sampling.ignore_eos = true;
            let mut state = None;
            let mut first_buf = Vec::new();
            let capture_first = !gpu_argmax;
            let (ids, counts) = placed(direct, || {
                let (ids, _) = crate::seam::runner::generate_dense_backend_bound(
                    &spy,
                    &crate::seam::cpu_upload_bind(&spy.inner),
                    &self.g,
                    run_cfg,
                    &ec,
                    crate::seam::TokenEmbd::new(&self.embd, &self.g, run_cfg),
                    None,
                    prompt,
                    steps,
                    |_| {},
                    &mut state,
                    64,
                    crate::seam::ForwardJob {
                        logits_out: capture_first.then_some(&mut first_buf),
                        ..Default::default()
                    },
                )
                .expect("synthetic generate");
                ids
            });
            let st = state.as_ref().expect("session state");
            // Read the in-graph copied host buffer directly BEFORE standalone `read()` touches it.
            let copied_row = if !direct && !gpu_argmax {
                let mut row = vec![0.0f32; VOCAB];
                let (_, c) = placed(direct, || {
                    st.logits
                        .read_copied(&spy, &mut row)
                        .expect("direct read_copied of last step");
                });
                assert_eq!(
                    c,
                    CopyCounts {
                        one_shot: 0,
                        in_graph: 1,
                    }
                );
                Some(row)
            } else {
                None
            };
            let mut tail_row = vec![0.0f32; VOCAB];
            let (_, tail_counts) = placed(direct, || {
                st.logits
                    .read(&spy, &mut tail_row)
                    .expect("tail logits read");
            });
            let graphs = spy.graphs.into_inner().unwrap();
            RunOut {
                ids,
                first_row: capture_first.then_some(first_buf),
                copied_row,
                tail_row,
                graphs,
                counts,
                tail_counts,
            }
        }
    }

    /// The per-token decode path, staged against direct and against GPU sampling.
    fn check_per_token(rig: &Rig) {
        let cfg = &rig.cfg;
        // 1. Per-token path: prompt length 2 feeds pos 0 (non-frontier) then samples 3 frontier
        //    steps at pos 1..=3.
        const STEPS: usize = 3;
        let pt_staged = rig.run(cfg, false, false, false, &[1, 2], STEPS);
        assert_eq!(pt_staged.graphs.len(), 1 + STEPS);
        assert!(
            !has_trailing_logits_copy(&pt_staged.graphs[0]),
            "non-frontier prompt step must not copy logits to host"
        );
        for (i, graph) in pt_staged.graphs[1..].iter().enumerate() {
            assert!(
                has_trailing_logits_copy(graph),
                "staged host-sampled decode step {i} must append Op::Copy to host Output"
            );
        }
        assert_eq!(
            pt_staged.counts,
            CopyCounts {
                one_shot: 0,
                in_graph: STEPS as u64,
            }
        );
        // Standalone read after the run still copies from dev -> host idempotently.
        assert_eq!(
            pt_staged.tail_counts,
            CopyCounts {
                one_shot: 1,
                in_graph: 0,
            }
        );

        let pt_direct = rig.run(cfg, false, true, false, &[1, 2], STEPS);
        assert!(
            pt_direct
                .graphs
                .iter()
                .all(|gr| !has_trailing_logits_copy(gr)),
            "direct placement must omit trailing Op::Copy"
        );
        for (i, (sg, dg)) in pt_staged
            .graphs
            .iter()
            .zip(pt_direct.graphs.iter())
            .enumerate()
        {
            assert_eq!(
                infr_core::precision::graph_id(sg),
                infr_core::precision::graph_id(dg),
                "per-token step {i}: staged trailing Output Op::Copy must keep the same graph_id"
            );
        }
        assert_eq!(
            pt_direct.counts,
            CopyCounts {
                one_shot: 0,
                in_graph: 0,
            }
        );
        assert_eq!(
            pt_direct.tail_counts,
            CopyCounts {
                one_shot: 0,
                in_graph: 0,
            }
        );
        assert_eq!(pt_staged.ids, pt_direct.ids);
        // Directly check bit-identity of BOTH the first frontier step (`logits_out` via
        // `read_copied`) and the last step (`read_copied` before `read`), as well as `tail_row`.
        assert_eq!(
            bits(pt_staged.first_row.as_deref().unwrap()),
            bits(pt_direct.first_row.as_deref().unwrap()),
            "per-token first-step read_copied logits must be bit-identical to direct"
        );
        assert_eq!(
            bits(pt_staged.copied_row.as_deref().unwrap()),
            bits(&pt_direct.tail_row),
            "per-token last-step read_copied logits must be bit-identical to direct"
        );
        assert_eq!(bits(&pt_staged.tail_row), bits(&pt_direct.tail_row));

        let pt_gpu = rig.run(cfg, false, false, true, &[1, 2], STEPS);
        assert!(
            pt_gpu.graphs.iter().all(|gr| !has_trailing_logits_copy(gr)),
            "GPU-sampled decode must omit trailing Op::Copy"
        );
        assert!(
            matches!(pt_gpu.graphs[1].ops.last(), Some(Op::Argmax { .. })),
            "GPU-sampled decode graph should end in Op::Argmax"
        );
        assert_eq!(
            pt_gpu.counts,
            CopyCounts {
                one_shot: 0,
                in_graph: 0,
            }
        );
        assert_eq!(
            pt_gpu.tail_counts,
            CopyCounts {
                one_shot: 1,
                in_graph: 0,
            }
        );
        assert_eq!(pt_gpu.ids, pt_direct.ids);
        assert_eq!(bits(&pt_gpu.tail_row), bits(&pt_direct.tail_row));
    }

    /// The record-once replay path, the same three ways. Returns the direct placement's run.
    fn check_replay(rig: &Rig) -> RunOut {
        let cfg = &rig.cfg;
        // 2. Decode replay path (`replay_only = true`, pos 0 single-token step): staged
        //    host-sampled graph includes the trailing Op::Copy; direct and GPU-sampled omit it.
        let ro_staged = rig.run(cfg, true, false, false, &[1], 1);
        assert_eq!(ro_staged.graphs.len(), 1);
        assert!(ro_staged.graphs[0].replay_only);
        assert!(
            has_trailing_logits_copy(&ro_staged.graphs[0]),
            "staged host-sampled replay graph must append Op::Copy"
        );
        assert_eq!(
            ro_staged.counts,
            CopyCounts {
                one_shot: 0,
                in_graph: 1,
            }
        );

        let ro_direct = rig.run(cfg, true, true, false, &[1], 1);
        assert_eq!(ro_direct.graphs.len(), 1);
        assert!(!has_trailing_logits_copy(&ro_direct.graphs[0]));
        assert_eq!(
            infr_core::precision::graph_id(&ro_staged.graphs[0]),
            infr_core::precision::graph_id(&ro_direct.graphs[0]),
            "replay graph: staged trailing Output Op::Copy must keep the same graph_id"
        );
        assert_eq!(
            ro_direct.counts,
            CopyCounts {
                one_shot: 0,
                in_graph: 0,
            }
        );
        assert_eq!(ro_staged.ids, ro_direct.ids);
        assert_eq!(
            bits(ro_staged.first_row.as_deref().unwrap()),
            bits(ro_direct.first_row.as_deref().unwrap()),
            "replay first-step read_copied logits must be bit-identical to direct"
        );
        assert_eq!(
            bits(ro_staged.copied_row.as_deref().unwrap()),
            bits(&ro_direct.tail_row),
            "replay last-step read_copied logits must be bit-identical to direct"
        );
        assert_eq!(bits(&ro_staged.tail_row), bits(&ro_direct.tail_row));

        let ro_gpu = rig.run(cfg, true, false, true, &[1], 1);
        assert_eq!(ro_gpu.graphs.len(), 1);
        assert!(!has_trailing_logits_copy(&ro_gpu.graphs[0]));
        assert!(matches!(
            ro_gpu.graphs[0].ops.last(),
            Some(Op::Argmax { .. })
        ));
        assert_eq!(
            ro_gpu.counts,
            CopyCounts {
                one_shot: 0,
                in_graph: 0,
            }
        );
        assert_eq!(ro_gpu.ids, ro_direct.ids);
        assert_eq!(bits(&ro_gpu.tail_row), bits(&ro_direct.tail_row));

        ro_direct
    }

    /// A model with a final softcap: the copy takes the post-softcap logits. `uncapped` is the
    /// direct run of the same step without the cap.
    fn check_softcap(rig: &Rig, uncapped: &RunOut) {
        let cfg = &rig.cfg;
        // 3. Final softcap (`final_softcap = 30.0`): staged host-sampled decode must emit
        //    `Op::Linear -> Op::Softcap -> Op::Copy` in that exact order, preserve `graph_id`
        //    parity with direct placement, and copy the post-softcap logits bit-identically.
        const SOFTCAP: f32 = 30.0;
        let mut cfg_softcap = cfg.clone();
        cfg_softcap.final_softcap = SOFTCAP;
        for replay in [false, true] {
            let sc_staged = rig.run(&cfg_softcap, replay, false, false, &[1], 1);
            let sc_direct = rig.run(&cfg_softcap, replay, true, false, &[1], 1);
            assert_eq!(sc_staged.graphs.len(), 1);
            assert!(
                has_trailing_softcap_logits_copy(&sc_staged.graphs[0], SOFTCAP),
                "replay={replay}: staged softcap decode must emit Linear -> Softcap -> Copy"
            );
            assert!(
                matches!(sc_direct.graphs[0].ops.last(), Some(Op::Softcap { .. })),
                "replay={replay}: direct softcap decode must end in Op::Softcap"
            );
            assert_eq!(
                infr_core::precision::graph_id(&sc_staged.graphs[0]),
                infr_core::precision::graph_id(&sc_direct.graphs[0]),
                "replay={replay}: softcap staged trailing Output Op::Copy must keep graph_id"
            );
            assert_eq!(
                sc_staged.counts,
                CopyCounts {
                    one_shot: 0,
                    in_graph: 1,
                }
            );
            assert_eq!(sc_staged.ids, sc_direct.ids);
            let sc_copied = sc_staged.copied_row.as_deref().unwrap();
            assert_eq!(
                bits(sc_staged.first_row.as_deref().unwrap()),
                bits(sc_direct.first_row.as_deref().unwrap()),
                "replay={replay}: softcap first-step read_copied logits differ from direct"
            );
            assert_eq!(
                bits(sc_copied),
                bits(&sc_direct.tail_row),
                "replay={replay}: softcap last-step read_copied logits differ from direct"
            );
            assert_ne!(
                bits(sc_copied),
                bits(&uncapped.tail_row),
                "replay={replay}: softcap must actually transform logits so post-softcap copy is proven"
            );
        }
    }

    /// Pure unit test (no GPU): the decode graph appends a trailing `Op::Copy` from the LM head's
    /// output into a host-visible Output tensor when staged and host-sampled (on both the per-token
    /// and record-once decode replay paths), omits it when direct, GPU-sampled, or on a
    /// non-frontier prompt-feed step, and produces bit-identical tokens and logits with zero
    /// standalone copies on host-sampled steps.
    #[test]
    fn decode_graph_copies_staged_host_sampled_logits_in_graph() {
        let tmp = TempGguf::write("logits-in-graph-copy", &tiny_llama());
        let g = Gguf::open(tmp.path()).expect("open synthetic GGUF");
        let cfg = crate::Config::from_gguf(&g).expect("synthetic config");
        let rig = Rig {
            g,
            cfg,
            embd: OnceLock::new(),
        };
        check_per_token(&rig);
        let ro_direct = check_replay(&rig);
        check_softcap(&rig, &ro_direct);
    }

    const PROMPT: &str = "The quick brown fox jumps over the lazy dog, and then it";

    /// Qwen3-0.6B under the test environment's device configuration, or `None` (said so) without
    /// it.
    fn model() -> Option<SeamModel> {
        let path = crate::test_qwen3_06b()?;
        let cfg = Arc::new(infr_testkit::env_device_config());
        Some(SeamModel::load_with(&path, None, cfg).expect("model load"))
    }

    /// `f` with the session decode rows it allocates placed `direct` (or device-local), and the
    /// standalone and in-graph copies its reads made.
    fn placed<T>(direct: bool, f: impl FnOnce() -> T) -> (T, CopyCounts) {
        FORCE_DIRECT.with(|d| d.set(Some(direct)));
        COPIES.with(|c| c.set(0));
        IN_GRAPH_COPIES.with(|c| c.set(0));
        let out = f();
        FORCE_DIRECT.with(|d| d.set(None));
        (
            out,
            CopyCounts {
                one_shot: COPIES.with(std::cell::Cell::get),
                in_graph: IN_GRAPH_COPIES.with(std::cell::Cell::get),
            },
        )
    }

    /// `f` with no forced placement (the tuning decides), and the standalone and in-graph copies
    /// its reads made.
    #[cfg(vulkan_backend)]
    fn placed_by_tuning<T>(f: impl FnOnce() -> T) -> (T, CopyCounts) {
        FORCE_DIRECT.with(|d| d.set(None));
        COPIES.with(|c| c.set(0));
        IN_GRAPH_COPIES.with(|c| c.set(0));
        let out = f();
        (
            out,
            CopyCounts {
                one_shot: COPIES.with(std::cell::Cell::get),
                in_graph: IN_GRAPH_COPIES.with(std::cell::Cell::get),
            },
        )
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
        assert_eq!(
            direct_copies,
            CopyCounts {
                one_shot: 0,
                in_graph: 0,
            },
            "the direct placement copied"
        );
        assert!(direct.prefill_rows > 0, "no prefill rows were read");
        // The prefill tap is written directly; `forced_logits` runs with GPU argmax on and reads
        // via `logits_out`, so each decode step copies once via `HostLogits::read`.
        assert_eq!(
            dev_copies,
            CopyCounts {
                one_shot: STEPS as u64,
                in_graph: 0,
            },
            "not one standalone copy per GPU-sampled forced_logits decode step"
        );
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
            "forced: {} prefill + {STEPS} decode rows bit-identical, {dev_copies:?}",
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
        assert_eq!(
            direct_copies,
            CopyCounts {
                one_shot: 0,
                in_graph: 0,
            },
            "the direct placement copied"
        );
        assert_eq!(
            dev_copies,
            CopyCounts {
                one_shot: 1,
                in_graph: 0,
            },
            "device-sampled steps copied, or the step after them did not"
        );
        assert_eq!(direct.ids, dev.ids, "the generations differ");
        assert_eq!(
            bits(&direct.row),
            bits(&dev.row),
            "the step after the generation differs between the placements"
        );
        println!(
            "greedy tail: {} ids ({} chained), row bit-identical, {dev_copies:?}",
            dev.ids.len(),
            dev.chained
        );
    }

    /// Host sampling, greedy: every step samples the row the host read, copied in-graph inside the
    /// forward command buffer with zero standalone `one_shot` copies, so it must pick what the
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
        assert_eq!(
            direct_copies,
            CopyCounts {
                one_shot: 0,
                in_graph: 0,
            },
            "the direct placement copied"
        );
        assert_eq!(
            dev_copies,
            CopyCounts {
                one_shot: 0,
                in_graph: N as u64 + 1,
            },
            "expected zero standalone copies and one in-graph copy per host-sampled step + tail"
        );
        assert_eq!(
            dev.ids, device.ids,
            "host sampling left the device's argmax"
        );
        assert_eq!(direct.ids, dev.ids, "the placements sampled differently");
        assert_eq!(bits(&direct.row), bits(&dev.row), "the step after differs");
        println!("host greedy: {N} ids match the device argmax, {dev_copies:?}");
    }

    /// Host sampling, greedy on the static per-token decode path (`replay = false`): every step
    /// copies in-graph inside its per-token forward command buffer with zero standalone copies.
    #[test]
    #[ignore = "requires a Vulkan GPU and Qwen3-0.6B"]
    fn host_greedy_no_replay_reads_each_steps_logits_in_graph() {
        let Some(m) = model() else { return };
        let prompt = m.encode(PROMPT).unwrap();
        const N: usize = 6;
        let edit = |ec: &mut crate::EngineConfig| {
            ec.spec.gpu_argmax = false;
            ec.kernels.vulkan.replay = false;
        };
        let run = |direct| placed(direct, || m.greedy_tail_vulkan(edit, &prompt, N).unwrap());
        let (direct, direct_copies) = run(true);
        let (dev, dev_copies) = run(false);
        assert_eq!(
            direct_copies,
            CopyCounts {
                one_shot: 0,
                in_graph: 0,
            },
            "the direct placement copied"
        );
        assert_eq!(
            dev_copies,
            CopyCounts {
                one_shot: 0,
                in_graph: N as u64 + 1,
            },
            "expected zero standalone copies and one in-graph copy per per-token step + tail"
        );
        assert_eq!(direct.ids, dev.ids, "the placements sampled differently");
        assert_eq!(bits(&direct.row), bits(&dev.row), "the step after differs");
        println!("host greedy static decode: {N} ids identical, {dev_copies:?}");
    }

    /// Host sampling, stochastic (temperature, top-k, a fixed seed, the device sampler off): the
    /// same draws over the same rows pick the same tokens in both placements, using in-graph
    /// copies with zero standalone `one_shot` copies when staged.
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
        assert_eq!(
            direct_copies,
            CopyCounts {
                one_shot: 0,
                in_graph: 0,
            },
            "the direct placement copied"
        );
        assert_eq!(
            dev_copies,
            CopyCounts {
                one_shot: 0,
                in_graph: N as u64 + 1,
            },
            "expected zero standalone copies and one in-graph copy per sampled step + tail"
        );
        assert_eq!(direct.ids, dev.ids, "the placements sampled differently");
        assert_eq!(bits(&direct.row), bits(&dev.row), "the step after differs");
        println!("host temperature: {N} ids identical, {dev_copies:?}");
    }

    /// `logits.decode_row` picks the placement itself, with no test hook: `direct` never copies,
    /// `auto` copies once per decode step where the device's `Readback` memory is not mapped
    /// device-local, and the rows are the same bits either way.
    #[cfg(vulkan_backend)]
    #[test]
    #[ignore = "requires a Vulkan GPU and Qwen3-0.6B"]
    fn the_decode_row_tuning_picks_the_placement_with_identical_rows() {
        use infr_core::backend::{Backend, BufferUsage};
        let Some(path) = crate::test_qwen3_06b() else {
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
        assert_eq!(
            direct_copies,
            CopyCounts {
                one_shot: 0,
                in_graph: 0,
            },
            "logits.decode_row = direct copied"
        );
        let want = CopyCounts {
            one_shot: if readback_local { 0 } else { STEPS as u64 },
            in_graph: 0,
        };
        assert_eq!(auto_copies, want, "logits.decode_row = auto");
        assert_eq!(direct.seq, auto.seq, "the forced tokens differ");
        assert_eq!(
            bits(&direct.logits),
            bits(&auto.logits),
            "the rows differ between the values"
        );
        println!("decode_row: direct {direct_copies:?}, auto {auto_copies:?}, rows bit-identical");
    }

    /// Which placement the device's own `Readback` memory picks, printed for the report; a
    /// placement the device does not pick is still exercised by the tests above.
    #[cfg(vulkan_backend)]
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
