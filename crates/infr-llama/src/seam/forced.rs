//! Teacher-forced and greedy-tail runs.

use super::*;

/// The backend a teacher-forced run drives ([`crate::SeamModel::forced_logits`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForcedOn {
    /// The CPU backend in reference mode (`kernels.cpu.reference`: quantized weights decoded to
    /// f32 and dotted in f32, no int8 activations).
    CpuReference,
    /// The production CPU backend.
    Cpu,
    /// The Vulkan backend on the engine configuration's device.
    Vulkan,
    /// The Metal backend; an error where the target is not macOS.
    Metal,
}

/// Which prefill rows a teacher-forced run scores ([`crate::SeamModel::forced_logits`]). Each
/// scored row costs a vocabulary-wide head the production prefill never runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillHead {
    /// Every prompt row before the frontier.
    All,
    /// The last row of each prefill chunk.
    LastOfChunk,
    /// No prefill row: the batched prefill runs exactly as in production, and only the decode
    /// rows are scored.
    Off,
    /// Every prompt row from this position on, to the frontier: the tail of a long prompt, so a
    /// run at depth reads back as many vocabulary-wide rows as it scores and no more. A chunk
    /// that straddles the position runs the head over its rows from there on.
    From(usize),
}

/// One canvas-denoise step in a teacher-forced run (`forced_run`).
#[derive(Clone, Debug, PartialEq)]
pub struct DenoiseStep {
    /// The canvas token ids fed at this step.
    pub canvas_tokens: Vec<u32>,
    /// Self-conditioning softmax temperature divisor (`probs = softmax(sc_logits * temp_inv)`).
    /// Unused on step 0 (`ScLogits::Off`).
    pub temp_inv: f32,
}

/// What a teacher-forced run produced: the logits at every position it scored, in position
/// order. See [`crate::SeamModel::forced_logits`].
#[derive(Clone, Debug)]
pub struct ForcedLogits {
    /// The scored positions; row `r` of `logits` is the next-token distribution after
    /// `seq[..=positions[r]]` for prefill and decode rows, and the 0-based denoise row index for
    /// the trailing [`Self::denoise_rows`] canvas-denoise rows.
    pub positions: Vec<usize>,
    /// `[positions.len() * vocab]` raw logits (post-softcap, pre-softmax).
    pub logits: Vec<f32>,
    pub vocab: usize,
    /// How many of the leading rows came from the batched prefill; the middle rows came from one
    /// decode step each, and the trailing [`Self::denoise_rows`] from canvas denoise steps.
    pub prefill_rows: usize,
    /// How many of the trailing rows came from canvas denoise steps (`0` for non-diffusion runs).
    pub denoise_rows: usize,
    /// The whole sequence the run fed: the prompt, then each forced token.
    pub seq: Vec<u32>,
    /// The compute kernels the backend built for the run (Vulkan) or dispatched in it (Metal);
    /// empty on the CPU. So a test can assert which kernel families a configuration actually
    /// reached.
    pub kernels: Vec<&'static str>,
    /// The backend ran with the packed int8 dot (`Capabilities::i8_dot`: the device has it and
    /// `kernels.vulkan.i8_dot` did not turn it off); `false` on the CPU. A configuration meant to
    /// score the int8 kernels says nothing of them when this is `false`.
    pub i8_dot: bool,
    /// The backend exposed live 16×16×16 f16 cooperative-matrix kernels
    /// (`Capabilities::f16_coopmat`: `false` on non-coopmat GPUs, forced wave64,
    /// `INFR_COOPMAT=0`, and the CPU).
    pub f16_coopmat: bool,
    /// The backend's resolved `gemm.float_coopmat` tuning value, whichever level set it (a device
    /// row such as `radv-rdna4-float-coopmat-off`, the config, or `INFR_TUNE`): F16 and BF16
    /// prefill Linears take the cooperative-matrix GEMMs where the device has them. `false` on
    /// the CPU.
    pub float_coopmat: bool,
    /// The backend's resolved `gemm.quant_coopmat` tuning value, whichever level set it:
    /// quantized-weight prefill Linears take the cooperative-matrix GEMMs where the device has
    /// them. `false` on the CPU.
    pub quant_coopmat: bool,
    /// The backend's resolved `gemm.coopmat_fresh_acc` tuning value, whichever level set it (a
    /// device row such as `radv-rdna4-coopmat-fresh-acc`, the config, or `INFR_TUNE`): the f16
    /// coopmat GEMMs accumulate each BK tile in fresh accumulators. `false` on the CPU.
    pub coopmat_fresh_acc: bool,
    /// The GPU architecture bucket (`DeviceFacts::arch`, e.g. `"AmdRdna3"`, `"AmdRdna2"`); `None`
    /// on the CPU or backends without a tuning device table.
    pub device_arch: Option<&'static str>,
    /// The Vulkan driver identifier (`DeviceFacts::driver`, e.g. `"MESA_RADV"`,
    /// `"AMD_PROPRIETARY"`); `None` on the CPU or when the driver reports none.
    pub device_driver: Option<String>,
    /// Whether the GPU is integrated (`DeviceFacts::integrated`); `None` on the CPU.
    pub device_integrated: Option<bool>,
    /// The PCI device id (`DeviceFacts::device_id`); `None` on the CPU.
    pub device_id: Option<u32>,
    /// What the backend's own routers selected at every position the run fed, whether or not
    /// the run was forced along another run's selection; `None` for a model with no
    /// router-selected expert layer.
    pub routing: Option<Routing>,
    /// The first position of each chunk of the batched prefill, in order; empty when the run
    /// scored no prefill row ([`PrefillHead::Off`]) or took no batched prefill.
    pub chunk_starts: Vec<usize>,
    /// Which data type each phase's Linear and attention dispatches computed in (Vulkan; `None`
    /// on the CPU): `docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision report".
    pub precision: Option<infr_core::precision::PrecisionReport>,
    /// The choices that shaped the run's graphs, which an emulated CPU reference of it makes the
    /// same way ([`crate::SeamModel::forced_logits_emulated`]).
    pub shape: GraphShape,
}

impl ForcedLogits {
    /// How many rows came from teacher-forced decode steps (between prefill and denoise).
    pub fn decode_rows(&self) -> usize {
        self.positions.len() - self.prefill_rows - self.denoise_rows
    }

    /// The trailing denoise rows' logits (`[denoise_rows * vocab]`), or `None` when the run has
    /// no denoise steps.
    pub fn denoise_logits(&self) -> Option<&[f32]> {
        if self.denoise_rows == 0 {
            return None;
        }
        let start = (self.positions.len() - self.denoise_rows) * self.vocab;
        Some(&self.logits[start..])
    }
}

/// The backend choices that decide which graphs the runner builds for a model, beyond the model
/// and the configuration: the CPU reference of a GPU run has to build that run's graphs, or the
/// precision report it emulates does not describe them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphShape {
    /// The backend's `Capabilities::combined_gu`: whether the runner fused gate and up (and,
    /// for a format with a native dense kernel, Q, K and V) into one weight.
    pub combined_gu: bool,
    /// Whether the runner fused qwen35's silu-gated RMSNorm into one `Op::GatedRmsNorm`
    /// (`Capabilities::gated_rmsnorm` and `kernels.gated_rmsnorm` both on) rather than emitting
    /// `Op::QkNorm` then `Op::GatedAct`.
    pub gated_rmsnorm: bool,
    /// Whether a block-diffusion canvas step held its norm and self-conditioning in the graph
    /// (Vulkan and Metal), which the CPU computes on the host unless told otherwise
    /// ([`infr_cpu::CpuBackend::with_canvas_in_graph`]).
    pub canvas_in_graph: bool,
    /// Whether the graph-shape knob `kernels.exp_sparse_sc` was on: the in-graph
    /// self-conditioning then holds `Op::ExpSparseSoft` instead of the dense softmax +
    /// `sc_embT` GEMM, so an emulated reference has to build that graph too.
    pub sparse_sc: bool,
    /// Whether the run's backend fused the dense in-graph self-conditioning softmax into its
    /// `sc_embT` GEMM (`Backend::sc_softmax_linear`): the graph then holds one `Op::SoftmaxLinear`
    /// in place of `Op::Softmax` + `Op::Linear`, so an emulated reference has to build that graph.
    pub sc_softmax_linear: bool,
    /// Whether the run's backend builds DiffusionGemma's `sc_embT` from the resident `token_embd`
    /// table on the device (`Backend::embed_transpose`): the canvas denoise graph then gathers the
    /// canvas rows in the graph (`Op::EmbedGather`) and the host f32 table is never
    /// materialized, so an emulated reference has to build that canvas graph too.
    pub embed_transpose: bool,
    /// The prefill chunk height; `None` leaves the backend's own.
    pub ubatch: Option<usize>,
}

impl GraphShape {
    /// The shape of the graphs a run on `be` over the model `cfg` under `ec` builds.
    pub(crate) fn of(be: &dyn Backend, g: &Gguf, cfg: &Config, ec: &EngineConfig) -> Self {
        let caps = be.capabilities();
        let token_embd = g
            .tensors()
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .map(|t| t.dtype);
        Self {
            combined_gu: caps.combined_gu,
            gated_rmsnorm: caps.gated_rmsnorm && ec.kernels.gated_rmsnorm,
            canvas_in_graph: runner::canvas_in_graph(be),
            sparse_sc: ec.kernels.exp_sparse_sc,
            sc_softmax_linear: be.sc_softmax_linear(cfg.canvas_length, cfg.vocab, cfg.n_embd),
            embed_transpose: token_embd
                .is_some_and(|dt| be.embed_transpose(dt, cfg.n_embd, cfg.vocab)),
            ubatch: Some(ubatch_rows(ec)),
        }
    }

    /// An emulated reference of a run of this shape, and the configuration to run it under (`ec`
    /// at the run's prefill chunk height, with the graph-shape knobs pinned to this shape).
    pub(crate) fn emulated_reference(
        self,
        ec: &std::sync::Arc<EngineConfig>,
        emulation: std::sync::Arc<infr_cpu::emulation::Emulation>,
    ) -> (std::sync::Arc<EngineConfig>, CpuBackend) {
        let mut pinned = (**ec).clone();
        if let Some(rows) = self.ubatch {
            pinned.device.ubatch = Some(rows);
            pinned.device.ubatch_specified = true;
        }
        pinned.kernels.exp_sparse_sc = self.sparse_sc;
        let ec = std::sync::Arc::new(pinned);
        let be = CpuBackend::reference_emulating(
            ec.clone(),
            emulation,
            self.combined_gu,
            self.gated_rmsnorm,
        )
        .with_canvas_in_graph(self.canvas_in_graph);
        let be = be.with_sc_softmax_linear(self.sc_softmax_linear);
        let be = be.with_embed_transpose(self.embed_transpose);
        (ec, be)
    }
}

/// Drive `prompt` and then `n_steps` forced tokens through `be`, capturing the logits at every
/// position, on the production paths: one ORDINARY batched prefill of `prompt[..len-1]` (chunked
/// at the engine's `device.ubatch`; the LM head is added over its rows through
/// `ForwardJob::prefill_logits`, nothing else changes), then one per-token decode step per
/// position from `len-1` on, each a warm call on the same session that feeds exactly the one new
/// token, so it reads KV written by the prefill and by every earlier decode step.
/// `next(step, row)` picks the token fed after each decode row: the reference's greedy argmax, or
/// the reference's recorded token when the backend under test is forced along it.
///
/// The decode step is the per-token path: where the backend replays, each step is a warm call that
/// builds, records and executes a fresh replay plan once, so the record-once-replay-many mechanism
/// (parameters advancing across replays of one recording) and the chained decode (several steps
/// per submit, the production greedy path) are NOT exercised; the static per-token path runs when
/// the configuration turns `kernels.vulkan.replay` off. Forcing needs every step's logits, which
/// the chain does not read back; [`greedy_tail_vulkan`] is how those two are compared with this
/// path.
///
/// A model whose prompt takes no batched prefill (MoE without the batched kernels, gemma-4 E2B)
/// returns no prefill rows; its prompt positions are not scored.
///
/// On a model with router-selected expert layers, every graph also reads back what each such
/// router selected ([`ForcedLogits::routing`], with the selection scores when `route_scores`),
/// and with `route` every such layer runs on that selection instead of its own, at every position
/// (`Op::MoeFfn::expert_ids`): the run is then forced along a reference's routing as well as its
/// tokens. The selection it reads back is its own either way.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn forced_run(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n_steps: usize,
    head: PrefillHead,
    route: Option<&Routing>,
    route_scores: bool,
    denoise: &[DenoiseStep],
    denoise_sc: Option<&[f32]>,
    next: impl FnMut(usize, &[f32]) -> u32,
) -> AResult<ForcedLogits> {
    forced_run_bound(
        be,
        bind_weight,
        &mut None,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        n_steps,
        head,
        route,
        route_scores,
        denoise,
        denoise_sc,
        next,
    )
}

/// [`forced_run`] with optional pre-bound weights (`bound`): reuses `bound` when `Some`, or
/// captures the newly bound weights into `bound` after cold init so a resident backend can reuse
/// them across runs.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn forced_run_bound(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    bound: &mut Option<weights::BoundWeights>,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n_steps: usize,
    head: PrefillHead,
    route: Option<&Routing>,
    route_scores: bool,
    denoise: &[DenoiseStep],
    denoise_sc: Option<&[f32]>,
    mut next: impl FnMut(usize, &[f32]) -> u32,
) -> AResult<ForcedLogits> {
    let routed = !routing::router_selected_layers(cfg).is_empty();
    if route.is_some() && !routed {
        return Err(anyhow!(
            "a routing was supplied for a model with no router-selected expert layer"
        ));
    }
    let mut route_tap = routed.then_some(routing::RouteTap {
        forced: route,
        scores: route_scores,
        taken: Vec::new(),
    });
    if prompt.len() < 4 {
        return Err(anyhow!(
            "a forced run needs a prompt of at least 4 tokens for a batched prefill, got {}",
            prompt.len()
        ));
    }
    let max_canvas = denoise
        .iter()
        .map(|s| s.canvas_tokens.len())
        .max()
        .unwrap_or(0);
    let want_ctx = forced_want_ctx(prompt.len(), n_steps) + max_canvas;
    let mut state = None;
    let mut tap = runner::PrefillTap {
        rows: match head {
            PrefillHead::LastOfChunk => runner::TapRows::LastOfChunk,
            PrefillHead::From(p) => runner::TapRows::From(p),
            PrefillHead::All | PrefillHead::Off => runner::TapRows::All,
        },
        ..Default::default()
    };
    runner::generate_dense_backend_bound(
        be,
        bind_weight,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        0,
        |_| {},
        &mut state,
        want_ctx,
        ForwardJob {
            prebound: bound.as_ref(),
            prefill_logits: (head != PrefillHead::Off).then_some(&mut tap),
            route: route_tap.as_mut(),
            ..Default::default()
        },
    )?;
    if bound.is_none() {
        *bound = state.as_ref().map(SeamKv::bound);
    }
    let vocab = cfg.vocab;
    let prefill_rows = tap.positions.len();
    if tap.logits.len() != prefill_rows * vocab {
        return Err(anyhow!(
            "prefill logits are not one row of {vocab} per position"
        ));
    }
    // Every row the head ran must be a prompt position before the frontier, in order; an
    // every-row head must have covered all of them, and a tail head exactly its tail.
    let in_order = tap.positions.windows(2).all(|w| w[0] < w[1])
        && tap.positions.last().is_none_or(|&p| p + 2 == prompt.len());
    let covered = match head {
        PrefillHead::All => prefill_rows == 0 || prefill_rows == prompt.len() - 1,
        PrefillHead::From(p) => {
            prefill_rows == 0
                || (tap.positions.first() == Some(&p) && p + 1 + prefill_rows == prompt.len())
        }
        PrefillHead::LastOfChunk | PrefillHead::Off => true,
    };
    if !in_order || !covered {
        return Err(anyhow!(
            "the batched prefill returned rows at {:?} for a {}-token prompt",
            tap.positions,
            prompt.len()
        ));
    }
    let chunk_starts = tap.chunk_starts;
    let mut positions = tap.positions;
    let mut logits = tap.logits;
    let mut seq = prompt.to_vec();
    for step in 0..n_steps {
        let mut row = Vec::new();
        let (_, stats) = runner::generate_dense_backend_bound(
            be,
            bind_weight,
            g,
            cfg,
            ec,
            token_embd,
            ple,
            &seq,
            1,
            |_| {},
            &mut state,
            want_ctx,
            ForwardJob {
                logits_out: Some(&mut row),
                route: route_tap.as_mut(),
                ..Default::default()
            },
        )?;
        if row.len() != vocab {
            return Err(anyhow!(
                "decode step {step} returned {} logits, not {vocab}",
                row.len()
            ));
        }
        // A step that re-prefilled the sequence would score the prefill again, not the decode
        // path reading the session's KV.
        if (stats.n_cached, stats.n_prompt) != (seq.len() - 1, 1) {
            return Err(anyhow!(
                "decode step {step} reused {} of {} tokens and fed {}, not exactly the new one",
                stats.n_cached,
                seq.len(),
                stats.n_prompt
            ));
        }
        positions.push(seq.len() - 1);
        seq.push(next(step, &row));
        logits.extend_from_slice(&row);
    }
    let mut denoise_rows = 0usize;
    let mut prev_denoise_logits: Option<Vec<f32>> = None;
    let mut route_pos = seq.len() - 1;
    let mut sc_offset = 0usize;
    if let Some(supplied) = denoise_sc {
        let total_canvas: usize = denoise.iter().map(|s| s.canvas_tokens.len()).sum();
        if supplied.len() != total_canvas * vocab {
            return Err(anyhow!(
                "denoise_sc length {} != {total_canvas}*{vocab}",
                supplied.len()
            ));
        }
    }
    for (step_idx, dstep) in denoise.iter().enumerate() {
        let cc = dstep.canvas_tokens.len();
        let sc_logits = if step_idx == 0 {
            ScLogits::Off
        } else if let Some(supplied) = denoise_sc {
            let prev_cc = denoise[step_idx - 1].canvas_tokens.len();
            let prev_start = sc_offset - prev_cc * vocab;
            ScLogits::Supplied(&supplied[prev_start..sc_offset])
        } else {
            ScLogits::Kept(
                prev_denoise_logits
                    .as_deref()
                    .expect("step_idx > 0 implies previous denoise logits exist"),
            )
        };
        let mut step_logits = Vec::new();
        let mut reduced = None;
        let step_forced = match route {
            Some(r) => Some(r.slice(route_pos, cc)?),
            None => None,
        };
        let mut step_tap = routed.then_some(routing::RouteTap {
            forced: step_forced.as_ref(),
            scores: route_scores,
            taken: Vec::new(),
        });
        runner::generate_dense_backend_bound(
            be,
            bind_weight,
            g,
            cfg,
            ec,
            token_embd,
            ple,
            &[],
            0,
            |_| {},
            &mut state,
            want_ctx,
            ForwardJob {
                denoise_req: Some(DenoiseReq {
                    canvas_tokens: &dstep.canvas_tokens,
                    sc_logits,
                    temp_inv: dstep.temp_inv,
                    out_logits: &mut step_logits,
                    u: None,
                    sample_temp_inv: 1.0,
                    reduced: &mut reduced,
                    device: None,
                }),
                route: step_tap.as_mut(),
                ..Default::default()
            },
        )?;
        if step_logits.len() != cc * vocab {
            return Err(anyhow!(
                "denoise step {step_idx} returned {} logits, not {}",
                step_logits.len(),
                cc * vocab
            ));
        }
        if let (Some(main_tap), Some(st)) = (route_tap.as_mut(), step_tap) {
            for mut t in st.taken {
                t.pos += route_pos;
                main_tap.taken.push(t);
            }
        }
        for row in 0..cc {
            positions.push(denoise_rows + row);
        }
        denoise_rows += cc;
        route_pos += cc;
        sc_offset += cc * vocab;
        logits.extend_from_slice(&step_logits);
        prev_denoise_logits = Some(step_logits);
    }
    // Every token but the last was fed (the last forced token is only a row's choice), plus every
    // canvas denoise row.
    let routing = match &route_tap {
        Some(t) => Some(routing::assemble_routing(
            routing::router_selected_layers(cfg),
            cfg.moe.as_ref().expect("a routed model has a MoeConfig"),
            &t.taken,
            route_pos,
            route_scores,
        )?),
        None => None,
    };
    Ok(ForcedLogits {
        positions,
        logits,
        vocab,
        prefill_rows,
        denoise_rows,
        seq,
        kernels: Vec::new(),
        i8_dot: false,
        f16_coopmat: false,
        float_coopmat: false,
        quant_coopmat: false,
        coopmat_fresh_acc: false,
        device_arch: None,
        device_driver: None,
        device_integrated: None,
        device_id: None,
        routing,
        chunk_starts,
        precision: None,
        shape: GraphShape::of(be, g, cfg, ec),
    })
}

/// [`forced_run_bound`] on an existing `CpuBackend` and its optional [`weights::BoundWeights`],
/// releasing the CPU spin pool before returning so a resident backend leaves no idle workers
/// behind.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn forced_run_cpu_on(
    be: &mut CpuBackend,
    bound: &mut Option<weights::BoundWeights>,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n_steps: usize,
    head: PrefillHead,
    route: Option<&Routing>,
    denoise: &[DenoiseStep],
    denoise_sc: Option<&[f32]>,
    next: impl FnMut(usize, &[f32]) -> u32,
) -> AResult<ForcedLogits> {
    let out = {
        let bind = cpu_upload_bind(be);
        forced_run_bound(
            be, &bind, bound, g, cfg, ec, token_embd, ple, prompt, n_steps, head, route, true,
            denoise, denoise_sc, next,
        )
    };
    be.release_pool();
    out
}

/// [`forced_run`] on a fresh CPU backend (`reference` picks `kernels.cpu.reference`). With
/// `emulated`, the backend is an emulated reference ([`CpuBackend::reference_emulating`]) that
/// makes the GPU run's graph choices and runs at its prefill chunk height
/// ([`GraphShape`]), so the runner builds that run's graphs. What holds it to them is the emulation
/// itself: a graph whose id or ops the GPU run's report does not hold is refused when it executes.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn forced_run_cpu(
    reference: bool,
    emulated: Option<(std::sync::Arc<infr_cpu::emulation::Emulation>, GraphShape)>,
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n_steps: usize,
    head: PrefillHead,
    route: Option<&Routing>,
    denoise: &[DenoiseStep],
    denoise_sc: Option<&[f32]>,
    next: impl FnMut(usize, &[f32]) -> u32,
) -> AResult<ForcedLogits> {
    let Some((emulation, shape)) = emulated else {
        let mut be = if reference {
            CpuBackend::reference_with(ec.clone())
        } else {
            CpuBackend::new_with(ec.clone())
        };
        return forced_run_cpu_on(
            &mut be, &mut None, g, cfg, ec, token_embd, ple, prompt, n_steps, head, route, denoise,
            denoise_sc, next,
        );
    };
    let (ec, be) = shape.emulated_reference(ec, emulation);
    let bind = cpu_upload_bind(&be);
    let run = forced_run(
        &be, &bind, g, cfg, &ec, token_embd, ple, prompt, n_steps, head, route, true, denoise,
        denoise_sc, next,
    )
    .map_err(|e| relabel_refusal(e, be.emulation_refusal()))?;
    // Not a refusal: the emulated run executed other forwards than the GPU run it emulates, so
    // its per-forward roundings may belong to other forwards.
    be.emulated_forwards_check().map_err(|m| anyhow!(m))?;
    Ok(run)
}

/// `e`, a failed emulated run, as an [`EmulationRefused`] when it is the refusal the backend
/// recorded (`refusal`): the runner turns a backend error into its text, so the run's error is
/// that refusal when its text holds it whole. Any other error stays as it is, even with a
/// refusal on record: a refusal followed by another failure is the other failure.
pub fn relabel_refusal(e: anyhow::Error, refusal: Option<String>) -> anyhow::Error {
    match refusal {
        Some(why) if format!("{e:#}").contains(&why) => anyhow::Error::new(EmulationRefused(why)),
        _ => e,
    }
}

/// An emulated run ([`crate::SeamModel::forced_logits_emulated`]) that stopped because its table
/// cannot reproduce the GPU run it was made from: a graph, op or part the report did not file, or
/// a rounding no arm of the CPU backend emulates. It is the one error of such a run that says the
/// emulation, not the run, is what failed.
#[derive(Debug)]
pub struct EmulationRefused(pub String);

impl std::fmt::Display for EmulationRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EmulationRefused {}

/// Wait for driver-reported VRAM usage on `vk` to settle before placement reads `vram()`, so
/// async BO frees from an earlier forced/greedy run or probe backend finish first.
#[cfg(vulkan_backend)]
pub fn settle_vram(vk: &infr_vulkan::VulkanBackend) {
    const PERIOD: std::time::Duration = std::time::Duration::from_millis(100);
    const STEADY: usize = 4;
    const SLACK_BYTES: u64 = 1 << 20;
    const MAX_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

    let first = vk.vram();
    if !first.live {
        return;
    }
    let used = |v: infr_vulkan::VramInfo| v.total.saturating_sub(v.available);
    let first_used = used(first);
    let start = std::time::Instant::now();
    let mut window = vec![first_used];
    loop {
        let (lo, hi) = window
            .iter()
            .fold((u64::MAX, 0), |(lo, hi), &u| (lo.min(u), hi.max(u)));
        if window.len() >= STEADY && hi.saturating_sub(lo) <= SLACK_BYTES {
            let settled = *window.last().expect("a reading");
            tracing::debug!(
                first_used,
                settled,
                elapsed_ms = start.elapsed().as_millis(),
                "VRAM usage settled before forced run"
            );
            return;
        }
        if start.elapsed() >= MAX_WAIT {
            tracing::debug!(
                first_used,
                last_readings = ?window,
                elapsed_ms = start.elapsed().as_millis(),
                "VRAM usage did not settle before forced run timeout"
            );
            return;
        }
        std::thread::sleep(PERIOD);
        window.push(used(vk.vram()));
        if window.len() > STEADY {
            window.remove(0);
        }
    }
}

/// [`forced_run_bound`] on an existing Vulkan backend and its optional [`weights::BoundWeights`].
/// Resets per-run backend state before starting and reports only kernels requested during this
/// run via `used_kernel_names`.
#[cfg(vulkan_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn forced_run_vulkan_on(
    vk: &infr_vulkan::VulkanBackend,
    bound: &mut Option<weights::BoundWeights>,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n_steps: usize,
    head: PrefillHead,
    route: Option<&Routing>,
    denoise: &[DenoiseStep],
    denoise_sc: Option<&[f32]>,
    next: impl FnMut(usize, &[f32]) -> u32,
) -> AResult<ForcedLogits> {
    vk.reset_run_state();
    vk.record_precision();
    let _scope = enter_model_scope(vk, cfg, g);
    let bind: Box<BindWeight<'_>> = if bound.is_some() {
        warm_binder()
    } else {
        Box::new(vulkan_upload_bind(vk, g, cfg))
    };
    // `moe_topk` writes a selection, not the scores it ranked by (`Op::MoeRoute::dst_scores`).
    let mut out = forced_run_bound(
        vk, &*bind, bound, g, cfg, ec, token_embd, ple, prompt, n_steps, head, route, false,
        denoise, denoise_sc, next,
    )?;
    out.kernels = vk.used_kernel_names();
    out.i8_dot = vk.capabilities().i8_dot;
    out.f16_coopmat = vk.capabilities().f16_coopmat();
    let tuned_flag = |key: &str| -> AResult<bool> {
        vk.tuning_report()
            .params
            .iter()
            .find(|p| p.key == key)
            .ok_or_else(|| anyhow!("the tuning report lists no {key}"))
            .and_then(|p| infr_vulkan::tuning::parse_bool(&p.value).map_err(|e| anyhow!(e)))
    };
    out.float_coopmat = tuned_flag("gemm.float_coopmat")?;
    out.quant_coopmat = tuned_flag("gemm.quant_coopmat")?;
    out.coopmat_fresh_acc = tuned_flag("gemm.coopmat_fresh_acc")?;
    out.device_arch = Some(vk.tuning_report().device.arch);
    out.device_driver
        .clone_from(&vk.tuning_report().device.driver);
    out.device_integrated = Some(vk.tuning_report().device.integrated);
    out.device_id = Some(vk.tuning_report().device.device_id);
    out.precision = Some(vk.precision());
    Ok(out)
}

/// [`forced_run`] on a fresh Vulkan backend for `ec`'s device.
#[cfg(vulkan_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn forced_run_vulkan(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n_steps: usize,
    head: PrefillHead,
    route: Option<&Routing>,
    denoise: &[DenoiseStep],
    denoise_sc: Option<&[f32]>,
    next: impl FnMut(usize, &[f32]) -> u32,
) -> AResult<ForcedLogits> {
    crate::seam::runner::refuse_unimplemented_arch_on(cfg, "vulkan")?;
    let vk = infr_vulkan::VulkanBackend::new_with(ec.clone())
        .map_err(|e| anyhow!("vulkan init: {e}"))?;
    settle_vram(&vk);
    forced_run_vulkan_on(
        &vk, &mut None, g, cfg, ec, token_embd, ple, prompt, n_steps, head, route, denoise,
        denoise_sc, next,
    )
}

/// [`forced_run_bound`] on an existing Metal backend and its optional [`weights::BoundWeights`].
#[cfg(metal_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn forced_run_metal_on(
    be: &infr_metal::MetalBackend,
    bound: &mut Option<weights::BoundWeights>,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n_steps: usize,
    head: PrefillHead,
    route: Option<&Routing>,
    denoise: &[DenoiseStep],
    denoise_sc: Option<&[f32]>,
    next: impl FnMut(usize, &[f32]) -> u32,
) -> AResult<ForcedLogits> {
    let bind = metal_upload_bind(be);
    be.observe_dispatches(true);
    let mut out = forced_run_bound(
        be, &bind, bound, g, cfg, ec, token_embd, ple, prompt, n_steps, head, route, false,
        denoise, denoise_sc, next,
    )?;
    out.kernels = be.dispatched_kernel_names();
    Ok(out)
}

/// [`forced_run`] on a fresh Metal backend. It fills in the kernels the run dispatched; the
/// precision report stays `None`, since Metal files none.
#[cfg(metal_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn forced_run_metal(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n_steps: usize,
    head: PrefillHead,
    route: Option<&Routing>,
    denoise: &[DenoiseStep],
    denoise_sc: Option<&[f32]>,
    next: impl FnMut(usize, &[f32]) -> u32,
) -> AResult<ForcedLogits> {
    crate::seam::runner::refuse_unimplemented_arch_on(cfg, "metal")?;
    let be =
        infr_metal::MetalBackend::new_with(ec.clone()).map_err(|e| anyhow!("metal init: {e}"))?;
    forced_run_metal_on(
        &be, &mut None, g, cfg, ec, token_embd, ple, prompt, n_steps, head, route, denoise,
        denoise_sc, next,
    )
}

/// The KV context a forced run of a `prompt_len`-token prompt and `n_steps` forced steps asks its
/// session for (`SeamModel::forced_logits`); a device short of room grants less
/// (`SeamModel::forced_ctx_vulkan` reads what it grants).
pub fn forced_want_ctx(prompt_len: usize, n_steps: usize) -> usize {
    prompt_len + n_steps + 2
}

/// The KV context a [`forced_run_vulkan`] asking for `want_ctx` gets on this machine's Vulkan
/// device: the same backend, weight upload and session sizing, on a one-token prompt (`first`)
/// with nothing generated, which sizes the session and runs no forward. The session is sized
/// against the room the uploaded weights leave (`reclamp_ctx_to_live_room`) before the prompt is
/// read, so this is the context the real run would get, learned for the cost of a model load: a
/// caller sees that a run would not fit before it spends anything on that run's reference.
#[cfg(vulkan_backend)]
pub fn forced_ctx_vulkan(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    first: u32,
    want_ctx: usize,
) -> AResult<usize> {
    crate::seam::runner::refuse_unimplemented_arch_on(cfg, "vulkan")?;
    let vk = infr_vulkan::VulkanBackend::new_with(ec.clone())
        .map_err(|e| anyhow!("vulkan init: {e}"))?;
    settle_vram(&vk);
    let _scope = enter_model_scope(&vk, cfg, g);
    let bind = vulkan_upload_bind(&vk, g, cfg);
    let mut state = None;
    runner::generate_dense_backend_bound(
        &vk,
        &bind,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        &[first],
        0,
        |_| {},
        &mut state,
        want_ctx,
        ForwardJob::default(),
    )?;
    state
        .map(|s| s.max_ctx())
        .ok_or_else(|| anyhow!("the probe left no session to read its context from"))
}

/// What a production greedy generation on Vulkan produced, and what it left in its session
/// ([`crate::SeamModel::greedy_tail_vulkan`]).
#[derive(Clone, Debug)]
pub struct GreedyTail {
    /// The tokens the generation sampled, in order.
    pub ids: Vec<u32>,
    /// How many of them came back from chained submits ([`GenStats::n_chained`]).
    pub chained: usize,
    /// How many it took alone because the pace of its cache allowed no chain
    /// (`VulkanBackend::chains_unpaced`).
    pub chain_declined: u64,
    /// The longest chain the generation's backend allowed ([`GenStats::decode_chain_allowed`]):
    /// what decides whether this generation could chain, which a fresh backend for the same
    /// device cannot say, since the bound tightens as the backend measures its forwards.
    pub chain_allowed: Option<usize>,
    /// The generation's backend's submit cap for decode after the generation (`0`: decode is not
    /// split), reported beside a chain that backend bounded.
    pub submit_cap: usize,
    /// The record-once decode recordings the generation made: one where the whole decode replayed
    /// a single recording, none where the backend does not replay the model.
    pub recordings: u64,
    /// Why the backend would not replay the last graph the generation compiled, its last decode
    /// step's where it compiles one per token
    /// (`infr_vulkan::VulkanBackend::decode_refusal`); `None` where it would.
    pub decode_refusal: Option<&'static str>,
    /// The expert layers the pager still served when the generation ended.
    pub paged_layers: usize,
    /// The generation ended itself on an end token ([`GenStats::natural_stop`]), which is then
    /// the last of `ids`; otherwise it ran the length it was asked for.
    pub natural_stop: bool,
    /// The logits after `prompt ++ ids`: one more per-token step on the same session, which feeds
    /// the last sampled token and attends over every KV row the generation wrote; unless
    /// [`Self::resumed_at_boundary`].
    pub row: Vec<f32>,
    /// The step after the generation resumed from the prefill-boundary snapshot of the recurrent
    /// state and fed the generation again, so [`Self::row`] does not read what the generation
    /// left. Only a recurrent model's chained generation that ended on an end token does this: a
    /// chain runs every one of its steps on the device, past such a stop, and the session then
    /// declines the state the chain left for the snapshot the decode loop took at its start.
    pub resumed_at_boundary: bool,
    /// Which data type each phase of the generation and the step after it computed in:
    /// `docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision report".
    pub precision: infr_core::precision::PrecisionReport,
}

/// Whether the step after a generation (`step`, after `stats` over a prompt of `prompt_len` and
/// `seq_len` tokens with what it sampled) resumed from the prefill-boundary snapshot, every prompt
/// token but the last, as it must after a recurrent model's chained generation that ended on an
/// end token ([`GreedyTail::resumed_at_boundary`]). Without a chain the decode never runs past
/// its stop, so the same resume there is a fault, not this.
#[cfg(any(test, vulkan_backend))]
pub(super) fn resumed_at_boundary(
    recurrent: bool,
    stats: &crate::GenStats,
    step: &crate::GenStats,
    prompt_len: usize,
    seq_len: usize,
) -> bool {
    let boundary = prompt_len.saturating_sub(1);
    recurrent
        && stats.natural_stop
        && stats.n_chained > 0
        && (step.n_cached, step.n_prompt) == (boundary, seq_len - boundary)
}

/// [`greedy_tail_vulkan`] on an existing Vulkan backend and its optional
/// [`weights::BoundWeights`]. Resets per-run backend state before starting so counters and
/// precision logs reflect only this call.
#[cfg(vulkan_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn greedy_tail_vulkan_on(
    vk: &infr_vulkan::VulkanBackend,
    bound: &mut Option<weights::BoundWeights>,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n: usize,
) -> AResult<GreedyTail> {
    vk.reset_run_state();
    vk.record_precision();
    // One scope over the generation and the step after it, which reuses its session.
    let _scope = enter_model_scope(vk, cfg, g);
    let want_ctx = prompt.len() + n + 2;
    let mut state = None;
    let mut generate = |state: &mut _| {
        let counts = (vk.decode_recordings(), vk.chains_unpaced());
        generate_dense_vulkan_session_bound(
            vk,
            bound,
            g,
            cfg,
            ec,
            token_embd,
            ple,
            prompt,
            n,
            |_| {},
            state,
            want_ctx,
            None,
            None,
        )
        .map(|run| (run, counts))
    };
    let (mut run, mut counts) = generate(&mut state)?;
    // A chain declined for want of a pace: the caches have one now.
    if vk.chains_unpaced() > counts.1 {
        if let Some(slot) = state.as_mut() {
            slot.reset();
        }
        (run, counts) = generate(&mut state)?;
    }
    let ((ids, stats), (recorded, unpaced)) = (run, counts);
    let recordings = vk.decode_recordings() - recorded;
    let decode_refusal = vk.decode_refusal();
    let submit_cap = vk.decode_submit_cap_now();
    let chain_declined = vk.chains_unpaced() - unpaced;
    let paged_layers = vk.paged_moe_layers().len();
    let seq: Vec<u32> = prompt.iter().chain(&ids).copied().collect();
    let mut row = Vec::new();
    let (_, tail) = runner::generate_dense_backend(
        vk,
        &*warm_binder(),
        g,
        cfg,
        ec,
        token_embd,
        ple,
        &seq,
        1,
        |_| {},
        &mut state,
        want_ctx,
        ForwardJob {
            logits_out: Some(&mut row),
            ..Default::default()
        },
    )?;
    // A step that re-prefilled would score a prefill, not the KV the generation wrote. The one
    // re-prefill allowed is `resumed_at_boundary`'s.
    let resumed_at_boundary = resumed_at_boundary(
        cfg.has_recurrent_state(),
        &stats,
        &tail,
        prompt.len(),
        seq.len(),
    );
    if !resumed_at_boundary && (tail.n_cached, tail.n_prompt) != (seq.len() - 1, 1) {
        return Err(anyhow!(
            "the step after the generation reused {} of {} tokens and fed {}, not exactly the last \
             sampled one",
            tail.n_cached,
            seq.len(),
            tail.n_prompt
        ));
    }
    if row.len() != cfg.vocab {
        return Err(anyhow!(
            "the step after the generation returned {} logits, not {}",
            row.len(),
            cfg.vocab
        ));
    }
    Ok(GreedyTail {
        ids,
        chained: stats.n_chained,
        chain_declined,
        chain_allowed: stats.decode_chain_allowed,
        submit_cap,
        recordings,
        decode_refusal,
        paged_layers,
        natural_stop: stats.natural_stop,
        row,
        resumed_at_boundary,
        precision: vk.precision(),
    })
}

/// Generate `n` greedy tokens after `prompt` on a fresh Vulkan backend for `ec`'s device through
/// [`generate_dense_vulkan_session`], the function [`generate_dense_vulkan`] is (the production
/// placement, prefill and decode: chained where `spec.decode_chain` and the device allow, else
/// one replay of a single recording per token, else the static per-token path), then run one more
/// per-token step on the same session and return its logits. That row is how a caller sees what
/// the generation left in the KV cache, which the chain itself never reads back.
///
/// Two things differ from [`generate_dense_vulkan`]. The session is opened with room for that
/// extra step, a context one row longer than the one-shot call asks for. And where the backend
/// declined a chain because its cache had no pace yet, which it does once for a new cache, the
/// generation runs again on the same caches, emptied, and that second run is the one returned: the
/// first took a step alone at its start, so one a step longer than its chains ended on a chain, not
/// on the hand-off to a single replay.
#[cfg(vulkan_backend)]
pub fn greedy_tail_vulkan(
    g: &Gguf,
    cfg: &Config,
    ec: &std::sync::Arc<EngineConfig>,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    n: usize,
) -> AResult<GreedyTail> {
    crate::seam::runner::refuse_unimplemented_arch_on(cfg, "vulkan")?;
    let vk = infr_vulkan::VulkanBackend::new_with(ec.clone())
        .map_err(|e| anyhow!("vulkan init: {e}"))?;
    settle_vram(&vk);
    greedy_tail_vulkan_on(&vk, &mut None, g, cfg, ec, token_embd, ple, prompt, n)
}
