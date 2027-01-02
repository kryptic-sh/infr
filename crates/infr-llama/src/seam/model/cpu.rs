//! [`SeamModel`] on the CPU reference backend: the kept resident, generation and bench.

use super::reply::ReplyStream;
use super::*;
use crate::seam::bench_depth::BenchDepth;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamModel {
    /// Run `f` on this model's CPU resident, on a backend built from the model's configuration
    /// (reference mode when `kernels.cpu.reference` is set). The resident is taken out of the
    /// model for the call, and only the model's own goes back (see [`CpuSlot`]): a generation
    /// that starts while another has it out opens a resident of its own (the behaviour every CPU
    /// generation had before residents existed), shares no backend or paged store with it, and
    /// drops it at the end. The model's own goes back if it got as far as binding the weights;
    /// otherwise it is dropped, and the next generation opens a new one.
    pub(super) fn with_cpu<T>(
        &self,
        f: impl FnOnce(&mut crate::seam::CpuResident) -> Result<T>,
    ) -> Result<T> {
        // The lock is never held across `f`, so a panic in a generation cannot poison it.
        let (taken, own) = {
            let mut slot = self
                .cpu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let own = !slot.out;
            slot.out = true;
            #[cfg(test)]
            if slot.resident.is_none() {
                slot.opened += 1;
            }
            (slot.resident.take(), own)
        };
        // The model's own resident goes back, and `out` clears, under one lock when this call ends
        // however it ends (a failed open and a panic in `f` included): a generation starting in
        // between must never see the model's resident in the slot while `out` still says it is
        // away, or it would take it as an overflow one and drop it. A resident a panic unwound
        // through is not kept: a lock inside its backend may be poisoned.
        struct Lease<'a> {
            slot: Option<&'a std::sync::Mutex<CpuSlot>>,
            res: Option<crate::seam::CpuResident>,
        }
        impl Drop for Lease<'_> {
            fn drop(&mut self) {
                if let Some(m) = self.slot {
                    let mut slot = m.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    slot.resident = self
                        .res
                        .take()
                        .filter(|r| r.is_bound() && !std::thread::panicking());
                    slot.out = false;
                }
            }
        }
        let mut lease = Lease {
            slot: own.then_some(&self.cpu),
            res: None,
        };
        let res = lease.res.insert(match taken {
            Some(res) => res,
            None => crate::seam::CpuResident::open(
                CpuBackend::new_with(self.ecfg.clone()),
                &self.ecfg,
                &self.gguf,
                &self.cfg,
            )?,
        });
        f(res)
    }

    /// Look at the CPU resident this model holds between generations (`None` before the first, and
    /// while one is running), and how many residents it has opened.
    #[cfg(test)]
    pub(crate) fn with_cpu_resident<T>(
        &self,
        f: impl FnOnce(Option<&crate::seam::CpuResident>, usize) -> T,
    ) -> T {
        let slot = self.cpu.lock().unwrap();
        f(slot.resident.as_ref(), slot.opened)
    }

    /// Token-level bench on the CPU backend (no GPU), `llama-bench -ngl 0`-comparable: one
    /// discarded warm rep, then `reps` measured ones, each returning tokens/sec for ONE metric:
    /// `pg` = a whole (P prefill + G decode) turn, `n_gen > 0` = decode at `depth`, else prefill
    /// of `n_prompt` at `depth`. With `depth > 0` the depth is filled once before the warm rep and
    /// the slot goes back to it between reps: by truncation where
    /// [`Config::can_truncate_to_depth`] holds, else by restoring a copy of what a rep
    /// overwrites (DiffusionGemma resets and refills `depth` untimed per rep). Only what follows
    /// `depth` is timed. Every step, warm or timed, feeds what `workload` says.
    pub fn bench_cpu(
        &self,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
    ) -> Result<Vec<f64>> {
        Ok(self
            .bench_cpu_reps(workload, n_prompt, n_gen, depth, pg, reps)?
            .into_iter()
            .map(|(ts, _)| ts)
            .collect())
    }

    /// [`bench_cpu`](Self::bench_cpu), each sample with the [`crate::GenStats`] of the call that
    /// was timed, so a test can read which rows that call prefilled and which it reused.
    pub(crate) fn bench_cpu_reps(
        &self,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
    ) -> Result<Vec<(f64, crate::GenStats)>> {
        let bench_depth = BenchDepth::new(&self.cfg, depth, pg);
        let (samples, _) =
            self.bench_cpu_reps_inner(workload, n_prompt, n_gen, depth, pg, reps, bench_depth)?;
        Ok(samples
            .into_iter()
            .map(|(ts, stats, _, _)| (ts, stats))
            .collect())
    }

    /// Test-only entrypoint returning per-rep `(t/s, GenStats, generated_ids, final_logits)` plus
    /// the number of untimed depth fills executed, going back to the depth as `bench_depth` says.
    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        clippy::type_complexity,
        reason = "the arguments are the bench shape, and the per-rep tuple has no other user"
    )]
    pub(in crate::seam) fn bench_cpu_reps_traced(
        &self,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
        bench_depth: BenchDepth,
    ) -> Result<(Vec<(f64, crate::GenStats, Vec<u32>, Vec<f32>)>, usize)> {
        self.bench_cpu_reps_inner(workload, n_prompt, n_gen, depth, pg, reps, bench_depth)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::type_complexity,
        reason = "the arguments are the bench shape, and the per-rep tuple has no other user"
    )]
    fn bench_cpu_reps_inner(
        &self,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
        mut bench_depth: BenchDepth,
    ) -> Result<(Vec<(f64, crate::GenStats, Vec<u32>, Vec<f32>)>, usize)> {
        let (p_eff, g_eff) = pg.unwrap_or((n_prompt, n_gen));
        // The most any call below feeds: the timed prompt (the depth, the rows it measures and
        // the frontier token) plus the decode. The slack keeps a tiny shape from sizing the KV
        // below what the warm feeds.
        let want = depth + p_eff.max(1) + g_eff + 16;
        let vocab = self.cfg.vocab;
        self.with_cpu(|res| {
            // The depth warm's ids must be a prefix of the timed run's, so the KV the warm left is
            // reused and the timed call prefills only the suffix; every workload's prompts are
            // prefixes of its longer ones.
            let run = |res: &mut crate::seam::CpuResident,
                       prompt_len: usize,
                       gen_tokens: usize,
                       state: &mut Option<crate::seam::SeamKv>|
             -> Result<(Vec<u32>, crate::GenStats, Vec<f32>)> {
                let prompt = workload.prompt(prompt_len.max(1), vocab)?;
                let req = workload.decode_req(prompt.len(), gen_tokens, vocab);
                let (generated, stats) = crate::seam::generate_dense_cpu_session(
                    res,
                    &self.gguf,
                    &self.cfg,
                    &self.ecfg,
                    self.embd(),
                    self.per_layer_embd.as_ref(),
                    &prompt,
                    gen_tokens,
                    None, // constraint
                    // A sole sequence: env sampling, no abort latch, no gate; only the decode feed.
                    req.as_ref(),
                    |_| {},
                    state,
                    want,
                )?;
                // A stop cuts a generation short, and its time over the tokens asked for is no
                // rate.
                infr_core::shutdown::ensure_not_requested()?;
                let logits = if gen_tokens > 0 {
                    let mut buf = vec![0.0f32; vocab];
                    if let Some(st) = state.as_ref() {
                        st.logits.read(&res.be, &mut buf)?;
                    }
                    buf
                } else {
                    Vec::new()
                };
                Ok((generated, stats, logits))
            };
            let mut depth_fills = 0usize;
            let mut state: Option<crate::seam::SeamKv> = None;
            // ONE rep, exactly as measured, so the discarded warm rep and the measured ones run
            // byte-identical code: a warm rep that differs from a timed one is a second
            // measurement of something else. Its decode feeds the ids the timed reps feed, so a
            // MoE model routes through the experts the timed reps will touch, and every weight
            // they read is faulted in from the mapping.
            let mut one_rep = |res: &mut crate::seam::CpuResident,
                               bench_depth: &mut BenchDepth,
                               state: &mut Option<crate::seam::SeamKv>|
             -> Result<(f64, crate::GenStats, Vec<u32>, Vec<f32>)> {
                // `depth + 1`, for the reason the timed prefill below adds one: at `gen == 0`
                // the decode loop breaks before feeding the frontier token, so a warm of `n`
                // tokens leaves only `n - 1` KV rows resident, and a bare `depth` would leave
                // the cache a row short for the timed call to absorb.
                bench_depth.back_to_depth(
                    &self.cfg,
                    res,
                    |res| &res.be,
                    state,
                    |res, state| {
                        crate::with_profiling_suppressed(|| run(res, depth + 1, 0, state))?;
                        depth_fills += 1;
                        Ok(())
                    },
                )?;
                if let Some((p, g)) = pg {
                    // A coding-agent turn: prompt ingest and reply generation timed together.
                    let (gen_ids, s, logits) = run(res, depth + p, g, state)?;
                    Ok((
                        (p + g) as f64 / (s.prompt_secs + s.decode_secs).max(1e-9),
                        s,
                        gen_ids,
                        logits,
                    ))
                } else if n_gen > 0 {
                    // Decode at depth: the 1-token suffix feeds the loop, and the decode is
                    // the timed part.
                    let (gen_ids, s, logits) = run(res, depth + 1, n_gen, state)?;
                    Ok((n_gen as f64 / s.decode_secs.max(1e-9), s, gen_ids, logits))
                } else {
                    // +1: the suffix's last token is the decode feed and is never processed
                    // at `gen == 0`, so `depth + n` would time n - 1 rows.
                    let (gen_ids, s, logits) = run(res, depth + n_prompt + 1, 0, state)?;
                    Ok((
                        n_prompt as f64 / s.prompt_secs.max(1e-9),
                        s,
                        gen_ids,
                        logits,
                    ))
                }
            };
            crate::with_profiling_suppressed(|| one_rep(res, &mut bench_depth, &mut state))?;
            let samples = (0..reps)
                .map(|_| one_rep(res, &mut bench_depth, &mut state))
                .collect::<Result<Vec<_>>>()?;
            Ok((samples, depth_fills))
        })
    }

    /// Greedy generation on the CPU reference backend (no GPU). Returns the decoded text plus
    /// timing/counts ([`crate::GenStats`]) for the caller's stats line.
    /// The generated text is delivered through `on_piece` as it streams; only timing/counts are
    /// returned.
    pub fn generate_cpu(
        &self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        self.generate_cpu_constrained(prompt, max_new, None, req, on_piece)
    }

    /// [`Self::generate_cpu`] with an optional `mskr` grammar constraint applied to the decode
    /// (serve's forced `tool_choice`), through the same runner path the Vulkan session uses.
    pub fn generate_cpu_constrained(
        &self,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        // Stream each generated token: incrementally detokenize and emit the new suffix.
        let mut reply = ReplyStream::new(&self.tokenizer, req, on_piece);
        let (_generated, stats) = self.with_cpu(|res| {
            crate::seam::generate_dense_cpu_mode(
                res,
                &self.gguf,
                &self.cfg,
                &self.ecfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                &prompt_tokens,
                max_new,
                constraint,
                req,
                |id| reply.push(id),
            )
        })?;
        reply.finish();
        Ok(stats)
    }

    /// [`Self::generate_cpu`] on the REFERENCE CPU backend ([`infr_cpu::CpuBackend::reference`]):
    /// quantized weights are decoded to f32 and dotted in f32, so the run carries the weight's own
    /// quantization error and nothing else. The production path quantizes ACTIVATIONS to int8
    /// (llama.cpp's `vec_dot_*_q8_K` regime) at ~4e-3 relative error. That flips greedy tokens at
    /// Q2_K, and at Q4_K it can still flip a near tie (ERNIE 4.5 0.3B Q4_K_M, recorded in
    /// `docs/testing/gpu-tolerance.md`) — so this, not `generate_cpu`, is the oracle a GPU-vs-CPU
    /// token comparison must be scored against, on a prompt whose margins clear that error.
    /// Slower; not what the CPU goldens pin.
    pub fn generate_cpu_reference(
        &self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let mut reply = ReplyStream::new(&self.tokenizer, req, on_piece);
        // Its own resident, dropped with the call: the oracle is not a serving path, and its
        // backend runs a different mode from the model's kept one.
        let mut res = crate::seam::CpuResident::open(
            infr_cpu::CpuBackend::reference_with(self.ecfg.clone()),
            &self.ecfg,
            &self.gguf,
            &self.cfg,
        )?;
        let (_generated, stats) = crate::seam::generate_dense_cpu_mode(
            &mut res,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            None, // constraint
            req,
            |id| reply.push(id),
        )?;
        reply.finish();
        Ok(stats)
    }

    /// Token-level CPU greedy generation: prefill the given prompt token ids and stream each
    /// GENERATED token id through `on_id` (BOS/template handling is entirely the caller's — nothing
    /// is prepended). Returns the generated ids. The id-exact counterpart to
    /// [`Self::generate_cpu`], used for token-identity checks against a reference implementation.
    pub fn generate_cpu_ids(
        &self,
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        let (generated, _stats) = self.with_cpu(|res| {
            crate::seam::generate_dense_cpu(
                res,
                &self.gguf,
                &self.cfg,
                &self.ecfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                prompt_tokens,
                max_new,
                None, // req: token-identity checks are a sole sequence — env sampling, no gate
                on_id,
            )
        })?;
        Ok(generated)
    }

    /// Compute the L2-normalized sequence embedding vector for `text` on the CPU backend.
    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let tokens = self.encode_for_embedding(text)?;
        self.embed_ids(&tokens)
    }

    /// Compute the L2-normalized sequence embedding vector for `tokens` on the CPU backend.
    pub fn embed_ids(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let ctx = crate::seam::one_shot_ctx(&self.cfg, &self.ecfg);
        let want_ctx = crate::seam::model::reply_rows(tokens.len(), 0, ctx);
        // No reply row is kept here, so an encoder's embedding may fill the context. The runner
        // still refuses a full one for a model that also generates.
        if tokens.len() > ctx {
            return Err(crate::ContextOverflow {
                prompt: tokens.len(),
                r#gen: 0,
                max_ctx: ctx,
            }
            .into());
        }
        let mut state = None;
        let (vec_out, _) = self.with_cpu(|res| {
            crate::seam::embed_dense_cpu_session(
                res,
                &self.gguf,
                &self.cfg,
                &self.ecfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                tokens,
                None,
                &mut state,
                want_ctx,
            )
        })?;
        Ok(vec_out)
    }

    /// Run one non-causal text diffusion forward over `tokens` on the CPU backend using a
    /// caller-held [`crate::seam::SeamKv`] so weights and buffers stay warm across diffusion steps.
    pub(crate) fn text_diffusion_step_logits_cpu(
        &self,
        state: &mut Option<crate::seam::SeamKv>,
        tokens: &[u32],
        req: Option<&crate::sampling::RequestCtx>,
    ) -> Result<Vec<f32>> {
        let want_ctx = tokens.len() + 2;
        let ctx = crate::seam::one_shot_ctx(&self.cfg, &self.ecfg);
        if tokens.len() > ctx {
            return Err(crate::ContextOverflow {
                prompt: tokens.len(),
                r#gen: 0,
                max_ctx: ctx,
            }
            .into());
        }
        if state.as_ref().is_some_and(|kv| kv.max_ctx() < want_ctx) {
            *state = None;
        }
        self.with_cpu(|res| {
            crate::seam::text_diffusion_logits_cpu_session(
                res,
                &self.gguf,
                &self.cfg,
                &self.ecfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                tokens,
                req,
                state,
                want_ctx,
            )
        })
    }
}
