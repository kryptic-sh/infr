//! [`SeamModel`]'s multi-GPU generations: pipeline (layer split), tensor-parallel and
//! expert-parallel.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamModel {
    /// Multi-GPU PIPELINE (layer-split) twin of
    /// [`generate_dense_vulkan`](Self::generate_dense_vulkan): split this model's transformer
    /// layers across the physical `devices` (e.g. `[0, 1]`), each layer's weights + KV resident on
    /// its device, the residual handed across at the boundary. BIT-IDENTICAL to the single-device
    /// path (same ops + per-device kernels). Dense models only.
    pub fn generate_dense_vulkan_pipeline(
        &self,
        devices: &[usize],
        prompt: &str,
        max_new: usize,
    ) -> Result<(String, crate::GenStats)> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let (generated, stats) = crate::seam::generate_dense_vulkan_pipeline(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            |_| {},
        )?;
        let text = self.decode(&generated)?;
        Ok((text, stats))
    }

    /// Token-id twin of [`generate_dense_vulkan_pipeline`](Self::generate_dense_vulkan_pipeline)
    /// (raw ids for a bit-identity check vs [`generate_vulkan_ids`](Self::generate_vulkan_ids)).
    pub fn generate_pipeline_ids(
        &self,
        devices: &[usize],
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        let (generated, _stats) = crate::seam::generate_dense_vulkan_pipeline(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            max_new,
            on_id,
        )?;
        Ok(generated)
    }

    /// Multi-GPU TENSOR-PARALLEL (dense) twin of
    /// [`generate_dense_vulkan`](Self::generate_dense_vulkan): each layer's weight matrices are
    /// SHARDED across the physical `devices` (column-parallel q/k/v/gate/up, row-parallel o/down),
    /// every device computes its shard and the partials are all-reduced per attention + per FFN.
    /// Output equals single-device to reduction-order tolerance. Dense models only. `devices` of
    /// length 1 is the identity (single-rank) reference.
    pub fn generate_dense_vulkan_tp(
        &self,
        devices: &[usize],
        prompt: &str,
        max_new: usize,
    ) -> Result<(String, crate::GenStats)> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let (generated, stats) = crate::seam::generate_dense_vulkan_tp(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            |_| {},
        )?;
        let text = self.decode(&generated)?;
        Ok((text, stats))
    }

    /// Token-id twin of [`generate_dense_vulkan_tp`](Self::generate_dense_vulkan_tp) — raw ids for
    /// the `tensor_parallel_matches_single_device` correctness check (single-rank vs multi-rank).
    pub fn generate_tp_ids(
        &self,
        devices: &[usize],
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        let (generated, _stats) = crate::seam::generate_dense_vulkan_tp(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            max_new,
            on_id,
        )?;
        Ok(generated)
    }

    /// Multi-GPU EXPERT-PARALLEL (MoE) twin of
    /// [`generate_dense_vulkan`](Self::generate_dense_vulkan): the model's experts are split across
    /// the physical `devices` (rank `r` owns experts `[r·E/W, (r+1)·E/W)`), the router + attention
    /// run replicated on every rank, and one P2P all-reduce per MoE layer combines the partial
    /// expert outputs. Output equals single-device to reduction-order tolerance. MoE models only.
    /// `devices` of length 1 is the identity reference.
    pub fn generate_moe_vulkan_ep(
        &self,
        devices: &[usize],
        prompt: &str,
        max_new: usize,
    ) -> Result<(String, crate::GenStats)> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let (generated, stats) = crate::seam::generate_moe_vulkan_ep(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            |_| {},
        )?;
        let text = self.decode(&generated)?;
        Ok((text, stats))
    }

    /// Token-id twin of [`generate_moe_vulkan_ep`](Self::generate_moe_vulkan_ep) — raw ids for the
    /// `expert_parallel_matches_single_device` correctness check (single-rank vs multi-rank).
    pub fn generate_ep_ids(
        &self,
        devices: &[usize],
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        let (generated, _stats) = crate::seam::generate_moe_vulkan_ep(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            max_new,
            on_id,
        )?;
        Ok(generated)
    }

    /// Multi-GPU twin of [`bench_vulkan`](Self::bench_vulkan): opens the configured
    /// [`PipelineBackend`](infr_vulkan::PipelineBackend),
    /// [`TensorParallelBackend`](infr_vulkan::TensorParallelBackend), or
    /// [`ExpertParallelBackend`](infr_vulkan::ExpertParallelBackend) for `multi`, uploads weights
    /// ONCE into a persistent [`crate::seam::SeamKv`] during the untimed warmup, and runs the
    /// shared pp/tg/pg + depth bench loop across `reps`.
    #[expect(clippy::too_many_arguments, reason = "the shape of one bench")]
    pub fn bench_vulkan_multi(
        &self,
        multi: &BenchMulti,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
        rep_pause: std::time::Duration,
    ) -> Result<(Vec<f64>, BenchPlacement, BenchDevice)> {
        match multi.mode {
            BenchMultiMode::Pipeline => {
                let pb = crate::seam::open_pipeline_backend(&multi.devices, &self.cfg, &self.ecfg)?;
                let bind = crate::seam::pipeline_binder(&pb, &self.gguf, &self.cfg);
                let ranks: Vec<&infr_vulkan::VulkanBackend> =
                    (0..pb.n_devices()).map(|d| pb.backend(d)).collect();
                self.bench_multi_on(
                    &pb, &*bind, multi, &ranks, workload, n_prompt, n_gen, depth, pg, reps,
                    rep_pause,
                )
            }
            BenchMultiMode::TensorParallel => {
                let tp = crate::seam::open_tp_backend(&multi.devices, &self.cfg, &self.ecfg)?;
                let bind = crate::seam::tensor_parallel_binder(&tp, &self.gguf, &self.cfg);
                let ranks: Vec<&infr_vulkan::VulkanBackend> =
                    (0..tp.world()).map(|r| tp.rank(r)).collect();
                self.bench_multi_on(
                    &tp, &*bind, multi, &ranks, workload, n_prompt, n_gen, depth, pg, reps,
                    rep_pause,
                )
            }
            BenchMultiMode::ExpertParallel => {
                let ep = crate::seam::open_ep_backend(&multi.devices, &self.cfg, &self.ecfg)?;
                let bind = crate::seam::expert_parallel_binder(&ep, &self.gguf, &self.cfg);
                let ranks: Vec<&infr_vulkan::VulkanBackend> =
                    (0..ep.world()).map(|r| ep.rank(r)).collect();
                self.bench_multi_on(
                    &ep, &*bind, multi, &ranks, workload, n_prompt, n_gen, depth, pg, reps,
                    rep_pause,
                )
            }
        }
    }

    #[expect(clippy::too_many_arguments, reason = "the shape of one bench")]
    fn bench_multi_on(
        &self,
        be: &dyn infr_core::backend::Backend,
        bind: &crate::seam::BindWeight<'_>,
        multi: &BenchMulti,
        ranks: &[&infr_vulkan::VulkanBackend],
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
        rep_pause: std::time::Duration,
    ) -> Result<(Vec<f64>, BenchPlacement, BenchDevice)> {
        let _scope = crate::seam::backend_chunk_scope(be, &self.cfg);
        let warm = crate::seam::warm_binder();
        let (samples, state) = self.bench_backend_loop(
            be,
            workload,
            n_prompt,
            n_gen,
            depth,
            pg,
            reps,
            rep_pause,
            |prompt, gen_tokens, want, req, state| {
                let binder: &crate::seam::BindWeight<'_> =
                    if state.is_some() { &*warm } else { bind };
                let (_, stats) = crate::seam::generate_dense_backend(
                    be,
                    binder,
                    &self.gguf,
                    &self.cfg,
                    &self.ecfg,
                    self.embd(),
                    self.per_layer_embd.as_ref(),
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
        )?;
        let submit_cap = ranks
            .iter()
            .map(|vk| vk.submit_cap_now())
            .max()
            .unwrap_or(0);
        let placement = BenchPlacement {
            rep_pause,
            ..self.build_bench_placement(state.as_ref(), submit_cap, 0)
        };
        Ok((
            samples,
            placement,
            BenchDevice::vulkan_multi(multi.clone(), ranks),
        ))
    }
}
