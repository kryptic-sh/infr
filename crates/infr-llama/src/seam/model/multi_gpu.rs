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
        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("decode: {e}"))?;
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
        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("decode: {e}"))?;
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
        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("decode: {e}"))?;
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
}
