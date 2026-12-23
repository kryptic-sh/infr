//! What the sampling kernels share with the host.

/// Max `top_k` the GPU sampler supports (`sample_topk.comp` is built with it); larger falls back to
/// host.
pub const SAMPLE_KMAX: usize = crate::recorder::SAMPLE_KMAX;
