//! Sequence embedding pooling and L2 normalization over post-`output_norm` hidden rows.

use crate::{EmbeddingsUnsupported, PoolingType, l2_normalize};
use anyhow::Result;

/// Accumulates post-`output_norm` hidden vectors across prefill chunks and decode steps, then
/// pools and L2-normalizes them into a single `[n_embd]` embedding vector.
pub(super) struct EmbedAccum {
    pooling: PoolingType,
    ne: usize,
    n_tokens: usize,
    sum: Vec<f64>,
    wrote: bool,
}

impl EmbedAccum {
    pub(super) fn new(pooling: PoolingType, ne: usize, n_tokens: usize) -> Result<Self> {
        match pooling {
            PoolingType::Last | PoolingType::Mean | PoolingType::Cls => Ok(Self {
                pooling,
                ne,
                n_tokens,
                sum: vec![0.0; ne],
                wrote: false,
            }),
            PoolingType::None | PoolingType::Rank => Err(EmbeddingsUnsupported(format!(
                "embedding pooling_type {pooling:?} is not supported"
            ))
            .into()),
        }
    }

    /// How many trailing rows the graph's tail should output for a batched prefill chunk at
    /// `cstart` of `m` rows (`0` skips `output_norm` and `h_out`).
    pub(super) fn prefill_h_rows(&self, cstart: usize, m: usize) -> usize {
        match self.pooling {
            PoolingType::Last => 0,
            PoolingType::Mean => m,
            PoolingType::Cls => {
                if cstart == 0 {
                    m
                } else {
                    0
                }
            }
            PoolingType::None | PoolingType::Rank => 0,
        }
    }

    /// Whether a single-token step at `pos` should emit `output_norm` + `h_out`.
    pub(super) fn wants_step(&self, pos: usize) -> bool {
        match self.pooling {
            PoolingType::Last => pos + 1 == self.n_tokens,
            PoolingType::Mean => true,
            PoolingType::Cls => pos == 0,
            PoolingType::None | PoolingType::Rank => false,
        }
    }

    /// Record `m` contiguous rows starting at token position `start_pos`.
    pub(super) fn push_rows(&mut self, rows: &[f32], start_pos: usize) {
        let m = rows.len() / self.ne;
        debug_assert_eq!(rows.len(), m * self.ne);
        if m == 0 {
            return;
        }
        match self.pooling {
            PoolingType::Last => {
                if start_pos + m == self.n_tokens {
                    let last = &rows[(m - 1) * self.ne..];
                    for (dst, &val) in self.sum.iter_mut().zip(last) {
                        *dst = f64::from(val);
                    }
                    self.wrote = true;
                }
            }
            PoolingType::Mean => {
                for row in rows.chunks_exact(self.ne) {
                    for (dst, &val) in self.sum.iter_mut().zip(row) {
                        *dst += f64::from(val);
                    }
                }
                self.wrote = true;
            }
            PoolingType::Cls => {
                if start_pos == 0 && !self.wrote {
                    let first = &rows[..self.ne];
                    for (dst, &val) in self.sum.iter_mut().zip(first) {
                        *dst = f64::from(val);
                    }
                    self.wrote = true;
                }
            }
            PoolingType::None | PoolingType::Rank => {}
        }
    }

    /// Finalize the pooled vector without L2 normalization.
    pub(super) fn finish_unnormalized(self) -> Vec<f32> {
        debug_assert!(self.wrote, "embedding accumulator received no hidden rows");
        let denom = match self.pooling {
            PoolingType::Mean => self.n_tokens.max(1) as f64,
            _ => 1.0,
        };
        self.sum.into_iter().map(|v| (v / denom) as f32).collect()
    }

    /// Finalize the pooled vector and L2-normalize it.
    pub(super) fn finish(self) -> Vec<f32> {
        let mut out = self.finish_unnormalized();
        l2_normalize(&mut out);
        out
    }
}
