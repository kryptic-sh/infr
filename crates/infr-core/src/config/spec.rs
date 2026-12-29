//! Speculative decode and MTP.

use std::path::PathBuf;

use super::partial::cfg_struct;

cfg_struct! {
    /// Speculative decode / MTP.
    SpecCfg / PartialSpecCfg {
        /// `INFR_MTP`.
        mtp: bool = false,
        /// `INFR_MTP_CKPT`.
        mtp_ckpt: bool = true,
        /// `INFR_MTP_REPRIME`. ANDed with [`SpecCfg::mtp_ckpt`] at the site.
        mtp_reprime: bool = true,
        /// `INFR_MTP_DRAFT_CHAIN`.
        mtp_draft_chain: bool = true,
        /// `INFR_SPEC_DRAFT`: draft-model path.
        draft: Option<PathBuf> = None,
        /// `INFR_SPEC_K`: draft-length upper bound.
        k: usize = 6,
        /// `INFR_SPEC_NGRAM`: draft-free prompt-lookup / n-gram speculation.
        ngram: bool = false,
        /// `INFR_SPEC_NGRAM_MIN`: minimum suffix n-gram length for prompt-lookup speculation.
        ngram_min: usize = 2,
        /// `INFR_SPEC_NGRAM_MAX`: maximum suffix n-gram length for prompt-lookup speculation.
        ngram_max: usize = 4,
        /// `INFR_SPEC_DEBUG`.
        debug: bool = false,
        /// `INFR_DECODE_CHAIN`: decode iterations per submission.
        decode_chain: usize = 8,
        /// `INFR_GPU_DRAFT_PROB`.
        gpu_draft_prob: bool = true,
        /// `INFR_GPU_MTP_ACCEPT`.
        gpu_mtp_accept: bool = true,
        /// `INFR_GPU_ARGMAX`.
        gpu_argmax: bool = true,
        /// `INFR_GPU_SAMPLE`.
        gpu_sample: bool = true,
        /// `INFR_GPU_EMBED`.
        gpu_embed: bool = true,
    }
}
