//! The KV cache settings.

use super::partial::cfg_struct;
#[cfg(doc)]
use super::Config;
use crate::DType;

cfg_struct! {
    /// KV cache format, slots and host-overflow.
    KvCfg / PartialKvCfg {
        /// `INFR_KV_TYPE_K`: requested K-cache dtype. The runner's backend/alignment GATES stay at
        /// the call site (a gated-out request silently falls back to f16) — R5.
        type_k: Option<DType> = None,
        /// Was `INFR_KV_TYPE_K` supplied AT ALL, parseable or not? An
        /// unparseable name still counts as supplied (the SWA ring gate reads it) but falls through
        /// to f16 for the dtype.
        type_k_specified: bool = false,
        /// `INFR_KV_TYPE_V`: requested V-cache dtype.
        type_v: Option<DType> = None,
        /// Was `INFR_KV_TYPE_V` supplied at all (see [`KvCfg::type_k_specified`])?
        type_v_specified: bool = false,
        /// `INFR_KV_SLOTS`: prefix-cache slots.
        slots: usize = 4,
        /// `INFR_KV_RING`: the SWA ring cache.
        ring: bool = true,
        /// `INFR_KV_INLINE`.
        inline_decode: bool = false,
        /// `INFR_KV_OVERFLOW`: spill the part of the KV cache that does not fit VRAM to host RAM.
        /// ON by default. Armed only where `infr_vulkan::kv_spill_armed` allows it (not on
        /// unified memory, not without `VK_EXT_memory_budget`).
        overflow: bool = true,
        /// Did any layer (the TOML file, `INFR_KV_OVERFLOW`, `--set kv.overflow=`) supply
        /// `kv.overflow`? Set by [`Config::load_from_layers`] from the merged layers, not by a
        /// layer of its own, unlike [`KvCfg::type_k_specified`], which only the environment
        /// layer sets. The default is on, so only a user who touched the key is told when this
        /// driver cannot honour it.
        overflow_specified: bool = false,
        /// `INFR_KV_OVERFLOW_VRAM_MIB`, in MiB (the byte conversion is the accessor's).
        overflow_vram_mib: Option<u64> = None,
        /// `INFR_KV_OVERFLOW_RESERVE_MIB`, in MiB: device memory the `overflow` spill leaves free
        /// beyond what the run is priced to need after its cache (`budget::reserve_bytes`).
        /// `None` = no extra.
        overflow_reserve_mib: Option<u64> = None,
    }
}
