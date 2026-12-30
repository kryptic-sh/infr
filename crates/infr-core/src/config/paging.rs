//! Weight and expert paging, and the spill budgets.

use std::path::PathBuf;

use super::partial::cfg_struct;
use crate::SizeSpec;

cfg_struct! {
    /// Weight/expert paging and the VRAM-first spill budgets.
    PagingCfg / PartialPagingCfg {
        /// `INFR_CACHE`: paged expert-cache budget. A percentage is of the allocatable room (free
        /// VRAM less the allocation guard's headroom) when placement runs.
        cache: Option<SizeSpec> = None,
        /// `INFR_PAGER_RING`: upload staging ring. `None` = the budget-fraction policy.
        ring: Option<SizeSpec> = None,
        /// `INFR_PAGER_STATS`.
        stats: bool = false,
        /// `INFR_PAGER_TRACE`: write every pager pool's touch trace to this file (the format is
        /// `infr_core::pager::trace`'s). One file holds every pool of the run; it is replayable to
        /// the exact hit, miss and eviction counts `stats` prints. `None` = no trace, and no cost.
        trace: Option<PathBuf> = None,
        /// `INFR_DRAM_CACHE`: the HOST weight-cache budget — the DRAM tier
        /// (`infr_core::hostpager`), which reads weights from the model file itself instead of
        /// leaving residency to the OS page cache.
        ///
        /// What a value does is decided by `infr_core::hostmem::streaming_arena_plan` (the GPU
        /// tiers, reached only once the weights do not fit VRAM) and `cpu_arena_plan` (the CPU
        /// backend); read those for the arithmetic.
        ///
        /// - `None` (the default) is automatic. The CPU backend keeps the zero-copy mmap path when
        ///   the weights fit host memory. Otherwise an arena is sized from what the host can spare,
        ///   or the mmap path stays when nothing can be measured or too little is free. On a GPU,
        ///   a KV cache spilled to system RAM (`kv.overflow`) is priced first and the arena takes
        ///   what it leaves. On a
        ///   unified-memory GPU the automatic answer is no arena at all: blocks are read from the
        ///   file straight into the GPU-visible streaming arena, as with `dram_bypass`.
        /// - `Some(0)` keeps the mmap path.
        /// - Any other size is the arena's budget, on unified memory too (a budget too small to
        ///   seat one block keeps the mmap path). A spilled KV cache that does not fit beside it is
        ///   refused at load.
        ///
        /// `dram_bypass` outranks every value here: the GPU tiers then read through with no
        /// arena, and the CPU backend keeps the mmap path.
        dram: Option<SizeSpec> = None,
        /// `INFR_DRAM_BYPASS`: read paged blocks straight from disk into GPU memory, with NO host
        /// cache in between — the shape a unified-memory device takes automatically, because there
        /// its streaming arena is already GPU-accessible RAM and a cache beneath it would be a
        /// second copy the device cannot read in place.
        ///
        /// Exists as a flag so that behaviour can be exercised on a DISCRETE GPU, which is the
        /// only hardware most of this is developed and tested on. Also the honest choice on a
        /// machine whose RAM is better spent elsewhere.
        dram_bypass: bool = false,
        /// `INFR_LAYER_MAJOR`, TRI-state: `None` = decide from the placement (layer-major whenever
        /// the model's weights STREAM, chunk-major when they are resident), `Some(true)` = force it
        /// on, `Some(false)` = force it off.
        ///
        /// Layer-major prefill runs the chunk loop INSIDE the layer loop, so a prompt sweeps the
        /// weight set once instead of once per `device.ubatch` chunk. That is the whole prefill
        /// cost of a streamed model and nothing at all when the weights are resident, where it
        /// would only add activation residency — hence the auto rule. Both overrides exist for A/B:
        /// forcing it ON is how a resident model can be diffed against the chunk-major order.
        layer_major: Option<bool> = None,
        /// The most prompt rows one layer-major prefill SEGMENT carries between layers. Config
        /// only, no `INFR_*` key. A longer prompt runs as consecutive segments of whole chunks,
        /// each layer-major, so the residual streams it holds stay bounded and the weights are
        /// swept once per segment. `None` = automatic: on DeepSeek V4, as many rows as one GiB of
        /// carried activations holds; every other family carries the whole prompt.
        layer_major_rows: Option<usize> = None,
        /// Early-submit cadence for PAGED Vulkan forwards, in dispatches (`0` = off). Config
        /// only, no `INFR_*` key.
        ///
        /// A paged forward is re-recorded every token (its staging decisions change, so it cannot
        /// replay one recording as a resident decode does). Recorded as one command buffer, the
        /// GPU idles until the host has recorded all of it; closing the open segment and
        /// submitting it once it holds this many dispatches lets the GPU run those while the host
        /// records the rest. The count doubles after every cut, and starts over each time the
        /// forward drains the queue (a paged MoE layer reading its router ids back) or rotates its
        /// staging ring, so a forward takes a logarithmic number of cuts between two of those,
        /// and those can come once per layer (the adapter's `EarlySubmit` in `infr-vulkan`). A
        /// throughput mechanism, separate from the submit splitter (`submit.initial_dispatches`),
        /// which bounds a submit against the GPU hang watchdog: a segment is closed when EITHER
        /// count is reached, so this never lengthens a submit the splitter would have cut.
        early_submit_dispatches: usize = 8,
        /// Hand a resident weight's mapped pages back to the OS file cache once its bytes are in
        /// a DISCRETE GPU's memory (`infr_gguf::TensorBytes::release_resident`). Config only, no
        /// `INFR_*` key; `false` is the A/B switch.
        ///
        /// Without it, every page the upload read stays in the process's resident set for as long
        /// as the model is loaded. On Windows those pages count as in use, not as standby cache,
        /// so the host keeps about the model's size of memory unavailable beside the copy in VRAM.
        /// The mapping stays valid either way: a later host read of a released weight faults its
        /// pages back in once. Never applied on a unified-memory device, on the CPU backend, or
        /// to paged and streamed weights, which are read through the mapping again; see
        /// `vulkan_moe_binder` in `infr-llama`.
        release_uploaded: bool = true,
    }
}
