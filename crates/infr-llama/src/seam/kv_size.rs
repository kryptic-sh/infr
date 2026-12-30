//! KV cache formats and sizes, and the largest context that fits them.

use super::*;

/// Does this model's V cache format follow its K format, whatever `INFR_KV_TYPE_V` says?
///
/// True for deepseek4: it has no V cache at all (its attention reads the K cache as V, see
/// [`kv_row_elems`]), so a V format would describe nothing. Every place a V format is chosen or
/// gates something — the runner's format pick, the SWA ring gate, Metal's mixed-format clamp, the
/// fit estimates — reads it through [`kv_v_fmt`] or this predicate, so the setting is
/// ignored the same way everywhere rather than half-honoured.
pub fn kv_v_follows_k(cfg: &Config) -> bool {
    cfg.deepseek4
}

/// The format the V side takes for `cfg`: `k_fmt` when [`kv_v_follows_k`], else `v_fmt`.
pub fn kv_v_fmt(cfg: &Config, k_fmt: DType, v_fmt: DType) -> DType {
    if kv_v_follows_k(cfg) { k_fmt } else { v_fmt }
}

/// Per-token (K, V) ELEMENT counts for layer `l` — the one answer to "how wide is a row of this
/// layer's KV cache", shared by the runner's allocation, the graph declaration, the fork/seed
/// copies and every footprint estimate. Multiply by a row count for a whole cache side.
///
/// DeepSeek2 MLA caches ONE compressed row per token (`kv_lora_rank + qk_rope_dim`) and has **no
/// V cache at all**: V is an aliased prefix view of that same row, so the V side is 0 elements and
/// its buffer/tensor is a placeholder ([`kv_side_elems`]). Every other arch stores
/// `n_kv * head_dim` per side. Reading an MLA layer's row off `layer_n_kv * layer_head_dim` gives
/// less than the kernels index.
///
/// **deepseek32 (V3.2) puts its lightning indexer's SECOND cache on that free V side**: one
/// `indexer_head_size`-wide row per token per layer, on top of the compressed MLA row. It is a
/// genuinely independent per-token cache written by its own `Op::WriteKv` and read by
/// `Op::LightningIndexer`, and it is carried here — rather than as a third per-layer buffer — so
/// that every site this helper feeds (allocation, graph declaration, `SeamKv::fork`,
/// `SeamKv::seed_from`, the VRAM estimates) sizes and copies it without growing a private branch.
/// The precedent is `MixerW::DeltaNet`, which puts a qwen35 layer's recurrent `S` state in the
/// same `v_cache[l]` slot; the difference is that DeltaNet's state is fixed-size and this one is
/// per-token, which is what makes it fit the K side's own geometry.
///
/// The indexer cache **must never ring**: `Op::LightningIndexer` masks causally only, so position 0
/// stays eligible for every query row and every backend refuses a cache holding fewer rows than
/// `kv_len`. That is why it is sized off [`kv_rows_at`] like any full-context side — V3.2 has no
/// sliding-window layer, so `kv_rows_at` returns the whole context — and why the allocation asserts
/// it (see `generate_dense_backend`'s KV loop).
///
/// Recurrent-state layers (qwen35 DeltaNet, LFM short convolution) cache nothing per token, so
/// both counts are 0: their two buffers hold a fixed-size state instead
/// ([`Config::recurrent_state_elems`]), which the allocation and the graph declaration size
/// before they would read a row width.
///
/// **deepseek4 (V4) caches ONE `head_dim`-wide MQA row per token and has no V cache**: its raw
/// attention is `build_attn_mha(q, k_all, k_all, …)`, so K and V are the same rows. The emit writes
/// the row once and points `Op::Attention`'s `k_cache` and `v_cache` at the same tensor, which
/// every backend accepts (the CPU arm reads an aliased pair through one guard and dequantizes it
/// once). The V side has no rows: the graph declares no V tensor for a V4 layer (its `v_cache`
/// handle IS the K cache's) and the session's V buffer is an unbound placeholder. Its format
/// follows K ([`kv_v_follows_k`]).
///
/// The compressed caches (CSA/HCA/LID) and the compressor state rings a ratio-4 / ratio-128 layer
/// owns are NOT modelled here: they are per-layer (a ratio-0 layer has none), one row per BLOCK
/// rather than per token, and the rings are fixed-size. [`dsv4_comp_bufs`] owns their geometry.
pub fn kv_row_elems(cfg: &Config, l: usize) -> (usize, usize) {
    if cfg.is_recurrent_layer(l) || cfg.is_nemotron_ffn_layer(l) {
        return (0, 0);
    }
    if cfg.has_mla() {
        let k_row = if cfg.has_own_kv(l) {
            cfg.layer_kv_lora_rank(l) + cfg.qk_rope_dim
        } else {
            0
        };
        let v_row = if cfg.has_full_indexer(l) && !cfg.glm5_next {
            if cfg.hy_v4_flash {
                2 * cfg.indexer_head_size
            } else {
                cfg.indexer_head_size
            }
        } else {
            0
        };
        return (k_row, v_row);
    }
    if cfg.deepseek4 {
        // Read straight off `head_dim` rather than through `layer_head_dim`/`layer_n_kv`: those
        // route via `is_swa_layer`, which is TRUE for every V4 layer, and so would answer with
        // gemma4's `head_dim_swa`/`n_kv_swa` fields. They happen to equal `head_dim`/`n_kv` for
        // every non-gemma4 model, which is an accident this arch should not depend on.
        return (cfg.head_dim, 0);
    }
    if cfg.gemma4_assistant && l != cfg.kv_src_layer(l) {
        return (0, 0);
    }
    let row = cfg.layer_n_kv(l) * cfg.layer_head_dim(l);
    (row, row)
}

/// One persistent buffer a DeepSeek V4 compressed layer owns beside its raw cache: a compressed
/// cache (`kv_hca`, `kv_csa`, `kv_lid` in `llama_kv_cache_dsv4`) or one half of a compressor's
/// state ring (`llama_dsv4_comp_state`'s kv or score tensor).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv4CompBuf {
    pub(crate) dtype: DType,
    pub(crate) elems: usize,
    /// A state ring (f32, fixed size, reset with the session); `false` for a compressed cache.
    pub(crate) ring: bool,
}

impl Dsv4CompBuf {
    /// Bytes the session allocates for it.
    pub(crate) fn bytes(&self) -> usize {
        kv_side_bytes(self.dtype, self.elems)
    }
}

/// Buffers per compressor tier in [`dsv4_comp_bufs`]: the compressed cache, then the ring's kv
/// half, then its score half.
pub const DSV4_TIER_BUFS: usize = 3;

/// Layer `l`'s compressed-tier buffers for a `want_ctx`-token session whose raw cache is `k_fmt`,
/// in the order the graph declares and the session allocates them; empty for a ratio-0 layer and
/// for every other arch. The ONE answer to their geometry, shared by the allocation, the graph
/// declaration, `SeamKv::fork`, the reset and every footprint estimate.
///
/// Each compressor tier contributes [`DSV4_TIER_BUFS`] buffers:
/// - its compressed cache, one `width`-wide row per block of `ratio` positions,
///   `ceil(want_ctx / ratio)` rows (`dsv4_comp_size`), in `k_fmt`: the CPU attention's compressed
///   segment shares the raw cache's dtype (`check_attention`), as `llama_kv_cache_dsv4` builds
///   every tier with the same `type_k`. infr skips the reference's 256-row padding, which only
///   widens a masked view;
/// - the ring's kv and score halves, f32 `[state_rows, state_width]` each: `ratio` rows of `width`
///   for the non-overlapping HCA compressor, `2*ratio` rows of `2*width` for the overlapping
///   CSA and LID ones (`llama_kv_cache_dsv4`'s `csa_state` / `hca_state` / `lid_state`).
///
/// An HCA layer (ratio 128) has one tier at `head_dim`. A CSA layer (ratio 4) has two: its own at
/// `head_dim`, then the lightning indexer's at `indexer_head_size`.
pub fn dsv4_comp_bufs(cfg: &Config, l: usize, want_ctx: usize, k_fmt: DType) -> Vec<Dsv4CompBuf> {
    if cfg.minimax_m3 {
        if cfg.is_msa_layer(l) {
            return vec![Dsv4CompBuf {
                dtype: k_fmt,
                elems: want_ctx * cfg.indexer_head_size,
                ring: false,
            }];
        }
        return Vec::new();
    }
    if cfg.qwen4exp {
        let ratio = cfg.layer_compress_ratio(l);
        if cfg.is_qwen4exp_attn_layer(l) && ratio > 0 {
            return vec![
                Dsv4CompBuf {
                    dtype: k_fmt,
                    elems: want_ctx.div_ceil(ratio).max(1) * cfg.indexer_head_size,
                    ring: false,
                },
                Dsv4CompBuf {
                    dtype: DType::F32,
                    elems: ratio * cfg.indexer_head_size,
                    ring: true,
                },
            ];
        }
        return Vec::new();
    }
    if cfg.deepseek41 {
        if cfg.dsv41_kv_src.get(l).copied().flatten() != Some(l) {
            return Vec::new();
        }
        let ratio = cfg.layer_compress_ratio(l);
        let rows = want_ctx.div_ceil(ratio).max(1);
        let mut bufs = vec![
            Dsv4CompBuf {
                dtype: k_fmt,
                elems: rows * cfg.head_dim,
                ring: false,
            },
            Dsv4CompBuf {
                dtype: k_fmt,
                elems: rows * cfg.indexer_head_size,
                ring: false,
            },
        ];
        if ratio > 1 {
            let ring = Dsv4CompBuf {
                dtype: DType::F32,
                elems: ratio * cfg.head_dim,
                ring: true,
            };
            bufs.push(ring);
            bufs.push(ring);
        }
        return bufs;
    }
    if cfg.glm5_next {
        if cfg.has_full_indexer(l) && cfg.indexer_kpool > 0 {
            return vec![
                Dsv4CompBuf {
                    dtype: k_fmt,
                    elems: want_ctx.div_ceil(cfg.indexer_kpool).max(1) * cfg.indexer_head_size,
                    ring: false,
                },
                Dsv4CompBuf {
                    dtype: DType::F32,
                    elems: cfg.indexer_kpool * cfg.indexer_head_size,
                    ring: true,
                },
                Dsv4CompBuf {
                    dtype: DType::F32,
                    elems: cfg.indexer_kpool * cfg.indexer_head_size,
                    ring: true,
                },
            ];
        }
        return Vec::new();
    }
    if cfg.falcon_h1 {
        return vec![
            Dsv4CompBuf {
                dtype: DType::F32,
                elems: (cfg.ssm_d_conv - 1) * cfg.q35_conv_channels(),
                ring: true,
            },
            Dsv4CompBuf {
                dtype: DType::F32,
                elems: cfg.ssm_d_inner * cfg.ssm_d_state,
                ring: true,
            },
        ];
    }
    if !cfg.deepseek4 {
        return Vec::new();
    }
    let ratio = cfg.layer_compress_ratio(l);
    let tier = |ratio: usize, width: usize, overlap: bool| {
        let (state_rows, state_width) = if overlap {
            (2 * ratio, 2 * width)
        } else {
            (ratio, width)
        };
        let ring = Dsv4CompBuf {
            dtype: DType::F32,
            elems: state_rows * state_width,
            ring: true,
        };
        [
            Dsv4CompBuf {
                dtype: k_fmt,
                elems: want_ctx.div_ceil(ratio).max(1) * width,
                ring: false,
            },
            ring,
            ring,
        ]
    };
    match ratio as u32 {
        0 => Vec::new(),
        dsv4_plan::DSV4_HCA_RATIO => tier(ratio, cfg.head_dim, false).to_vec(),
        dsv4_plan::DSV4_CSA_RATIO => [
            tier(ratio, cfg.head_dim, true),
            tier(ratio, cfg.indexer_head_size, true),
        ]
        .concat(),
        _ => unreachable!("Config::from_gguf accepts compress ratios 0, 4 and 128 only"),
    }
}

/// Elements a KV side that the arch does NOT cache still allocates: MLA's V and deepseek4's V,
/// whose [`kv_row_elems`] count is 0. No backend ever indexes it (the MLA kernels read V as a
/// prefix of the K row; deepseek4's attention reads its K cache as V). MLA still declares and binds
/// a graph Input for the side; deepseek4 declares none (its layer's `v_cache` handle is the K
/// cache's) and leaves the buffer unbound. A zero-size allocation is not portable, so the
/// placeholder is a handful of elements, sized identically at the allocation and any declaration.
pub const KV_PLACEHOLDER_ELEMS: usize = 4;

/// A KV side's element count as DECLARED in the graph: `elems`, or the placeholder when the arch
/// does not cache that side at all (see [`KV_PLACEHOLDER_ELEMS`]).
pub fn kv_side_elems(elems: usize) -> usize {
    if elems == 0 {
        KV_PLACEHOLDER_ELEMS
    } else {
        elems
    }
}

/// Smallest KV-side allocation any backend will accept.
///
/// The floor has to be in BYTES rather than elements, because a block-quant format prices
/// [`KV_PLACEHOLDER_ELEMS`] at zero bytes (`kv_fmt_bytes(Q8_0, 4)` is `4 / 32 * 34`) and a
/// zero-size allocation is refused outright by the Vulkan allocator.
const KV_MIN_SIDE_BYTES: usize = 4;

/// Bytes to ALLOCATE for one KV side holding [`kv_side_elems`]`(elems)` values of `fmt`, floored at
/// [`KV_MIN_SIDE_BYTES`]. A side the arch really caches is far past that floor at any usable
/// context; only the placeholder ever meets it.
pub fn kv_side_bytes(fmt: DType, elems: usize) -> usize {
    kv_fmt_bytes(fmt, kv_side_elems(elems)).max(KV_MIN_SIDE_BYTES)
}

/// Layout half of the Q8_0 / block-quant KV gate — every layer's KV row must be whole 32-elem
/// blocks. Pure geometry: it says the format *fits* the rows, not that this model may use it (an
/// MLA session is held to f16 by [`mla_kv_fmt`]).
pub fn kv_row_align_ok(cfg: &Config) -> bool {
    (0..cfg.n_layer).all(|l| {
        let (k, v) = kv_row_elems(cfg, l);
        // A V4 compressed cache takes the raw cache's format, so its rows are held to it too; at
        // a one-token context each compressed cache is exactly one row.
        let comp_ok = dsv4_comp_bufs(cfg, l, 1, DType::F32)
            .iter()
            .filter(|b| !b.ring)
            .all(|b| b.elems.is_multiple_of(32));
        k.is_multiple_of(32) && v.is_multiple_of(32) && comp_ok
    })
}

/// Layout half of the TurboQuant KV gate: every layer's cache row is whole 128-element groups
/// (a WHT group is a 128-element slice of the row). A V4 compressed cache takes the raw cache's
/// format, so its rows are held to it too, the LID cache's indexer-wide row among them.
pub fn kv_turbo_align_ok(cfg: &Config) -> bool {
    (0..cfg.n_layer).all(|l| {
        let comp_ok = dsv4_comp_bufs(cfg, l, 1, DType::F32)
            .iter()
            .filter(|b| !b.ring)
            .all(|b| b.elems.is_multiple_of(128));
        cfg.layer_head_dim(l).is_multiple_of(128) && comp_ok
    })
}

/// The KV formats an MLA (deepseek2) session may actually run with on `backend`, given the pair
/// the dtype ladder resolved.
///
/// The GPU MLA kernels type the cache f16 UNCONDITIONALLY — `mla.comp`'s `kread2` is
/// `unpackHalf2x16`, Metal's `mla_f16kv_one` takes `device const half*` — so any other dtype is
/// REINTERPRETED rather than converted: silent wrong output, no error. (The CPU `Op::Mla` arm
/// dequantizes through its own closure and is dtype-correct, which is why a CPU-vs-GPU parity run
/// would show a correct oracle beside a wrong GPU and read as a kernel bug.)
///
/// So on every backend but `cpu`, a deepseek2 session is f16 on both sides. A format the USER named
/// is REFUSED rather than downgraded behind their back; a format nothing asked for (the ladder's
/// own default) is forced.
pub fn mla_kv_fmt(
    cfg: &Config,
    backend: &str,
    ec: &EngineConfig,
    k_fmt: DType,
    v_fmt: DType,
) -> AResult<(DType, DType)> {
    if !cfg.has_mla() || backend == "cpu" {
        return Ok((k_fmt, v_fmt));
    }
    let named = |dt: Option<DType>| matches!(dt, Some(dt) if dt != DType::F16);
    if named(ec.kv.type_k) || named(ec.kv.type_v) {
        return Err(anyhow!(
            "deepseek2 (MLA) KV cache is f16-only on the {backend} backend: its attention kernel \
             reads the compressed KV row as f16 and would reinterpret any other dtype. Requested \
             k={:?} (INFR_KV_TYPE_K), v={:?} (INFR_KV_TYPE_V) — unset them, ask for f16, or \
             run this model on the CPU backend, which dequantizes every KV dtype.",
            ec.kv.type_k,
            ec.kv.type_v
        ));
    }
    Ok((DType::F16, DType::F16))
}

/// Row capacity of layer `l`'s K/V cache at context `want_ctx`, for prefill chunk height
/// `ubatch`. With `ring` (SWA ring sizing on for this session — see [`kv_ring_wanted`] + the
/// backend's `Capabilities::kv_swa_ring`), a sliding-window layer allocates only
/// `min(want_ctx, round64(window + ubatch))` rows and the backends write/read position `p` at row
/// `p % rows` (WriteKv/Attention ring semantics).
///
/// Correctness bound: during one forward of `B <= ubatch` rows starting at position `p0`, the
/// oldest position any query's window reaches is `p0 + 1 - window` and the newest written is
/// `p0 + B - 1` — at most `window + B - 1 <= window + ubatch` distinct live positions, so a ring
/// of `window + ubatch` rows never recycles a row the sliding-window mask hasn't ALREADY excluded
/// (that mask discards everything older than `pos - window`); attention output is therefore
/// identical to the full-context cache. Global (non-SWA) layers keep full `want_ctx` rows.
///
/// A live slot passes the height its rings were sized with (`SeamKv::ubatch`); placement passes
/// [`ubatch_rows`] or the candidate height it is pricing.
///
/// `row_align` is the backend's `Backend::kv_row_align`: from the context length it names
/// (`KvRowAlign::from_ctx`) the capacity is rounded up to its multiple, so a backend whose
/// attention reads whole KV blocks finds every row it reads allocated; a shorter `want_ctx` keeps
/// the rows it asked for, rings included. The extra rows are capacity only (the session's context
/// stays `want_ctx`).
pub fn kv_rows_at(
    cfg: &Config,
    l: usize,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    row_align: KvRowAlign,
) -> usize {
    let rows = if ring && cfg.is_swa_layer(l) {
        want_ctx.min((cfg.swa_window + ubatch).next_multiple_of(64))
    } else {
        want_ctx
    };
    row_align.capacity(want_ctx, rows)
}

/// The rows the shortest sliding-window ring holds in a slot of `max_ctx` tokens whose prefill
/// chunk is `ubatch` rows, on a backend whose cache rows align to `row_align`
/// (`Backend::kv_row_align`), or `None` for a model with no window layer. A slot that has written
/// past that many positions has wrapped the ring and recycled its earliest rows.
pub fn window_ring_rows(
    cfg: &Config,
    max_ctx: usize,
    ubatch: usize,
    row_align: KvRowAlign,
) -> Option<usize> {
    (0..cfg.n_layer)
        .filter(|&l| cfg.is_swa_layer(l))
        .map(|l| kv_rows_at(cfg, l, max_ctx, true, ubatch, row_align))
        .min()
}

/// How the backend a session runs on sizes its KV cache: every layer's row capacity rounded up to
/// `rows` (`Backend::kv_row_align`, see [`kv_rows_at`]), and what the device commits for each
/// buffer, `commit` (`Backend::kv_alloc_cost`). The footprint estimates take both; the allocation
/// itself asks for the padded rows and leaves the rest to the allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAlign {
    pub(crate) rows: KvRowAlign,
    pub(crate) commit: KvAllocCost,
}

impl KvAlign {
    /// No rounding at all: the CPU backend's, and what a sizing decision without a backend prices.
    pub(crate) const NONE: Self = Self {
        rows: KvRowAlign::NONE,
        commit: KvAllocCost::IDENTITY,
    };

    /// How `be` sizes a KV cache.
    pub(crate) fn of(be: &(impl Backend + ?Sized)) -> Self {
        Self {
            rows: be.kv_row_align(),
            commit: be.kv_alloc_cost(),
        }
    }
}

/// Bytes of device memory one session slot's KV cache takes: every buffer of [`kv_slot_allocs`],
/// each priced at what the device commits for it (`align.commit`), so the figure every fit and
/// placement decision compares against a budget is the allocation itself and not a model of it.
/// `align` is the [`KvAlign`] of the backend the session will run on.
///
/// The recurrent-state snapshot is in it although a slot allocates that on first use: a context
/// sized to fill the device has to leave room for it. That is where this differs from the refuse
/// rung's floor ([`kv_floor_alloc_bytes`]), which lists only what the runner's init allocates.
///
/// On Vulkan every KV buffer has its own allocation, and `align.commit` is the driver's rounding
/// and per-allocation cost as the backend measured them off its own heap usage. Measured on the
/// integrated GPU only, where they match each buffer exactly; the device's free memory still drops
/// by a few KB a buffer more than that, unexplained and unpriced
/// (docs/backlog/kv-estimate-left.md), and a driver the probe cannot measure is priced by a guess.
pub fn kv_bytes_estimate_fmt(
    cfg: &Config,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> u64 {
    let committed = |bytes: usize| align.commit.committed(bytes as u64);
    kv_slot_allocs(cfg, want_ctx, ring, ubatch, align.rows, k_fmt, v_fmt)
        .map(|(a, b)| committed(a) + committed(b))
        .sum()
}

/// The `BufferUsage::KvCache` allocations the runner's cold init makes for one slot, in bytes, in
/// the `(bytes, bytes)` form the KV guard reads ([`refuse_unallocatable_kv`]), in the order the
/// cold init makes them:
///
/// - first `cfg.n_layer` entries, layer by layer: its two cache buffers
///   ([`kv_layer_alloc_bytes`]), which `SeamKv::fork` also allocates through;
/// - then a DeepSeek V4 compressed layer's block caches and rings ([`dsv4_comp_allocs`]), layer by
///   layer.
///
/// The cold init allocates its K/V pairs from the leading `cfg.n_layer` entries of this list.
pub fn kv_init_allocs(
    cfg: &Config,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    row_align: KvRowAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    (0..cfg.n_layer)
        .map(move |l| kv_layer_alloc_bytes(cfg, l, want_ctx, ring, ubatch, row_align, k_fmt, v_fmt))
        .chain((0..cfg.n_layer).flat_map(move |l| dsv4_comp_allocs(cfg, l, want_ctx, k_fmt)))
        .chain(q4_ple_state_bytes(cfg).map(|b| (b, 0)))
}

/// The bytes a slot's cold init (or `SeamKv::fork_sized`) allocates at `ctx` tokens: the sum of
/// [`kv_init_allocs`]. At the positions a slot has written in place of its context, the bytes it
/// has written: a ring fills as far as its own length, and a recurrent state or compressor ring
/// is written whole.
pub fn kv_init_bytes(
    cfg: &Config,
    ctx: usize,
    ring: bool,
    ubatch: usize,
    row_align: KvRowAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> u64 {
    kv_init_allocs(cfg, ctx, ring, ubatch, row_align, k_fmt, v_fmt)
        .map(|(k, v)| (k + v) as u64)
        .sum()
}

/// Extra device allocations owned by the MTP head when a dense qwen35 model ships an MTP layer:
/// its 1-layer f16 KV cache and (when on-device `Op::EmbedGather` is supported for its table) its
/// device embedding buffer (`build_embed_chain_buf`).
fn mtp_head_allocs(cfg: &Config, want_ctx: usize) -> impl Iterator<Item = (usize, usize)> {
    let has_mtp =
        cfg.qwen35 && cfg.n_layer_nextn > 0 && cfg.moe.is_none() && cfg.hadamard.is_none();
    let kv = has_mtp.then(|| {
        let bytes = want_ctx.saturating_mul(cfg.n_kv * cfg.head_dim * 2);
        (bytes, bytes)
    });
    let embed =
        (has_mtp && cfg.mtp_embed_chain_bytes > 0).then_some((cfg.mtp_embed_chain_bytes, 0));
    kv.into_iter().chain(embed)
}

/// Every `BufferUsage::KvCache` allocation one session slot can make, in the form
/// [`kv_init_allocs`] gives: those, then the snapshot of each recurrent layer's state
/// ([`kv_recurrent_alloc_bytes`]), which `snapshot_delta` allocates on first use, plus any
/// MTP head KV and device embedding buffer (`build_embed_chain_buf`).
pub fn kv_slot_allocs(
    cfg: &Config,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    row_align: KvRowAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    kv_init_allocs(cfg, want_ctx, ring, ubatch, row_align, k_fmt, v_fmt)
        .chain((0..cfg.n_layer).filter_map(|l| kv_recurrent_alloc_bytes(cfg, l)))
        .chain(q4_ple_state_bytes(cfg).map(|b| (b, 0)))
        .chain(mtp_head_allocs(cfg, want_ctx))
}

/// Config/env-level gate for SWA ring KV sizing, shared by the runner's allocation and the
/// KV-footprint ESTIMATES (ctx clamp, dense/MoE placement) so they price the same allocation the
/// runner will make. The runner additionally requires the backend capability
/// (`Capabilities::kv_swa_ring`) and the FINAL per-side KV formats; this checks the env-requested
/// formats (a format the runner gates back to f16 stays ring-capable, so the estimate is only
/// ever conservative). Gated OFF for:
///   - non-SWA models (no window — nothing to ring);
///   - DiffusionGemma (its canvas denoise attends a fixed bidirectional `[lo, kv_len)` range that
///     is NOT a per-query sliding window, so the ring's mask-already-excludes-it argument doesn't
///     hold there);
///   - non-f16/q8 KV formats (the low-bit block quants / bf16 / f32 / turbo read the cache
///     through a dequant-the-prefix prepass sized in positions, and their static-only writes
///     never learned the ring split — they keep full-context caches, documented scope gate);
///   - `kv.ring = false` (`INFR_KV_RING=0`, A/B and escape hatch).
pub fn kv_ring_wanted(cfg: &Config, ec: &EngineConfig) -> bool {
    // Not-supplied = the f16 default = ring-capable; otherwise the requested format must PARSE to
    // f16 or q8 (a name the runner would not recognize either is not ring-capable — the
    // `specified && dtype.is_none()` case). The dtype comes from the ONE shared
    // spelling table (`budget::parse_kv_dtype`, applied in the config's env layer), so adding an
    // alias cannot make this gate and the runner disagree.
    let fmt_ok = |specified: bool, dt: Option<DType>| {
        !specified || matches!(dt, Some(DType::F16 | DType::Q8_0))
    };
    cfg.swa_window > 0
        && !cfg.diffusion_gemma
        && !cfg.non_causal
        && ec.kv.ring
        && fmt_ok(ec.kv.type_k_specified, ec.kv.type_k)
        && (kv_v_follows_k(cfg) || fmt_ok(ec.kv.type_v_specified, ec.kv.type_v))
}

/// Whether a session with these settings and formats rings its window layers' caches, on a
/// backend that can (`Capabilities::kv_swa_ring`): [`kv_ring_wanted`], with f16 or q8 caches on
/// both sides.
pub fn kv_ring_for(cfg: &Config, ec: &EngineConfig, k_fmt: DType, v_fmt: DType) -> bool {
    let fmt_ok = |dt| matches!(dt, DType::F16 | DType::Q8_0);
    kv_ring_wanted(cfg, ec) && fmt_ok(k_fmt) && fmt_ok(v_fmt)
}

/// Will the KV cache a placement/fit decision is pricing actually RING (SWA rows capped at
/// `window + chunk`)? The config/env gate AND f16/q8 on BOTH sides — the same pair of conditions
/// the runner applies. A low-bit side keeps full-context caches, so pricing it as a ring would
/// hand out a context the allocation cannot honor.
pub fn placement_ring(cfg: &Config, ec: &EngineConfig, k_fmt: DType, v_fmt: DType) -> bool {
    kv_ring_wanted(cfg, ec)
        && matches!(k_fmt, DType::F16 | DType::Q8_0)
        && matches!(kv_v_fmt(cfg, k_fmt, v_fmt), DType::F16 | DType::Q8_0)
}

/// The smallest context a session is worth opening with. A window below this is useless for any
/// real prompt, so it is the line between "clamp the default context" and "this model cannot be
/// served on this device at all" (`SeamModel::clamp_default_ctx`'s refuse rung), and the floor
/// every derived per-slot / fractional window is held to.
pub const MIN_SESSION_CTX: usize = 1024;

/// Hard ceiling on `kv_fit_ctx_for`'s search. Reached only by a model whose KV bytes AND
/// activation reserve both PLATEAU with context — every attention layer sliding-window (so the
/// ring caps its rows) and head_dim 128 with no score tile. There the fit is bounded by nothing
/// physical, and a number is still needed; 4 Mi tokens is past any trained window in existence.
const CTX_FIT_SEARCH_MAX_TOKENS: usize = 1 << 22;

/// The EXACT largest context whose KV cache + activation reserve fit `available` bytes alongside
/// `weights` — the arithmetic half of [`SeamModel::kv_fit_ctx`], split out so it is testable
/// without a GPU (`kv_fit_*` in `seam_helper_tests`). `weights` is everything the device holds
/// beside the cache and the reserve: `SeamModel::preload_held` passes the weights as the arena
/// commits them, the upload staging past the reserve ([`staging_past_reserve`]) and the snapshot's
/// post-KV reserve (`VramInfo::post_kv_reserve`, `memory.post_kv_reserve_mib`).
///
/// Two things make it exact:
///
///  - **KV bytes are the real allocation**, not a bytes-per-token rate divided into a budget:
///    [`kv_bytes_estimate_fmt`] prices each layer's K and V buffers through the same
///    `kv_fmt_bytes` sizer the runner hands `Backend::alloc`, including the SWA ring's row cap
///    and each side's own dtype, so the block-quant rounding and the ring split are computed, not
///    approximated.
///  - **The reserve is priced at the chunk height placement will ACTUALLY settle on.** A context
///    is accepted when it fits at ANY height in [`ubatch_candidates`], because the dense
///    placement sweep walks that same ladder and will shrink the prefill chunk to keep the
///    session resident. Pricing only the default 1024-row chunk would clamp or refuse a context
///    that a shorter chunk would hold.
///
/// Returns the RAW fit, which may be below [`MIN_SESSION_CTX`] (or `0`) — that is the signal the
/// refuse rung reads. `None` for a pure recurrent-state arch: no per-token KV to size.
///
/// An MoE model whose experts stay resident is priced here, against the ladder placement's
/// residency sweep ([`moe_resident_rung`]) walks. One whose banks page is priced by
/// [`paged_fit_ctx`] instead, at the session's chunk alone: the paged placement never sweeps the
/// ladder, so pricing every rung here would admit a context the pager's grant cannot host.
#[cfg(not(target_os = "macos"))]
pub fn kv_fit_ctx_for(
    cfg: &Config,
    ec: &EngineConfig,
    weights: u64,
    vram: &infr_vulkan::VramInfo,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Option<usize> {
    // The ALLOCATOR's ceiling, derived by the same function the placement sweeps use, so the two
    // decide against one budget (see the `budgets_agree_with_the_allocator_ceiling` drift test).
    kv_fit_ctx_in_budget(
        cfg,
        ec,
        vram.alloc_room().saturating_sub(weights),
        &ubatch_candidates(ec),
        align,
        k_fmt,
        v_fmt,
    )
}

/// The prefill-chunk rungs a default-context fit prices for a model whose expert banks PAGE:
/// exactly one — the session's chunk ([`ubatch_rows`]). The paged branch of the placement
/// ([`moe_expert_budget`] at [`moe_kv_and_act_at`]) prices that chunk and never walks the ladder:
/// it pins a shorter rung only when that rung makes the experts RESIDENT, which the fit's refusal
/// has ruled out. So a context admitted at a shorter rung would be one the pager's grant cannot
/// host, and the fit admits it only where placement prices it.
#[cfg(not(target_os = "macos"))]
pub fn paged_fit_candidates(ec: &EngineConfig) -> Vec<usize> {
    vec![ubatch_rows(ec)]
}

/// The default-context fit for a model whose expert banks page: the device holds `held` — the
/// resident half at its arena floor, the pager's arena floor and upload ring, the upload staging
/// past the reserve and the re-clamp's reserve (`paged_load_held`) — and the pager's grant is
/// priced at the session's chunk ([`paged_fit_candidates`]), so the context this admits is one the
/// grant hosts.
#[cfg(not(target_os = "macos"))]
pub fn paged_fit_ctx(
    cfg: &Config,
    ec: &EngineConfig,
    held: u64,
    vram: &infr_vulkan::VramInfo,
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Option<usize> {
    kv_fit_ctx_in_budget(
        cfg,
        ec,
        vram.alloc_room().saturating_sub(held),
        &paged_fit_candidates(ec),
        align,
        k_fmt,
        v_fmt,
    )
}

/// The largest context at which `fits` holds, by double-then-bisect: the caller's terms are
/// monotone in the context, so doubling finds a bound and bisecting the boundary. Reaching
/// [`CTX_FIT_SEARCH_MAX_TOKENS`] means the terms plateaued, and the cap is the answer.
pub(super) fn largest_fitting_ctx(fits: impl Fn(usize) -> bool) -> usize {
    if !fits(0) {
        return 0;
    }
    let (mut lo, mut hi) = (0usize, 1usize);
    while hi < CTX_FIT_SEARCH_MAX_TOKENS && fits(hi) {
        lo = hi;
        hi = (hi * 2).min(CTX_FIT_SEARCH_MAX_TOKENS);
    }
    if fits(hi) {
        return hi; // plateaued: the cap IS the answer.
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The search half of `kv_fit_ctx_for`, against a budget that is ALREADY net of the weights:
/// the largest context whose KV cache plus its activation reserve fit `budget` bytes.
///
/// Split out because the two callers know the weight bytes with very different confidence. Before
/// the load, `kv_fit_ctx_for` can only subtract an ESTIMATE of them (`SeamModel::preload_held`:
/// the arena's commitment at the least ([`weight_arena_floor`]) plus the pre-load allowance for
/// first-fit tails and driver memory ([`with_preload_weight_overhead`]), the upload staging past
/// the reserve ([`staging_past_reserve`]) and the snapshot's `post_kv_reserve`). After the load,
/// the runner asks the device what is left (`DeviceMemory::alloc_room`) and passes that here — a
/// budget with the real tails and the driver's own memory already netted out, because they have
/// been allocated, and the upload staging already freed. Same arithmetic either way; only the
/// confidence in the input differs.
///
/// [`kv_fit_ctx_in_budget_for`] for a non-streamed session (`streamed = false`), where the
/// layer-major residual stream is priced only when `paging.layer_major = true`.
#[cfg(any(test, not(target_os = "macos")))]
pub fn kv_fit_ctx_in_budget(
    cfg: &Config,
    ec: &EngineConfig,
    budget: u64,
    cands: &[usize],
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Option<usize> {
    kv_fit_ctx_in_budget_for(cfg, ec, budget, cands, align, k_fmt, v_fmt, false)
}

/// [`kv_fit_ctx_in_budget`] parameterized by whether the session streams its dense weights
/// (`streamed`, `Backend::dense_paged`): a streamed session charges [`stream_layer_major_bytes`]
/// (on unless `paging.layer_major = false`), while a resident session charges only
/// [`forced_layer_major_bytes`] (`paging.layer_major = true`).
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
pub fn kv_fit_ctx_in_budget_for(
    cfg: &Config,
    ec: &EngineConfig,
    budget: u64,
    cands: &[usize],
    align: KvAlign,
    k_fmt: DType,
    v_fmt: DType,
    streamed: bool,
) -> Option<usize> {
    if (0..cfg.n_layer).all(|l| kv_row_elems(cfg, l) == (0, 0)) {
        return None;
    }
    // Same gate the runner applies (`generate_dense_backend`'s `kv_ring`) — see `placement_ring`.
    let ring = placement_ring(cfg, ec, k_fmt, v_fmt);
    let fits = |ctx: usize| -> bool {
        cands.iter().any(|&ubatch| {
            let kv = kv_bytes_estimate_fmt(cfg, ctx, ring, ubatch, align, k_fmt, v_fmt);
            let reserve = dense_act_reserve_with_kv(cfg, ctx, ubatch, ring, k_fmt, v_fmt)
                .saturating_add(session_layer_major_bytes(cfg, ec, ctx, ubatch, streamed));
            kv.saturating_add(reserve) <= budget
        })
    };
    // Monotone in ctx (both terms grow with it), so double-then-bisect finds the exact boundary.
    Some(largest_fitting_ctx(fits))
}

/// The (K, V) cache formats a session on `backend` allocates for `ec`'s KV settings, short of the
/// MLA rule [`kv_session_fmts`] adds. The runner's choice and every footprint estimate
/// ([`kv_fit_fmts`], [`cpu_kv_bytes`](super::host_tier::cpu_kv_bytes)) go through this one ladder,
/// so a format the runner gates out is priced as the format it falls back to rather than as the one
/// that was asked for.
///
/// Each side takes its requested format when `backend` reads it and the model's rows fit it:
/// - turbo2/3/4 need whole 128-element WHT groups in every cache row ([`kv_turbo_align_ok`]);
/// - q8_0 and the low-bit block quants need 32-element blocks ([`kv_row_align_ok`]);
/// - f32/bf16 need only a backend that reads them (Vulkan converts both to an f16 scratch for its
///   f16 attention, so there an f32 cache yields the f16 cache's numerics).
///
/// Every one of those runs on cpu, vulkan (single-device and multi-GPU `vulkan-*` wrappers:
/// `vulkan-pipeline`, `vulkan-tensor-parallel`, `vulkan-expert-parallel`) and metal only. A side
/// left unset, named with a word nothing parses, or gated out falls to f16: the KV precision is
/// never lowered on its own. The `*_specified` flags play no part here: an unparsed name allocates
/// f16.
///
/// deepseek4's V side follows K ([`kv_v_fmt`]). Metal's q8 and f32 attention reads BOTH sides as
/// one dtype, so there a mixed pair with either on one side is coupled to f16; the prepass formats
/// expand each side to its own f16 scratch and compose freely.
pub fn kv_ladder_fmts(cfg: &Config, ec: &EngineConfig, backend: &str) -> (DType, DType) {
    // Multi-device Vulkan wrappers are named `vulkan-<scheme>` (see `seam::exl3`).
    let backend_ok =
        matches!(backend, "cpu" | "vulkan" | "metal") || backend.starts_with("vulkan-");
    let align_ok = kv_row_align_ok(cfg);
    let blk_ok = backend_ok && align_ok;
    let turbo_ok = backend_ok && kv_turbo_align_ok(cfg);
    let default_dt = if cfg.is_embedding_only() && backend == "cpu" {
        DType::F32
    } else {
        DType::F16
    };
    let side = |want: Option<DType>| match want {
        Some(dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4)) if turbo_ok => dt,
        Some(
            dt @ (DType::Q8_0
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::Iq4Nl),
        ) if blk_ok => dt,
        Some(dt @ (DType::Bf16 | DType::F32)) if backend_ok => dt,
        Some(DType::F16) => DType::F16,
        _ => default_dt,
    };
    let k = side(ec.kv.type_k);
    let v = kv_v_fmt(cfg, k, side(ec.kv.type_v));
    let native_read = |dt| matches!(dt, DType::Q8_0 | DType::F32);
    if backend == "metal" && k != v && (native_read(k) || native_read(v)) {
        return (DType::F16, DType::F16);
    }
    (k, v)
}

/// The (K, V) cache formats the runner allocates for a session on `backend`: [`kv_ladder_fmts`],
/// then the MLA rule ([`mla_kv_fmt`]), which forces f16 on a GPU deepseek2 session and refuses a
/// non-f16 format the user named there rather than downgrading it.
pub fn kv_session_fmts(cfg: &Config, ec: &EngineConfig, backend: &str) -> AResult<(DType, DType)> {
    let (k, v) = kv_ladder_fmts(cfg, ec, backend);
    mla_kv_fmt(cfg, backend, ec, k, v)
}

/// The per-side KV dtypes a Vulkan fit/footprint estimate prices: [`kv_session_fmts`] on `vulkan`,
/// so every session the runner opens is priced at the formats it opens with.
///
/// A request the runner refuses (a non-f16 format named for a GPU deepseek2 session) opens no
/// session and allocates nothing; the runner reports that refusal itself, before any cache is
/// allocated, so until then the estimate prices the ladder's pair.
pub fn kv_fit_fmts(cfg: &Config, ec: &EngineConfig) -> (DType, DType) {
    let ladder = kv_ladder_fmts(cfg, ec, "vulkan");
    kv_session_fmts(cfg, ec, "vulkan").unwrap_or(ladder)
}

/// The KV bytes the MoE expert-placement budget holds back: [`kv_bytes_estimate_fmt`] at the pair
/// the runner will allocate ([`kv_fit_fmts`]), in the backend's own rounding. Over-reserving pages
/// experts for room the cache never takes; under-reserving spends the difference and lands in the
/// alloc-time VRAM guard mid-load, which is a backstop against over-commit, not a placement
/// decision.
#[cfg(any(test, not(target_os = "macos")))]
pub fn moe_kv_estimate(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    align: KvAlign,
) -> u64 {
    let (k, v) = kv_fit_fmts(cfg, ec);
    kv_bytes_estimate_fmt(cfg, want_ctx, ring, ubatch, align, k, v)
}

/// f32 element count of `qwen4exp`'s PLE dilated depthwise causal conv1d recurrent state
/// (`[(conv_kernel - 1) * ngram_size, hc_mult * n_embd]`), or `None` when PLE is absent.
pub fn q4_ple_state_elems(cfg: &Config) -> Option<usize> {
    let ple = cfg.qwen4_ple.as_ref()?;
    let hist = ple.conv_kernel.saturating_sub(1) * ple.ngram_size;
    Some(hist * cfg.hc_mult * cfg.n_embd)
}

/// Byte size of [`q4_ple_state_elems`] (`BufferUsage::KvCache`, f32).
pub fn q4_ple_state_bytes(cfg: &Config) -> Option<usize> {
    q4_ple_state_elems(cfg).map(|elems| elems * std::mem::size_of::<f32>())
}

/// Bytes a recurrent layer's two state buffers allocate (`Config::recurrent_state_elems`, f32
/// whatever the session's KV formats), or `None` for a layer that caches K/V per token. The slot's
/// live state ([`kv_layer_alloc_bytes`]) and the one snapshot of it a slot can hold
/// (`SeamKv::mtp_delta_ckpt`, shared by MTP rollback and the decode loop's prefill-boundary
/// snapshot) are each this size.
pub fn kv_recurrent_alloc_bytes(cfg: &Config, l: usize) -> Option<(usize, usize)> {
    let f32_bytes = |elems: usize| elems * std::mem::size_of::<f32>();
    cfg.recurrent_state_elems(l)
        .map(|(k_elems, v_elems)| (f32_bytes(k_elems), f32_bytes(v_elems)))
}

/// Bytes layer `l`'s two cache buffers ALLOCATE at `want_ctx` and prefill chunk `ubatch` —
/// `(K side, V side)`, exactly what the runner's cold init and `SeamKv::fork` hand `Backend::alloc`
/// with `BufferUsage::KvCache`, and the per-layer term of every estimate ([`kv_slot_allocs`]).
/// A recurrent layer (qwen35 DeltaNet, LFM short convolution) holds its fixed-size f32 state there
/// instead ([`Config::recurrent_state_elems`], not `want_ctx`-scaled); an attention layer holds
/// `kv_rows_at` rows of its own per-side width.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent term of the memory budget"
)]
pub fn kv_layer_alloc_bytes(
    cfg: &Config,
    l: usize,
    want_ctx: usize,
    ring: bool,
    ubatch: usize,
    row_align: KvRowAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> (usize, usize) {
    if let Some(state) = kv_recurrent_alloc_bytes(cfg, l) {
        return state;
    }
    // Per-token row widths, MLA included: DeepSeek2 caches ONE compressed row
    // (kv_lora_rank + qk_rope_dim) per token and has no V side, so `v_row` is 0 and `kv_side_bytes`
    // allocates the placeholder buffer the backends still bind. deepseek32 puts its
    // lightning-indexer cache on that otherwise-unused V side, so `v_row` there is
    // `indexer_head_size` and is reserved like any other side.
    let (k_row, v_row) = kv_row_elems(cfg, l);
    // SWA ring: window layers hold only `window + ubatch` rows (the ring recycles rows the window
    // mask already excludes — `kv_rows_at` has the argument).
    let rows = kv_rows_at(cfg, l, want_ctx, ring, ubatch, row_align);
    // The indexer cache MUST hold the whole context: `Op::LightningIndexer` masks causally only, so
    // position 0 stays eligible for every query row and a ring that had wrapped would have
    // overwritten it — every backend refuses `cap_rows < kv_len` rather than score a row holding
    // some other position. V3.2 declares no sliding window, so `kv_rows_at` already returns
    // `want_ctx` here; this is what keeps that true if the ring gate ever widens, checked where the
    // buffer is actually sized.
    assert!(
        !(cfg.has_full_indexer(l) || cfg.is_msa_layer(l)) || rows >= want_ctx,
        "layer {l}: the lightning indexer's KV cache was sized at {rows} rows for a \
         {want_ctx}-token context — it must not ring, because the indexer's causal-only mask keeps \
         position 0 eligible for every query"
    );
    (
        kv_side_bytes(k_fmt, rows * k_row),
        kv_side_bytes(v_fmt, rows * v_row),
    )
}

/// The smallest KV cache `n_slots` sessions of `want_ctx` tokens can still end up allocating,
/// priced BEFORE the runner settles the details: [`kv_init_allocs`] with each side at the cheapest
/// of the format the fit math expects, f16 and q8_0 (the runner falls back to one of those when it
/// gates a format out), the SWA ring wherever ringing is possible at all, and the shortest prefill
/// chunk placement may lower to. Each of those choices can only shrink the figure, so
/// [`refuse_unallocatable_kv`] reading it stays provable before a single weight is loaded.
///
/// It lists what the runner's init must allocate and nothing more, which is where it differs from
/// the estimate a context is fitted with ([`kv_bytes_estimate_fmt`]): the recurrent-state snapshot
/// is left out. A slot allocates that on first use, a decode loop that is refused it carries on
/// without it, and a slot that never snapshots never allocates it, so counting it here could
/// refuse a run that would have worked. Nor is the allocator's byte rounding here: the guard
/// checks a request's memory requirements, which are never below the request.
#[cfg(any(test, not(target_os = "macos")))]
pub fn kv_floor_alloc_bytes(
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    n_slots: usize,
    row_align: KvRowAlign,
    k_fmt: DType,
    v_fmt: DType,
) -> Vec<(usize, usize)> {
    let cheapest = |dt: DType| {
        [dt, DType::F16, DType::Q8_0]
            .into_iter()
            .min_by_key(|&d| kv_side_bytes(d, 1 << 20))
            .expect("the candidate list is not empty")
    };
    let (k_fmt, v_fmt) = (cheapest(k_fmt), cheapest(v_fmt));
    let ring = kv_ring_wanted(cfg, ec);
    let ubatch = ubatch_candidates(ec)
        .into_iter()
        .min()
        .expect("ubatch_candidates is never empty");
    let one: Vec<(usize, usize)> =
        kv_init_allocs(cfg, want_ctx, ring, ubatch, row_align, k_fmt, v_fmt).collect();
    std::iter::repeat_n(one, n_slots.max(1)).flatten().collect()
}

/// Layer `l`'s [`dsv4_comp_bufs`] as allocation entries in the `(bytes, bytes)` form the KV guard
/// reads ([`refuse_unallocatable_kv`]): one `(bytes, 0)` per buffer, since each is its own
/// allocation.
pub fn dsv4_comp_allocs(
    cfg: &Config,
    l: usize,
    want_ctx: usize,
    k_fmt: DType,
) -> impl Iterator<Item = (usize, usize)> {
    dsv4_comp_bufs(cfg, l, want_ctx, k_fmt)
        .into_iter()
        .map(|b| (b.bytes(), 0))
}

/// The KV allocations of `sizes` the Vulkan VRAM guard will check, summed — `None` when nothing can
/// be proven: no budget to compare against, or a configuration where the guard is not the last word
/// (`spill`, `DeviceMemory::kv_spill_armed`: `INFR_KV_OVERFLOW` places what does not fit in system
/// RAM; `INFR_VRAM_GUARD=0` turns the guard off).
///
/// A LOWER bound on what the guard will see, never an over-estimate: a sub-MiB request is skipped
/// even though its aligned size may reach the guard, and the guard checks `requirements.size`,
/// which is never below the request.
fn kv_guarded_bytes(
    sizes: &[(usize, usize)],
    room: Option<u64>,
    ec: &EngineConfig,
    spill: bool,
) -> Option<u64> {
    if room.is_none() || spill || !ec.kernels.vulkan.vram_guard {
        return None;
    }
    let total = sizes
        .iter()
        .flat_map(|&(k, v)| [k as u64, v as u64])
        .filter(|&b| b >= infr_core::budget::VRAM_GUARD_MIN_ALLOC)
        .sum();
    Some(total)
}

/// Refuse rung for a context no rung can save: `Err` when the KV cache buffers `sizes` ALONE
/// cannot be allocated in `room`, the device's allocation ceiling. Two callers: the
/// explicit-`--ctx` path before any weight loads (pricing [`kv_floor_alloc_bytes`] against the
/// whole device), and the runner between the weight upload and the KV allocation (pricing the exact
/// buffers against what the device reports is left). `fit` supplies the window to suggest instead,
/// when one is known. `spill` is whether the cache can spill (`DeviceMemory::kv_spill_armed`),
/// which refuses nothing.
///
/// **Which room a check reads, and where it counts reclaimable bytes** (the one statement of the
/// rule `DeviceMemory::reclaimable` points to):
/// - Before the load, every refusal reads the bare `VramInfo::alloc_room`: this function's
///   pre-load call, the streaming floor and `refuse_spill_short_of_room`. A fresh backend's
///   reclaimable bytes are only a leftover block, the bare room is the conservative side, and one
///   room for every pre-load refusal keeps two of them from disagreeing at an edge.
/// - Before the load, a split price reads the room plus what the backend gives back first
///   (`VramInfo::held`): `preload_spill_split` and dense placement's resident spill rung. Nothing
///   is released there: a fresh backend holds only a leftover block.
/// - After the load, a split price reads [`placement_room`]: the backend gives back what it holds
///   (`DeviceMemory::release_reclaimable`) where the cache can spill, and the room read after it,
///   with what is still reclaimable, is the one the `kv.overflow` placement decides on. That is the
///   re-clamp's split (its spill rung), the forks' check and the runner's cold init, which the
///   price a placement is checked against comes from. The estimate is not what a release returns,
///   so a price read before the release would fall short of the placement's room.
/// - After the load, the runner's call here reads [`room_with_reclaimable`]: by then held memory
///   is real, and the guard gives it back and retries before it refuses a KV buffer, so a refusal
///   at the bare room would refuse a run the guard admits. The re-clamp's
///   `refuse_spill_short_of_reserve` (in `reclamp_ctx_with_host`) reads the bare live room: it
///   checks that the spill reserve is free, as its pre-load twin `refuse_spill_short_of_room`
///   does, and stands in for no guard admission.
/// - A difference of two room readings takes reclaimable bytes on both readings or on neither.
///
/// Provable, so it can never refuse a run that would have worked: it counts only the buffers the
/// guard checks ([`kv_guarded_bytes`]), against the room its caller passes, with no weights and no
/// activation reserve. If they sum past `room`, the first buffer that crosses it is refused, and
/// the room only shrinks as the earlier ones land. Without this an oversized explicit window failed
/// on a misleading streaming-floor error or on one layer's buffer with the guard's generic message.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent input of the refusal and its message"
)]
pub fn refuse_unallocatable_kv(
    ec: &EngineConfig,
    spill: bool,
    sizes: &[(usize, usize)],
    room: Option<u64>,
    want_ctx: usize,
    k_fmt: DType,
    v_fmt: DType,
    room_is: &str,
    fit: impl FnOnce() -> Option<usize>,
) -> AResult<()> {
    let Some(need) = kv_guarded_bytes(sizes, room, ec, spill) else {
        return Ok(());
    };
    let room = room.expect("kv_guarded_bytes is None without a room");
    if need <= room {
        return Ok(());
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    Err(anyhow!(
        "context {want_ctx} cannot be served on this device: its KV cache alone needs at least \
         {:.2} GiB (requested {k_fmt:?}/{v_fmt:?}), and only {:.2} GiB can be allocated {room_is}.\n  \
         Try a smaller window (--ctx N / INFR_CTX=N{}), an explicit q8_0 cache \
         (INFR_KV_TYPE_K=q8_0 INFR_KV_TYPE_V=q8_0), the CPU backend (INFR_DEV=cpu), or a smaller \
         quant of the model. The cache could not be spilled to system RAM here: kv.overflow \
         (INFR_KV_OVERFLOW) is on by default, so it was turned off, or this device cannot spill \
         (unified memory, or no VK_EXT_memory_budget).",
        gib(need),
        gib(room),
        match fit() {
            Some(f) if f > 0 => format!("; about {f} tokens fit here"),
            _ => String::new(),
        },
    ))
}
