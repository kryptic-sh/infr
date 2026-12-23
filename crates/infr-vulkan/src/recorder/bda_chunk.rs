//! The u32 addressing caps of the resident-BDA weights: when a dense weight breaches one, how its
//! output rows are split into chunks, and the chunked GEMV dispatch.

use super::*;

/// The u32 addressing-unit caps a single dense weight (or one output-row chunk of it) must stay
/// under: `< 2^32` ELEMENTS (in-kernel element/word indices are u32 — see native_weight_addr.glsl)
/// AND `< 2^32` BYTES (the `wi << 2` word→byte offset inside `arena_word` is also u32). Chunked
/// dispatch (see [`Recorder::dispatch_gemv_chunked`]) splits an over-cap dense output projection
/// (lm_head / embed) into output-row ranges each strictly under BOTH — the DISPATCH-level answer to
/// a `>= 2^32`-element tensor that does NOT widen any in-kernel index (widening per-element indices
/// to u64 was measured at a 2.4x RDNA3 regression — see the resident-BDA campaign). Both default to
/// `2^32`; `INFR_BDA_CHUNK_ELEMS` / `INFR_BDA_CHUNK_BYTES` (`kernels.vulkan.bda_chunk_{elems,bytes}`)
/// lower them to FORCE a normal model's lm_head/embed to split so the always-1-chunk path can be
/// proven bitwise-identical to the split one on real hardware.
///
/// This pair used to be two `AtomicU64` cells seeded from the environment on first read
/// (`cap_from_env`) — a memo, and therefore unsettable from a test. The caps are now
/// resolved ONCE per `Recorder` at construction (`Recorder::bda_chunk_elem_cap` /
/// `bda_chunk_byte_cap` fields, hoisted from the backend's `Config`) and passed down, so nothing
/// reads the environment and nothing latches process-wide.
pub(super) const BDA_CHUNK_UNIT_MAX: u64 = 1 << 32;

/// Whether [`Recorder::embed_gather`] must fold each row into the table's 64-bit base instead of
/// addressing the table by a u32 element offset: when the table's ELEMENT count reaches
/// `elem_cap` (the `ids*ne` element base wraps) or its BYTE size reaches `byte_cap` (the byte and
/// word offsets the decode computes from that element base, e.g. `wi << 2` in `arena_word`, wrap
/// first for any format of more than a byte per element: f16/bf16 at half the element cap, Q8_0
/// a little sooner than the element cap). Driving this off the caps — not
/// a hardcoded 2^32 — lets `INFR_BDA_CHUNK_ELEMS` / `INFR_BDA_CHUNK_BYTES` force the fold path on a
/// normal model, so the forced-chunking proof exercises BOTH the lm_head GEMV split and this embed
/// fold in one run.
pub(super) fn embed_gather_folds(
    vocab: usize,
    ne: usize,
    row_stride: usize,
    caps: (u64, u64),
) -> bool {
    let (elem_cap, byte_cap) = caps;
    (vocab as u64) * (ne as u64) >= elem_cap || (vocab as u64) * (row_stride as u64) >= byte_cap
}

/// `(elem_cap, byte_cap)` from a backend's Vulkan config. `None` (unset) = the real u32 cap.
/// Values below `MIN_BDA_CHUNK_SIZE` (`0` and `1`) are refused at config load from every source,
/// and [`check_bda_chunk_cap`] refuses a cap too small to split any breaching dense weight at
/// model load. A weight that reaches a cap is split into output-row chunks in the dense GEMV; the
/// embedding gather folds rows into the 64-bit base instead (`embed_gather_folds`).
pub fn bda_chunk_caps(vk: &infr_core::config::VulkanCfg) -> (u64, u64) {
    (
        vk.bda_chunk_elems.unwrap_or(BDA_CHUNK_UNIT_MAX),
        vk.bda_chunk_bytes.unwrap_or(BDA_CHUNK_UNIT_MAX),
    )
}

// In-process cap override for the chunked-vs-unchunked GPU parity test (recorder `mod tests`).
// Scoped to the calling thread (recording is synchronous on the test thread), so it is race-free
// under parallel test execution and cannot be seen by any other test. NOT the environment and NOT
// a config layer: the test drives ONE backend and has to flip the caps between two recordings on
// it, which a per-backend `Config` cannot express. Compiled only under `cfg(test)`.
#[cfg(test)]
thread_local! {
    static TEST_BDA_CHUNK_SIZES: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn test_chunk_cap_override() -> Option<(u64, u64)> {
    TEST_BDA_CHUNK_SIZES.with(|c| c.get())
}

#[cfg(test)]
pub(super) fn with_bda_chunk_caps<R>(elem_cap: u64, byte_cap: u64, f: impl FnOnce() -> R) -> R {
    let prev = TEST_BDA_CHUNK_SIZES.with(|c| c.replace(Some((elem_cap, byte_cap))));
    let r = f();
    TEST_BDA_CHUNK_SIZES.with(|c| c.set(prev));
    r
}

/// Whether a `[out_f, in_f]` dense weight read at within-tensor element offset `w_base` breaches
/// either u32 addressing cap and therefore needs chunked dispatch. Cheap (two multiplies and two
/// comparisons against already-resolved caps, no allocation, no env lookup) so it sits on the decode
/// hot path in front of the LITERAL original single dispatch — the always-on chunk loop runs exactly
/// one iteration (this returns `false`) for every current model.
pub(super) fn bda_gemv_needs_chunk(
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    w_base: usize,
    caps: (u64, u64),
) -> bool {
    let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
    let whole_elems = w_base as u64 + (out_f as u64) * (in_f as u64);
    // Row bytes are exact only when a row and slice offset are whole numbers of blocks (always
    // true for a real weight); if somehow not, fall back to the element cap alone rather than
    // mis-estimate bytes.
    let whole_bytes = if in_f.is_multiple_of(block_elems) && w_base.is_multiple_of(block_elems) {
        ((w_base / block_elems) as u64 + (out_f as u64) * ((in_f / block_elems) as u64))
            * (block_bytes as u64)
    } else {
        0
    };
    whole_elems >= caps.0 || whole_bytes >= caps.1
}

/// Load-time guard for the BDA chunk caps (`kernels.vulkan.bda_chunk_elems` and
/// `kernels.vulkan.bda_chunk_bytes`). For a `[out_f, in_f]` dense weight, if it breaches either
/// active cap, checks that both caps can split the weight along `out_f` into at least one
/// `BDA_CHUNK_ROW_ALIGN`-aligned group of rows — returning an `Err` naming the config key and
/// the minimum required value instead of panicking later when the GEMV is recorded.
pub fn check_bda_chunk_cap(
    name: &str,
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    vk: &infr_core::config::VulkanCfg,
) -> std::result::Result<(), String> {
    let (elem_cap, byte_cap) = bda_chunk_caps(vk);
    if !bda_gemv_needs_chunk(dtype, in_f, out_f, 0, (elem_cap, byte_cap)) {
        return Ok(());
    }
    let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
    if !in_f.is_multiple_of(block_elems) {
        return Err(format!(
            "weight tensor {name}: in_f {in_f} is not a whole number of {dtype:?} blocks \
             ({block_elems}), so it cannot be split under the BDA addressing caps"
        ));
    }
    let row_elems = in_f as u64;
    let row_bytes = ((in_f / block_elems) * block_bytes) as u64;
    let min_elem_cap = (BDA_CHUNK_ROW_ALIGN as u64)
        .saturating_mul(row_elems)
        .saturating_add(1);
    let min_byte_cap = (BDA_CHUNK_ROW_ALIGN as u64)
        .saturating_mul(row_bytes)
        .saturating_add(1);
    if elem_cap < min_elem_cap {
        return Err(format!(
            "weight tensor {name} ([{out_f}, {in_f}] {dtype:?}) breaches the BDA addressing cap, \
             but `kernels.vulkan.bda_chunk_elems` ({elem_cap}) is too small to split it into \
             {BDA_CHUNK_ROW_ALIGN}-row chunks (minimum: {min_elem_cap})"
        ));
    }
    if byte_cap < min_byte_cap {
        return Err(format!(
            "weight tensor {name} ([{out_f}, {in_f}] {dtype:?}) breaches the BDA addressing cap, \
             but `kernels.vulkan.bda_chunk_bytes` ({byte_cap}) is too small to split it into \
             {BDA_CHUNK_ROW_ALIGN}-row chunks (minimum: {min_byte_cap})"
        ));
    }
    Ok(())
}

/// Whether a `[out_f, in_f]` dense weight breaches a u32 addressing cap (at slice offset 0). The
/// tiled-GEMM prefill tiers (coopmat / nc_mmq / nc_fma) cannot be
/// output-row chunked the way the GEMV can (their 64-row M-tile is not decomposable into single
/// input rows), so a breaching weight on those paths — a multi-row lm_head, i.e. MTP speculative
/// verify or an all-position-logits request on a big-vocab model — must fail LOUDLY rather than
/// wrap. The adapter guards the GEMM dispatch with this. (Decode m=1 and the per-row GEMV ARE
/// chunk-covered — see [`Recorder::dispatch_gemv_chunked`].)
pub fn bda_weight_breaches(
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    vk: &infr_core::config::VulkanCfg,
) -> bool {
    #[cfg(test)]
    if let Some(caps) = test_chunk_cap_override() {
        return bda_gemv_needs_chunk(dtype, in_f, out_f, 0, caps);
    }
    bda_gemv_needs_chunk(dtype, in_f, out_f, 0, bda_chunk_caps(vk))
}

/// The alignment, in output rows, of a chunk's start in a chunked dense GEMV. See [`OutRowChunk`].
pub(super) const BDA_CHUNK_ROW_ALIGN: usize = 64;

/// One contiguous run of output rows (weight rows / vocab logits) that a chunked dense GEMV
/// dispatches together, plus the BYTE offset of its first row from the tensor's base address (added
/// to the 64-bit arena base so the kernel's per-output element index stays chunk-local and u32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct OutRowChunk {
    /// First output row (element index into `out_f`) — always a multiple of [`BDA_CHUNK_ROW_ALIGN`]
    /// so the f32 output/activation binding offset `o0 * 4` meets any device's
    /// `minStorageBufferOffsetAlignment` (Vulkan spec max 256 bytes).
    pub(super) o0: usize,
    /// Number of output rows in this chunk.
    pub(super) n: usize,
    /// Byte offset of row `o0` (plus any 4-byte-aligned portion of `w_base`) from the tensor base
    /// (`chunk_base = tensor.device_addr() + byte_off`). Always a multiple of 4 so `ArenaWords`
    /// keeps its `buffer_reference_align = 4` alignment.
    pub(super) byte_off: u64,
    /// Residual within-chunk element offset for `pc.w_base`: `0` when `w_base` folds cleanly into
    /// a 4-byte-aligned `byte_off` (all fused-QKV and DSV4 `wo_a` slices), at most 3 blocks when
    /// `w_base`'s byte offset is not 4-byte aligned, or the original `w_base` when no split ran.
    pub(super) w_base: usize,
}

/// Split the `out_f` output rows of a `[out_f, in_f]` dense weight (at within-tensor element
/// offset `w_base`) into dispatch chunks each strictly under BOTH the element cap (`elem_cap`) and
/// the byte cap (`byte_cap`). Returns a single whole-slice chunk (`o0=0, n=out_f, byte_off=0,
/// w_base`) whenever the slice already fits — the zero-cost path for every current model. Chunk
/// starts are [`BDA_CHUNK_ROW_ALIGN`]-aligned.
///
/// When `w_base` is nonzero (e.g. fused-QKV decode or a quantized DSV4 `wo_a` group) and the slice
/// breaches a cap, the 4-byte-aligned portion of `w_base` is folded into `byte_off` (leaving at
/// most a tiny sub-dword block remainder in `chunk.w_base`).
///
/// Errors (never loops forever) when `in_f` or `w_base` is not a whole number of dtype blocks, or
/// when a single aligned group of rows cannot fit under the active caps.
pub(super) fn bda_out_f_chunks(
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    w_base: usize,
    elem_cap: u64,
    byte_cap: u64,
) -> std::result::Result<Vec<OutRowChunk>, String> {
    let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
    if !in_f.is_multiple_of(block_elems) {
        return Err(format!(
            "chunk-split: in_f {in_f} is not a whole number of {dtype:?} blocks ({block_elems})"
        ));
    }
    if !w_base.is_multiple_of(block_elems) {
        return Err(format!(
            "chunk-split: w_base {w_base} is not a whole number of {dtype:?} blocks ({block_elems})"
        ));
    }
    let row_elems = in_f as u64;
    let row_bytes = ((in_f / block_elems) * block_bytes) as u64;
    let base_blocks = w_base / block_elems;
    let base_bytes = (base_blocks as u64) * (block_bytes as u64);
    let whole_elems = w_base as u64 + (out_f as u64) * row_elems;
    let whole_bytes = base_bytes + (out_f as u64) * row_bytes;
    if whole_elems < elem_cap && whole_bytes < byte_cap {
        return Ok(vec![OutRowChunk {
            o0: 0,
            n: out_f,
            byte_off: 0,
            w_base,
        }]);
    }
    // Fold the 4-byte-aligned prefix of `w_base` into `byte_off` (matching `ArenaWords`'s
    // `buffer_reference_align = 4`), leaving any sub-dword block remainder in `chunk.w_base`.
    let blocks_per_dword = match block_bytes % 4 {
        0 => 1,
        2 => 2,
        _ => 4,
    };
    let aligned_blocks = (base_blocks / blocks_per_dword) * blocks_per_dword;
    let rem_blocks = base_blocks - aligned_blocks;
    let folded_base_bytes = (aligned_blocks as u64) * (block_bytes as u64);
    let rem_w_base = rem_blocks * block_elems;
    let rem_bytes = (rem_blocks as u64) * (block_bytes as u64);
    if rem_w_base as u64 + (out_f as u64) * row_elems < elem_cap
        && rem_bytes + (out_f as u64) * row_bytes < byte_cap
    {
        return Ok(vec![OutRowChunk {
            o0: 0,
            n: out_f,
            byte_off: folded_base_bytes,
            w_base: rem_w_base,
        }]);
    }
    // Rows per chunk under each cap (strict `<`), then floored to the row alignment so every chunk
    // start keeps the output/x binding offset device-aligned. A zero row size (impossible for a
    // real weight — guarded only so the division can't trap) imposes no limit.
    let by_elem = elem_cap
        .saturating_sub(1 + rem_w_base as u64)
        .checked_div(row_elems)
        .unwrap_or(u64::MAX);
    let by_byte = byte_cap
        .saturating_sub(1 + rem_bytes)
        .checked_div(row_bytes)
        .unwrap_or(u64::MAX);
    let max_rows = (by_elem.min(by_byte) as usize) / BDA_CHUNK_ROW_ALIGN * BDA_CHUNK_ROW_ALIGN;
    if max_rows == 0 {
        return Err(format!(
            "chunk-split: a single dense output row (in_f={in_f}, {row_bytes} bytes, {dtype:?}) \
             cannot be split under the addressing caps (elems {elem_cap}, bytes {byte_cap}) — this \
             tensor needs a wider addressing scheme, not chunking"
        ));
    }
    let mut chunks = Vec::with_capacity(out_f.div_ceil(max_rows));
    let mut o0 = 0usize;
    while o0 < out_f {
        chunks.push(OutRowChunk {
            o0,
            n: max_rows.min(out_f - o0),
            byte_off: folded_base_bytes + (o0 as u64) * row_bytes,
            w_base: rem_w_base,
        });
        o0 += max_rows;
    }
    Ok(chunks)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// The `(elem, byte)` u32 addressing caps for chunked dense GEMV dispatch — the two values
    /// hoisted at construction. The `cfg(test)` arm is the chunk-parity test's thread-local
    /// override (see [`with_bda_chunk_caps`]); production compiles to two field reads.
    #[inline]
    pub(super) fn chunk_caps(&self) -> (u64, u64) {
        #[cfg(test)]
        if let Some(caps) = test_chunk_cap_override() {
            return caps;
        }
        (self.bda_chunk_elem_cap, self.bda_chunk_byte_cap)
    }

    /// Chunked twin of one `dispatch_wide` GEMV: when a `[out_f, in_f]` dense weight (at the
    /// default caps only lm_head/embed) breaches a u32 addressing cap, split the dispatch into
    /// output-row chunks — each under BOTH caps, its weight read from the pre-offset base
    /// `arena_addr + chunk.byte_off` (u64 base, u32 in-kernel indices, NO widening) — and, at m>1,
    /// into single input rows so every sub-dispatch writes a CONTIGUOUS slice of `y` bound at its
    /// own offset. Bitwise-identical to the single big dispatch: each output row's dot-product
    /// reduction is independent of how the output rows are partitioned across dispatches. The
    /// caller has already ruled out the no-chunk case with [`bda_gemv_needs_chunk`], so this only
    /// runs on a genuinely over-cap projection.
    /// `residual` present ⇒ the fused-add binding order `[filler, x, residual, y]`; absent ⇒
    /// `[filler, x, y]`. `grid(chunk_n)` gives the workgroup count for a `chunk_n`-row chunk at ONE
    /// input row. `push` carries `in_f` (`[4..8]`) unchanged; this overwrites `rows` (`[0..4]` →
    /// 1), `out_f` (`[8..12]`), `w_base` (`[12..16]`) and the arena base (`[16..24]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "the kernel, the operands and shape that each chunk re-binds and re-pushes, and the grid"
    )]
    pub(super) fn dispatch_gemv_chunked(
        &self,
        k: ComputeKernel,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
        mut push: [u8; 24],
        grid: impl Fn(u32) -> u32,
    ) {
        let (elem_cap, byte_cap) = self.chunk_caps();
        let chunks = bda_out_f_chunks(dtype, in_f, out_f, w_base, elem_cap, byte_cap)
            .expect("chunked dense GEMV cannot split this weight");
        if rows > 1 {
            // Per-row binding offsets (r*in_f for x, r*out_f for y/residual) must stay
            // 256-byte aligned; the chunk-start alignment only covers o0.
            assert!(
                in_f.is_multiple_of(BDA_CHUNK_ROW_ALIGN)
                    && out_f.is_multiple_of(BDA_CHUNK_ROW_ALIGN),
                "chunked dense GEMV at m>1 needs in_f/out_f multiples of {BDA_CHUNK_ROW_ALIGN} to \
                 keep every per-row binding offset device-aligned (in_f={in_f}, out_f={out_f})"
            );
        }
        if self.be.cfg().debug.bda_chunk {
            tracing::info!(
                "[infr] dispatch_gemv_chunked {dtype:?} rows={rows} in_f={in_f} out_f={out_f} \
                 -> {} chunks (caps: elems {elem_cap}, bytes {byte_cap})",
                chunks.len(),
            );
        }
        // Each sub-dispatch is a single input row.
        push[0..4].copy_from_slice(&1u32.to_ne_bytes());
        // Every sub-dispatch runs the one kernel the caller marked (the precision report).
        let mark = self
            .math_on
            .then(|| self.be.precision_log().pending())
            .flatten();
        for r in 0..rows {
            for c in &chunks {
                if let Some(m) = mark {
                    self.be.precision_log().mark_next(m);
                }
                let base = arena_addr + c.byte_off;
                push[8..12].copy_from_slice(&(c.n as u32).to_ne_bytes());
                push[12..16].copy_from_slice(&(c.w_base as u32).to_ne_bytes());
                push[16..20].copy_from_slice(&(base as u32).to_ne_bytes());
                push[20..24].copy_from_slice(&((base >> 32) as u32).to_ne_bytes());
                let out_off = r * out_f + c.o0;
                let xb = Self::vkb_off(x, r * in_f);
                let yb = Self::vkb_off(y, out_off);
                match residual {
                    Some(res) => self.dispatch_wide(
                        k,
                        &[Self::vkb(x), xb, Self::vkb_off(res, out_off), yb],
                        1,
                        &push,
                        grid(c.n as u32),
                    ),
                    None => {
                        self.dispatch_wide(k, &[Self::vkb(x), xb, yb], 1, &push, grid(c.n as u32))
                    }
                }
            }
        }
    }
}
