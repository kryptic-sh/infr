//! Checks and grid counts the `Recorder`'s dispatch sites share: the native-block K grid, the
//! tiled GEMMs' workgroup counts and the splitting of rows into chunks.

use super::*;

// The limits the kernels' shared arrays are built with (`gen_shared_limits` in build/codegen.rs).
include!(concat!(env!("OUT_DIR"), "/shared_limits.rs"));

/// Reject a multi-row GEMV dispatch outside the activation rows its kernel takes.
///
/// `native_gemv_mrow.comp`, `native_gemv_bf16.comp -DMROW` and `native_mmv_mrow.comp` keep one
/// slot per row in arrays sized by the build's limit, and index them by row. More rows than that
/// write past the `shared` array: a GPU fault on one driver, silent garbage on another. A hard
/// `assert!` and not a `debug_assert!`, because a release build is the one that reaches a device
/// with it.
#[track_caller]
pub(super) fn assert_mrow_rows(kernel: &str, rows: usize, min: usize, max: usize) {
    assert!(
        (min..=max).contains(&rows),
        "{kernel}: takes {min}..={max} activation rows (got rows={rows}) — its shader keeps a \
         slot per row up to {max}, and more write past the array"
    );
}

/// Refuse a dispatch whose `what` is past `max`, the most its shader takes: past it, a shared array
/// is overrun or head dims are left out of a sum.
#[track_caller]
pub(super) fn assert_shared_limit(kernel: &str, what: &str, value: usize, max: usize) {
    assert!(
        value <= max,
        "{kernel}: {what}={value} is past {max}, the most its shader takes — past it, shared \
         memory is overrun or dims are left out of a sum"
    );
}

/// The head, chunk and chunk count of a split-K decode pass and its combine.
#[track_caller]
pub(super) fn assert_split_limits(kernel: &str, hd: usize, chunk: usize, n_chunks: usize) {
    assert_shared_limit(kernel, "hd", hd, ATTN_SPLIT_MAX_HD);
    assert_shared_limit(kernel, "chunk", chunk, ATTN_PARTIAL_MAX_CHUNK);
    assert_shared_limit(kernel, "n_chunks", n_chunks, ATTN_MAX_CHUNKS);
}

/// Number of head-dim tiles `attn_combine.comp` splits each head across.
///
/// Plain combine only requires `hd % ntile == 0` (`4` when `hd % 4 == 0`, else `1`).
/// Fused `-DQ8` combine quantizes one 32-element Q8 block per wave32 iteration of `d`, so each
/// tile's width `hd / ntile` must be a multiple of 32 (for `hd % 32 == 0`).
pub(super) fn attn_combine_ntile(hd: usize, q8: bool) -> u32 {
    if q8 {
        if hd.is_multiple_of(128) {
            4
        } else if hd.is_multiple_of(64) {
            2
        } else {
            1
        }
    } else if hd.is_multiple_of(4) {
        4
    } else {
        1
    }
}

/// Head-dim tile count for `attn_combine_live_fast[_q8]`: one workgroup, a subgroup of `sg`
/// lanes, for every 32 dims (64 at 64 lanes) where they divide `hd` (4 at hd=128 and 32 lanes), else
/// [`attn_combine_ntile`].
pub(super) fn attn_combine_fast_ntile(hd: usize, q8: bool, sg: u32) -> u32 {
    let block = sg.max(32) as usize;
    if hd > 0 && hd.is_multiple_of(block) {
        (hd / block) as u32
    } else {
        attn_combine_ntile(hd, q8)
    }
}

/// The widest head `attn_partial.comp` takes: its query and V partials are unrolled for this many
/// dims and no more.
pub const ATTN_SPLIT_MAX_HD: usize = 512;

/// The widest head `attn_partial_mrows.comp` takes: one or two vec4s per lane over its 32-lane
/// reduction (`HD_MAX = 128` or `256`).
pub const ATTN_MROWS_MAX_HD: usize = 256;

/// The log2 of `native_gemv_f32_mo.comp`'s workgroup size, which its `red[]` holds one slot a
/// thread of.
pub const F32_MO_MAX_TPO_LOG2: usize = 8;

/// Refuse a fused residual on more than one row of a FUSE_QUANT mrow build: the adapter only
/// records it for one-row decode, and no test compares it past one row.
#[track_caller]
pub(super) fn assert_residual_rows(kernel: &str, residual: bool, rows: usize) {
    assert!(
        !residual || rows == 1,
        "{kernel}: fused residual is decode-only (got rows={rows}) — this build is untested past \
         one row"
    );
}

/// Refuses a native-block K off the 32-element sub-block grid.
///
/// Every `native_decode.glsl` consumer walks K as `nsub = in_f / 32` whole 32-element sub-blocks —
/// the `native_gemv*`, `native_mmv*` and `embed_gather` shader families. That integer division
/// turns an off-grid K into a wrong answer with nothing to notice it by. A ragged `in_f % 32`
/// drops the leftover elements from the dot product; `in_f < 32` runs ZERO iterations, and because
/// the GEMV kernels write their accumulator unconditionally, the dispatch completes cleanly and
/// stores an exact `0.0` over every output — measured, not inferred: a BF16 id-GEMV at `in_f = 8`
/// overwrote a `-7.0` sentinel with zeros while the host reference was ~3.1. No driver error, no
/// validation-layer message, no seam error, and no zero-init check can tell it from a real answer.
/// (`embed_gather` differs in shape only — it writes inside the sub-block loop, so a short row
/// leaves `dst` untouched instead — not in consequence.) The prefill MMQ GEMMs
/// (`native_gemm_mmq_*`, `native_gemm_i8cm_q8_0`) floor K the same way (`nblk = k / BLK`, with
/// every `BLK` dividing 32), so their `matmul_*` entry points refuse it too.
///
/// No GGUF reaches either case — quant block sizes are 32/64/128/256, and every float projection
/// width in a real model is 32-aligned — so this guards the floor rather than lifting it with a
/// masked tail block across the whole shader family. Checked in release builds too: the failure
/// being guarded is a plausible-looking RELEASE-build result. Cost is two integer ops in front of
/// a GPU dispatch.
///
/// K comes from a graph's dimensions, so it is an error and not a panic.
pub(super) fn check_native_k(kernel: &str, in_f: usize) -> Result<()> {
    if in_f != 0 && in_f.is_multiple_of(32) {
        return Ok(());
    }
    Err(be(format!(
        "{kernel}: native-block K must be a nonzero multiple of 32 (got in_f={in_f}) — the \
         shaders loop `nsub = in_f / 32` whole sub-blocks, so an off-grid K silently drops the \
         tail, and in_f < 32 silently yields all-zero output"
    )))
}

impl Recorder<'_> {
    /// [`check_native_k`] while recording: `false` fails the recording, and the caller records no
    /// dispatch.
    #[must_use]
    pub(super) fn native_k_fits(&self, kernel: &str, in_f: usize) -> bool {
        check_native_k(kernel, in_f)
            .map_err(|e| self.fail(e))
            .is_ok()
    }

    /// [`check_block_align`] while recording: `false` fails the recording, and the caller records
    /// no dispatch.
    #[must_use]
    pub(super) fn block_align_fits(
        &self,
        kernel: &str,
        in_f: usize,
        w_base: usize,
        align: usize,
    ) -> bool {
        check_block_align(kernel, in_f, w_base, align)
            .map_err(|e| self.fail(e))
            .is_ok()
    }

    /// [`check_f32_mo_align`] while recording: `false` fails the recording, and the caller records
    /// no dispatch.
    #[must_use]
    pub(super) fn f32_mo_align_fits(&self, kernel: &str, in_f: usize, arena_addr: u64) -> bool {
        check_f32_mo_align(kernel, in_f, arena_addr)
            .map_err(|e| self.fail(e))
            .is_ok()
    }

    /// [`check_kq_fma_gemm_align`] while recording: `false` fails the recording, and the caller
    /// records no dispatch.
    #[must_use]
    pub(super) fn kq_fma_gemm_align_fits(&self, kernel: &str, align: KqFmaAlign) -> bool {
        check_kq_fma_gemm_align(kernel, align)
            .map_err(|e| self.fail(e))
            .is_ok()
    }

    /// [`check_fma_wide_gemm_align`] while recording: `false` fails the recording, and the caller
    /// records no dispatch.
    #[must_use]
    pub(super) fn fma_wide_gemm_align_fits(
        &self,
        kernel: &str,
        k: usize,
        n: usize,
        bn: usize,
        w_base: usize,
        splits: usize,
    ) -> bool {
        check_fma_wide_gemm_align(kernel, k, n, bn, w_base, splits)
            .map_err(|e| self.fail(e))
            .is_ok()
    }
}

/// Refuses a block-quantized GEMV whose `in_f` or `w_base` is off the kernel's `align`-element
/// block grid (`64` for `Q2_0`, `128` for `PQ2_0`, `256` for K-quants).
///
/// The shaders step `in_f` and `w_base` in whole blocks without a masked tail, so an off-grid
/// call silently drops the end of a row or reads the wrong blocks in release builds.
pub(super) fn check_block_align(
    kernel: &str,
    in_f: usize,
    w_base: usize,
    align: usize,
) -> Result<()> {
    if in_f == 0 || !in_f.is_multiple_of(align) {
        return Err(be(format!(
            "{kernel}: in_f must be a nonzero multiple of {align} (got in_f={in_f})"
        )));
    }
    if !w_base.is_multiple_of(align) {
        return Err(be(format!(
            "{kernel}: w_base must be a multiple of {align} (got w_base={w_base})"
        )));
    }
    Ok(())
}

/// Refuses a `native_gemv_f32_mo` dispatch whose `in_f` is off its vec4 grid or whose weight
/// address is not 16-byte aligned.
///
/// The shader reads weights as aligned `vec4`s (`in_f / 4` iterations), so an off-grid `in_f`
/// silently drops the tail and an unaligned `arena_addr` breaks buffer-reference alignment in
/// release builds.
pub(super) fn check_f32_mo_align(kernel: &str, in_f: usize, arena_addr: u64) -> Result<()> {
    if in_f == 0 || !in_f.is_multiple_of(4) {
        return Err(be(format!(
            "{kernel}: in_f must be a nonzero multiple of 4 (got in_f={in_f})"
        )));
    }
    if !arena_addr.is_multiple_of(16) {
        return Err(be(format!(
            "{kernel}: arena_addr must be 16-byte aligned (got arena_addr={arena_addr:#x})"
        )));
    }
    Ok(())
}

/// The shape, weight offset, tile width, split count and format block of a `native_gemm_kq_fma`
/// dispatch whose grid alignment [`check_kq_fma_gemm_align`] holds.
#[derive(Clone, Copy, Debug)]
pub(super) struct KqFmaAlign {
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) bn: usize,
    pub(super) w_base: usize,
    pub(super) splits: usize,
    pub(super) block: usize,
}

/// Refuses a `native_gemm_kq_fma` dispatch whose tile width, block grid or split-K stride is
/// off-grid.
///
/// The shader steps `n` in whole `bn`-wide column tiles and `k` / `w_base` in whole
/// block-element weight blocks, split evenly across `splits` k-slices; an off-grid shape silently
/// drops output columns or K tail blocks in release builds.
pub(super) fn check_kq_fma_gemm_align(kernel: &str, align: KqFmaAlign) -> Result<()> {
    let KqFmaAlign {
        k,
        n,
        bn,
        w_base,
        splits,
        block,
    } = align;
    if bn == 0 || n == 0 || !n.is_multiple_of(bn) {
        return Err(be(format!(
            "{kernel}: n must be a nonzero multiple of bn (got n={n}, bn={bn})"
        )));
    }
    if k == 0 || !k.is_multiple_of(block) {
        return Err(be(format!(
            "{kernel}: k must be a nonzero multiple of {block} (got k={k})"
        )));
    }
    if !w_base.is_multiple_of(block) {
        return Err(be(format!(
            "{kernel}: w_base must be a multiple of {block} (got w_base={w_base})"
        )));
    }
    if splits == 0
        || !block
            .checked_mul(splits)
            .is_some_and(|step| k.is_multiple_of(step))
    {
        return Err(be(format!(
            "{kernel}: k must be a multiple of {block} * splits with splits >= 1 \
             (got k={k}, splits={splits})"
        )));
    }
    Ok(())
}

/// Refuses a wide `native_gemm_fma` (`-DWIDE`) dispatch whose tile width, K-tile stride, weight
/// offset alignment, or split-K stride is off-grid.
///
/// The shader steps `n` in whole `bn`-wide column tiles, `k` in whole `BK=32` chunks evenly
/// divided across `splits` k-slices, and reads weights via 16-byte `NW4` loads (requiring 8-element
/// alignment for F16/BF16 and 4-element alignment for F32, satisfied by `w_base % 8 == 0`).
pub(super) fn check_fma_wide_gemm_align(
    kernel: &str,
    k: usize,
    n: usize,
    bn: usize,
    w_base: usize,
    splits: usize,
) -> Result<()> {
    if bn == 0 || n == 0 || !n.is_multiple_of(bn) {
        return Err(be(format!(
            "{kernel}: n must be a nonzero multiple of bn (got n={n}, bn={bn})"
        )));
    }
    if k == 0 || !k.is_multiple_of(32) {
        return Err(be(format!(
            "{kernel}: k must be a nonzero multiple of 32 (got k={k})"
        )));
    }
    if !w_base.is_multiple_of(8) {
        return Err(be(format!(
            "{kernel}: w_base must be a multiple of 8 (got w_base={w_base})"
        )));
    }
    if splits == 0
        || !32usize
            .checked_mul(splits)
            .is_some_and(|step| k.is_multiple_of(step))
    {
        return Err(be(format!(
            "{kernel}: k must be a multiple of 32 * splits with splits >= 1 \
             (got k={k}, splits={splits})"
        )));
    }
    Ok(())
}

/// The flat workgroup grid of the dense tiled GEMMs without matrix units
/// ([`Recorder::matmul_mmq_at`], [`Recorder::matmul_fma_at`], [`Recorder::matmul_mmq_q4k`],
/// [`Recorder::matmul_mmq_q6k`]): one workgroup per square output tile of the kernels' BM = BN.
/// Recorded through `Recorder::dispatch_wide`, so a count past the x limit takes the 2-D split
/// and the shaders rebuild the flat tile index.
pub fn nc_gemm_groups(m: usize, n: usize) -> usize {
    /// The kernels' output tile edge (`native_gemm_mmq*` / `native_gemm_fma.comp`).
    const TILE: usize = 64;
    m.div_ceil(TILE) * (n / TILE)
}

/// The x workgroup count of the batched-MoE expert GEMMs' grid ([`Recorder::matmul_mmq_experts`]
/// and its paged twin) — `rows` worst-case row tiles of `bm` times the `bn`-wide column tiles of
/// `n` — or, as the error, that count when it is past `max_x`. Their `.y` is the expert id, so
/// that grid cannot take `dispatch_wide`'s 2-D split, and a wider one must be refused rather than
/// truncated by a driver that enforces the limit.
pub(super) fn expert_grid_x(
    rows: usize,
    bm: usize,
    n: usize,
    bn: usize,
    max_x: u32,
) -> std::result::Result<u32, usize> {
    let gx = rows.div_ceil(bm) * (n / bn);
    if gx <= max_x as usize {
        Ok(gx as u32)
    } else {
        Err(gx)
    }
}

/// The `(first row, row count)` of each chunk of `chunk` rows that `m` rows split into, the last
/// one the remainder.
pub fn row_chunks(m: usize, chunk: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..m)
        .step_by(chunk)
        .map(move |row0| (row0, chunk.min(m - row0)))
}

/// Workgroups one `native_gemm_kq_fma` dispatch records — row tiles × column tiles × k slices —
/// or, as the error, that count when it is past `max_x`. The kernel recovers the flat id from
/// `gl_WorkGroupID.x` alone (the k slice is the top of it), so this grid records through plain
/// `Recorder::dispatch`, NOT `dispatch_wide`'s 2-D split: a wider one must be refused rather than
/// truncated by a driver that enforces the limit. The adapter's plan (`kq_fma_plan`) asks this
/// first and takes another kernel instead. Same shape as [`expert_grid_x`].
pub fn kq_fma_grid_x(
    m: usize,
    n: usize,
    bn: usize,
    splits: usize,
    max_x: u32,
) -> std::result::Result<u32, usize> {
    let gx = m.div_ceil(crate::kernels::KQ_FMA_BM) * (n / bn).max(1) * splits;
    if gx <= max_x as usize {
        Ok(gx as u32)
    } else {
        Err(gx)
    }
}

/// Workgroups one wide `native_gemm_fma` (`-DWIDE`) dispatch records — row tiles × column tiles ×
/// k slices — or, as the error, that count when it is past `max_x`. Same 1-D grid convention as
/// [`kq_fma_grid_x`].
pub fn fma_wide_grid_x(
    m: usize,
    n: usize,
    bn: usize,
    splits: usize,
    max_x: u32,
) -> std::result::Result<u32, usize> {
    let gx = m.div_ceil(crate::kernels::FMA_WIDE_BM) * (n / bn).max(1) * splits;
    if gx <= max_x as usize {
        Ok(gx as u32)
    } else {
        Err(gx)
    }
}

/// Which entries of `ids` an expert GEMV reads, and so how many rows of `x` and `y` there are.
#[derive(Clone, Copy)]
pub(super) enum ExpertSlots {
    /// The one expert `ids[slot]`, for every row.
    One { slot: usize },
    /// `n_used` experts a row, `ids` being `[rows, n_used]` flat. `x` is one row of `in_f` for
    /// each row, or for each of its experts with `x_per_slot`.
    All { n_used: usize, x_per_slot: bool },
}

/// The bytes an expert GEMV on f32 activations reads or writes through `ids`, `x` and `y`, as
/// `native_gemv_id.comp`, `native_gemv_id_multi.comp` and their variants index them.
pub(super) fn expert_gemv_needs(
    rows: usize,
    in_f: usize,
    out_f: usize,
    slots: ExpertSlots,
) -> [(&'static str, usize); 3] {
    let (ids, x_rows, y_rows) = match slots {
        ExpertSlots::One { slot } => (slot.saturating_add(1), rows, rows),
        ExpertSlots::All { n_used, x_per_slot } => {
            let pairs = rows.saturating_mul(n_used);
            (pairs, if x_per_slot { pairs } else { rows }, pairs)
        }
    };
    let f32s = |a: usize, b: usize| a.saturating_mul(b).saturating_mul(4);
    [
        ("ids", f32s(ids, 1)),
        ("x", f32s(x_rows, in_f)),
        ("y", f32s(y_rows, out_f)),
    ]
}

/// What a paged expert GEMV's LUT must hold at least: the window starts at word `lut_base`, and
/// how far past it the reads go is up to the expert ids, which only the GPU holds.
pub(super) fn expert_lut_need(lut_base: usize) -> (&'static str, usize) {
    ("lut", lut_base.saturating_add(1).saturating_mul(4))
}

/// The bytes `native_mmv_id_q4_k.comp` reads or writes, one row: the int8 activation and its two
/// f16 figures a 32-element block, then `ids` and `y`.
pub(super) fn expert_mmv_needs(
    n_used: usize,
    in_f: usize,
    out_f: usize,
) -> [(&'static str, usize); 5] {
    expert_mmv_multi_needs(1, n_used, in_f, out_f, false)
}

/// The bytes `native_mmv_id_multi.comp` reads or writes across `rows` tokens and `n_used` slots
/// per token: int8 activation (`qa`, `dact`, `sact`, sized for `rows` or `rows * n_used` when
/// `x_per_slot`), then `ids` and `y`.
pub(super) fn expert_mmv_multi_needs(
    rows: usize,
    n_used: usize,
    in_f: usize,
    out_f: usize,
    x_per_slot: bool,
) -> [(&'static str, usize); 5] {
    let n_slots = rows.saturating_mul(n_used);
    let x_rows = if x_per_slot { n_slots } else { rows };
    let blocks = in_f / 32;
    [
        ("qa", x_rows.saturating_mul(in_f)),
        ("dact", x_rows.saturating_mul(blocks).saturating_mul(2)),
        ("sact", x_rows.saturating_mul(blocks).saturating_mul(2)),
        ("ids", n_slots.saturating_mul(4)),
        ("y", n_slots.saturating_mul(out_f).saturating_mul(4)),
    ]
}

/// Refuses a binding shorter than what its dispatch reads or writes. `have` holds the lengths in
/// the order of `needs`.
pub(super) fn check_binding_lens(
    kernel: &str,
    needs: &[(&'static str, usize)],
    have: &[usize],
) -> Result<()> {
    debug_assert_eq!(needs.len(), have.len());
    for (&(what, need), &have) in needs.iter().zip(have) {
        if have < need {
            return Err(be(format!(
                "vulkan recorder: {kernel}: `{what}` holds {have} bytes and the dispatch takes {need}"
            )));
        }
    }
    Ok(())
}

impl Recorder<'_> {
    /// [`check_binding_lens`] while recording: `false` fails the recording, and the caller records
    /// no dispatch. A buffer's length is the bytes it was allocated for, for a sub-range of an
    /// arena block too, so a binding of the right size always passes.
    pub(super) fn bindings_fit<const N: usize>(
        &self,
        kernel: &str,
        needs: [(&'static str, usize); N],
        bindings: [&dyn Buffer; N],
    ) -> bool {
        check_binding_lens(kernel, &needs, &bindings.map(|b| b.len_bytes()))
            .map_err(|e| self.fail(e))
            .is_ok()
    }
}

#[cfg(test)]
mod expert_gemv_len_tests {
    use super::{
        ExpertSlots, check_binding_lens, expert_gemv_needs, expert_lut_need,
        expert_mmv_multi_needs, expert_mmv_needs,
    };

    /// Exact lengths pass, and each binding one byte short is refused by name.
    fn holds_each(needs: &[(&'static str, usize)], want: &[(&str, usize)]) {
        assert_eq!(needs, want);
        let exact: Vec<usize> = want.iter().map(|w| w.1).collect();
        check_binding_lens("k", needs, &exact).expect("exact lengths");
        for (i, (what, _)) in want.iter().enumerate() {
            let mut have = exact.clone();
            have[i] -= 1;
            let e = check_binding_lens("k", needs, &have)
                .expect_err(what)
                .to_string();
            assert!(e.contains(&format!("`{what}`")), "{e}");
        }
    }

    #[test]
    fn a_short_binding_of_an_expert_gemv_is_refused() {
        // Three rows, so a length counted for one row fails.
        holds_each(
            &expert_gemv_needs(3, 64, 8, ExpertSlots::One { slot: 1 }),
            &[("ids", 8), ("x", 768), ("y", 96)],
        );
        let shared = ExpertSlots::All {
            n_used: 2,
            x_per_slot: false,
        };
        holds_each(
            &expert_gemv_needs(3, 64, 8, shared),
            &[("ids", 24), ("x", 768), ("y", 192)],
        );
        let per_slot = ExpertSlots::All {
            n_used: 2,
            x_per_slot: true,
        };
        holds_each(
            &expert_gemv_needs(3, 64, 8, per_slot),
            &[("ids", 24), ("x", 1536), ("y", 192)],
        );
        holds_each(&[expert_lut_need(5)], &[("lut", 24)]);
        holds_each(
            &expert_mmv_needs(2, 256, 8),
            &[
                ("qa", 256),
                ("dact", 16),
                ("sact", 16),
                ("ids", 8),
                ("y", 64),
            ],
        );
        holds_each(
            &expert_mmv_multi_needs(4, 2, 256, 8, false),
            &[
                ("qa", 1024),
                ("dact", 64),
                ("sact", 64),
                ("ids", 32),
                ("y", 256),
            ],
        );
        holds_each(
            &expert_mmv_multi_needs(4, 2, 256, 8, true),
            &[
                ("qa", 2048),
                ("dact", 128),
                ("sact", 128),
                ("ids", 32),
                ("y", 256),
            ],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The packed combine's tiles at every width a device can run it at: they divide the head, a Q8
    /// tile is whole blocks of 32 dims, and none is narrower than the subgroup that fills it where
    /// the head can be cut that way.
    #[test]
    fn the_packed_combine_cuts_a_head_by_the_subgroup() {
        for (hd, narrow, wide) in [
            (64, 2, 1),
            (128, 4, 2),
            (256, 8, 4),
            (512, 16, 8),
            (32, 1, attn_combine_ntile(32, true)),
            (96, 3, attn_combine_ntile(96, true)),
        ] {
            for sg in [8, 16, 32] {
                assert_eq!(
                    attn_combine_fast_ntile(hd, true, sg),
                    narrow,
                    "{hd} at {sg}"
                );
            }
            assert_eq!(attn_combine_fast_ntile(hd, true, 64), wide, "{hd} at 64");
        }
        for sg in [8, 16, 32, 64] {
            for hd in (32..=512).step_by(32) {
                for q8 in [false, true] {
                    let tiles = attn_combine_fast_ntile(hd, q8, sg) as usize;
                    assert!(hd.is_multiple_of(tiles), "{hd} at {sg}");
                    assert!(!q8 || (hd / tiles).is_multiple_of(32), "{hd} at {sg}");
                }
            }
            assert_eq!(
                attn_combine_fast_ntile(48, false, sg),
                attn_combine_ntile(48, false)
            );
        }
    }

    /// Each limit as the recorder passes it, with the kernel it names.
    const LIMITS: [(&str, usize, usize); 3] = [
        ("linear_native_mrow_at", 2, GEMV_MROW_ROWS),
        ("linear_mmv_mrow_at", 1, MMV_MROW_M16_ROWS),
        ("linear_mmv_mrow_fuseq_at", 1, MMV_MROW_M4_ROWS),
    ];

    #[test]
    fn a_multi_row_dispatch_takes_its_limit_and_refuses_one_more() {
        for (kernel, min, max) in LIMITS {
            assert_mrow_rows(kernel, min, min, max);
            assert_mrow_rows(kernel, max, min, max);
            for rows in [min - 1, max + 1] {
                let refused = std::panic::catch_unwind(|| assert_mrow_rows(kernel, rows, min, max));
                let message = *refused
                    .expect_err("rows outside the range were taken")
                    .downcast::<String>()
                    .unwrap();
                assert!(
                    message.contains(kernel) && message.contains(&format!("rows={rows}")),
                    "{message}"
                );
            }
        }
    }

    #[test]
    fn a_shared_array_limit_takes_itself_and_refuses_one_more() {
        assert_shared_limit("kernel", "top_k", SAMPLE_KMAX, SAMPLE_KMAX);
        let refused = std::panic::catch_unwind(|| {
            assert_shared_limit("kernel", "top_k", SAMPLE_KMAX + 1, SAMPLE_KMAX)
        });
        assert!(refused.is_err(), "one past the limit was taken");
    }

    #[test]
    fn a_split_pass_takes_its_limits_and_refuses_one_past_each() {
        let max = [ATTN_SPLIT_MAX_HD, ATTN_PARTIAL_MAX_CHUNK, ATTN_MAX_CHUNKS];
        assert_split_limits("kernel", max[0], max[1], max[2]);
        for (i, what) in ["hd", "chunk", "n_chunks"].iter().enumerate() {
            let mut over = max;
            over[i] += 1;
            let refused = std::panic::catch_unwind(|| {
                assert_split_limits("kernel", over[0], over[1], over[2])
            });
            let message = *refused
                .expect_err("one past the limit was taken")
                .downcast::<String>()
                .unwrap();
            assert!(
                message.contains(&format!("{what}={}", over[i])),
                "{message}"
            );
        }
    }

    #[test]
    fn a_fused_residual_takes_one_row_and_refuses_two() {
        assert_residual_rows("linear_mmv_mrow_fuseq_at", true, 1);
        assert_residual_rows("linear_mmv_mrow_fuseq_at", false, 2);
        let refused =
            std::panic::catch_unwind(|| assert_residual_rows("linear_mmv_mrow_fuseq_at", true, 2));
        assert!(
            refused.is_err(),
            "a fused residual on two rows was let through"
        );
    }

    #[test]
    fn block_alignment_takes_aligned_and_refuses_off_grid() {
        for (in_f, w_base, align) in [
            (64, 0, 64),
            (128, 64, 64),
            (128, 128, 128),
            (256, 0, 256),
            (512, 256, 256),
        ] {
            check_block_align("test_kernel", in_f, w_base, align)
                .expect("aligned block shape should pass");
        }
        for (in_f, w_base, align, needle) in [
            (0, 0, 64, "in_f=0"),
            (96, 0, 64, "in_f=96"),
            (192, 0, 128, "in_f=192"),
            (128, 0, 256, "in_f=128"),
            (64, 32, 64, "w_base=32"),
            (128, 64, 128, "w_base=64"),
            (256, 128, 256, "w_base=128"),
        ] {
            let err = check_block_align("test_kernel", in_f, w_base, align)
                .expect_err("off-grid block shape must be refused")
                .to_string();
            assert!(err.contains("test_kernel") && err.contains(needle), "{err}");
        }
    }

    #[test]
    fn f32_mo_alignment_takes_aligned_and_refuses_off_grid() {
        for (in_f, addr) in [(4, 0), (256, 16), (12, 0x1000)] {
            check_f32_mo_align("linear_f32_mo_at", in_f, addr)
                .expect("aligned f32_mo shape should pass");
        }
        for (in_f, addr, needle) in [
            (0, 16, "in_f=0"),
            (3, 0, "in_f=3"),
            (6, 16, "in_f=6"),
            (4, 4, "arena_addr=0x4"),
            (256, 0x1008, "arena_addr=0x1008"),
        ] {
            let err = check_f32_mo_align("linear_f32_mo_at", in_f, addr)
                .expect_err("off-grid f32_mo shape must be refused")
                .to_string();
            assert!(
                err.contains("linear_f32_mo_at") && err.contains(needle),
                "{err}"
            );
        }
    }

    #[test]
    fn kq_fma_gemm_alignment_takes_aligned_and_refuses_off_grid() {
        for (k, n, bn, w_base, splits, block) in [
            (256, 64, 64, 0, 1, 256),
            (512, 128, 64, 256, 2, 256),
            (1024, 32, 32, 512, 4, 256),
            (896, 64, 64, 32, 4, 32),
            (1152, 128, 64, 0, 4, 32),
        ] {
            check_kq_fma_gemm_align(
                "kq_fma_gemm",
                KqFmaAlign {
                    k,
                    n,
                    bn,
                    w_base,
                    splits,
                    block,
                },
            )
            .expect("aligned kq_fma_gemm shape should pass");
        }
        for (k, n, bn, w_base, splits, block, needle) in [
            (256, 64, 0, 0, 1, 256, "bn=0"),
            (256, 0, 64, 0, 1, 256, "n=0"),
            (256, 96, 64, 0, 1, 256, "n=96"),
            (0, 64, 64, 0, 1, 256, "k=0"),
            (128, 64, 64, 0, 1, 256, "k=128"),
            (896, 64, 64, 0, 1, 256, "k=896"),
            (896, 64, 64, 16, 1, 32, "w_base=16"),
            (256, 64, 64, 128, 1, 256, "w_base=128"),
            (256, 64, 64, 0, 0, 256, "splits=0"),
            (256, 64, 64, 0, 2, 256, "splits=2"),
            (768, 64, 64, 0, 2, 256, "splits=2"),
            (896, 64, 64, 0, 8, 32, "splits=8"),
            (256, 64, 64, 0, usize::MAX, 256, "splits="),
        ] {
            let err = check_kq_fma_gemm_align(
                "kq_fma_gemm",
                KqFmaAlign {
                    k,
                    n,
                    bn,
                    w_base,
                    splits,
                    block,
                },
            )
            .expect_err("off-grid kq_fma_gemm shape must be refused")
            .to_string();
            assert!(err.contains("kq_fma_gemm") && err.contains(needle), "{err}");
        }
    }

    /// The limits bound the kernels only while the shaders size their arrays by them.
    #[test]
    fn the_multi_row_shaders_size_their_rows_by_the_generated_limits() {
        for (src, wants) in [
            (
                include_str!("../../shaders/native_gemv_mrow.comp"),
                &[
                    "#include \"params.glsl\"",
                    "#define MRV GEMV_MROW_ROWS\n#endif\nconst uint MR = MRV;",
                    "shared float part[MR * P_WARPS];",
                    "part[r * P_WARPS + gl_SubgroupID] = sg;",
                    "for (uint s = 0u; s < P_WARPS; s++)",
                    "float acc[MR];",
                ][..],
            ),
            (
                include_str!("../../shaders/native_gemv_bf16.comp"),
                &[
                    "#include \"params.glsl\"",
                    "#define MRV GEMV_MROW_ROWS\n#endif\nconst uint MR = MRV;",
                    "shared float part[NR * MR * P_WARPS];",
                    "shared float part[MR * P_WARPS];",
                    "part[ACC_OF(r) * P_WARPS + gl_SubgroupID] = sg;",
                    "part[r * P_WARPS + gl_SubgroupID] = sg;",
                    "float acc[NR * MR];",
                    "float acc[MR];",
                ][..],
            ),
            (
                include_str!("../../shaders/native_mmv_mrow.comp"),
                &[
                    "#include \"params.glsl\"",
                    "#define MRV MMV_MROW_ROWS\n#endif\nconst uint MR = uint(MRV);",
                    "shared float part[2u * MR * P_WARPS];",
                    "part[r * P_WARPS + gl_SubgroupID] = s0;",
                    "part[(MR + r) * P_WARPS + gl_SubgroupID] = s1;",
                    "for (uint s = 0u; s < P_WARPS; s++)",
                    "shared float part4[4u * MR * 2u];",
                    "float acc[MR];",
                    "float acc0[MR];",
                    "float acc1[MR];",
                ][..],
            ),
        ] {
            // A Windows checkout ends these lines in `\r\n`.
            let src = src.replace("\r\n", "\n");
            for want in wants {
                assert!(src.contains(want), "a multi-row shader lacks `{want}`");
            }
        }
    }
}
