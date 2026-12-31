//! `Op::Linear` and the GEMM routes it chooses between.

use super::*;
use crate::kernels::{PQ1_0_QK, PQ2_0_QK, Q1_0_QK, Q2_0_QK};
use infr_core::decode_spec::block_layout;

/// Weight rows one task of [`CpuBackend::add_hi`] takes on an o-major output.
const HI_ROWS: usize = 64;

/// Fewest weight rows a single-token `Op::Linear` task claims: a row's dot is well under a
/// microsecond, so fewer would make the shared task cursor the bottleneck.
const DECODE_ROWS_MIN: usize = 16;

/// Most weight rows a single-token `Op::Linear` task claims: fewer make the tasks contend for the
/// shared cursor, and many more leave too few tasks to balance. Sizing by shape up to this cap does
/// at least as well as a fixed size.
const DECODE_ROWS_MAX: usize = 128;

/// A prefill batch kernel on the native-32-block activation ([`Q8x32`]): `kernel(row, q8s, in_f,
/// out)` writes `out[r]` for each `q8s[r]`.
pub type Blk32Batch = fn(&[u8], &[Q8x32], usize, &mut [f32]);

/// The [`Q8x32`]-activation batch kernel an `Op::Linear` of `dt` over `in_f` inputs takes, at one
/// row and at several, or `None` when it takes the 256-superblock [`Q8`] or a float route: the
/// native-32-block formats (64-block for Q2_0, PQ1_0 and NVFP4, 128-block for PQ2_0, PTQ1_0 and
/// Q1_0, whose blocks span several activation blocks) on an `in_f` of whole blocks, and Q8_0 where
/// [`q8_0_needs_blk32`].
pub fn blk32_batch<const CAPPED: bool>(dt: DType, in_f: usize) -> Option<Blk32Batch> {
    // Whole weight blocks of `dt`: each kernel below drops a partial one.
    let whole = in_f.is_multiple_of(block_layout(dt).0);
    Some(match dt {
        DType::Q8_0 if q8_0_needs_blk32(dt, in_f) => vec_dot_q8_0_32_batch::<CAPPED>,
        DType::Q5_0 if whole => vec_dot_q5_0_32_batch::<CAPPED>,
        DType::Q5_1 if whole => vec_dot_q5_1_32_batch::<CAPPED>,
        DType::Q4_0 if whole => vec_dot_q4_0_32_batch::<CAPPED>,
        DType::Q4_1 if whole => vec_dot_q4_1_32_batch::<CAPPED>,
        DType::Iq4Nl if whole => vec_dot_iq4nl_32_batch::<CAPPED>,
        DType::Mxfp4 if whole => vec_dot_mxfp4_32_batch::<CAPPED>,
        DType::Q2_0 if whole => vec_dot_q2_0_batch::<CAPPED, Q2_0_QK>,
        DType::Pq2_0 if whole => vec_dot_q2_0_batch::<CAPPED, PQ2_0_QK>,
        DType::Ptq1_0 if whole => vec_dot_ptq1_0_batch::<CAPPED>,
        DType::Q1_0 if whole => vec_dot_q1_0_batch::<CAPPED, Q1_0_QK>,
        DType::Pq1_0 if whole => vec_dot_q1_0_batch::<CAPPED, PQ1_0_QK>,
        DType::Nvfp4 if whole => vec_dot_nvfp4_batch::<CAPPED>,
        _ => return None,
    })
}

/// How a fused residual `Op::Add` folds into an `Op::Linear`'s output.
#[derive(Clone, Copy)]
pub(super) enum ResidualAdd<'a> {
    /// Standalone `Op::Linear`: overwrite `out`.
    None,
    /// `out` already holds the residual; replace each element with
    /// `fusion::add_ordered(dot, out[i], dst_is_a)`.
    InPlace { dst_is_a: bool },
    /// Read the residual from `res` and write `fusion::add_ordered(dot, res[i], dst_is_a)`.
    OutOfPlace { res: &'a [f32], dst_is_a: bool },
}
/// What the steps of one `Op::Linear` share.
pub(super) struct LinearArgs<'a> {
    pub(super) dt: DType,
    /// The weight's `out_f` rows, `bpr` bytes each.
    pub(super) wbytes: &'a [u8],
    pub(super) bpr: usize,
    /// The activations, `m × in_f`.
    pub(super) xs: &'a [f32],
    pub(super) m: usize,
    pub(super) in_f: usize,
    pub(super) out_f: usize,
    /// The op's index in its graph, which names it in a refusal.
    pub(super) op_idx: usize,
    pub(super) dots: Dots,
}

impl<'a> LinearArgs<'a> {
    /// Weight row `o`.
    fn row(&self, o: usize) -> &'a [u8] {
        &self.wbytes[o * self.bpr..o * self.bpr + self.bpr]
    }
}

/// Whether this is a Q8_0 weight that must take the [`Q8x32`] activation. Q8_0 is a native
/// 32-block weight, so its `in_f` can be a multiple of 32 but not of 256 (e.g. gemma3-1b's
/// 1152-dim projections), and the 256-superblock [`Q8`] kernels silently drop that tail. Every
/// other format that takes [`Q8`] has a 256-element weight block, so its `in_f` is always a
/// multiple of 256.
fn q8_0_needs_blk32(dt: DType, in_f: usize) -> bool {
    dt == DType::Q8_0 && !in_f.is_multiple_of(256)
}

/// Whether an `Op::Linear` of `dt` over `in_f` inputs takes the 32-element activation ([`Q8x32`])
/// and the native-block int8 kernels that read it.
pub(super) fn takes_q8_32(dt: DType, in_f: usize) -> bool {
    blk32_batch::<false>(dt, in_f).is_some()
}

/// Whether an `Op::Linear` of `dt` over `in_f` inputs takes the 256-element activation ([`Q8`])
/// and the int8 kernels that read it.
pub(super) fn takes_q8(dt: DType, in_f: usize) -> bool {
    matches!(
        dt,
        DType::Q4K
            | DType::Q6K
            | DType::Q8_0
            | DType::Q5K
            | DType::Iq4Xs
            | DType::Iq2S
            | DType::Iq2Xs
            | DType::Iq2Xxs
            | DType::Iq1S
            | DType::Iq1M
            | DType::Iq3S
            | DType::Iq3Xxs
            | DType::Q2K
            | DType::Q3K
            | DType::Tq2_0
            | DType::Tq1_0
    ) && !q8_0_needs_blk32(dt, in_f)
}

/// The blocking of the per-row batch kernels: one weight row per unit.
fn per_row_blocks(
    tiling: &prefill::Tiling,
    l: &LinearArgs<'_>,
    token_bytes: usize,
) -> prefill::Blocks {
    let LinearArgs {
        dt, bpr, m, out_f, ..
    } = *l;
    tiling.blocks_for(
        "per-row batch",
        dt,
        prefill::Shape {
            units: out_f,
            unit_rows: 1,
            unit_bytes: bpr,
            token_bytes,
            tile: 1,
            kernel: prefill::Kernel::Fixed,
            m,
        },
    )
}

/// Whether Q8_0 prefill takes the decode-once route ([`CpuBackend::linear_rows`]) at this tier:
/// below AVX-512 only. On Llama-3.2-1B at AVX2 it trades a small loss on short prompts for a
/// larger gain on long ones, which the owner accepted, since deep prefill is where speed matters
/// more. At AVX-512 it lost at both prompt sizes on a Ryzen 5 7600, so it keeps the batch
/// kernel's fixed schedule there. The figures are in `docs/perf/cpu.md`.
#[cfg(target_arch = "x86_64")]
pub fn q8_0_decodes_once<const CAPPED: bool>() -> bool {
    !simd::avx512::<CAPPED>()
}

/// Whether a prefill `Op::Linear` of `m` tokens over this weight runs on
/// [`CpuBackend::linear_packed`]: Q4_K, Q5_K or Q6_K with at least one full 8-row group, at
/// least [`repack::packed_min_tokens`] tokens, at the AVX-512 VNNI tier.
#[cfg(target_arch = "x86_64")]
fn linear_packed_ok<const CAPPED: bool>(dt: DType, in_f: usize, out_f: usize, m: usize) -> bool {
    matches!(dt, DType::Q4K | DType::Q5K | DType::Q6K)
        && out_f >= 8
        && in_f.is_multiple_of(256)
        && m >= repack::packed_min_tokens(dt)
        && simd::vnni::<CAPPED>()
}

/// The packed GEMM is x86_64-only, so off it no Linear takes that route.
#[cfg(not(target_arch = "x86_64"))]
const fn linear_packed_ok<const CAPPED: bool>(
    _dt: DType,
    _in_f: usize,
    _out_f: usize,
    _m: usize,
) -> bool {
    false
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl CpuBackend {
    /// Add each activation row's sparse part ([`Q8::hi`], [`vec_dot_hi`]) into a prefill
    /// `Op::Linear`'s o-major output `out` (`out[o * m + r]`) over the weight rows `wbytes`
    /// (`bpr` bytes each). Each value becomes `dense + vec_dot_hi(..)`, the one-row route's
    /// expression ([`HiBatch`] computes the same bits for many weight rows at once); rows with
    /// no sparse part are not touched, and when no row has one nothing runs. (The packed GEMM's
    /// row-major output takes its parts in [`Self::linear_packed`].)
    fn add_hi(
        &self,
        dt: DType,
        wbytes: &[u8],
        bpr: usize,
        in_f: usize,
        q8s: &[Q8],
        out: &mut [f32],
    ) {
        let Some(hb) = HiBatch::new(dt, in_f, q8s) else {
            return;
        };
        // Each task owns a run of whole weight rows' columns.
        let m = q8s.len();
        self.pool()
            .for_chunks_mut(out, HI_ROWS * m, 1, &|c, block| {
                hb.add_o_major(wbytes, bpr, c * HI_ROWS, block.len() / m, block, m);
            });
    }

    /// Same as [`Self::add_hi`] for the 32-element activation path ([`Q8x32::hi`],
    /// [`vec_dot_hi_32`]): no-op when no row has a sparse part.
    fn add_hi_32(
        &self,
        dt: DType,
        wbytes: &[u8],
        bpr: usize,
        in_f: usize,
        q8s: &[Q8x32],
        out: &mut [f32],
    ) {
        let Some(hb) = HiBatch32::new(dt, in_f, q8s) else {
            return;
        };
        let m = q8s.len();
        self.pool()
            .for_chunks_mut(out, HI_ROWS * m, 1, &|c, block| {
                hb.add_o_major(wbytes, bpr, c * HI_ROWS, block.len() / m, block, m);
            });
    }

    /// Record one `Op::Linear` for the test tap (`linear_tap`): the `rows` of its activation
    /// `l.xs` (`m × in_f`), its output `out` (`m × out_f`), and each row recomputed exactly from
    /// the weight rows `l.wbytes` (`l.bpr` bytes each, stored as `l.dt`).
    fn tap_linear(&self, l: &LinearArgs<'_>, out: &[f32], rows: &[usize]) {
        let LinearArgs {
            dt,
            wbytes,
            bpr,
            xs,
            m,
            in_f,
            out_f,
            op_idx,
            ..
        } = *l;
        // Each row as it is, and after a round trip through each production
        // activation quantizer.
        let variants: Vec<[Vec<f32>; 3]> = rows
            .iter()
            .map(|&r| {
                let x = &xs[r * in_f..r * in_f + in_f];
                [
                    x.to_vec(),
                    quant::dequantize_q8(&quantize_q8(x)),
                    quant::dequantize_q8_32(&quantize_q8_32(x)),
                ]
            })
            .collect();
        let exact: Vec<Vec<[f64; 3]>> = self.pool().collect(out_f, &|o| {
            let w = bytes_to_f32(&wbytes[o * bpr..o * bpr + bpr], dt);
            let dot = |x: &[f32]| w.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum();
            variants
                .iter()
                .map(|v| [dot(&v[0]), dot(&v[1]), dot(&v[2])])
                .collect()
        });
        let rows = rows
            .iter()
            .enumerate()
            .map(|(k, &r)| linear_tap::TappedRow {
                row: r,
                x: xs[r * in_f..r * in_f + in_f].to_vec(),
                out: out[r * out_f..r * out_f + out_f].to_vec(),
                exact: exact.iter().map(|e| e[k][0]).collect(),
                exact_q256: exact.iter().map(|e| e[k][1]).collect(),
                exact_q32: exact.iter().map(|e| e[k][2]).collect(),
            })
            .collect();
        linear_tap::record(linear_tap::TappedLinear {
            op_idx,
            dtype: dt,
            m,
            in_f,
            out_f,
            rows,
        });
    }

    /// Prefill `Op::Linear` on the packed VNNI GEMM (see [`linear_packed_ok`]): `out` is the
    /// row-major `[m, out_f]` result, written in full. Each task packs its 8-row groups into its
    /// thread's scratch groups and runs the GEMM over the tokens in [`prefill`]'s blocking: the
    /// pack costs one pass over the groups' weights, which the tokens of a span share, and
    /// nothing is held past the call. The
    /// `out_f % 8` tail rows take the per-row batch kernels. Every kernel here is bit-identical
    /// to the single-token one, so the result does not depend on the route. Rows with a sparse
    /// activation part ([`Q8::hi`]) get it added as every route adds it (`dense +
    /// vec_dot_hi(..)`, through [`HiBatch`]).
    #[cfg(target_arch = "x86_64")]
    #[expect(
        clippy::too_many_arguments,
        reason = "dtype, weight bytes, shape, quantized activations, output slice, and optional fused residual"
    )]
    fn linear_packed<const CAPPED: bool>(
        &self,
        dt: DType,
        wbytes: &[u8],
        in_f: usize,
        out_f: usize,
        q8s: &[Q8],
        out: &mut [f32],
        add_res: Option<(&[f32], bool)>,
    ) {
        assert!(
            simd::vnni::<CAPPED>(),
            "linear_packed: the packed GEMM needs AVX-512BW and AVX-512 VNNI, which this CPU or its \
             tier ceiling lacks"
        );
        let m = q8s.len();
        assert_eq!(out.len(), m * out_f);
        let (nb, bpr, groups) = (in_f / 256, wbytes.len() / out_f, out_f / 8);
        let gout = repack::GemmOut::row_major(out, out_f);
        let tile = self.packed_tile();
        let b = self.tiling().blocks_for(
            "packed GEMM",
            dt,
            prefill::Shape {
                units: groups,
                unit_rows: 8,
                unit_bytes: repack::packed_group_bytes(dt, nb),
                token_bytes: q8s[0].bytes(),
                tile: tile.tokens(),
                kernel: prefill::Kernel::Packed,
                m,
            },
        );
        let rows = |g: usize| -> [&[u8]; 8] {
            std::array::from_fn(|i| &wbytes[(8 * g + i) * bpr..(8 * g + i + 1) * bpr])
        };
        for span in b.spans(m) {
            let (q8span, sout) = (&q8s[span.clone()], gout.tokens_from(span.start));
            // The sparse activation parts ([`HiBatch`]): each GEMM task adds them to its own
            // groups' results while it holds those weight rows, so they read no weight memory
            // again.
            let hb = HiBatch::new(dt, in_f, q8span);
            self.pool().run(b.tasks(groups), &|task| {
                let gs = b.task_units(task, groups);
                // SAFETY: the `assert!` at the top of this function checked AVX-512BW + VNNI; each
                // task writes only its own groups' rows `8 * gs.start..8 * gs.end` of `out`, which
                // outlives the `run`.
                unsafe {
                    repack::pack_and_gemm_groups(
                        dt,
                        &rows,
                        gs.clone(),
                        nb,
                        q8span,
                        b.token_blocks(0..span.len()),
                        sout,
                        tile,
                    )
                };
                if let Some(hb) = &hb {
                    // One allocation per task (`chunk_len` i32s: 16 per distinct element and
                    // block); the thread-local scratch (`moe::with_block_scratch`) holds f32s, so
                    // is not reused.
                    let mut tab = vec![0i32; hb.chunk_len()];
                    for g in gs.clone() {
                        hb.for_group(wbytes, bpr, 8 * g, 8, &mut tab, |r, acc| {
                            // SAFETY: as the GEMM's stores: this task's group, rows `8g..8g + 8`.
                            unsafe { sout.add8(8 * g, r, acc) }
                        });
                    }
                }
                // Fused residual add runs strictly AFTER both the dense GEMM and `HiBatch` so the
                // floating-point evaluation order `(dense + hi) + residual` stays bit-identical.
                if let Some((res, dst_is_a)) = add_res {
                    for r_local in 0..span.len() {
                        let base = (span.start + r_local) * out_f;
                        for o in 8 * gs.start..8 * gs.end {
                            // SAFETY: this task owns rows `8 * gs.start..8 * gs.end` of tokens
                            // `span` in `sout`.
                            unsafe { sout.add_ordered_at(o, r_local, res[base + o], dst_is_a) };
                        }
                    }
                }
            });
        }
        let tail = out_f - 8 * groups;
        if tail > 0 {
            let mut cols = vec![0f32; tail * m];
            self.pool().for_chunks_mut(&mut cols, m, 1, &|i, col| {
                let o = 8 * groups + i;
                let row = &wbytes[o * bpr..(o + 1) * bpr];
                match dt {
                    DType::Q4K => vec_dot_q4k_batch::<CAPPED>(row, q8s, in_f, col),
                    DType::Q5K => vec_dot_q5k_batch::<CAPPED>(row, q8s, in_f, col),
                    _ => vec_dot_q6k_batch::<CAPPED>(row, q8s, in_f, col),
                }
            });
            if let Some(hb) = &HiBatch::new(dt, in_f, q8s) {
                hb.add_o_major(wbytes, bpr, 8 * groups, tail, &mut cols, m);
            }
            for (i, col) in cols.chunks(m).enumerate() {
                for (r, &v) in col.iter().enumerate() {
                    let idx = r * out_f + 8 * groups + i;
                    out[idx] = match add_res {
                        Some((res, dst_is_a)) => fusion::add_ordered(v, res[idx], dst_is_a),
                        None => v,
                    };
                }
            }
        }
    }

    /// Prefill per-row `Op::Linear` on the decode-once kernels ([`kernels::rows`]) where `dt` has
    /// one at this tier and it pays: Q4_K and Q6_K (and Q8_0 where [`q8_0_decodes_once`] says so,
    /// below AVX-512) on `q8s` (the 256-element activation, empty when the route took
    /// the 32-element one), Q5_0 on `q8s32`. Writes every value of the o-major `out_t` in
    /// [`prefill::for_decoded_rows_mut`]'s blocking and returns true; returns false, writing
    /// nothing, where there is no such kernel, and the caller runs the batch kernels.
    #[cfg(target_arch = "x86_64")]
    fn linear_rows<'w, const CAPPED: bool>(
        &self,
        dt: DType,
        in_f: usize,
        q8s: &[Q8],
        q8s32: &[Q8x32],
        row: &(dyn Fn(usize) -> &'w [u8] + Sync),
        out_t: &mut [f32],
    ) -> bool {
        use kernels::rows::{Q4kRows, Q5_0Rows, Q6kRows, Q8_0Rows, RowDots};
        fn go<'w, K: RowDots>(
            be: &CpuBackend,
            dt: DType,
            k: Option<K>,
            row: &(dyn Fn(usize) -> &'w [u8] + Sync),
            acts: &[K::Act],
            out_t: &mut [f32],
        ) -> bool {
            let Some(k) = k else { return false };
            prefill::for_decoded_rows_mut(be.pool(), be.tiling(), dt, &k, row, acts, out_t);
            #[cfg(test)]
            be.decoded_linears
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        }
        match dt {
            DType::Q8_0 if !q8s.is_empty() && q8_0_decodes_once::<CAPPED>() => {
                go(self, dt, Q8_0Rows::<CAPPED>::new(in_f), row, q8s, out_t)
            }
            DType::Q4K if !q8s.is_empty() => {
                go(self, dt, Q4kRows::<CAPPED>::new(in_f), row, q8s, out_t)
            }
            DType::Q6K if !q8s.is_empty() => {
                go(self, dt, Q6kRows::<CAPPED>::new(in_f), row, q8s, out_t)
            }
            DType::Q5_0 if !q8s32.is_empty() => {
                go(self, dt, Q5_0Rows::<CAPPED>::new(in_f), row, q8s32, out_t)
            }
            _ => false,
        }
    }

    /// Off x86-64 there are no decode-once kernels: every per-row route runs the batch kernels.
    #[cfg(not(target_arch = "x86_64"))]
    fn linear_rows<'w, const CAPPED: bool>(
        &self,
        _dt: DType,
        _in_f: usize,
        _q8s: &[Q8],
        _q8s32: &[Q8x32],
        _row: &(dyn Fn(usize) -> &'w [u8] + Sync),
        _out_t: &mut [f32],
    ) -> bool {
        false
    }
}

impl CpuBackend {
    pub(super) fn op_linear<const CAPPED: bool>(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            q8_cache,
            q8_32_cache,
            fusion,
            dots,
            emu,
            op_idx,
            reference,
            ..
        } = cx;
        let linear_emu = self.linear_emu_reader(emu);
        let min_err = |op_idx: usize| self.min_err_mapper(op_idx);
        let Op::Linear {
            x,
            weight: w,
            dst,
            m,
            in_f,
            out_f,
            w_off,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Linear` here")
        };
        let (m, in_f, out_f) = (m as usize, in_f as usize, out_f as usize);
        // The row size below is the weight's bytes over its rows: an empty weight has neither.
        if in_f == 0 || g.desc(w).numel() == 0 {
            let name = g.tensors[w.0 as usize]
                .label
                .as_deref()
                .map_or_else(|| format!("tensor {}", w.0), |l| format!("{l:?}"));
            return Err(infr_core::error::Error::Backend(format!(
                "cpu backend: Op::Linear (op {op_idx}) reads the empty weight {name}"
            )));
        }
        // Stream the (row-major [out_f, in_f]) weight one row at a time straight from the
        // mmap, dequantizing inside the dot — no full f32 materialization. GGUF rows are
        // block-aligned, so each row is an equal `bytes/out_f` slice. Output rows are
        // independent → fan out over the backend's pool.
        let buf = bound(g, bindings, w)?;
        let bytes = cpu_buf(buf).read();
        let dt = g.desc(w).dtype;
        // `w_off` (elements, row-aligned) selects a projection's rows inside a
        // CONCATENATED weight (fused QKV): total rows = declared numel / in_f.
        let total_rows = g.desc(w).numel() / in_f;
        let bpr = bytes.len() / total_rows; // bytes per weight row
        let row0 = w_off as usize / in_f;
        let wbytes: &[u8] = &bytes[row0 * bpr..(row0 + out_f) * bpr];
        // The prefill routes size their blocks off the first token, and there is none here.
        if m == 0 {
            rc.set(vals, dst.0 as usize, Vec::new());
            return Ok(());
        }
        let fused_add = fusion.and_then(|f| f.linear_add.get(&op_idx).copied());
        let final_dst = fused_add.map_or(dst, |fa| fa.dst);
        // The test tap (`linear_tap`): the rows it wants, `None` when it is off.
        let tap_rows = linear_tap::wanted(m);
        // REFERENCE mode (see `CpuBackend::reference`): decode the weight row to f32 and
        // take a plain f32 dot, so the ONLY error is the weight's own quantization —
        // the int8-activation kernels below carry ~4e-3 relative error, which flips
        // greedy tokens at Q2_K. The float dtypes already take an exact dot, so they
        // stay on their (identical, faster) production arms.
        // An emulated reference (`CpuBackend::reference_emulating`) takes this arm for
        // every dtype its table rounds anything for, and for every dtype under a
        // non-default `SumOrder`.
        let lemu = linear_emu(op_idx, Part::Whole)?;
        let kernel_arm = match emu {
            Some((e, phase, id, forward)) => e
                .int8_arm(phase, id, forward, op_idx as u32, lemu)
                .map_err(min_err(op_idx))?,
            None => None,
        };
        let order = emu.map(|(e, ..)| e.sum_order());
        let reversed = order == Some(emulation::SumOrder::Reversed);
        // Any other non-default order sums through `SumOrder::explicit_dot`.
        let explicit = order.filter(|o| o.is_explicit());
        if let Some(arm) = kernel_arm {
            let xs = &vals[x.0 as usize];
            let args = LinearArgs {
                dt,
                wbytes,
                bpr,
                xs,
                m,
                in_f,
                out_f,
                op_idx,
                dots,
            };
            let mut out = rc.for_overwrite(m * out_f);
            arm.linear(
                self.pool(),
                dt,
                (wbytes, bpr),
                xs,
                (m, in_f, out_f),
                &mut out,
            )
            .map_err(min_err(op_idx))?;
            if let Some(rows) = &tap_rows {
                self.tap_linear(&args, &out, rows);
            }
            rc.set(vals, dst.0 as usize, out);
            return Ok(());
        }
        if reference
            && (!matches!(dt, DType::F32 | DType::F16 | DType::Bf16)
                || !lemu.is_identity(dt)
                || reversed
                || explicit.is_some())
        {
            let xs = &vals[x.0 as usize];
            let args = LinearArgs {
                dt,
                wbytes,
                bpr,
                xs,
                m,
                in_f,
                out_f,
                op_idx,
                dots,
            };
            let mut out = rc.for_overwrite(m * out_f);
            let add = match fused_add {
                Some(fa) => ResidualAdd::OutOfPlace {
                    res: &vals[fa.residual.0 as usize],
                    dst_is_a: fa.dst_is_a,
                },
                None => ResidualAdd::None,
            };
            self.linear_reference(&args, lemu, reversed, explicit, rc, &mut out, add)?;
            if let Some(rows) = &tap_rows {
                self.tap_linear(&args, &out, rows);
            }
            rc.set(vals, final_dst.0 as usize, out);
            return Ok(());
        }

        // Resolve or quantize int8 activations before borrowing `vals` mutably for in-place
        // fused residual addition. When `x` was produced by a `QuantOnly` fused op, `q8_cache` /
        // `q8_32_cache` already holds the exact rows and `vals[x]` is not touched.
        let use_q8 = takes_q8(dt, in_f);
        let blk32 = (!use_q8).then(|| blk32_batch::<CAPPED>(dt, in_f)).flatten();
        let mut owned_q8: Option<Vec<Q8>> = None;
        let mut owned_q8_32: Option<Vec<Q8x32>> = None;
        if use_q8 {
            let hit = matches!(
                q8_cache[x.0 as usize].as_ref(),
                Some((ci, v)) if *ci == in_f && v.len() == m
            );
            if !hit {
                let xs = &vals[x.0 as usize];
                let q8s = if m == 1 {
                    vec![quantize_q8(&xs[..in_f])]
                } else {
                    // Parallel: serially this collect is real work per Linear while the other
                    // threads idle. Rows are independent and the indexed collect preserves their
                    // order, so the result is bit-identical.
                    self.pool()
                        .collect(m, &|r| quantize_q8(&xs[r * in_f..r * in_f + in_f]))
                };
                if fusion.is_some_and(|f| f.cache_q8_on_read.contains(&op_idx)) {
                    q8_cache[x.0 as usize] = Some((in_f, q8s));
                } else {
                    owned_q8 = Some(q8s);
                }
            }
        } else if blk32.is_some() {
            let hit = matches!(
                q8_32_cache[x.0 as usize].as_ref(),
                Some((ci, v)) if *ci == in_f && v.len() == m
            );
            if !hit {
                let xs = &vals[x.0 as usize];
                let q8s32 = if m == 1 {
                    vec![quantize_q8_32(&xs[..in_f])]
                } else {
                    self.pool()
                        .collect(m, &|r| quantize_q8_32(&xs[r * in_f..r * in_f + in_f]))
                };
                if fusion.is_some_and(|f| f.cache_q8_32_on_read.contains(&op_idx)) {
                    q8_32_cache[x.0 as usize] = Some((in_f, q8s32));
                } else {
                    owned_q8_32 = Some(q8s32);
                }
            }
        }
        let q8_slice: Option<&[Q8]> = if use_q8 {
            owned_q8
                .as_deref()
                .or_else(|| q8_cache[x.0 as usize].as_ref().map(|(_, v)| v.as_slice()))
        } else {
            None
        };
        let q8_32_slice: Option<&[Q8x32]> = if blk32.is_some() {
            owned_q8_32.as_deref().or_else(|| {
                q8_32_cache[x.0 as usize]
                    .as_ref()
                    .map(|(_, v)| v.as_slice())
            })
        } else {
            None
        };

        // Determine whether prefill will take the packed VNNI route (which overwrites `out` via
        // `store8`, so it cannot mutate `vals[residual]` in place).
        let packed = m > 1 && linear_packed_ok::<CAPPED>(dt, in_f, out_f, m);
        #[cfg(test)]
        let packed = packed && !self.per_row_only.load(std::sync::atomic::Ordering::Relaxed);

        let can_in_place = fused_add.is_some_and(|fa| {
            !packed
                && fa.dst == fa.residual
                && (fa.dst != x || q8_slice.is_some() || q8_32_slice.is_some())
                && vals[fa.dst.0 as usize].len() == m * out_f
        });

        if can_in_place {
            let fa = fused_add.expect("checked above");
            let add = ResidualAdd::InPlace {
                dst_is_a: fa.dst_is_a,
            };
            if fa.dst != x {
                let (xs, out) = borrow_two_mut(vals, x.0 as usize, fa.dst.0 as usize);
                let args = LinearArgs {
                    dt,
                    wbytes,
                    bpr,
                    xs,
                    m,
                    in_f,
                    out_f,
                    op_idx,
                    dots,
                };
                if m == 1 {
                    self.linear_one_token::<CAPPED>(&args, q8_slice, blk32, q8_32_slice, out, add);
                } else {
                    self.linear_prefill::<CAPPED>(
                        &args,
                        q8_slice,
                        blk32,
                        q8_32_slice,
                        packed,
                        rc,
                        out,
                        add,
                    );
                }
            } else {
                // `fa.dst == x`, safe because `q8_slice` or `q8_32_slice` supplies the input.
                let out = &mut vals[fa.dst.0 as usize];
                let args = LinearArgs {
                    dt,
                    wbytes,
                    bpr,
                    xs: &[],
                    m,
                    in_f,
                    out_f,
                    op_idx,
                    dots,
                };
                if m == 1 {
                    self.linear_one_token::<CAPPED>(&args, q8_slice, blk32, q8_32_slice, out, add);
                } else {
                    self.linear_prefill::<CAPPED>(
                        &args,
                        q8_slice,
                        blk32,
                        q8_32_slice,
                        packed,
                        rc,
                        out,
                        add,
                    );
                }
            }
            return Ok(());
        }

        let xs = &vals[x.0 as usize];
        let args = LinearArgs {
            dt,
            wbytes,
            bpr,
            xs,
            m,
            in_f,
            out_f,
            op_idx,
            dots,
        };
        let add = match fused_add {
            Some(fa) => ResidualAdd::OutOfPlace {
                res: &vals[fa.residual.0 as usize],
                dst_is_a: fa.dst_is_a,
            },
            None => ResidualAdd::None,
        };
        let mut out = rc.for_overwrite(m * out_f);
        // One token (decode) is the hot path.
        if m == 1 {
            self.linear_one_token::<CAPPED>(&args, q8_slice, blk32, q8_32_slice, &mut out, add);
        } else {
            self.linear_prefill::<CAPPED>(
                &args,
                q8_slice,
                blk32,
                q8_32_slice,
                packed,
                rc,
                &mut out,
                add,
            );
        }
        if let Some(rows) = &tap_rows {
            self.tap_linear(&args, &out, rows);
        }
        rc.set(vals, final_dst.0 as usize, out);
        Ok(())
    }

    /// The reference arm: each weight row decoded to f32 and summed against the activations in
    /// the order asked for (`reversed`, `explicit`), with both rounded and the min corrections
    /// added as `lemu` says, then transposed into the row-major `out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "linear args, emulation params, recycler, output, and optional fused residual"
    )]
    pub(super) fn linear_reference(
        &self,
        l: &LinearArgs<'_>,
        lemu: LinearEmu,
        reversed: bool,
        explicit: Option<emulation::SumOrder>,
        rc: &mut recycle::Recycler,
        out: &mut [f32],
        add: ResidualAdd<'_>,
    ) -> Result<()> {
        let LinearArgs {
            dt,
            xs,
            m,
            in_f,
            out_f,
            op_idx,
            dots,
            ..
        } = *l;
        let emu_xs = lemu
            .activations(dt, in_f, xs)
            .map_err(self.emu_err_mapper())?;
        let xd: &[f32] = emu_xs.as_deref().unwrap_or(xs);
        // `SumOrder::Reversed`: the same dot over both operands reversed along K.
        let xd_rev: Option<Vec<f32>> = reversed.then(|| {
            xd.chunks_exact(in_f)
                .flat_map(|x| x.iter().rev().copied())
                .collect()
        });
        let xd: &[f32] = xd_rev.as_deref().unwrap_or(xd);
        let min_corr = lemu
            .min_corrections(dt, in_f, xs)
            .map_err(self.min_err_mapper(op_idx))?;
        let mut out_t = rc.zeroed(out_f * m);
        self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
            let row = l.row(o);
            let mut wf = bytes_to_f32(row, dt);
            lemu.round_weights(&mut wf);
            if reversed {
                wf.reverse();
            }
            for r in 0..m {
                let xr = &xd[r * in_f..r * in_f + in_f];
                chunk[r] = match explicit {
                    Some(o) => o.explicit_dot(&wf, xr).expect("an explicit order"),
                    None => dots.dot(&wf, xr),
                };
            }
            if let Some(c) = &min_corr {
                emulation::add_min_term(dt, row, in_f, c, chunk);
            }
        });
        self.transpose_o_major_add(&out_t, m, out_f, out, add);
        rc.give(out_t);
        Ok(())
    }

    /// `Op::Linear` of one token: `out` is its `out_f` values. Dispatches on the weight dtype to
    /// the fastest per-row kernel: integer Q8×Q4_K/Q6_K dots (quantize the activation once),
    /// direct f16/bf16/f32 dots, else fall back to dequant-to-f32 + dot. All fan out over rows.
    fn linear_one_token<const CAPPED: bool>(
        &self,
        l: &LinearArgs<'_>,
        q8s: Option<&[Q8]>,
        blk32: Option<Blk32Batch>,
        q8s32: Option<&[Q8x32]>,
        out: &mut [f32],
        add: ResidualAdd<'_>,
    ) {
        let LinearArgs {
            dt,
            xs,
            in_f,
            out_f,
            dots,
            ..
        } = *l;
        let q8 = q8s.and_then(|s| s.first());
        // Rows per claimed task: enough tasks for every thread to take two,
        // but no smaller than `DECODE_ROWS_MIN` (per-row claims would be all
        // cursor contention) nor larger than `DECODE_ROWS_MAX`.
        let grain = (out_f / (2 * self.pool().threads())).clamp(DECODE_ROWS_MIN, DECODE_ROWS_MAX);
        self.pool().for_chunks_mut(out, 1, grain, &|o, dst_o| {
            let row = l.row(o);
            // The int8 kernels on the 256-element activation: the dense dot,
            // plus the sparse part's for a row that has one (`vec_dot_hi`).
            let dot = if let Some(q) = q8 {
                let dense = vec_dot_q8_any::<CAPPED>(dt, row, q, in_f);
                if q.hi.is_empty() {
                    dense
                } else {
                    dense + vec_dot_hi(dt, row, q, in_f)
                }
            } else if let (Some(kernel), Some(q)) = (blk32, q8s32) {
                let mut v = [0.0f32; 1];
                kernel(row, q, in_f, &mut v);
                if q[0].hi.is_empty() {
                    v[0]
                } else {
                    v[0] + vec_dot_hi_32(dt, row, &q[0], in_f)
                }
            } else {
                let xrow = &xs[..in_f];
                match dt {
                    DType::F32 => dots.dot(&f32_row(row), xrow),
                    DType::F16 => dots.dot_f16(row, xrow),
                    DType::Bf16 => dots.dot_bf16(row, xrow),
                    _ => dots.dot(&bytes_to_f32(row, dt), xrow),
                }
            };
            dst_o[0] = match add {
                ResidualAdd::None => dot,
                ResidualAdd::InPlace { dst_is_a } => fusion::add_ordered(dot, dst_o[0], dst_is_a),
                ResidualAdd::OutOfPlace { res, dst_is_a } => {
                    fusion::add_ordered(dot, res[o], dst_is_a)
                }
            };
        });
    }

    /// `Op::Linear` of several tokens: `out` is the row-major `[m, out_f]` result, written in
    /// full.
    #[expect(
        clippy::too_many_arguments,
        reason = "linear args, pre-quantized activations, blk32 kernel, packed flag, recycler, output, and residual"
    )]
    fn linear_prefill<const CAPPED: bool>(
        &self,
        l: &LinearArgs<'_>,
        q8_slice: Option<&[Q8]>,
        blk32: Option<Blk32Batch>,
        q8_32_slice: Option<&[Q8x32]>,
        packed: bool,
        rc: &mut recycle::Recycler,
        out: &mut [f32],
        add: ResidualAdd<'_>,
    ) {
        let LinearArgs {
            dt,
            wbytes,
            bpr,
            m,
            in_f,
            out_f,
            ..
        } = *l;
        let q8s: &[Q8] = q8_slice.unwrap_or(&[]);
        // AVX-512 VNNI: Q4_K, Q5_K and Q6_K run the packed 8-row GEMM straight
        // into the row-major output, with no o-major temp to transpose after.
        if packed {
            #[cfg(target_arch = "x86_64")]
            {
                let add_res = match add {
                    ResidualAdd::None => None,
                    ResidualAdd::OutOfPlace { res, dst_is_a } => Some((res, dst_is_a)),
                    ResidualAdd::InPlace { .. } => {
                        unreachable!("packed route never uses in-place residual")
                    }
                };
                self.linear_packed::<CAPPED>(dt, wbytes, in_f, out_f, q8s, out, add_res);
            }
            #[cfg(not(target_arch = "x86_64"))]
            unreachable!("linear_packed_ok is false off x86_64");
        } else {
            let mut out_t = rc.zeroed(out_f * m);
            let tiling = self.tiling();
            let row = |o: usize| l.row(o);
            // The 8- and 2-row Q4_K tiles share the activation loads across
            // their rows only at AVX-512; below it they are the per-row batch
            // kernel per row, so Q4_K takes the per-row route below instead: the
            // decode-once kernels at AVX2, the batch kernel at the scalar tier
            // and off x86-64.
            #[cfg(target_arch = "x86_64")]
            let q4k_tiles = dt == DType::Q4K && simd::avx512::<CAPPED>();
            #[cfg(not(target_arch = "x86_64"))]
            let q4k_tiles = false;
            if q4k_tiles && out_f >= 2 {
                self.linear_q4k_tiles::<CAPPED>(l, tiling, q8s, &mut out_t);
            } else if let Some(kernel) = blk32 {
                // The native-32-block weights, and Q8_0 where `q8_0_needs_blk32`,
                // on the Q8x32 activation.
                let q8s32 = q8_32_slice.expect("blk32 route quantized Q8x32 activations");
                if !self.linear_rows::<CAPPED>(dt, in_f, &[], q8s32, &row, &mut out_t) {
                    let b = per_row_blocks(tiling, l, q8s32[0].bytes());
                    prefill::for_blocks_mut(self.pool(), &mut out_t, m, 1, b, &|o, t, c| {
                        kernel(row(o), &q8s32[t.clone()], in_f, &mut c[t]);
                    });
                }
            } else if !self.linear_rows::<CAPPED>(dt, in_f, q8s, &[], &row, &mut out_t) {
                self.linear_per_row_batch::<CAPPED>(l, tiling, q8s, &mut out_t);
            }
            // The sparse activation parts (empty slice on routes that do not use that quantizer,
            // so nothing runs there).
            self.add_hi(dt, wbytes, bpr, in_f, q8s, &mut out_t);
            if let Some(q8s32) = q8_32_slice {
                self.add_hi_32(dt, wbytes, bpr, in_f, q8s32, &mut out_t);
            }
            self.transpose_o_major_add(&out_t, m, out_f, out, add);
            rc.give(out_t);
        }
    }

    /// Fill a prefill `Op::Linear`'s o-major `out_t` from Q4_K weights on the multi-row tiles.
    /// Takes `out_f >= 2`. The route is for AVX-512, where the tiles share the activation loads
    /// across their rows; below it they are correct but pointless.
    fn linear_q4k_tiles<const CAPPED: bool>(
        &self,
        l: &LinearArgs<'_>,
        tiling: &prefill::Tiling,
        q8s: &[Q8],
        out_t: &mut [f32],
    ) {
        let LinearArgs {
            dt,
            bpr,
            m,
            in_f,
            out_f,
            ..
        } = *l;
        let row = |o: usize| l.row(o);
        // For Q4_K, use 8-row tiling: each unit is 8 consecutive output rows,
        // and the kernel loads the Q8 activation zmm ONCE per (block,
        // nibble-pair), reusing it across all 8 weight rows. This is 4× less
        // activation traffic than the 2-row path and 8× less than the
        // single-row path. Remainder rows (out_f % 8) fall through to the
        // 2-row tile then the 1-row batch.
        if out_f >= 8 {
            let groups8 = out_f / 8;
            let rem = out_f % 8;
            let (g8_t, rest_t) = out_t.split_at_mut(groups8 * 8 * m);
            let b8 = tiling.blocks_for(
                "Q4_K 8-row tile",
                dt,
                prefill::Shape {
                    units: groups8,
                    unit_rows: 8,
                    unit_bytes: 8 * bpr,
                    token_bytes: q8s[0].bytes(),
                    tile: 1,
                    kernel: prefill::Kernel::Fixed,
                    m,
                },
            );
            prefill::for_blocks_mut(self.pool(), g8_t, m, 8, b8, &|g, t, dc| {
                let o = g * 8;
                let mut outs = dc.chunks_mut(m).map(|c| &mut c[t.clone()]);
                let outs: [&mut [f32]; 8] = std::array::from_fn(|_| outs.next().expect("8 rows"));
                vec_dot_q4k_batch8::<CAPPED>(
                    std::array::from_fn(|i| row(o + i)),
                    &q8s[t.clone()],
                    in_f,
                    outs,
                );
            });
            // Remainder: up to 7 rows → 2-row pairs, then at most 1 odd tail.
            let pairs_rem = rem / 2;
            let (g2_t, odd_t) = rest_t.split_at_mut(pairs_rem * 2 * m);
            if pairs_rem > 0 {
                self.pool().for_chunks_mut(g2_t, 2 * m, 1, &|pair, dc| {
                    let o = groups8 * 8 + pair * 2;
                    let (chunk_a, chunk_b) = dc.split_at_mut(m);
                    vec_dot_q4k_batch2::<CAPPED>(row(o), row(o + 1), q8s, in_f, chunk_a, chunk_b);
                });
            }
            if rem % 2 != 0 {
                vec_dot_q4k_batch::<CAPPED>(row(out_f - 1), q8s, in_f, odd_t);
            }
        } else {
            // Small out_f < 8: fall back to 2-row tile.
            let pairs = out_f / 2;
            let (even_t, odd_t) = out_t.split_at_mut(pairs * 2 * m);
            self.pool().for_chunks_mut(even_t, 2 * m, 1, &|pair, dc| {
                let o = pair * 2;
                let (chunk_a, chunk_b) = dc.split_at_mut(m);
                vec_dot_q4k_batch2::<CAPPED>(row(o), row(o + 1), q8s, in_f, chunk_a, chunk_b);
            });
            if out_f % 2 != 0 {
                vec_dot_q4k_batch::<CAPPED>(row(out_f - 1), q8s, in_f, odd_t);
            }
        }
    }

    /// Fill a prefill `Op::Linear`'s o-major `out_t` on the per-row batch kernel of its dtype:
    /// the int8 ones on `q8s`, the float ones on the activations as they are.
    fn linear_per_row_batch<const CAPPED: bool>(
        &self,
        l: &LinearArgs<'_>,
        tiling: &prefill::Tiling,
        q8s: &[Q8],
        out_t: &mut [f32],
    ) {
        let LinearArgs {
            dt,
            xs,
            m,
            in_f,
            dots,
            ..
        } = *l;
        let row = |o: usize| l.row(o);
        let token_bytes = q8s.first().map_or(4 * in_f, Q8::bytes);
        let b = per_row_blocks(tiling, l, token_bytes);
        prefill::for_blocks_mut(self.pool(), out_t, m, 1, b, &|o, t, c| {
            let (row, chunk) = (row(o), &mut c[t.clone()]);
            // Only the int8 arms take `q`: the float ones run on `xs`, and
            // `q8s` is empty for them.
            let q = || &q8s[t.clone()];
            let x = |r: usize| &xs[r * in_f..r * in_f + in_f];
            match dt {
                DType::Q4K => vec_dot_q4k_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Q6K => vec_dot_q6k_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Q8_0 => vec_dot_q8_0_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Q5K => vec_dot_q5k_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Q2K => vec_dot_q2k_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Q3K => vec_dot_q3k_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Iq4Xs => vec_dot_iq4xs_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Iq2S => vec_dot_iq2s_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Iq2Xs => vec_dot_iq2xs_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Iq2Xxs => vec_dot_iq2xxs_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Iq1S => vec_dot_iq1s_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Iq1M => vec_dot_iq1m_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Iq3S => vec_dot_iq3s_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Iq3Xxs => vec_dot_iq3xxs_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Tq2_0 => vec_dot_tq2_0_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::Tq1_0 => vec_dot_tq1_0_batch::<CAPPED>(row, q(), in_f, chunk),
                DType::F32 => {
                    let w32 = f32_row(row);
                    for (dst, r) in chunk.iter_mut().zip(t.clone()) {
                        *dst = dots.dot(&w32, x(r));
                    }
                }
                DType::F16 => {
                    for (dst, r) in chunk.iter_mut().zip(t.clone()) {
                        *dst = dots.dot_f16(row, x(r));
                    }
                }
                DType::Bf16 => {
                    for (dst, r) in chunk.iter_mut().zip(t.clone()) {
                        *dst = dots.dot_bf16(row, x(r));
                    }
                }
                _ => {
                    // Dequant the weight row once per token block.
                    let wf = bytes_to_f32(row, dt);
                    for (dst, r) in chunk.iter_mut().zip(t.clone()) {
                        *dst = dots.dot(&wf, x(r));
                    }
                }
            }
        });
    }

    /// Transpose the o-major `out_t[o * m + r]` into the row-major `out[r * out_f + o]`, parallel
    /// over the `m` output rows (each gathers its `out_f` values from the temp), optionally
    /// folding a fused residual `Op::Add` strictly after `add_hi`.
    fn transpose_o_major_add(
        &self,
        out_t: &[f32],
        m: usize,
        out_f: usize,
        out: &mut [f32],
        add: ResidualAdd<'_>,
    ) {
        // Serially this gather is a large part of the matvec at large out_f × m.
        self.pool()
            .for_chunks_mut(out, out_f, 1, &|r, orow| match add {
                ResidualAdd::None => {
                    for (o, dst) in orow.iter_mut().enumerate() {
                        *dst = out_t[o * m + r];
                    }
                }
                ResidualAdd::InPlace { dst_is_a } => {
                    for (o, dst) in orow.iter_mut().enumerate() {
                        *dst = fusion::add_ordered(out_t[o * m + r], *dst, dst_is_a);
                    }
                }
                ResidualAdd::OutOfPlace { res, dst_is_a } => {
                    let rrow = &res[r * out_f..r * out_f + out_f];
                    for (o, dst) in orow.iter_mut().enumerate() {
                        *dst = fusion::add_ordered(out_t[o * m + r], rrow[o], dst_is_a);
                    }
                }
            });
    }
}

#[cfg(test)]
#[path = "linear_tests.rs"]
mod tests;
