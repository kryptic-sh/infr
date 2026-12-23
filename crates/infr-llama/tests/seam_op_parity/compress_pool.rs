//! DeepSeek V4 compressor pooling and `Op::GatherRows`.

use super::*;

// ── DeepSeek V4 compressor pooling (`Op::CompressPool`, docs/models/deepseek-v4.md § "The compressed-KV
// state machine"). The four ggml nodes both compressor variants share, fused into one op. ──

/// One `Op::CompressPool` case.
#[derive(Clone, Copy)]
struct CpDims {
    blocks: usize,
    /// Rows pooled per block — `DSV4_HCA_RATIO` (128) for HCA, `2*ratio` (8, 4) for the
    /// overlapping CSA/LID compressor.
    window: usize,
    n_embd: usize,
    /// Leading window slots of block 0 that are `-inf` sentinel rows; block `b` gets
    /// `sentinels - b` of them, so the table mixes blocks that have some with blocks that have
    /// none (which is what the state gather produces for early blocks).
    sentinels: usize,
    /// Scores spread wide enough that `exp(score)` overflows f32 — the case that makes a dropped
    /// max-subtract a NaN rather than an algebraic no-op.
    wide: bool,
}

impl CpDims {
    /// Sentinel rows in block `b`, never the whole window (an all-`-inf` window is its own test).
    fn sentinels_in(&self, b: usize) -> usize {
        self.sentinels.saturating_sub(b).min(self.window - 1)
    }
}

/// Window 4 / 8 (the overlapping compressor's `2*ratio`) and 128 (HCA's `DSV4_HCA_RATIO`);
/// `blocks` 1 and >1; `n_embd` deliberately not a multiple of the 64-lane Vulkan workgroup on
/// every case but one; sentinels present on some blocks and absent on others.
fn cp_cases() -> Vec<(&'static str, CpDims)> {
    vec![
        (
            "hca window=128, 3 blocks, n_embd=5",
            CpDims {
                blocks: 3,
                window: 128,
                n_embd: 5,
                sentinels: 0,
                wide: false,
            },
        ),
        (
            "csa window=8 (2*ratio), 1 block, n_embd=129",
            CpDims {
                blocks: 1,
                window: 8,
                n_embd: 129,
                sentinels: 0,
                wide: false,
            },
        ),
        (
            "window=4, 5 blocks, sentinels on the first three",
            CpDims {
                blocks: 5,
                window: 4,
                n_embd: 7,
                sentinels: 3,
                wide: false,
            },
        ),
        (
            "window=8, 2 blocks, sentinels, n_embd=64 (exactly one workgroup)",
            CpDims {
                blocks: 2,
                window: 8,
                n_embd: 64,
                sentinels: 5,
                wide: false,
            },
        ),
        (
            "wide scores (exp overflows f32 without the max-subtract)",
            CpDims {
                blocks: 2,
                window: 4,
                n_embd: 33,
                sentinels: 1,
                wide: true,
            },
        ),
    ]
}

/// `values` for a case. Sentinel slots get a LARGE magnitude rather than the zero row llama.cpp's
/// `dsv4_append_zero_row` actually writes: their softmax weight has to be exactly zero, and a
/// zero value would hide any leak behind its own zero.
fn cp_values(d: CpDims) -> Vec<f32> {
    let mut v: Vec<f32> = (0..d.blocks * d.window * d.n_embd)
        .map(|i| (((i * 29 + 7) % 41) as f32 - 20.0) * 0.17)
        .collect();
    for b in 0..d.blocks {
        for w in 0..d.sentinels_in(b) {
            for (c, o) in v[(b * d.window + w) * d.n_embd..][..d.n_embd]
                .iter_mut()
                .enumerate()
            {
                *o = 1e4 * (c as f32 + 1.0);
            }
        }
    }
    v
}

/// `scores` for a case: mixed sign, no symmetry between the window and channel axes (a score
/// constant along either would hide a softmax reducing over the wrong one), with the sentinel rows
/// set to `-INFINITY` across every channel the way `dsv4_append_zero_row(…, true)` writes them.
fn cp_scores(d: CpDims) -> Vec<f32> {
    let amp = if d.wide { 12.0 } else { 0.3 };
    let mut s: Vec<f32> = (0..d.blocks * d.window * d.n_embd)
        .map(|i| (((i * 23 + 5) % 37) as f32 - 18.0) * amp)
        .collect();
    for b in 0..d.blocks {
        for w in 0..d.sentinels_in(b) {
            s[(b * d.window + w) * d.n_embd..][..d.n_embd].fill(f32::NEG_INFINITY);
        }
    }
    s
}

/// A way of getting `Op::CompressPool` wrong that still runs and still produces the right SHAPE.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CpVariant {
    Faithful,
    /// Softmax over the FEATURE axis (`n_embd`) instead of the window axis — what you get by
    /// dropping the reference's pair of `ggml_permute`s around the `ggml_soft_max`.
    FeatureAxisSoftmax,
    /// `exp(s)/Σexp(s)` with no max-subtract, in f32 as a kernel would compute it.
    NoMaxSubtract,
    /// `values` and `scores` read at each other's bindings.
    SwapValuesScores,
    /// Window stride `n_embd + 1` instead of `n_embd`, wrapped inside the block's own slab.
    StrideOffByOne,
}

/// From-definition f64 reference, written from `Op::CompressPool`'s formula rather than by calling
/// anything the kernels call. `Faithful` is the op; the other variants are the ways of getting it
/// wrong that `compress_pool_details_are_load_bearing` shows this case table can see.
fn cp_ref(values: &[f32], scores: &[f32], d: CpDims, v: CpVariant) -> Vec<f64> {
    let (nb, nw, ne) = (d.blocks, d.window, d.n_embd);
    let (values, scores) = if v == CpVariant::SwapValuesScores {
        (scores, values)
    } else {
        (values, scores)
    };
    let slab = nw * ne;
    let at = |b: usize, w: usize, c: usize| -> usize {
        let off = if v == CpVariant::StrideOffByOne {
            (w * (ne + 1) + c) % slab
        } else {
            w * ne + c
        };
        b * slab + off
    };
    let mut out = vec![0f64; nb * ne];
    for b in 0..nb {
        if v == CpVariant::FeatureAxisSoftmax {
            for w in 0..nw {
                let m = (0..ne)
                    .map(|c| scores[at(b, w, c)])
                    .fold(f32::NEG_INFINITY, f32::max);
                let e = |c: usize| ((scores[at(b, w, c)] - m) as f64).exp();
                let den: f64 = (0..ne).map(e).sum();
                for c in 0..ne {
                    out[b * ne + c] += values[at(b, w, c)] as f64 * e(c) / den;
                }
            }
            continue;
        }
        for c in 0..ne {
            if v == CpVariant::NoMaxSubtract {
                let e = |w: usize| scores[at(b, w, c)].exp() as f64;
                let num: f64 = (0..nw).map(|w| values[at(b, w, c)] as f64 * e(w)).sum();
                let den: f64 = (0..nw).map(e).sum();
                out[b * ne + c] = num / den;
                continue;
            }
            let m = (0..nw)
                .map(|w| scores[at(b, w, c)])
                .fold(f32::NEG_INFINITY, f32::max);
            if m == f32::NEG_INFINITY {
                // The all-`-inf` window: `Op::CompressPool` defines it as 0.0 on every backend.
                out[b * ne + c] = 0.0;
                continue;
            }
            let e = |w: usize| ((scores[at(b, w, c)] - m) as f64).exp();
            let num: f64 = (0..nw).map(|w| values[at(b, w, c)] as f64 * e(w)).sum();
            let den: f64 = (0..nw).map(e).sum();
            out[b * ne + c] = num / den;
        }
    }
    out
}

/// Build + run one `Op::CompressPool` on `be`.
fn cp_run(be: &dyn Backend, values: &[f32], scores: &[f32], d: CpDims) -> Vec<f32> {
    let mut g = Graph::new();
    let vi = g.input(f32d(d.blocks * d.window * d.n_embd));
    let si = g.input(f32d(d.blocks * d.window * d.n_embd));
    let dst = g.output(f32d(d.blocks * d.n_embd));
    g.push(Op::CompressPool {
        values: vi,
        scores: si,
        dst,
        blocks: d.blocks as u32,
        window: d.window as u32,
        n_embd: d.n_embd as u32,
    });
    run(
        be,
        &g,
        &[(vi, values), (si, scores)],
        &[],
        dst,
        d.blocks * d.n_embd,
    )
}

/// How far apart two references are, counting any non-finite element as infinitely far. A wrong
/// variant here can produce NaN (`0/0` from a dropped max-subtract, `inf/inf` from an overflowed
/// one), and `NaN > bound` is false — without this a NaN variant would read as "did not move".
fn cp_moved(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            if x.is_finite() && y.is_finite() {
                (x - y).abs()
            } else {
                f64::INFINITY
            }
        })
        .fold(0.0, f64::max)
}

/// Tolerance for every `Op::CompressPool` comparison, relative to `max(|out|, 1)`. The output is a
/// convex average of `values`, so it is bounded by them; the only transcendental is one `exp` per
/// lane, which a GPU is allowed ~3 ULP on, and the denominator is `>= 1` by construction (the max
/// lane contributes exactly `exp(0)`), so nothing here cancels. `1e-5` sits well above that floor
/// and far below the smallest deviation `compress_pool_details_are_load_bearing` measures.
const CP_TOL: f64 = 1e-5;

/// Every element of a `CompressPool` output must be FINITE, and no error metric in this file can
/// say so: `maxerr`/`maxerr64` fold with `f32::max`/`f64::max`, which return the non-NaN operand,
/// so a row of NaNs reduces to an error of `0.0` and reads as a perfect match. Every case here has
/// at least one non-sentinel lane in every window (`CpDims::sentinels_in` caps at `window - 1`),
/// so a finite result is guaranteed and a NaN means a defect — this is what makes a kernel that
/// dropped the max-subtract go red on the wide-score case rather than silently pass.
fn cp_assert_finite(what: &str, o: &[f32]) {
    if let Some((i, v)) = o.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        panic!("{what}: element {i} is {v}, not a finite pooled average");
    }
}

/// `Op::CompressPool` — CPU vs the from-definition f64 reference, plus CPU-vs-Vulkan.
#[test]
fn compress_pool_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    for (name, d) in cp_cases() {
        let values = cp_values(d);
        let scores = cp_scores(d);
        let want = cp_ref(&values, &scores, d, CpVariant::Faithful);
        let c = cp_run(&cpu, &values, &scores, d);
        cp_assert_finite(&format!("{name}: cpu"), &c);
        let scale_of = want.iter().fold(0f64, |m, v| m.max(v.abs())).max(1.0);
        let e = maxerr64(&c, &want) / scale_of;
        println!("CompressPool {name}: cpu vs ref rel={e:e} (|out|max={scale_of:e})");
        assert!(
            e < CP_TOL,
            "{name}: CompressPool diverges from the reference ({e:e})"
        );
        if let Some(vk) = gpu() {
            let v = cp_run(&vk, &values, &scores, d);
            cp_assert_finite(&format!("{name}: vulkan"), &v);
            let e = maxerr(&v, &c) as f64 / scale_of;
            println!("CompressPool {name}: vulkan vs cpu rel={e:e}");
            assert!(
                e < CP_TOL,
                "{name}: Vulkan CompressPool diverges from CPU ({e:e})"
            );
        }
    }
}

/// Each way of getting the op wrong, shown to CHANGE the answer. Without this,
/// `compress_pool_parity` would keep passing against a reference that shared the same defect — and
/// the first of these (softmaxing the feature axis) is precisely the one that runs, produces
/// finite plausibly-scaled output, and is wrong.
///
/// The bound is `1e-3`, two orders above `CP_TOL`. A `NaN`/`inf` variant counts as an infinite
/// move (see `cp_moved`).
///
/// **Dropping the max-subtract is the one deviation that is not detectable everywhere, and it is
/// asserted INERT where it cannot be seen rather than skipped.** `exp(-inf)` is exactly `0.0` in
/// IEEE, so on a window with SOME sentinel lanes the naive `exp(s)/Σexp(s)` is algebraically the
/// same answer — the sentinel alone does not expose it, which is the opposite of what the shape of
/// the code suggests. It becomes visible in exactly two places, and both are covered: the
/// `wide` case here, where `exp(score)` overflows f32 to `inf` and the ratio goes NaN, and
/// `compress_pool_all_neg_inf_window_is_zero`, where the naive form is `0/0` and a backend that
/// took it would return NaN instead of the required exact zero.
#[test]
fn compress_pool_details_are_load_bearing() {
    for (name, d) in cp_cases() {
        let values = cp_values(d);
        let scores = cp_scores(d);
        let want = cp_ref(&values, &scores, d, CpVariant::Faithful);
        let scale_of = want.iter().fold(0f64, |m, v| m.max(v.abs())).max(1.0);
        let moved = |what: &str, v: CpVariant| -> f64 {
            let e = cp_moved(&want, &cp_ref(&values, &scores, d, v)) / scale_of;
            println!("CompressPool {name}: {what} moves the answer by rel={e:e}");
            e
        };
        for (what, v) in [
            (
                "softmax over the feature axis",
                CpVariant::FeatureAxisSoftmax,
            ),
            ("values and scores swapped", CpVariant::SwapValuesScores),
            ("window stride n_embd+1", CpVariant::StrideOffByOne),
        ] {
            let e = moved(what, v);
            assert!(
                e > 1e-3,
                "{name}: {what} changed the answer by only {e:e} — this case cannot detect it"
            );
        }
        let e = moved("dropping the max-subtract", CpVariant::NoMaxSubtract);
        if d.wide {
            assert!(
                e > 1e-3,
                "{name}: dropping the max-subtract changed the answer by only {e:e} — the scores \
                 are meant to overflow f32's exp here"
            );
        } else {
            assert!(
                e < CP_TOL,
                "{name}: dropping the max-subtract was expected to be algebraically inert on \
                 finite moderate scores (exp(-inf) is exactly 0), but it moved the answer by \
                 {e:e} — re-read which case is supposed to expose it"
            );
        }
    }
}

/// The all-`-inf` window, which is `0/0`: `Op::CompressPool` defines it as `0.0` on every backend,
/// a deliberate deviation from ggml (`ggml_vec_soft_max_f32` computes `exp(-inf − -inf)` = NaN and
/// scales the row by `1/NaN`). Asserted as an EXACT zero, and asserted on both backends together —
/// the point of picking a value over NaN is that the backends can be shown to agree, which
/// `NaN != NaN` would make impossible.
///
/// The block table mixes a fully-sentinel block with an ordinary one, so this also pins that the
/// zero is per (block, channel) and does not leak into the neighbouring block's real average.
#[test]
fn compress_pool_all_neg_inf_window_is_zero() {
    let cpu = infr_cpu::CpuBackend::new();
    let d = CpDims {
        blocks: 3,
        window: 6,
        n_embd: 70,
        sentinels: 0,
        wide: false,
    };
    let values = cp_values(d);
    let mut scores = cp_scores(d);
    // Blocks 0 and 2 are entirely sentinel; block 1 keeps its real scores.
    for b in [0usize, 2] {
        scores[b * d.window * d.n_embd..][..d.window * d.n_embd].fill(f32::NEG_INFINITY);
    }
    let want = cp_ref(&values, &scores, d, CpVariant::Faithful);
    let mid = &want[d.n_embd..][..d.n_embd];
    assert!(
        mid.iter().any(|v| v.abs() > 1e-2),
        "the surviving block must carry a real average, or the zeros below prove nothing"
    );

    let mut outs = vec![("cpu", cp_run(&cpu, &values, &scores, d))];
    if let Some(vk) = gpu() {
        outs.push(("vulkan", cp_run(&vk, &values, &scores, d)));
    }
    for (be, o) in &outs {
        cp_assert_finite(&format!("all-(-inf): {be}"), o);
        for b in [0usize, 2] {
            let row = &o[b * d.n_embd..][..d.n_embd];
            println!(
                "CompressPool all-(-inf) block {b} on {be}: max|out|={:e}",
                row.iter().fold(0f32, |m, v| m.max(v.abs()))
            );
            assert!(
                row.iter().all(|v| *v == 0.0),
                "{be}: an all-(-inf) window must pool to exactly 0.0, got {row:?}"
            );
        }
        let e = maxerr64(&o[d.n_embd..][..d.n_embd], mid)
            / mid.iter().fold(1f64, |m, v| m.max(v.abs()));
        println!("CompressPool all-(-inf) neighbour block on {be}: rel={e:e}");
        assert!(
            e < CP_TOL,
            "{be}: the sentinel blocks disturbed the neighbouring block's average ({e:e})"
        );
    }
}

// ── DeepSeek V4 compressor source gather (`Op::GatherRows`) ──────────────────────────────────

/// The scalar fields of one `Op::GatherRows`.
#[derive(Clone, Copy)]
struct GrParams {
    rows: usize,
    idx_off: usize,
    src_stride: usize,
    src_col: usize,
    n: usize,
    group: usize,
    dst_group_stride: usize,
    dst_row_off: usize,
    fill: f32,
}

impl GrParams {
    /// Entry `r` to destination row `r`, `n` columns from column 0: the HCA shape.
    fn plain(rows: usize, n: usize) -> Self {
        GrParams {
            rows,
            idx_off: 0,
            src_stride: n,
            src_col: 0,
            n,
            group: 1,
            dst_group_stride: 1,
            dst_row_off: 0,
            fill: 0.0,
        }
    }

    /// The two CSA/LID overlap halves for `blocks` blocks of ratio `ratio` over `2*d`-wide state
    /// rows, as `Op::GatherRows`' doc spells them: previous windows from columns `[0, d)` into
    /// each block's first `ratio` slots, current windows from `[d, 2d)` into its last `ratio`.
    fn overlap(blocks: usize, ratio: usize, d: usize, fill: f32) -> [Self; 2] {
        let half = |idx_off, src_col, dst_row_off| GrParams {
            rows: ratio * blocks,
            idx_off,
            src_stride: 2 * d,
            src_col,
            n: d,
            group: ratio,
            dst_group_stride: 2 * ratio,
            dst_row_off,
            fill,
        };
        [half(0, 0, 0), half(ratio * blocks, d, ratio)]
    }

    fn op(&self, src: TensorId, idx: TensorId, dst: TensorId) -> Op {
        Op::GatherRows {
            src,
            idx,
            dst,
            rows: self.rows as u32,
            idx_off: self.idx_off as u32,
            src_stride: self.src_stride as u32,
            src_col: self.src_col as u32,
            n: self.n as u32,
            group: self.group as u32,
            dst_group_stride: self.dst_group_stride as u32,
            dst_row_off: self.dst_row_off as u32,
            fill: self.fill,
        }
    }
}

/// From-definition reference for a sequence of gathers into one destination of `dst_len`
/// elements, starting from zeros (what both backends allocate an output as). Written from the
/// op's formula, in f64, without anything the kernels call.
fn gr_ref(src: &[f32], idx: &[i32], dst_len: usize, gathers: &[GrParams]) -> Vec<f64> {
    let mut dst = vec![0f64; dst_len];
    for p in gathers {
        for r in 0..p.rows {
            let i = idx[p.idx_off + r];
            let row = (r / p.group) * p.dst_group_stride + p.dst_row_off + r % p.group;
            for c in 0..p.n {
                dst[row * p.n + c] = if i < 0 {
                    p.fill as f64
                } else {
                    src[i as usize * p.src_stride + p.src_col + c] as f64
                };
            }
        }
    }
    dst
}

/// The i32 index handle rides `run`'s f32 wire type as its bit pattern.
fn gr_wire(idx: &[i32]) -> Vec<f32> {
    idx.iter().map(|&e| f32::from_bits(e as u32)).collect()
}

/// One graph running `gathers` in order into one `dst_len`-element output.
fn gr_run(
    be: &dyn Backend,
    src: &[f32],
    idx: &[i32],
    dst_len: usize,
    gathers: &[GrParams],
) -> Vec<f32> {
    let mut g = Graph::new();
    let si = g.input(f32d(src.len()));
    let ii = g.input(TensorDesc::new(vec![idx.len()], DType::I32));
    let dst = g.output(f32d(dst_len));
    for p in gathers {
        g.push(p.op(si, ii, dst));
    }
    run(be, &g, &[(si, src), (ii, &gr_wire(idx))], &[], dst, dst_len)
}

/// A gather moves bits; it never computes. So the backends must equal the reference BIT for bit,
/// `-inf` fills included (where an absolute difference would be NaN and pass a tolerance).
fn gr_assert_exact(what: &str, got: &[f32], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (k, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            (w as f32).to_bits(),
            "{what}: element {k} is {g}, the definition gives {w}"
        );
    }
}

/// Distinct values per (row, column), so a wrong row or a wrong column offset is a wrong value.
fn gr_src(rows: usize, stride: usize) -> Vec<f32> {
    (0..rows * stride)
        .map(|i| (i / stride) as f32 * 100.0 + (i % stride) as f32 + 0.25)
        .collect()
}

/// Each case on CPU and, when present, Vulkan, against [`gr_ref`].
fn gr_check(name: &str, src: &[f32], idx: &[i32], dst_len: usize, gathers: &[GrParams]) {
    let want = gr_ref(src, idx, dst_len, gathers);
    let cpu = infr_cpu::CpuBackend::new();
    gr_assert_exact(
        &format!("{name} (cpu)"),
        &gr_run(&cpu, src, idx, dst_len, gathers),
        &want,
    );
    if let Some(vk) = gpu() {
        gr_assert_exact(
            &format!("{name} (vulkan)"),
            &gr_run(&vk, src, idx, dst_len, gathers),
            &want,
        );
        println!("GatherRows {name}: cpu and vulkan exact");
    } else {
        println!("GatherRows {name}: cpu exact (no Vulkan device)");
    }
}

/// The identity gather returns its source, and a permutation permutes it — the identity checked
/// against the source directly as well as against the reference.
#[test]
fn gather_rows_identity_and_permutation() {
    let (rows, n) = (6usize, 5usize);
    let src = gr_src(rows, n);
    let ident: Vec<i32> = (0..rows as i32).collect();
    let p = GrParams::plain(rows, n);
    let src64: Vec<f64> = src.iter().map(|&v| v as f64).collect();
    assert_eq!(gr_ref(&src, &ident, rows * n, &[p]), src64);
    gr_check("identity", &src, &ident, rows * n, &[p]);
    gr_check("permutation", &src, &[4, 0, 5, 5, 2, 1], rows * n, &[p]);
}

/// A negative index writes `fill` across the row: `0.0` (the sentinel's values) and `-inf` (its
/// scores). Mixed with real rows, so a fill that leaked into a neighbour shows.
#[test]
fn gather_rows_negative_index_fills() {
    let src = gr_src(4, 3);
    let idx = [-1, 3, -1, 0, 2];
    for fill in [0.0, f32::NEG_INFINITY] {
        let p = GrParams {
            fill,
            ..GrParams::plain(idx.len(), 3)
        };
        gr_check(&format!("fill {fill}"), &src, &idx, idx.len() * 3, &[p]);
    }
}

/// A column window of a wider source row: `n` columns from `src_col`.
#[test]
fn gather_rows_source_column_offset() {
    let src = gr_src(5, 10);
    let p = GrParams {
        src_stride: 10,
        src_col: 3,
        ..GrParams::plain(4, 4)
    };
    gr_check("column offset", &src, &[2, 4, 0, 3], 16, &[p]);
}

/// The plan's overlap index vector for [`gather_rows_overlap_halves_into_one_destination`] and
/// [`gather_rows_feeds_compress_pool`]: three blocks of ratio 4 over a `[ring of 8 | 5 step
/// rows]` source, every block's previous window then every block's current window, block 0's
/// previous window the sentinel.
const GR_PREV: [i32; 12] = [-1, -1, -1, -1, 8, 9, 10, 11, 1, 2, 3, 4];
const GR_CUR: [i32; 12] = [8, 9, 10, 11, 12, 0, 7, 6, 5, 4, 12, 3];

/// The CSA overlap layout: two gathers into one destination, block `b`'s window holding its
/// previous-window rows (columns `[0, d)`) in slots `[0, ratio)` and its current-window rows
/// (columns `[d, 2d)`) in `[ratio, 2*ratio)`, for both the value fill and the score fill.
#[test]
fn gather_rows_overlap_halves_into_one_destination() {
    let (blocks, ratio, d) = (3usize, 4usize, 6usize);
    let src = gr_src(2 * ratio + 5, 2 * d);
    let idx: Vec<i32> = GR_PREV.iter().chain(&GR_CUR).copied().collect();
    let dst_len = blocks * 2 * ratio * d;
    for fill in [0.0, f32::NEG_INFINITY] {
        let halves = GrParams::overlap(blocks, ratio, d, fill);
        gr_check(
            &format!("overlap fill {fill}"),
            &src,
            &idx,
            dst_len,
            &halves,
        );
    }
    // The layout spelled out for one slot of each half, independently of `gr_ref`: block 1, slot
    // 1 is the previous half's entry 5 (row 9, columns [0, d)); block 1, slot ratio + 2 is the
    // current half's entry 6 (row 7, columns [d, 2d)); block 0's previous slots are the fill.
    let out = gr_run(
        &infr_cpu::CpuBackend::new(),
        &src,
        &idx,
        dst_len,
        &GrParams::overlap(blocks, ratio, d, 0.0),
    );
    let slot = |b: usize, w: usize| &out[(b * 2 * ratio + w) * d..][..d];
    assert_eq!(slot(1, 1), &src[9 * 2 * d..][..d]);
    assert_eq!(slot(1, ratio + 2), &src[7 * 2 * d + d..][..d]);
    assert!(slot(0, 0).iter().all(|&v| v == 0.0));
}

/// The HCA layout at its real window: every block reads its own `DSV4_HCA_RATIO` rows in index
/// order, enough output elements that the Vulkan dispatch spans many workgroups.
#[test]
fn gather_rows_hca_layout() {
    let (blocks, window, d) = (2usize, 128usize, 5usize);
    let src_rows = window + 40;
    let src = gr_src(src_rows, d);
    let idx: Vec<i32> = (0..blocks * window)
        .map(|r| ((r * 37 + 11) % src_rows) as i32)
        .collect();
    gr_check(
        "hca",
        &src,
        &idx,
        blocks * window * d,
        &[GrParams::plain(blocks * window, d)],
    );
}

/// An index past the source's rows: the CPU refuses it, and the Vulkan kernel, which cannot see
/// index values when the host records it, writes the fill instead of reading past the buffer.
#[test]
fn gather_rows_out_of_range_index() {
    let src = gr_src(3, 2);
    let idx = [0, 3];
    let p = GrParams {
        fill: -7.0,
        ..GrParams::plain(2, 2)
    };
    let cpu = std::panic::catch_unwind(|| {
        gr_run(&infr_cpu::CpuBackend::new(), &src, &idx, 4, &[p]);
    });
    assert!(cpu.is_err(), "cpu gathered an index past the source rows");
    if let Some(vk) = gpu() {
        let out = gr_run(&vk, &src, &idx, 4, &[p]);
        assert_eq!(out, vec![src[0], src[1], -7.0, -7.0]);
    }
}

/// What the host check refuses, one guard per case: wrong dtypes, `src == dst`, `n` or `group` 0,
/// a column window past the row, groups that overlap, an index shorter than the entries read, a
/// destination too small. Every case is valid in every OTHER respect, and each must be refused by
/// its own guard (the message names it), so deleting any one guard turns exactly its case red.
#[test]
fn gather_rows_geometry_is_checked() {
    /// One graph for the check: dtypes of src/idx/dst, and whether dst is the src tensor itself.
    struct Shape {
        idx_len: usize,
        dst_len: usize,
        dtypes: [DType; 3],
        dst_is_src: bool,
    }
    let check = |p: GrParams, s: &Shape| {
        let mut g = Graph::new();
        let src = g.input(TensorDesc::new(vec![40], s.dtypes[0]));
        let idx = g.input(TensorDesc::new(vec![s.idx_len], s.dtypes[1]));
        let dst = if s.dst_is_src {
            src
        } else {
            g.output(TensorDesc::new(vec![s.dst_len], s.dtypes[2]))
        };
        infr_core::graph::check_gather_rows(&g, &p.op(src, idx, dst))
    };
    let shape = Shape {
        idx_len: 8,
        dst_len: 32,
        dtypes: [DType::F32, DType::I32, DType::F32],
        dst_is_src: false,
    };
    // The current half of two ratio-2 blocks over 8-wide rows: entries [4, 8), destination rows
    // 2, 3, 6, 7 of 4 columns.
    let ok = GrParams::overlap(2, 2, 4, 0.0)[1];
    assert_eq!(check(ok, &shape), Ok(5));
    let with = |f: fn(&mut Shape)| {
        let mut s = Shape { ..shape };
        f(&mut s);
        s
    };
    // Groups of 2 rows one group apart, the first entry at row 1: group 0 covers rows 1-2 and
    // group 1 rows 3-4, inside a 40-element destination, so only the overlap guard sees that
    // each group spills into the next one's first row.
    let overlap = GrParams {
        idx_off: 0,
        src_col: 0,
        group: 2,
        dst_group_stride: 2,
        dst_row_off: 1,
        ..ok
    };
    let cases: [(&str, GrParams, Shape, &str); 10] = [
        (
            "f16 src",
            ok,
            with(|s| s.dtypes[0] = DType::F16),
            "src must be",
        ),
        (
            "f32 idx",
            ok,
            with(|s| s.dtypes[1] = DType::F32),
            "idx must be",
        ),
        (
            "f16 dst",
            ok,
            with(|s| s.dtypes[2] = DType::F16),
            "dst must be",
        ),
        (
            "src == dst",
            ok,
            with(|s| s.dst_is_src = true),
            "same tensor",
        ),
        (
            "n 0",
            GrParams { n: 0, ..ok },
            with(|_| {}),
            "at least one column",
        ),
        (
            "group 0",
            GrParams { group: 0, ..ok },
            with(|_| {}),
            "at least one column",
        ),
        (
            "column window",
            GrParams { src_col: 5, ..ok },
            with(|_| {}),
            "source row",
        ),
        (
            "overlapping groups",
            overlap,
            with(|s| s.dst_len = 40),
            "into the next group",
        ),
        ("short index", ok, with(|s| s.idx_len = 7), "index"),
        (
            "short destination",
            ok,
            with(|s| s.dst_len = 31),
            "-element dst",
        ),
    ];
    for (what, p, s, guard) in cases {
        match check(p, &s) {
            Ok(_) => panic!("{what} was accepted"),
            Err(e) => assert!(
                e.contains(guard),
                "{what} was refused by another guard: {e}"
            ),
        }
    }
}

/// **Gather into `Op::CompressPool`, end to end.** The CSA overlap's value and score gathers feed
/// the pool in one graph, and the pooled rows are compared with a from-definition row computed
/// straight from the state rows and the plan's index vector: block `b`, channel `c` softmaxes over
/// its previous-window scores at column `c` and current-window scores at column `d + c` (the
/// sentinel contributing a zero value at `-inf`), and averages the values at the same places.
#[test]
fn gather_rows_feeds_compress_pool() {
    let (blocks, ratio, d) = (3usize, 4usize, 6usize);
    let n_src = 2 * ratio + 5;
    let kv: Vec<f32> = gr_src(n_src, 2 * d)
        .iter()
        .map(|v| (v * 0.37).sin())
        .collect();
    let sc: Vec<f32> = (0..n_src * 2 * d)
        .map(|i| (((i * 23 + 5) % 37) as f32 - 18.0) * 0.21)
        .collect();
    let idx: Vec<i32> = GR_PREV.iter().chain(&GR_CUR).copied().collect();
    let window = 2 * ratio;

    let mut want = vec![0f64; blocks * d];
    for b in 0..blocks {
        for c in 0..d {
            // (value, score) of each window slot, previous half then current half.
            let slot = |w: usize| -> (f64, f64) {
                let (i, col) = if w < ratio {
                    (GR_PREV[b * ratio + w], c)
                } else {
                    (GR_CUR[b * ratio + w - ratio], d + c)
                };
                if i < 0 {
                    (0.0, f64::NEG_INFINITY)
                } else {
                    let at = i as usize * 2 * d + col;
                    (kv[at] as f64, sc[at] as f64)
                }
            };
            let m = (0..window)
                .map(|w| slot(w).1)
                .fold(f64::NEG_INFINITY, f64::max);
            let (mut num, mut den) = (0f64, 0f64);
            for w in 0..window {
                let (v, s) = slot(w);
                let e = (s - m).exp();
                num += v * e;
                den += e;
            }
            want[b * d + c] = num / den;
        }
    }

    let go = |be: &dyn Backend| -> Vec<f32> {
        let mut g = Graph::new();
        let kvi = g.input(f32d(kv.len()));
        let sci = g.input(f32d(sc.len()));
        let ii = g.input(TensorDesc::new(vec![idx.len()], DType::I32));
        let values = g.internal(f32d(blocks * window * d));
        let scores = g.internal(f32d(blocks * window * d));
        let dst = g.output(f32d(blocks * d));
        for (src, gathered, fill) in [(kvi, values, 0.0), (sci, scores, f32::NEG_INFINITY)] {
            for p in GrParams::overlap(blocks, ratio, d, fill) {
                g.push(p.op(src, ii, gathered));
            }
        }
        g.push(Op::CompressPool {
            values,
            scores,
            dst,
            blocks: blocks as u32,
            window: window as u32,
            n_embd: d as u32,
        });
        run(
            be,
            &g,
            &[(kvi, &kv), (sci, &sc), (ii, &gr_wire(&idx))],
            &[],
            dst,
            blocks * d,
        )
    };
    let cpu = go(&infr_cpu::CpuBackend::new());
    let e = maxerr64(&cpu, &want);
    println!("GatherRows -> CompressPool: cpu vs definition max_err={e:e}");
    assert!(
        e < 1e-5,
        "cpu gathered pool diverges from the definition ({e:e})"
    );
    if let Some(vk) = gpu() {
        let v = go(&vk);
        let e = maxerr64(&v, &want);
        println!("GatherRows -> CompressPool: vulkan vs definition max_err={e:e}");
        assert!(
            e < 1e-5,
            "vulkan gathered pool diverges from the definition ({e:e})"
        );
    }
}
