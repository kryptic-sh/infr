//! The noise floor: each kernel's shape, and the host f32 output taken in it.

use super::*;

/// The shape of `stem`, from its shader, for a case of `case` with the flash splits it pins, on a
/// device that took `chunk` keys a decode chunk (read by `attn_partial` alone, which panics
/// without it). A stem with no entry panics, so a case for a new kernel cannot run with a guessed
/// shape.
pub(super) fn attn_order_of(stem: &str, case: &AttnCase, chunk: Option<usize>) -> AttnOrder {
    let flash_split =
        |kv: usize, splits: usize| (kv.div_ceil(splits)).div_ceil(FLASH_TILE) * FLASH_TILE;
    match stem {
        "attn_kv" => AttnOrder {
            qk: QkOrder::Sequential,
            tile: ATTN_KV_TILE,
            split: None,
            rowsum: RowSum::Halving64,
            pv: PvOrder::BlockSequential,
            combine: Combine::None,
            norm: Norm::MulInv,
        },
        "attn_partial" => {
            let chunk = chunk.expect("`attn_partial`'s shape needs the run's decode chunk");
            AttnOrder {
                qk: QkOrder::Lanes32,
                tile: chunk,
                split: Some(chunk),
                rowsum: RowSum::Halving64,
                pv: if case.hd <= 128 {
                    PvOrder::BlockSubgroups(2)
                } else {
                    PvOrder::BlockSequential
                },
                combine: Combine::Chunks,
                norm: Norm::MulInv,
            }
        }
        "attn_partial_mrows_c256" => AttnOrder {
            qk: QkOrder::Lanes32,
            tile: ATTN_MROWS_CHUNK,
            split: Some(ATTN_MROWS_CHUNK),
            rowsum: RowSum::Halving64,
            pv: PvOrder::BlockSubgroups(2),
            combine: Combine::Chunks,
            norm: Norm::MulInv,
        },
        "attn_partial_mrows_c256_sg16" => AttnOrder {
            qk: QkOrder::Lanes16,
            tile: ATTN_MROWS_CHUNK,
            split: Some(ATTN_MROWS_CHUNK),
            rowsum: RowSum::Halving64,
            pv: PvOrder::BlockSubgroups(4),
            combine: Combine::Chunks,
            norm: Norm::MulInv,
        },
        // A flash tile's rows (`BM_TILE`) size its workgroup and arrays and set `qmax`, so `kvend`:
        // a smaller tile stops sooner, skipping only fully masked blocks. Keys keep their order.
        "attn_flash_own"
        | "attn_flash_own_bm32"
        | "attn_flash_own_bm16_hd256"
        | "attn_flash_warp"
        | "attn_flash_warp_bm32" => AttnOrder {
            qk: QkOrder::Coopmat,
            tile: FLASH_TILE,
            split: Some(flash_split(case.kv, case.splits())),
            rowsum: RowSum::Cluster4x16,
            pv: PvOrder::Coopmat,
            combine: Combine::Flash,
            norm: Norm::Div,
        },
        "attn_flash_own_bm16_hd576_512" => AttnOrder {
            qk: QkOrder::Coopmat,
            tile: FLASH_TILE,
            split: Some(flash_split(case.kv, case.splits())),
            rowsum: RowSum::Threads8x8,
            pv: PvOrder::Coopmat,
            combine: Combine::Flash,
            norm: Norm::Div,
        },
        "attn_nc_fa_hd128_g2" | "attn_nc_fa_hd256_g2" => AttnOrder {
            qk: QkOrder::Sequential,
            tile: FLASH_TILE,
            split: None,
            rowsum: RowSum::Threads8x8,
            pv: PvOrder::BlockSequential,
            combine: Combine::None,
            norm: Norm::Div,
        },
        // Each block sums in an accumulator of its own, then joins the rescaled output: one fma in
        // the shader, a multiply and an add here. The row sum's parts are eight keys each; a 32-key
        // block has four, and the other four add 0.
        "attn_flash_cm8_hd128"
        | "attn_flash_cm8_hd128_g2"
        | "attn_flash_cm8_hd128_g4"
        | "attn_flash_cm8_hd256"
        | "attn_flash_cm8_hd256_g2"
        | "attn_flash_cm8_hd256_g4" => AttnOrder {
            qk: QkOrder::Coopmat,
            tile: flash_cm8_tile(case.hd),
            split: None,
            rowsum: RowSum::Threads8x8,
            pv: PvOrder::BlockSequential,
            combine: Combine::None,
            norm: Norm::Div,
        },
        "attention" => AttnOrder {
            qk: QkOrder::Sequential,
            tile: 1,
            split: None,
            rowsum: RowSum::Sequential,
            pv: PvOrder::Running,
            combine: Combine::None,
            norm: Norm::Div,
        },
        // Latent attention's score and projection orders are its own ([`mla_floor`]); the
        // softmax is one batch of `MLA_SG_BATCH` keys at a time, or the row at once.
        "mla_sg" | "mla_sg_ff" | "mla_sg_bias" | "mla_sg_ff_bias" => AttnOrder {
            qk: QkOrder::Sequential,
            tile: MLA_SG_BATCH,
            split: None,
            rowsum: RowSum::Sequential,
            pv: PvOrder::BlockSequential,
            combine: Combine::None,
            norm: Norm::MulInv,
        },
        "mla" => AttnOrder {
            qk: QkOrder::Sequential,
            tile: usize::MAX,
            split: None,
            rowsum: RowSum::Sequential,
            pv: PvOrder::Running,
            combine: Combine::None,
            norm: Norm::MulInv,
        },
        other => panic!("no attention shape for `{other}`: read its shader and add it"),
    }
}

/// The f32 Q·K of `stem`'s shape, before the scale.
pub(super) fn qk_f32(order: QkOrder, unit: CoopmatUnit, q: &[f32], k: &[f32]) -> f32 {
    // RDNA4's and Xe1's accumulates are fitted on GEMM tiles only (`coopmat_rdna4_dot`,
    // `coopmat_xe1_dot`): an attention tile on them is floored as sequential, like an unmodelled
    // unit.
    match (order, unit) {
        (QkOrder::Sequential, _)
        | (QkOrder::Coopmat, CoopmatUnit::Unmodelled | CoopmatUnit::Rdna4 | CoopmatUnit::Xe1) => {
            q.iter().zip(k).fold(0.0f32, |acc, (a, b)| acc + a * b)
        }
        (QkOrder::Coopmat, CoopmatUnit::Rdna3) => coopmat_rdna3_dot(q, k, 1),
        (QkOrder::Lanes32, _) => qk_lanes(q, k, 32),
        (QkOrder::Lanes16, _) => qk_lanes(q, k, 16),
    }
}

/// One split's online softmax in f32: its max, row sum and P·V accumulator.
struct Partial {
    m: f32,
    l: f32,
    acc: Vec<f32>,
}

/// One row of a kernel of shape `order`, in f32: the scores `s` (scaled) of the attended keys,
/// their values `vals`, P rounded to `p`, on a device whose coopmat unit is `unit`. A `sink` joins
/// the softmax where the chunks are combined, after them, as the decode combine adds it.
fn floor_row(
    order: &AttnOrder,
    unit: CoopmatUnit,
    p_round: Round,
    s: &[f32],
    vals: &[&[f32]],
    sink: Option<f32>,
) -> Vec<f32> {
    assert!(
        sink.is_none() || order.combine == Combine::Chunks,
        "only the decode combine's sink is modelled"
    );
    let n = s.len();
    let width = vals[0].len();
    let seg = order.split.unwrap_or(n).max(1);
    let partials: Vec<Partial> = (0..n)
        .step_by(seg)
        .map(|s0| {
            let s1 = (s0 + seg).min(n);
            let mut part = Partial {
                m: f32::NEG_INFINITY,
                l: 0.0,
                acc: vec![0.0; width],
            };
            let tile = order.tile.min(s1 - s0).max(1);
            for b0 in (s0..s1).step_by(tile) {
                let b1 = (b0 + tile).min(s1);
                let m_new = s[b0..b1].iter().fold(part.m, |a, &x| a.max(x));
                let corr = if part.m == f32::NEG_INFINITY {
                    0.0
                } else {
                    (part.m - m_new).exp()
                };
                let p: Vec<f32> = s[b0..b1].iter().map(|&x| (x - m_new).exp()).collect();
                part.l = part.l * corr + row_sum(order.rowsum, &p);
                let pr: Vec<f32> = p.iter().map(|&x| emulate::round(p_round, x)).collect();
                for (d, acc) in part.acc.iter_mut().enumerate() {
                    let term = |i: usize| pr[i] * vals[b0 + i][d];
                    *acc = match order.pv {
                        PvOrder::BlockSequential => {
                            *acc * corr + (0..pr.len()).fold(0.0f32, |a, i| a + term(i))
                        }
                        PvOrder::BlockSubgroups(subgroups) => {
                            let part = |sg: usize| {
                                (sg..pr.len())
                                    .step_by(subgroups)
                                    .fold(0.0f32, |a, i| a + term(i))
                            };
                            let sum = (1..subgroups).fold(part(0), |a, sg| a + part(sg));
                            *acc * corr + sum
                        }
                        PvOrder::Running => (0..pr.len()).fold(*acc * corr, |a, i| a + term(i)),
                        PvOrder::Coopmat => {
                            let start = *acc * corr;
                            match unit {
                                CoopmatUnit::Rdna3 => {
                                    pr.chunks(2).enumerate().fold(start, |a, (c, pair)| {
                                        let at = |i: usize| {
                                            pair.get(i).map_or((f16::ZERO, f16::ZERO), |&pv| {
                                                (
                                                    f16::from_f32(pv),
                                                    f16::from_f32(vals[b0 + 2 * c + i][d]),
                                                )
                                            })
                                        };
                                        coopmat_rdna3_step(a, [at(0), at(1)])
                                    })
                                }
                                CoopmatUnit::Unmodelled | CoopmatUnit::Rdna4 | CoopmatUnit::Xe1 => {
                                    (0..pr.len()).fold(start, |a, i| a + term(i))
                                }
                            }
                        }
                    };
                }
                part.m = m_new;
            }
            part
        })
        .collect();
    match order.combine {
        Combine::None => {
            let [part] = partials.as_slice() else {
                panic!("{} partials without a combine", partials.len())
            };
            match order.norm {
                Norm::Div => part.acc.iter().map(|&a| a / part.l).collect(),
                Norm::MulInv => {
                    let inv = 1.0 / part.l;
                    part.acc.iter().map(|&a| a * inv).collect()
                }
            }
        }
        Combine::Chunks | Combine::Flash => {
            let big_m = partials
                .iter()
                .fold(sink.unwrap_or(f32::NEG_INFINITY), |a, p| a.max(p.m));
            let w: Vec<f32> = partials.iter().map(|p| (p.m - big_m).exp()).collect();
            let l = partials
                .iter()
                .zip(&w)
                .fold(0.0f32, |a, (p, &w)| a + p.l * w);
            let l = sink.map_or(l, |x| l + (x - big_m).exp());
            (0..width)
                .map(|d| {
                    let acc = partials
                        .iter()
                        .zip(&w)
                        .filter(|&(_, &w)| w != 0.0)
                        .fold(0.0f32, |a, (p, &w)| a + p.acc[d] * w);
                    if order.combine == Combine::Flash {
                        acc / l
                    } else {
                        acc * (1.0 / l)
                    }
                })
                .collect()
        }
    }
}

/// The scale a kernel multiplies its scores by: the host's `1/√hd` in f32, which the decode
/// kernels are given and the others compute alike up to [`SCALE_ULPS`].
pub(super) fn scale_f32(hd: usize) -> f32 {
    1.0 / (hd as f32).sqrt()
}

/// The host f32 output of an `Op::Attention` case in its kernel's shape, every row and head.
pub(super) fn attention_floor(
    case: &AttnCase,
    inp: &AttnInputs,
    r: &Roundings,
    order: &AttnOrder,
    unit: CoopmatUnit,
    scale: f32,
) -> Vec<f32> {
    let rows: Vec<usize> = (0..case.rows).collect();
    attention_floor_rows(case, inp, r, order, unit, scale, &rows)
}

/// [`attention_floor`] of the query rows `rows` alone, in their order.
pub(super) fn attention_floor_rows(
    case: &AttnCase,
    inp: &AttnInputs,
    r: &Roundings,
    order: &AttnOrder,
    unit: CoopmatUnit,
    scale: f32,
    rows: &[usize],
) -> Vec<f32> {
    floor_rows(case, inp, r, (order, unit), scale, rows, None)
}

/// [`attention_floor`] of a decode case with an attention sink a head.
pub(super) fn attention_floor_sinks(
    case: &AttnCase,
    inp: &AttnInputs,
    r: &Roundings,
    order: &AttnOrder,
    scale: f32,
    sinks: &[f32],
) -> Vec<f32> {
    let shape = (order, CoopmatUnit::Unmodelled);
    let rows: Vec<usize> = (0..case.rows).collect();
    floor_rows(case, inp, r, shape, scale, &rows, Some(sinks))
}

fn floor_rows(
    case: &AttnCase,
    inp: &AttnInputs,
    r: &Roundings,
    (order, unit): (&AttnOrder, CoopmatUnit),
    scale: f32,
    rows: &[usize],
    sinks: Option<&[f32]>,
) -> Vec<f32> {
    let hd_k = case.hd_k();
    let hd_v = case.hd;
    let q: Vec<f32> = inp.q.iter().map(|&x| emulate::round(r.q, x)).collect();
    let k: Vec<f32> = inp.k.iter().map(|&x| emulate::round(r.k, x)).collect();
    let v: Vec<f32> = inp.v.iter().map(|&x| emulate::round(r.v, x)).collect();
    let mut out = Vec::with_capacity(rows.len() * case.nh * hd_v);
    for &row in rows {
        let n = case.pos() + row + 1;
        for h in 0..case.nh {
            let kvh = h / (case.nh / case.nkv);
            let at_k = |j: usize| (j * case.nkv + kvh) * hd_k;
            let at_v = |j: usize| (j * case.nkv + kvh) * hd_v;
            let qh = &q[(row * case.nh + h) * hd_k..][..hd_k];
            let s: Vec<f32> = (0..n)
                .map(|j| qk_f32(order.qk, unit, qh, &k[at_k(j)..at_k(j) + hd_k]) * scale)
                .collect();
            let vals: Vec<&[f32]> = (0..n).map(|j| &v[at_v(j)..at_v(j) + hd_v]).collect();
            let sink = sinks.map(|sinks| sinks[h]);
            out.extend(floor_row(order, unit, r.p, &s, &vals, sink));
        }
    }
    out
}

/// The host f32 output of a latent attention case in its kernel's shape: the absorbed query in
/// order, each score a lane sum (`mla_sg`: 32 lanes of strided f16 pairs, a subgroup add, then the
/// 4 subgroups in order; `mla`: 128 lanes and a halving tree), the softmax of [`floor_row`], and
/// the projection `Σ_i (sv_i · inv) · wv_b` in order.
pub(super) fn mla_floor(
    case: &AttnCase,
    inp: &MlaInputs,
    order: &AttnOrder,
    rows: &[usize],
) -> Vec<f32> {
    let key_len = MLA_LORA + MLA_ROPE;
    let qd = MLA_NOPE + MLA_ROPE;
    let scale = mla_scale() as f32;
    let sg = matches!(case.kind, Kind::Mla { sg: true, .. });
    let freqs = infr_core::math::rope_freqs(10_000.0, MLA_ROPE);
    let mut out = Vec::with_capacity(rows.len() * case.nh * MLA_VHD);
    for &row in rows {
        let abs_pos = (case.pos() + row) as f32;
        let n = case.pos() + row + 1;
        for h in 0..case.nh {
            let qhead = &inp.q[(row * case.nh + h) * qd..][..qd];
            let qn = &qhead[..MLA_NOPE];
            let q_pe = &qhead[MLA_NOPE..];
            let mut sq = vec![0.0f32; key_len];
            for (lat, x) in sq.iter_mut().take(MLA_LORA).enumerate() {
                let w = &inp.wk[(h * MLA_LORA + lat) * MLA_NOPE..][..MLA_NOPE];
                *x = w.iter().zip(qn).fold(0.0f32, |a, (&w, &q)| a + w * q);
            }
            for p in 0..MLA_ROPE / 2 {
                let (s, c) = infr_core::math::rope_sin_cos(
                    abs_pos,
                    freqs[p],
                    inp.freq_factors.as_deref().map(|f| f[p]),
                );
                let (i0, i1) = (2 * p, 2 * p + 1);
                let (a, b) = (q_pe[i0], q_pe[i1]);
                sq[MLA_LORA + i0] = a * c - b * s;
                sq[MLA_LORA + i1] = a * s + b * c;
            }
            let lane_part = |k: &[f32], tid: usize| {
                (tid..key_len / 2).step_by(128).fold(0.0f32, |a, dp| {
                    let d = 2 * dp;
                    a + sq[d] * k[d] + sq[d + 1] * k[d + 1]
                })
            };
            let s: Vec<f32> = (0..n)
                .map(|j| {
                    let k = &inp.cache[j * key_len..][..key_len];
                    let dot = if sg {
                        (0..4).fold(0.0f32, |a, g| {
                            a + adjacent_tree((0..32).map(|l| lane_part(k, g * 32 + l)).collect())
                        })
                    } else {
                        halving_tree((0..128).map(|t| lane_part(k, t)).collect())
                    };
                    let mut sc = dot * scale;
                    if let Some(kb) = &inp.key_bias {
                        sc += kb[row * case.kv + j];
                    }
                    sc
                })
                .collect();
            let vals: Vec<&[f32]> = (0..n)
                .map(|j| &inp.cache[j * key_len..][..MLA_LORA])
                .collect();
            let lat = floor_row(order, CoopmatUnit::Unmodelled, Round::None, &s, &vals, None);
            for d in 0..MLA_VHD {
                out.push((0..MLA_LORA).fold(0.0f32, |a, i| {
                    a + lat[i] * inp.wv[h * MLA_LORA * MLA_VHD + i + d * MLA_LORA]
                }));
            }
        }
    }
    out
}
