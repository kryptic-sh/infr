//! The replayed decode's combine (`attn_combine_live` and its `_q8`, `_fast`, `_fast_q8`, `_sinks`
//! and `_q8_sinks` builds), on a capacity recorded once and replayed at growing lengths.
//!
//! The first pass is `attn_partial_dynac` throughout, so an output is held to the reference, the
//! bound and the floor of `attn_partial`'s shape at the chunk the prologue takes for the length.
//! A Q8 build also stores the output's activation blocks: their codes, scales and code sums have to
//! be the host quantizer's on the output the GPU itself wrote.
//! The packed builds have no sink term, so a layer with sinks has to keep its `_sinks` build with
//! `attn_split.combine_fast` on, over partials laid out by the packed stride.

use super::super::direct::{down, down_f32, open_op, up_f32};
use super::super::elementwise::device_of;
use super::super::moe::{Stored, judge_quant};
use super::*;
use crate::attn_chunk::{replay_stride, static_chunk};
use std::collections::BTreeSet;

const NKV: usize = 2;
/// Written into and behind every scratch buffer: NaN, so a partial that is read before it is
/// written, or addressed by another stride, shows in the output.
const JUNK: f32 = f32::NAN;
/// Elements past the end of each scratch buffer, which must keep [`JUNK`].
const GUARD: usize = 64;

/// One recorded capacity: heads, head dim, the chunk floor it bakes, the chunks it holds, and the
/// lengths it is replayed at, growing.
struct Tape {
    nh: usize,
    hd: usize,
    chunk: usize,
    n_chunks: usize,
    lens: &'static [usize],
}

/// Head dims that are a multiple of 32 (one 32-lane tile a block) and that are not, a live count
/// on each side of the loops' batches of 4 and 8, the most chunks a short span can count (63 at a
/// floor of 1) and more than that behind a long one (65 at a floor of 64).
/// 32 heads each: a score's error moves all of its head's outputs together, so the RMS and the
/// floor have only as many independent samples as there are heads. With 16, a correct output at one
/// key and a sink came to 1.9 times the floor, of the 2 allowed.
const TAPES: &[Tape] = &[
    Tape {
        nh: 32,
        hd: 64,
        chunk: 16,
        n_chunks: 40,
        lens: &[1, 16, 17, 65, 113, 129, 640],
    },
    Tape {
        nh: 32,
        hd: 72,
        chunk: 16,
        n_chunks: 40,
        lens: &[3, 47, 130, 640],
    },
    Tape {
        nh: 32,
        hd: 96,
        chunk: 16,
        n_chunks: 40,
        lens: &[2, 77, 640],
    },
    Tape {
        nh: 32,
        hd: 128,
        chunk: 1,
        n_chunks: 700,
        lens: &[1, 5, 31, 63, 64, 700],
    },
    Tape {
        nh: 32,
        hd: 128,
        chunk: 64,
        n_chunks: 513,
        lens: &[4095, 4096, 16449, 32832],
    },
    Tape {
        nh: 32,
        hd: 256,
        chunk: 16,
        n_chunks: 65,
        lens: &[9, 511, 1040],
    },
    Tape {
        nh: 32,
        hd: 512,
        chunk: 16,
        n_chunks: 40,
        lens: &[5, 200, 640],
    },
];

impl Tape {
    /// The attention of the first `len` keys, which the reference and floor are of.
    fn case(&self, len: usize) -> AttnCase {
        AttnCase::attention(
            "attn_decode",
            (1, len, self.nh, NKV, self.hd),
            "attn_partial",
            &[],
        )
    }

    fn capacity(&self) -> usize {
        self.chunk * self.n_chunks
    }

    /// The chunks the prologue counts at `len` keys.
    fn live(&self, len: usize) -> usize {
        len.div_ceil(static_chunk(len, self.chunk))
    }

    /// Head `h`'s scaled scores over the first `len` keys.
    fn scores(&self, len: usize, inp: &AttnInputs, h: usize) -> Vec<f64> {
        let hd = self.hd;
        let scale = f64::from(scale_f32(hd));
        let q = &inp.q[h * hd..][..hd];
        let kvh = h / (self.nh / NKV);
        let dot = |j: usize| -> f64 {
            let k = &inp.k[(j * NKV + kvh) * hd..][..hd];
            q.iter()
                .zip(k)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        };
        (0..len).map(|j| scale * dot(j)).collect()
    }

    /// The sinks at `len` keys.
    fn sinks(&self, len: usize, inp: &AttnInputs) -> Sinks {
        let mut at = Sinks::default();
        for h in 0..self.nh {
            let scores = self.scores(len, inp, h);
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let all = max + scores.iter().map(|s| (s - max).exp()).sum::<f64>().ln();
            // A sink that outweighs its head's keys, two they outweigh, and one below the
            // heaviest key, which leaves the running max alone.
            let sink = [all + 0.5, all - 1.0, max - 0.5, all - 0.25][h % 4] as f32;
            at.values.push(sink);
            at.keys.push(all);
        }
        at
    }

    /// The shape of the first pass at `len` keys on `width` lanes: 32, which `attn_order_of`
    /// describes, or 16. There `attn_partial.comp` takes Q·K in 16 lanes, and one thread adds every
    /// key of a chunk in turn, whatever the head dim.
    fn order(&self, len: usize, width: u32) -> AttnOrder {
        let chunk = static_chunk(len, self.chunk);
        let at_32 = attn_order_of("attn_partial", &self.case(len), Some(chunk));
        match width {
            32 => at_32,
            16 => AttnOrder {
                qk: QkOrder::Lanes16,
                pv: PvOrder::BlockSequential,
                ..at_32
            },
            _ => panic!("no shape for {width} lanes"),
        }
    }

    /// The references at `len` keys, without and with sinks, and the noise floor of the host shape
    /// at `width` lanes against each.
    fn side(&self, len: usize, width: u32, inp: &AttnInputs, prec: &Precision) -> Side {
        let case = self.case(len);
        let order = self.order(len, width);
        let scale = scale_f32(self.hd);
        let reference =
            attention_reference(&case, inp, prec, &order, f64::from(scale)).expect("a reference");
        let r = roundings(prec).expect("roundings");
        let floor = attention_floor(&case, inp, &r, &order, CoopmatUnit::Unmodelled, scale);
        let floor = reference.score(&floor).rms_ratio;
        let sinks = self.sinks(len, inp);
        let sunk =
            attention_reference_sinks(&case, inp, prec, &order, f64::from(scale), &sinks.values)
                .expect("a reference with sinks");
        let sunk_floor = attention_floor_sinks(&case, inp, &r, &order, scale, &sinks.values);
        let sunk_floor = sunk.score(&sunk_floor).rms_ratio;
        Side {
            reference,
            floor,
            sinks,
            sunk,
            sunk_floor,
        }
    }

    fn label(&self) -> String {
        format!(
            "nh={} hd={} floor={} chunks={}",
            self.nh, self.hd, self.chunk, self.n_chunks
        )
    }
}

/// One sink a head.
#[derive(Default)]
struct Sinks {
    values: Vec<f32>,
    /// The log of the head's softmax sum over its keys, which its sink competes with.
    keys: Vec<f64>,
}

/// What the replays at one length are held to.
struct Side {
    /// Without sinks.
    reference: RowRef,
    /// The host shape's noise without sinks, as a ratio.
    floor: f64,
    sinks: Sinks,
    /// With them.
    sunk: RowRef,
    /// The host shape's noise with them. It is not `floor`: an error that all of a head's scores
    /// share cancels among its keys and not against its sink. At one key `floor` is 0.
    sunk_floor: f64,
}

impl Side {
    fn score(&self, sinks: bool, got: &[f32]) -> Score {
        if sinks {
            self.sunk.score(got).with_floor(self.sunk_floor)
        } else {
            self.reference.score(got).with_floor(self.floor)
        }
    }
}

/// Fails if a combine that leaves something out would pass at `len` keys: any one of the live
/// chunks, all but each head's heaviest, the partials of every head but the first, the sinks, or
/// every sink but the first head's. So every chunk and sink carries weight that shows, and no two
/// heads ask or hold the same.
fn assert_nothing_is_hidden(tape: &Tape, len: usize, inp: &AttnInputs, side: &Side) {
    let (hd, live) = (tape.hd, tape.live(len));
    let chunk = static_chunk(len, tape.chunk);
    let hidden_from = |sinks: bool, what: &str, out: &[f32]| {
        let score = side.score(sinks, out);
        assert!(
            score.verdict().is_err(),
            "{} keys={len}: {what} stays within the bound ({score})",
            tape.label()
        );
    };
    let hidden = |what: &str, out: &[f32]| hidden_from(false, what, out);
    let plain: Vec<f32> = side.reference.want.iter().map(|&x| x as f32).collect();
    hidden_from(true, "leaving out the sinks", &plain);
    let under_first: Vec<f32> = (0..tape.nh * hd)
        .map(|i| {
            let sink = f64::from(side.sinks.values[0]) - side.sinks.keys[i / hd];
            (side.reference.want[i] / (1.0 + sink.exp())) as f32
        })
        .collect();
    hidden_from(true, "head 0's sink for every head", &under_first);
    let first: Vec<f32> = side.reference.want[..hd]
        .iter()
        .map(|&x| x as f32)
        .collect();
    hidden("head 0 for every head", &first.repeat(tape.nh));
    if live == 1 {
        return;
    }
    // Per head: each chunk's weight, and its weighted values.
    let heads: Vec<(Vec<f64>, Vec<f64>)> = (0..tape.nh)
        .map(|h| {
            let at = |j: usize| (j * NKV + h / (tape.nh / NKV)) * hd;
            let scores = tape.scores(len, inp, h);
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (mut weight, mut value) = (vec![0.0; live], vec![0.0; live * hd]);
            for (j, s) in scores.iter().enumerate() {
                let (c, p) = (j / chunk, (s - max).exp());
                weight[c] += p;
                for (x, &v) in value[c * hd..][..hd].iter_mut().zip(&inp.v[at(j)..][..hd]) {
                    *x += p * f64::from(v);
                }
            }
            (weight, value)
        })
        .collect();
    let over = |keep: &dyn Fn(&[f64], usize) -> bool| -> Vec<f32> {
        let mut out = Vec::with_capacity(tape.nh * hd);
        for (weight, value) in &heads {
            let kept: Vec<usize> = (0..live).filter(|&c| keep(weight, c)).collect();
            let sum: f64 = kept.iter().map(|&c| weight[c]).sum();
            out.extend(
                (0..hd)
                    .map(|d| (kept.iter().map(|&c| value[c * hd + d]).sum::<f64>() / sum) as f32),
            );
        }
        out
    };
    for left_out in 0..live {
        hidden(
            &format!("leaving out chunk {left_out}"),
            &over(&|_, c| c != left_out),
        );
    }
    hidden(
        "each head's heaviest chunk alone",
        &over(&|weight, c| weight.iter().all(|&w| w <= weight[c])),
    );
}

/// How a replay is recorded.
#[derive(Clone, Copy)]
struct Mode {
    /// `attn_split.combine_fast`.
    fast: bool,
    q8: bool,
    sinks: bool,
}

/// Every mode.
fn modes() -> impl Iterator<Item = Mode> {
    (0..8).map(|i| Mode {
        fast: i & 1 != 0,
        q8: i & 2 != 0,
        sinks: i & 4 != 0,
    })
}

/// The combine a replay dispatches.
fn build(Mode { fast, q8, sinks }: Mode) -> &'static str {
    match (sinks, fast, q8) {
        (false, false, false) => "attn_combine_live",
        (false, false, true) => "attn_combine_live_q8",
        (false, true, false) => "attn_combine_live_fast",
        (false, true, true) => "attn_combine_live_fast_q8",
        (true, _, false) => "attn_combine_live_sinks",
        (true, _, true) => "attn_combine_live_q8_sinks",
    }
}

/// Every replayed combine: what a run has to dispatch.
fn is_replayed_combine(stem: &str) -> bool {
    stem.starts_with("attn_combine_live")
}

/// A backend with the packed combine on or off, whose first pass is `attn_partial_dynac`, at the
/// device's own subgroup width.
fn backend(fast: bool) -> Option<VulkanBackend> {
    backend_from(infr_testkit::env_config(), fast)
}

/// [`backend`] over `cfg`.
fn backend_from(mut cfg: infr_core::config::Config, fast: bool) -> Option<VulkanBackend> {
    let tune = &mut cfg.kernels.vulkan.tune;
    tune.pin("attn_decode.enabled", "false");
    tune.pin(
        "attn_split.combine_fast",
        if fast { "true" } else { "false" },
    );
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
}

/// Replay `tape` on `be` at each of its lengths, in one set of buffers, with `sinks[i]` at the
/// `i`th where there are any: the output, and for `q8` its activation blocks.
fn replay(
    be: &VulkanBackend,
    tape: &Tape,
    inp: &AttnInputs,
    q8: bool,
    sinks: Option<&[&[f32]]>,
) -> Vec<(Vec<f32>, Option<Stored>)> {
    let &Tape {
        nh,
        hd,
        chunk,
        n_chunks,
        lens,
    } = tape;
    let cap = tape.capacity();
    let scale = scale_f32(hd);
    let f16s = |x: &[f32], usage| {
        let b = be.alloc(x.len() * 2, usage).expect("alloc");
        be.upload(b.as_ref(), &infr_testkit::f16_bytes(x))
            .expect("upload");
        b
    };
    let q = f16s(&inp.q, BufferUsage::Activations);
    let k = f16s(&inp.k, BufferUsage::KvCache);
    let v = f16s(&inp.v, BufferUsage::KvCache);
    let stride = replay_stride(be.tuning().attn_combine_fast, chunk, n_chunks);
    let sizes = [nh * stride, nh * stride, nh * stride * hd];
    let scratch = sizes.map(|n| up_f32(be, &vec![JUNK; n + GUARD], BufferUsage::Activations));
    let [pm, pl, pacc] = &scratch;
    let new = |bytes: usize| be.alloc(bytes, BufferUsage::Activations).expect("alloc");
    let args = new(16);
    let n = nh * hd;
    let blocks = n / 32;
    let mut outs = Vec::new();
    for (i, &len) in lens.iter().enumerate() {
        assert!(len <= cap, "{}: {len} keys", tape.label());
        let params = new(8);
        be.upload(
            params.as_ref(),
            bytemuck::cast_slice(&[len as u32 - 1, len as u32]),
        )
        .expect("upload");
        let o = new(n * 4);
        let (qa, dact, sact) = (new(n), new(blocks * 2 + 4), new(blocks * 2 + 4));
        let rec = be.recorder().expect("a recorder");
        rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh, chunk, 0);
        let sinks = sinks.map(|s| up_f32(be, s[i], BufferUsage::Activations));
        // SAFETY: the prologue above wrote `args` for this call, `len` is within
        // `n_chunks * chunk`, and `finish` waits while every buffer is held.
        unsafe {
            rec.attn_kv_split_dynac_impl(
                q.as_ref(),
                k.as_ref(),
                v.as_ref(),
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                params.as_ref(),
                args.as_ref(),
                cap,
                nh,
                NKV,
                hd,
                chunk,
                n_chunks,
                scale,
                0,
                infr_core::DType::F16,
                0,
                None,
                q8.then(|| [qa.as_ref(), dact.as_ref(), sact.as_ref()]),
                sinks.as_deref(),
            );
        }
        rec.finish().expect("the replayed attention");
        let stored = q8.then(|| Stored {
            codes: bytemuck::cast_slice(&down(be, qa.as_ref(), n)).to_vec(),
            dact: bytemuck::cast_slice(&down(be, dact.as_ref(), blocks * 2)).to_vec(),
            sact: bytemuck::cast_slice(&down(be, sact.as_ref(), blocks * 2)).to_vec(),
            hres: vec![[0.0; 2]; blocks],
        });
        outs.push((down_f32(be, o.as_ref(), n), stored));
    }
    for (b, n) in scratch.iter().zip(sizes) {
        let all = down_f32(be, b.as_ref(), n + GUARD);
        assert!(
            all[n..].iter().all(|x| x.to_bits() == JUNK.to_bits()),
            "{}: wrote past a scratch of {n}",
            tape.label()
        );
    }
    outs
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_combine_live_builds_match_their_emulation() {
    let mut ran = BTreeSet::new();
    let mut failures = Vec::new();
    for tape in TAPES {
        let inp = attn_inputs(&tape.case(tape.capacity()), 0xc0b1);
        // Both sides depend on the length alone: they are made once, for every mode.
        let prec = row_of(TABLE, "attn_partial").unwrap().allowed[0];
        let sides: Vec<Side> = tape
            .lens
            .iter()
            .map(|&len| {
                let side = tape.side(len, 32, &inp, &prec);
                assert_nothing_is_hidden(tape, len, &inp, &side);
                side
            })
            .collect();
        let sunk: Vec<&[f32]> = sides.iter().map(|s| &s.sinks.values[..]).collect();
        for mode in modes() {
            let Mode { fast, q8, sinks } = mode;
            // The Q8 builds take whole blocks of 32 dims.
            if q8 && !tape.hd.is_multiple_of(32) {
                continue;
            }
            let Some(be) = backend(fast) else {
                assert!(ran.is_empty(), "no device opened after {ran:?}");
                say!("SKIPPED the replayed combines: no Vulkan device");
                return;
            };
            open_op(&be);
            let outs = replay(&be, tape, &inp, q8, sinks.then_some(&sunk[..]));
            be.precision_log().end_op();
            let stem = build(mode);
            let combines: Vec<&str> = be
                .built_kernel_names()
                .into_iter()
                .filter(|k| k.starts_with("attn_combine"))
                .collect();
            assert_eq!(combines, [stem], "{} combine_fast={fast}", tape.label());
            // The log keeps one tag for the replays' equal dispatches; another kernel or descriptor
            // would add one.
            let (ran_as, _) = check_dispatch(&be.precision_log().tags(), "attn_partial_dynac")
                .unwrap_or_else(|why| panic!("{} `{stem}`: {why}", tape.label()));
            assert_eq!(ran_as, prec, "{} `{stem}`", tape.label());
            for ((&len, (got, stored)), side) in tape.lens.iter().zip(&outs).zip(&sides) {
                let label = format!(
                    "{} keys={len} live={} combine_fast={fast}",
                    tape.label(),
                    tape.live(len)
                );
                let score = side.score(sinks, got);
                let codes = stored.as_ref().map_or(Ok(()), |s| {
                    judge_quant(&[&got[..]], s, got.len(), false).verdict()
                });
                let verdict = score.verdict().and(codes);
                say!(
                    "attn_combine_live {label:<71} {stem:<26} {} {score} on {}",
                    if verdict.is_ok() { "PASS" } else { "FAIL" },
                    device_of(&be)
                );
                if let Err(why) = verdict {
                    failures.push(format!("{label} `{stem}`: {why}"));
                }
            }
            ran.insert(stem);
        }
    }
    assert!(
        failures.is_empty(),
        "attn_combine_live:\n{}",
        failures.join("\n")
    );
    assert_built_stems_are_cased(is_replayed_combine, ran);
}

/// The packed combine reduces its workgroup's max over one subgroup, so its pipelines must hold a
/// whole workgroup in one: pinned to the width the family runs at.
/// The plain unquantized build needs no pin, which is why this one must not inherit its call.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_packed_combine_pins_a_whole_workgroup_to_a_subgroup() {
    let Some(be) = backend(true) else {
        return;
    };
    let tape = &TAPES[0];
    let inp = attn_inputs(&tape.case(tape.capacity()), 0xc0b1);
    for q8 in [false, true] {
        replay(&be, tape, &inp, q8, None);
    }
    assert_packed_pins(&be, crate::Recorder::native_sg_of(&be));
}

/// The packed builds take their workgroup from the subgroup width the host pins, so they combine
/// every chunk at 16 lanes too, where a loop that steps by a fixed 32 would skip half of them.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_packed_combine_holds_its_bound_at_16_lanes() {
    const WIDTH: u32 = 16;
    let Some(own) = backend(true) else {
        return;
    };
    let caps = own.caps();
    if !(caps.subgroup_min..=caps.subgroup_max).contains(&WIDTH) {
        say!("SKIPPED: {} has no {WIDTH} lanes", device_of(&own));
        return;
    }
    let mut cfg = infr_testkit::env_config();
    cfg.kernels.vulkan.subgroup_width = Some(WIDTH);
    let be = backend_from(cfg, true).expect("the device opened at its own width");
    let prec = row_of(TABLE, "attn_partial").unwrap().allowed[0];
    let mut failures = Vec::new();
    for tape in TAPES {
        let inp = attn_inputs(&tape.case(tape.capacity()), 0xc0b1);
        for q8 in [false, true] {
            if q8 && !tape.hd.is_multiple_of(32) {
                continue;
            }
            let outs = replay(&be, tape, &inp, q8, None);
            for (&len, (got, stored)) in tape.lens.iter().zip(&outs) {
                let score = tape.side(len, WIDTH, &inp, &prec).score(false, got);
                let codes = stored.as_ref().map_or(Ok(()), |s| {
                    judge_quant(&[&got[..]], s, got.len(), false).verdict()
                });
                let verdict = score.verdict().and(codes);
                let label = format!("{} keys={len} q8={q8}", tape.label());
                say!(
                    "packed combine at {WIDTH} lanes {label}: {} {score}",
                    if verdict.is_ok() { "PASS" } else { "FAIL" }
                );
                if let Err(why) = verdict {
                    failures.push(format!("{label}: {why}"));
                }
            }
        }
    }
    assert_packed_pins(&be, WIDTH);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Fails unless `be` built both packed combines, each pinned to `width` lanes.
fn assert_packed_pins(be: &VulkanBackend, width: u32) {
    let kernels = be.shared.kernels.lock().unwrap();
    for stem in ["attn_combine_live_fast", "attn_combine_live_fast_q8"] {
        let built = kernels
            .get(stem)
            .unwrap_or_else(|| panic!("{stem} never ran"));
        for k in built.values() {
            assert_eq!(k.pin.map(|p| p.width()), Some(width), "{stem}");
        }
    }
}

/// The tapes reach every edge of the combine's loops: live counts below, at and past its batches of
/// 4 and 8 and its 32 lanes, the most chunks a short span can count, and more behind a long one;
/// and every build is named by [`build`].
#[test]
fn the_combine_tapes_reach_every_loop_edge_and_build() {
    let live: BTreeSet<usize> = TAPES
        .iter()
        .flat_map(|t| t.lens.iter().map(|&len| t.live(len)))
        .collect();
    for count in [1, 2, 5, 8, 9, 31, 32, 63, 65] {
        assert!(live.contains(&count), "no tape counts {count}: {live:?}");
    }
    assert_built_stems_are_cased(is_replayed_combine, modes().map(build));
}

/// The bound sees every chunk, head and sink of the tapes ([`assert_nothing_is_hidden`]). The spans
/// past 4096 keys cost minutes on the host in a debug build; the GPU run holds those.
#[test]
fn the_bound_sees_every_chunk_head_and_sink_of_the_tapes() {
    let prec = row_of(TABLE, "attn_partial").unwrap().allowed[0];
    for tape in TAPES {
        let inp = attn_inputs(&tape.case(tape.capacity()), 0xc0b1);
        for &len in tape.lens.iter().filter(|&&len| len <= 4096) {
            for width in [32, 16] {
                let side = tape.side(len, width, &inp, &prec);
                assert_nothing_is_hidden(tape, len, &inp, &side);
            }
        }
    }
}

/// A correct kernel passes with and without sinks at every length: the host shape's output with
/// each head's Q and K turned end for end. The exact scores are the same and their rounding is not,
/// so its noise is as large as the floor's and independent of it.
#[test]
fn scores_summed_from_the_other_end_stay_within_the_bound_of_the_tapes() {
    let prec = row_of(TABLE, "attn_partial").unwrap().allowed[0];
    let r = roundings(&prec).expect("roundings");
    let mut failures = Vec::new();
    for tape in TAPES {
        let inp = attn_inputs(&tape.case(tape.capacity()), 0xc0b1);
        let scale = scale_f32(tape.hd);
        let turn = |x: &[f32]| -> Vec<f32> {
            x.chunks(tape.hd)
                .flat_map(|head| head.iter().rev().copied())
                .collect()
        };
        let turned = AttnInputs {
            q: turn(&inp.q),
            k: turn(&inp.k),
            v: inp.v.clone(),
            cap: inp.cap,
        };
        for &len in tape.lens.iter().filter(|&&len| len <= 4096) {
            for width in [32, 16] {
                let (case, side) = (tape.case(len), tape.side(len, width, &inp, &prec));
                let order = tape.order(len, width);
                let unit = CoopmatUnit::Unmodelled;
                let plain = attention_floor(&case, &turned, &r, &order, unit, scale);
                let sinks = &side.sinks.values;
                let sunk = attention_floor_sinks(&case, &turned, &r, &order, scale, sinks);
                for (sinks, out) in [(false, plain), (true, sunk)] {
                    let score = side.score(sinks, &out);
                    let verdict = score.verdict();
                    let label = format!("{} keys={len} lanes={width} sinks={sinks}", tape.label());
                    say!(
                        "{label}: {} {score}",
                        if verdict.is_ok() { "PASS" } else { "FAIL" }
                    );
                    if let Err(why) = verdict {
                        failures.push(format!("{label}: {why}"));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
