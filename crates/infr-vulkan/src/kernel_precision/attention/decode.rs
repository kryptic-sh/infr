//! The `attn_decode` builds, run themselves: every head width, with and without a sliding window,
//! one and several query heads a workgroup, the full and the short Q·K pipeline, on the static
//! path and the record-once replay.
//!
//! The family is `attn_partial`'s decode arm with the other arms deleted, so each build is held to
//! the reference, the bound and the floor of `attn_partial`'s shape at the same chunk. The graph
//! path cannot pick a build (a short case takes `attn_kv`), so a case drives the recorder and
//! asserts the one kernel it dispatched. A windowed case attends the last `keys` positions of a
//! ring cache that has wrapped, against the reference of those keys alone.

use super::super::direct::open_op;
use super::super::elementwise::device_of;
use super::*;
use crate::recorder::Recorder;
use std::collections::BTreeSet;

/// One decode attention: `keys` attended keys and the cache they sit in.
#[derive(Clone, Copy)]
struct Shape {
    keys: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    /// Rows of the ring cache, or 0 for a full-context cache with no window. A ring shape's
    /// window is `keys`.
    ring: usize,
}

const fn shape(keys: usize, nh: usize, nkv: usize, hd: usize, ring: usize) -> Shape {
    Shape {
        keys,
        nh,
        nkv,
        hd,
        ring,
    }
}

/// The 523- and 4107-key shapes end in a chunk of 11 keys, 6 and 5 a subgroup: the pipelined key
/// loop takes whole trips and its tail has to follow with the rest. The 513-key shape ends in a
/// chunk of one key, which the tail takes without a trip before it.
const SHAPES: &[Shape] = &[
    shape(512, 16, 16, 128, 0),
    shape(4096, 16, 16, 128, 0),
    shape(523, 32, 8, 128, 0),
    shape(16384, 32, 8, 128, 0),
    shape(513, 16, 16, 128, 1024),
    shape(4107, 16, 8, 128, 8192),
    shape(523, 8, 2, 256, 0),
    shape(4096, 8, 2, 256, 0),
    shape(523, 4, 1, 256, 1024),
    shape(523, 8, 2, 512, 0),
    shape(4096, 8, 2, 512, 0),
    shape(523, 8, 2, 512, 2048),
];

/// Every build of `attn_decode.comp` the crate has: a run of [`SHAPES`] has to dispatch each.
fn built_decode() -> BTreeSet<String> {
    crate::precision_table::BUILT_STEMS
        .iter()
        .filter(|stem| stem.starts_with("attn_decode"))
        .map(ToString::to_string)
        .collect()
}

impl Shape {
    /// The positions the cache has seen: a ring's has wrapped twice.
    fn kv_len(&self) -> usize {
        if self.ring == 0 {
            self.keys
        } else {
            2 * self.ring + self.keys / 2 + 7
        }
    }

    fn window(&self) -> usize {
        if self.ring == 0 { 0 } else { self.keys }
    }

    /// The query heads a workgroup can take: the `-DGQA_G` builds exist for hd 128 without a
    /// window, and take heads of one kv head.
    fn heads(&self) -> impl Iterator<Item = usize> {
        let (group, grouped) = (self.nh / self.nkv, self.hd == 128 && self.ring == 0);
        [1, 2, 4]
            .into_iter()
            .filter(move |&g| g == 1 || (grouped && group.is_multiple_of(g)))
    }

    /// Whether `attn_decode.short_pipeline` has a twin of the build this shape takes with
    /// `heads` query heads a workgroup.
    fn has_short(&self, heads: usize) -> bool {
        self.hd == 256 || (self.hd == 128 && heads == 2)
    }

    /// The settings of `short_pipeline` that dispatch different builds.
    fn pipelines(&self, heads: usize) -> impl Iterator<Item = bool> {
        let twin = self.has_short(heads);
        [false, true]
            .into_iter()
            .filter(move |&short| twin || !short)
    }

    /// The build this shape must dispatch.
    fn build(&self, heads: usize, replay: bool, short: bool) -> String {
        let hd = if self.hd == 128 {
            String::new()
        } else {
            format!("_hd{}", self.hd)
        };
        let swa = if self.ring == 0 { "" } else { "_swa" };
        let g = if heads == 1 {
            String::new()
        } else {
            format!("_g{heads}")
        };
        let replay = if replay { "_dynac" } else { "" };
        let short = if short { "_short" } else { "" };
        format!("attn_decode{hd}{swa}{g}{replay}{short}")
    }

    /// Whether in some chunk of the shape, cut at the floor `min_chunk`, a subgroup's pipelined
    /// key loop takes a trip and leaves keys to the tail after it. The two subgroups take
    /// alternate keys, and a trip takes 4 of a subgroup's keys in the full loop at head dim 128
    /// and 2 in every other.
    fn runs_the_tail_after_a_trip(&self, min_chunk: usize, short: bool) -> bool {
        let chunk = crate::attn_chunk::static_chunk(self.keys, min_chunk);
        let last = self.keys - (self.keys.div_ceil(chunk) - 1) * chunk;
        let width = if self.hd == 128 && !short { 4 } else { 2 };
        [chunk.min(self.keys), last].iter().any(|&len| {
            [len.div_ceil(2), len / 2]
                .iter()
                .any(|&keys| keys > width && !keys.is_multiple_of(width))
        })
    }

    /// The attention case of the attended keys alone, which the reference and floor are of.
    fn case(&self) -> AttnCase {
        AttnCase::attention(
            "attn_decode",
            (1, self.keys, self.nh, self.nkv, self.hd),
            "attn_partial",
            DECODE_TUNE,
        )
    }

    /// `rows`, one per attended key, laid out as the kernel reads them: attended key `i` sits at
    /// ring row `(lo + i) % ring`, `lo` the first attended position.
    fn cache(&self, rows: &[f32]) -> Vec<f32> {
        let row = self.nkv * self.hd;
        let cap = if self.ring == 0 { self.keys } else { self.ring };
        let lo = self.kv_len() - self.keys;
        let mut out = vec![0.0; cap * row];
        for i in 0..self.keys {
            let at = ((lo + i) % cap) * row;
            out[at..at + row].copy_from_slice(&rows[i * row..(i + 1) * row]);
        }
        out
    }
}

/// Record `shape`'s split-K pass 1 and its combine, static or as the replay records them, and
/// read back the output.
fn run_build(
    be: &VulkanBackend,
    s: &Shape,
    inp: &AttnInputs,
    scale: f32,
    chunk: usize,
    replay: bool,
) -> Vec<f32> {
    let (kv, nh, nkv, hd, window) = (s.kv_len(), s.nh, s.nkv, s.hd, s.window());
    let n_chunks = s.keys.div_ceil(chunk);
    let upload = |x: &[f32], usage| {
        let b = be.alloc(x.len() * 2, usage).expect("alloc");
        be.upload(b.as_ref(), &infr_testkit::f16_bytes(x))
            .expect("upload");
        b
    };
    let act = |bytes| be.alloc(bytes, BufferUsage::Activations).expect("alloc");
    let (kc, vc) = (s.cache(&inp.k), s.cache(&inp.v));
    let q = upload(&inp.q, BufferUsage::Activations);
    let (k, v) = (
        upload(&kc, BufferUsage::KvCache),
        upload(&vc, BufferUsage::KvCache),
    );
    let ka = k.device_addr().expect("the K address");
    let va = v.device_addr().expect("the V address");
    let cap = if s.ring == 0 { 0 } else { kc.len() };
    let (pm, pl) = (act(nh * n_chunks * 4), act(nh * n_chunks * 4));
    let (pacc, o) = (act(nh * n_chunks * hd * 4), act(nh * hd * 4));
    let params = act(8);
    let args = act(16);
    let pos = kv - 1;
    be.upload(
        params.as_ref(),
        bytemuck::cast_slice(&[pos as u32, kv as u32]),
    )
    .expect("upload");
    let rec: Recorder = be.recorder().expect("a recorder");
    if replay {
        let heads = rec.attn_split_replay_gqa_heads(kv, nh, nkv, hd, chunk, window, false, true);
        rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh / heads, chunk, window);
        // SAFETY: the prologue above wrote `args` for this call, the attended span is at most
        // `n_chunks * chunk` keys, and `finish` waits while the buffers are held.
        unsafe {
            rec.attn_kv_split_dynac_at(
                q.as_ref(),
                k.as_ref(),
                v.as_ref(),
                ka,
                va,
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                params.as_ref(),
                args.as_ref(),
                kv,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                scale,
                window,
                false, // q8
                cap,
            );
        }
    } else {
        rec.attn_kv_split_at(
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            ka,
            va,
            o.as_ref(),
            pm.as_ref(),
            pl.as_ref(),
            pacc.as_ref(),
            1, // rows
            pos,
            kv,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            None,  // canvas_lo
            false, // k Q8
            false, // v Q8
            cap,
            false, // batched
            None,  // kv_ml
        );
    }
    rec.finish().expect("the split dispatch");
    let mut got = vec![0.0f32; nh * hd];
    be.download(o.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .expect("download");
    got
}

/// A backend that takes the decode family with `heads` query heads a workgroup, and the short
/// Q·K pipeline where `short` says so. Both settings are pinned: a device's row may turn it on.
fn decode_backend(heads: usize, short: bool) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::env_config();
    for (key, value) in DECODE_TUNE {
        cfg.kernels.vulkan.tune.pin(key, value);
    }
    cfg.kernels.vulkan.tune.pin("attn_decode.enabled", "true");
    cfg.kernels
        .vulkan
        .tune
        .pin("attn_split.decode_gqa_heads", &heads.to_string());
    cfg.kernels.vulkan.tune.pin(
        "attn_decode.short_pipeline",
        if short { "all" } else { "off" },
    );
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
}

/// One build's output held to `reference` and `floor`, once its dispatch is the build the shape
/// expects.
fn score_build(
    be: &VulkanBackend,
    s: &Shape,
    inp: &AttnInputs,
    heads: usize,
    replay: bool,
    short: bool,
) -> Result<(Score, String), String> {
    let scale = scale_f32(s.hd);
    let chunk = crate::attn_chunk::static_chunk(s.keys, be.tuning().attn_decode_min_chunk);
    let case = s.case();
    let order = attn_order_of("attn_partial", &case, Some(chunk));
    let want = s.build(heads, replay, short);
    open_op(be);
    let got = run_build(be, s, inp, scale, chunk, replay);
    be.precision_log().end_op();
    let report = be.precision();
    // `open_op` files the dispatches under the prefill phase.
    let phase = report.phase(Phase::Prefill);
    assert!(phase.untagged.is_empty(), "untagged dispatches: {phase}");
    assert!(
        phase.inconsistent.is_empty(),
        "inconsistent dispatches: {phase}"
    );
    let (prec, _) = check_dispatch(&be.precision_log().tags(), &want)?;
    let reference = attention_reference(&case, inp, &prec, &order, f64::from(scale))?;
    let floor = attention_floor(
        &case,
        inp,
        &roundings(&prec)?,
        &order,
        CoopmatUnit::Unmodelled,
        scale,
    );
    let floor = reference.score(&floor).rms_ratio;
    Ok((reference.score(&got).with_floor(floor), want))
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_decode_builds_match_their_emulation() {
    let mut ran = BTreeSet::new();
    let mut failures = Vec::new();
    let mut device = String::new();
    for s in SHAPES {
        let inp = attn_inputs(&s.case(), 0xdec0de);
        for heads in s.heads() {
            for (replay, short) in [false, true]
                .into_iter()
                .flat_map(|replay| s.pipelines(heads).map(move |short| (replay, short)))
            {
                // A backend each, so the precision log holds this run's dispatch alone.
                let Some(be) = decode_backend(heads, short) else {
                    assert!(
                        ran.is_empty(),
                        "no device opened after {} builds",
                        ran.len()
                    );
                    assert!(failures.is_empty(), "attn_decode:\n{}", failures.join("\n"));
                    say!("SKIPPED the attn_decode builds: no Vulkan device");
                    return;
                };
                device = device_of(&be);
                let label = format!(
                    "keys={} nh={} nkv={} hd={} ring={}",
                    s.keys, s.nh, s.nkv, s.hd, s.ring
                );
                match score_build(&be, s, &inp, heads, replay, short) {
                    Ok((score, build)) => {
                        let verdict = score.verdict();
                        say!(
                            "attn_decode {label:<44} {build:<36} {} {score}",
                            if verdict.is_ok() { "PASS" } else { "FAIL" }
                        );
                        if let Err(why) = verdict {
                            failures.push(format!("{label} `{build}`: {why}"));
                        }
                        ran.insert(build);
                    }
                    Err(why) => failures.push(format!("{label}: {why}")),
                }
            }
        }
    }
    say!(
        "RAN the attn_decode builds on {device}: {} builds",
        ran.len()
    );
    assert!(failures.is_empty(), "attn_decode:\n{}", failures.join("\n"));
    assert_eq!(ran, built_decode(), "builds run");
}

/// The shapes reach every `attn_decode.comp` build the crate has, static and replayed, and in
/// each reach the key loop's tail after a pipelined trip.
#[test]
fn the_decode_shapes_name_every_attn_decode_build() {
    let min_chunk: usize = DECODE_TUNE[0].1.parse().expect("a chunk floor");
    let named = |keep: &dyn Fn(&Shape, bool) -> bool| -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        for s in SHAPES {
            for heads in s.heads() {
                for short in s.pipelines(heads).filter(|&short| keep(s, short)) {
                    names.extend([false, true].map(|replay| s.build(heads, replay, short)));
                }
            }
        }
        names
    };
    let built = built_decode();
    assert!(!built.is_empty(), "no attn_decode build");
    assert_eq!(named(&|_, _| true), built);
    assert_eq!(
        named(&|s, short| s.runs_the_tail_after_a_trip(min_chunk, short)),
        built
    );
}
