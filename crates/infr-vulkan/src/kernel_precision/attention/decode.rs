//! The `attn_decode` builds, run themselves: every head width, with and without a sliding window,
//! one and several query heads a workgroup, the full and the short Q·K pipeline, on the static
//! path and the record-once replay. The `attn_partial` builds decode takes with
//! `attn_decode.enabled` off run the same shapes. Every replayed run is made twice, with
//! `attn_split.combine_fast` off and on.
//!
//! The family is `attn_partial`'s decode arm with the other arms deleted, so each build is held to
//! the reference, the bound and the floor of `attn_partial`'s shape at the chunk the run takes.
//! The `-DG4_ROWSPLIT` builds (`attn_decode_g4_rowsplit` and `attn_decode_g4_rowsplit_dynac`) sum
//! their `P·V` pass sequentially in one 32-lane subgroup and reduce softmax across 32 lanes
//! instead of `attn_partial`'s `BlockSubgroups(2)` `P·V` / `Halving64` softmax order; they are
//! still scored here against `attn_partial`'s floor order, and stay well inside the computed bound.
//! The graph path cannot pick a build (a short case takes `attn_kv`), so a case drives the
//! recorder and asserts the one kernel it dispatched. A ring case attends the last `keys`
//! positions of a cache that has wrapped, against the reference of those keys alone.

use super::super::direct::open_op;
use super::super::elementwise::device_of;
use super::*;
use crate::attn_chunk::{replay_stride, static_chunk};
use crate::recorder::Recorder;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

/// The kernels a run takes: `attn_decode`'s builds, or `attn_partial` with the family off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Family {
    Decode,
    Partial,
}

/// How a run is recorded: with its shape as push constants, or as the record-once replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CallPath {
    Static,
    Replay,
}

const CALL_PATHS: [CallPath; 2] = [CallPath::Static, CallPath::Replay];

/// The Q·K loop `attn_decode.short_pipeline` picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Pipeline {
    Full,
    Short,
}

/// The settings a backend is pinned to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Setting {
    family: Family,
    /// Query heads a workgroup takes.
    heads: usize,
    pipeline: Pipeline,
    g4_rowsplit: bool,
    /// `attn_split.combine_fast`, which only a replayed run reads.
    combine_fast: bool,
}

/// One run of a shape.
#[derive(Clone, Copy, Debug)]
struct DecodeRun {
    setting: Setting,
    path: CallPath,
}

impl DecodeRun {
    /// The combine the run must dispatch.
    fn combine(&self) -> &'static str {
        match (self.path, self.setting.combine_fast) {
            (CallPath::Static, _) => "attn_combine",
            (CallPath::Replay, false) => "attn_combine_live",
            (CallPath::Replay, true) => "attn_combine_live_fast",
        }
    }
}

/// The seed of a shape's operands.
const SEED: u64 = 0xdec0de;

/// The seed of the values a ring cache holds outside the window.
const OUTSIDE_SEED: u64 = 0x0a75;

/// One decode attention: `keys` attended keys and the cache they sit in.
#[derive(Clone, Copy)]
struct Shape {
    keys: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    /// Rows of the ring cache, or 0 for a full-context cache. A ring shape's window is `keys`.
    ring: usize,
    /// The window of a full-context cache, at least `keys`, so that it attends every key and
    /// still takes the windowed build. 0 is none.
    window: usize,
    /// Whether a full-context cache pushes its capacity, as a ring cache always does.
    cap: bool,
    /// The chunk the recorder is given, or 0 for the one the pinned floor gives.
    chunk: usize,
    /// The scale pushed, `None` for the host's `1/√hd`. 0 leaves the kernel to its own default.
    scale: Option<f32>,
    /// A shape for the keys a subgroup has left over after its paired loop: it runs only the
    /// builds that have a short twin, and their twins, and not `attn_partial`.
    leftover: bool,
}

const fn shape(keys: usize, nh: usize, nkv: usize, hd: usize, ring: usize) -> Shape {
    Shape {
        keys,
        nh,
        nkv,
        hd,
        ring,
        window: 0,
        cap: false,
        chunk: 0,
        scale: None,
        leftover: false,
    }
}

/// A shape at a chunk of its own, the scale left to the kernel.
const fn chunked(
    keys: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    ring: usize,
    chunk: usize,
) -> Shape {
    Shape {
        chunk,
        scale: Some(0.0),
        ..shape(keys, nh, nkv, hd, ring)
    }
}

impl Shape {
    const fn capped(self) -> Self {
        Self { cap: true, ..self }
    }

    const fn windowed(self, window: usize) -> Self {
        Self { window, ..self }
    }

    const fn scaled(self, scale: f32) -> Self {
        Self {
            scale: Some(scale),
            ..self
        }
    }

    const fn leftover(self) -> Self {
        Self {
            leftover: true,
            ..self
        }
    }
}

/// The 523- and 4107-key shapes of the first group end in a chunk of 11 keys, 6 and 5 a subgroup:
/// the pipelined key loop takes whole trips and its tail has to follow with the rest. The 513-key
/// shapes end in a chunk of one key, which the tail takes without a trip before it. The second
/// group gives its chunk itself: past 16k a 64-key chunk on the static path and the replay's
/// 512-key one, where `span / 32` must clamp to the kernel's score slab.
const SHAPES: &[Shape] = &[
    shape(523, 64, 8, 64, 0),
    shape(523, 64, 8, 64, 1024),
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
    // hd 128, no window.
    chunked(2048, 32, 4, 128, 0, 512),
    chunked(1000, 32, 4, 128, 0, 256),
    chunked(513, 16, 2, 128, 0, 512),
    chunked(3000, 16, 8, 128, 0, 256),
    chunked(1024, 8, 8, 128, 0, 512),
    chunked(40, 8, 2, 128, 0, 32),
    chunked(1500, 16, 4, 128, 0, 256).scaled(1.0),
    chunked(1200, 16, 4, 128, 0, 256).capped(),
    chunked(8192, 32, 4, 128, 0, 256),
    chunked(32768, 32, 4, 128, 0, 512),
    chunked(32768, 32, 8, 128, 0, 512),
    // Records more chunks than a token can count, so the packed combine strides its partials
    // another way, under four heads of each kv head, which the row-split build takes.
    chunked(16416, 8, 2, 128, 0, 64),
    // hd 128, windowed: rings, then a full-context cache under a window as wide or wider.
    chunked(512, 32, 4, 128, 1024, 256),
    chunked(300, 16, 4, 128, 768, 256),
    chunked(513, 16, 4, 128, 1024, 512),
    chunked(1000, 16, 4, 128, 0, 256).windowed(4096).capped(),
    chunked(512, 16, 2, 128, 0, 256).windowed(512).capped(),
    // hd 256.
    chunked(2048, 16, 8, 256, 0, 512).capped(),
    chunked(1000, 8, 4, 256, 0, 256).scaled(1.0),
    chunked(1024, 16, 8, 256, 1536, 256),
    chunked(513, 8, 4, 256, 1024, 512),
    chunked(16416, 4, 1, 256, 0, 64),
    // hd 512.
    chunked(1024, 8, 2, 512, 0, 256).capped(),
    chunked(700, 8, 2, 512, 0, 256).scaled(1.0),
    chunked(512, 8, 2, 512, 1024, 256),
    chunked(513, 8, 2, 512, 1024, 512),
];

/// The chunk of the leftover-key shapes.
const LEFTOVER_CHUNK: usize = 32;

/// [`SHAPES`] and the leftover-key shapes: every count of keys a subgroup can have left when its
/// paired loop ends, in chunks from one key up, causal and windowed over a ring. At hd 256 the
/// leftover key is the one the tail loop has to compute, not the main loop.
fn shapes() -> Vec<Shape> {
    let leftover = |keys, hd, ring| chunked(keys, 8, 2, hd, ring, LEFTOVER_CHUNK).leftover();
    let mut out = SHAPES.to_vec();
    // A full chunk, a second, then one to ten more keys.
    for keys in 65..=74 {
        out.push(leftover(keys, 128, 0));
        out.push(leftover(keys, 256, 0));
    }
    // Under a window: a full chunk, then one to five more.
    for keys in 33..=37 {
        out.push(leftover(keys, 256, 48));
    }
    out
}

/// Every build of `attn_decode.comp` the crate has: a run of [`shapes`] has to dispatch each.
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
        if self.ring == 0 {
            self.window
        } else {
            self.keys
        }
    }

    /// The chunk the recorder is given at the floor `min_chunk`, which the static path's
    /// workgroups take as it is.
    fn recorded_chunk(&self, min_chunk: usize) -> usize {
        if self.chunk == 0 {
            static_chunk(self.keys, min_chunk)
        } else {
            self.chunk
        }
    }

    /// The chunk a run cuts the keys into: the replay's shaders raise the recorded one with the
    /// span, as [`static_chunk`] does at that floor.
    fn run_chunk(&self, min_chunk: usize, path: CallPath) -> usize {
        let chunk = self.recorded_chunk(min_chunk);
        match path {
            CallPath::Static => chunk,
            CallPath::Replay => static_chunk(self.keys, chunk),
        }
    }

    fn pushed_scale(&self) -> f32 {
        self.scale.unwrap_or_else(|| scale_f32(self.hd))
    }

    /// The scale the kernel multiplies by: its own default where it is pushed none.
    fn taken_scale(&self) -> f32 {
        let pushed = self.pushed_scale();
        if pushed > 0.0 {
            pushed
        } else {
            scale_f32(self.hd)
        }
    }

    /// The query heads a workgroup can take: the `-DGQA_G` builds exist for hd 64 (up to 8) and
    /// hd 128 (up to 4) without a window, and take heads of one kv head.
    fn heads(&self) -> impl Iterator<Item = usize> {
        let (group, grouped) = (
            self.nh / self.nkv,
            (self.hd == 64 || self.hd == 128) && self.window() == 0,
        );
        let (hd, leftover) = (self.hd, self.leftover);
        [1, 2, 4, 8]
            .into_iter()
            .filter(move |&g| {
                g == 1 || (grouped && (g <= 4 || hd == 64) && group.is_multiple_of(g))
            })
            .filter(move |&g| {
                !leftover || (hd == 128 && (g == 2 || g == 4)) || (hd != 128 && g == 1)
            })
    }

    /// Whether `attn_decode.short_pipeline` has a twin of the build this shape takes with
    /// `heads` query heads a workgroup.
    fn has_short(&self, heads: usize) -> bool {
        self.hd == 256 || (self.hd == 128 && heads == 2)
    }

    /// The settings of `short_pipeline` that dispatch different builds.
    fn pipelines(&self, heads: usize) -> impl Iterator<Item = Pipeline> {
        let twin = self.has_short(heads);
        [Pipeline::Full, Pipeline::Short]
            .into_iter()
            .filter(move |&p| twin || p == Pipeline::Full)
    }

    /// The `attn_decode` build this shape must dispatch.
    fn build(&self, heads: usize, path: CallPath, pipeline: Pipeline, g4_rowsplit: bool) -> String {
        let hd = if self.hd == 128 {
            String::new()
        } else {
            format!("_hd{}", self.hd)
        };
        let swa = if self.window() == 0 { "" } else { "_swa" };
        let g = if heads == 1 {
            String::new()
        } else {
            format!("_g{heads}")
        };
        let rowsplit = if g4_rowsplit { "_rowsplit" } else { "" };
        let replay = match path {
            CallPath::Static => "",
            CallPath::Replay => "_dynac",
        };
        let short = match pipeline {
            Pipeline::Full => "",
            Pipeline::Short => "_short",
        };
        format!("attn_decode{hd}{swa}{g}{rowsplit}{replay}{short}")
    }

    /// The kernel `run` of this shape must dispatch.
    fn kernel(&self, run: DecodeRun) -> String {
        match (run.setting.family, run.path) {
            (Family::Decode, path) => self.build(
                run.setting.heads,
                path,
                run.setting.pipeline,
                run.setting.g4_rowsplit,
            ),
            (Family::Partial, CallPath::Static) => "attn_partial_bda".to_string(),
            (Family::Partial, CallPath::Replay) => "attn_partial_dynac_bda".to_string(),
        }
    }

    /// The runs of the shape: every `attn_decode` build it takes and, but for a leftover-key
    /// shape, `attn_partial` on both call paths; the replayed ones also with the packed combine.
    fn runs(&self) -> Vec<DecodeRun> {
        let mut out = Vec::new();
        for heads in self.heads() {
            for path in CALL_PATHS {
                for pipeline in self.pipelines(heads) {
                    if !self.leftover || heads != 4 {
                        let setting = Setting {
                            family: Family::Decode,
                            heads,
                            pipeline,
                            g4_rowsplit: false,
                            combine_fast: false,
                        };
                        out.push(DecodeRun { setting, path });
                    }
                    if self.hd == 128
                        && self.window() == 0
                        && heads == 4
                        && pipeline == Pipeline::Full
                    {
                        let setting = Setting {
                            family: Family::Decode,
                            heads,
                            pipeline,
                            g4_rowsplit: true,
                            combine_fast: false,
                        };
                        out.push(DecodeRun { setting, path });
                    }
                }
            }
        }
        if !self.leftover {
            let setting = Setting {
                family: Family::Partial,
                heads: 1,
                pipeline: Pipeline::Full,
                g4_rowsplit: false,
                combine_fast: false,
            };
            out.extend(CALL_PATHS.map(|path| DecodeRun { setting, path }));
        }
        let packed: Vec<DecodeRun> = out
            .iter()
            .filter(|run| run.path == CallPath::Replay)
            .map(|&DecodeRun { setting, path }| DecodeRun {
                setting: Setting {
                    combine_fast: true,
                    ..setting
                },
                path,
            })
            .collect();
        out.extend(packed);
        out
    }

    /// Whether in some chunk of a run of the shape a subgroup's pipelined key loop takes a trip
    /// and leaves keys to the tail after it. For `g4_rowsplit`, each subgroup walks all keys of
    /// the chunk 4 at a time; otherwise the two subgroups take alternate keys, and a trip takes 4
    /// of a subgroup's keys in the full loop at head dim 128 and 2 in every other.
    fn runs_the_tail_after_a_trip(
        &self,
        min_chunk: usize,
        path: CallPath,
        pipeline: Pipeline,
        g4_rowsplit: bool,
    ) -> bool {
        let chunk = self.run_chunk(min_chunk, path);
        let last = self.keys - (self.keys.div_ceil(chunk) - 1) * chunk;
        if g4_rowsplit {
            return [chunk.min(self.keys), last]
                .iter()
                .any(|&len| len > 4 && !len.is_multiple_of(4));
        }
        let width = if self.hd == 128 && pipeline == Pipeline::Full {
            4
        } else {
            2
        };
        [chunk.min(self.keys), last].iter().any(|&len| {
            [len.div_ceil(2), len / 2]
                .iter()
                .any(|&keys| keys > width && !keys.is_multiple_of(width))
        })
    }

    /// The attention case of the attended keys alone, which the reference and floor are of.
    fn case(&self) -> AttnCase {
        self.case_of(self.keys, self.nh, self.nkv)
    }

    fn case_of(&self, keys: usize, nh: usize, nkv: usize) -> AttnCase {
        AttnCase::attention(
            "attn_decode",
            (1, keys, nh, nkv, self.hd),
            "attn_partial",
            DECODE_TUNE,
        )
    }

    /// The operands of the attended keys. [`attn_inputs`] draws Q and K for the scale `1/√hd`,
    /// so Q is shrunk for a larger one: the scores keep their spread, and no one key takes the
    /// softmax and hides a fault in the rest.
    fn inputs(&self) -> AttnInputs {
        let mut inp = attn_inputs(&self.case(), SEED);
        let shrink = scale_f32(self.hd) / self.taken_scale();
        for x in &mut inp.q {
            *x = emulate::round(Round::F16, *x * shrink);
        }
        inp
    }

    fn label(&self) -> String {
        format!(
            "keys={} nh={} nkv={} hd={} ring={} window={} cap={} chunk={} scale={}",
            self.keys,
            self.nh,
            self.nkv,
            self.hd,
            self.ring,
            self.window(),
            u8::from(self.cap),
            self.chunk,
            self.pushed_scale()
        )
    }

    /// `rows`, one per attended key, laid out as the kernel reads them: attended key `i` sits at
    /// ring row `(lo + i + shift) % ring`, `lo` the first attended position. A ring's other rows
    /// hold those of `outside`, which a kernel that read one would show. A nonzero `shift` is a
    /// planted fault.
    fn cache(&self, rows: &[f32], outside: Option<&[f32]>, shift: usize) -> Vec<f32> {
        let row = self.nkv * self.hd;
        let cap = if self.ring == 0 { self.keys } else { self.ring };
        let lo = self.kv_len() - self.keys;
        let mut out = outside.map_or_else(|| vec![0.0; cap * row], |o| o[..cap * row].to_vec());
        for i in 0..self.keys {
            let at = ((lo + i + shift) % cap) * row;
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
    chunk: usize,
    path: CallPath,
    shift: usize,
) -> Vec<f32> {
    let (kv, nh, nkv, hd, window) = (s.kv_len(), s.nh, s.nkv, s.hd, s.window());
    let scale = s.pushed_scale();
    let n_chunks = s.keys.div_ceil(chunk);
    let upload = |x: &[f32], usage| {
        let b = be.alloc(x.len() * 2, usage).expect("alloc");
        be.upload(b.as_ref(), &infr_testkit::f16_bytes(x))
            .expect("upload");
        b
    };
    let act = |bytes| be.alloc(bytes, BufferUsage::Activations).expect("alloc");
    let outside = (s.ring > 0).then(|| attn_inputs(&s.case_of(s.ring, nh, nkv), OUTSIDE_SEED));
    let kc = s.cache(&inp.k, outside.as_ref().map(|o| o.k.as_slice()), shift);
    let vc = s.cache(&inp.v, outside.as_ref().map(|o| o.v.as_slice()), shift);
    let q = upload(&inp.q, BufferUsage::Activations);
    let (k, v) = (
        upload(&kc, BufferUsage::KvCache),
        upload(&vc, BufferUsage::KvCache),
    );
    let ka = k.device_addr().expect("the K address");
    let va = v.device_addr().expect("the V address");
    let cap = if s.ring == 0 && !s.cap { 0 } else { kc.len() };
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
    if path == CallPath::Replay {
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

/// A backend pinned to `setting`. Every parameter is pinned: a device's row may turn one on.
fn decode_backend(setting: Setting) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::env_config();
    for (key, value) in DECODE_TUNE {
        cfg.kernels.vulkan.tune.pin(key, value);
    }
    cfg.kernels.vulkan.tune.pin(
        "attn_decode.enabled",
        match setting.family {
            Family::Decode => "true",
            Family::Partial => "false",
        },
    );
    cfg.kernels
        .vulkan
        .tune
        .pin("attn_split.decode_gqa_heads", &setting.heads.to_string());
    cfg.kernels.vulkan.tune.pin(
        "attn_decode.short_pipeline",
        match setting.pipeline {
            Pipeline::Full => "off",
            Pipeline::Short => "all",
        },
    );
    cfg.kernels.vulkan.tune.pin(
        "attn_decode.g4_rowsplit",
        if setting.g4_rowsplit { "true" } else { "false" },
    );
    cfg.kernels.vulkan.tune.pin(
        "attn_split.combine_fast",
        if setting.combine_fast {
            "true"
        } else {
            "false"
        },
    );
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
}

/// A reference and its floor, for the descriptor and chunk they were made under.
struct Held {
    prec: Precision,
    chunk: usize,
    reference: RowRef,
    floor: f64,
}

/// One run's output held to the reference and floor, once its dispatch is `want`. `held` keeps
/// the references made for this shape, which builds of one chunk share. `shift` is
/// [`Shape::cache`]'s.
fn score_build(
    be: &VulkanBackend,
    s: &Shape,
    inp: &AttnInputs,
    path: CallPath,
    shift: usize,
    want: &str,
    held: &mut Vec<Held>,
) -> Result<Score, String> {
    let min_chunk = be.tuning().attn_decode_min_chunk;
    let chunk = s.run_chunk(min_chunk, path);
    open_op(be);
    let got = run_build(be, s, inp, s.recorded_chunk(min_chunk), path, shift);
    be.precision_log().end_op();
    let report = be.precision();
    let tags = be.precision_log().tags();
    // The next run on this backend files its dispatch alone.
    be.precision_log().reset();
    // `open_op` files the dispatches under the prefill phase.
    let phase = report.phase(Phase::Prefill);
    assert!(phase.untagged.is_empty(), "untagged dispatches: {phase}");
    assert!(
        phase.inconsistent.is_empty(),
        "inconsistent dispatches: {phase}"
    );
    let (prec, _) = check_dispatch(&tags, want)?;
    let at = match held.iter().position(|h| h.prec == prec && h.chunk == chunk) {
        Some(at) => at,
        None => {
            let case = s.case();
            // `attn_decode_g4_rowsplit{,_dynac}` use a single-subgroup sequential P·V pass and
            // 32-lane softmax rather than `attn_partial`'s `BlockSubgroups(2)` P·V / `Halving64`
            // softmax order, but are scored here against `attn_partial`'s floor order too.
            let order = attn_order_of("attn_partial", &case, Some(chunk));
            let scale = s.taken_scale();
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
            held.push(Held {
                prec,
                chunk,
                reference,
                floor,
            });
            held.len() - 1
        }
    };
    Ok(held[at].reference.score(&got).with_floor(held[at].floor))
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_decode_builds_match_their_emulation() {
    let mut backends = BTreeMap::new();
    let mut ran = BTreeSet::new();
    let mut failures = Vec::new();
    let mut device = String::new();
    let mut rowsplit_skipped = false;
    for s in shapes() {
        let inp = s.inputs();
        let mut held = Vec::new();
        for run in s.runs() {
            let want = s.kernel(run);
            let opened = backends.len();
            let be = match backends.entry(run.setting) {
                Entry::Occupied(slot) => slot.into_mut(),
                Entry::Vacant(slot) => {
                    let Some(be) = decode_backend(run.setting) else {
                        assert!(opened == 0, "no device opened after {opened} backends");
                        infr_testkit::note_skip(&"the attn_decode builds: no Vulkan device");
                        return;
                    };
                    device = device_of(&be);
                    slot.insert(be)
                }
            };
            if run.setting.g4_rowsplit && !be.tuning().attn_decode_g4_rowsplit {
                rowsplit_skipped = true;
                continue;
            }
            let label = s.label();
            let combine = run.combine();
            match score_build(be, &s, &inp, run.path, 0, &want, &mut held) {
                Ok(score) => {
                    // A backend keeps every kernel it built: one with the packed combine runs
                    // replays alone, one without also runs the static path.
                    let allowed: &[&str] = if run.setting.combine_fast {
                        &["attn_combine_live_fast"]
                    } else {
                        &["attn_combine", "attn_combine_live"]
                    };
                    let combines: Vec<&str> = be
                        .built_kernel_names()
                        .into_iter()
                        .filter(|k| k.starts_with("attn_combine"))
                        .collect();
                    assert!(
                        combines.contains(&combine) && combines.iter().all(|k| allowed.contains(k)),
                        "{label} `{want}`: wanted `{combine}`, built {combines:?}"
                    );
                    let verdict = score.verdict();
                    say!(
                        "attn_decode {label:<80} {want:<36} {combine:<22} {} {score}",
                        if verdict.is_ok() { "PASS" } else { "FAIL" }
                    );
                    if let Err(why) = verdict {
                        failures.push(format!("{label} `{want}` `{combine}`: {why}"));
                    }
                    ran.insert(want);
                }
                Err(why) => failures.push(format!("{label} `{want}` `{combine}`: {why}")),
            }
        }
    }
    if rowsplit_skipped {
        say!(
            "SKIPPED attn_decode_g4_rowsplit / attn_decode_g4_rowsplit_dynac on {device}: device cannot pin 32-lane subgroups"
        );
    }
    say!(
        "RAN the attn_decode builds on {device}: {} builds",
        ran.len()
    );
    assert!(failures.is_empty(), "attn_decode:\n{}", failures.join("\n"));
    let mut expected = built_decode();
    if rowsplit_skipped {
        expected.remove("attn_decode_g4_rowsplit");
        expected.remove("attn_decode_g4_rowsplit_dynac");
    }
    expected.extend(["attn_partial_bda", "attn_partial_dynac_bda"].map(String::from));
    assert_eq!(ran, expected, "builds run");
}

/// A ring cache laid out one row off puts a row from outside the window into it and drops the
/// newest key, which a kernel that mapped a position to the wrong row would do. The output must
/// leave the bound, and the same run on the right layout must stay inside it, static and
/// replayed.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_ring_row_exceeds_the_bound() {
    let s = shape(523, 4, 1, 256, 1024);
    let inp = s.inputs();
    let setting = Setting {
        family: Family::Decode,
        heads: 1,
        pipeline: Pipeline::Full,
        g4_rowsplit: false,
        combine_fast: false,
    };
    let Some(be) = decode_backend(setting) else {
        infr_testkit::note_skip(&"the planted wrong ring row: no Vulkan device");
        return;
    };
    let mut held = Vec::new();
    for path in CALL_PATHS {
        let want = s.build(setting.heads, path, setting.pipeline, setting.g4_rowsplit);
        let caught = score_build(&be, &s, &inp, path, 1, &want, &mut held).expect("the dispatch");
        let err = caught
            .verdict()
            .expect_err("a cache one row off must exceed the bound");
        say!(
            "planted wrong ring row in `{want}` on {}: {err}",
            device_of(&be)
        );
        score_build(&be, &s, &inp, path, 0, &want, &mut held)
            .expect("the dispatch")
            .verdict()
            .unwrap_or_else(|why| panic!("`{want}` on the right layout: {why}"));
    }
}

/// The most query heads of the first kv head the dropped-key test scores, which bounds its work.
const HOST_HEADS: usize = 2;

/// Every shape can see a key fault: the host's floor with the last attended key dropped leaves
/// the limit the floor sets. A shape whose softmax one key takes would pass such a fault.
///
/// It scores up to [`HOST_HEADS`] query heads of the first kv head, and counts the outputs of
/// the others as exact, so the fault's RMS over the whole output is at least what it holds. Its
/// limit rests on the floor of those heads alone, where the GPU test's rests on the whole
/// output's floor.
#[test]
fn a_dropped_key_leaves_the_bound_in_every_decode_shape() {
    let prec = row_of(TABLE, "attn_partial").expect("the row").allowed[0];
    let r = roundings(&prec).expect("roundings");
    let min_chunk: usize = DECODE_TUNE[0].1.parse().expect("a chunk floor");
    let mut blind = Vec::new();
    let mut least = f64::INFINITY;
    for s in shapes() {
        let heads = (s.nh / s.nkv).min(HOST_HEADS);
        let full = s.inputs();
        let first_kv_head = |x: &[f32]| -> Vec<f32> {
            x.chunks(s.nkv * s.hd)
                .flat_map(|row| &row[..s.hd])
                .copied()
                .collect()
        };
        let inp = AttnInputs {
            q: full.q[..heads * s.hd].to_vec(),
            k: first_kv_head(&full.k),
            v: first_kv_head(&full.v),
            cap: full.cap,
        };
        let case = s.case_of(s.keys, heads, 1);
        let dropped = s.case_of(s.keys - 1, heads, 1);
        let chunks: BTreeSet<usize> = CALL_PATHS
            .iter()
            .map(|&path| s.run_chunk(min_chunk, path))
            .collect();
        for chunk in chunks {
            let order = attn_order_of("attn_partial", &case, Some(chunk));
            let scale = s.taken_scale();
            let reference = attention_reference(&case, &inp, &prec, &order, f64::from(scale))
                .expect("a reference");
            let host = |case: &AttnCase| {
                attention_floor(case, &inp, &r, &order, CoopmatUnit::Unmodelled, scale)
            };
            let floor = reference.score(&host(&case)).rms_ratio;
            let fault = reference.score(&host(&dropped)).with_floor(floor);
            let diluted = fault.rms_ratio * (heads as f64 / s.nh as f64).sqrt();
            let margin = fault.worst_ratio.max(diluted / fault.rms_limit());
            least = least.min(margin);
            if margin <= 1.0 {
                blind.push(format!("{} at chunk {chunk}: {margin:.3}", s.label()));
            }
        }
    }
    say!("a dropped key in the decode shapes: at least {least:.1}x the limit");
    assert!(
        blind.is_empty(),
        "shapes that would pass a dropped key, with the fault's ratio to the limit:\n{}",
        blind.join("\n")
    );
}

/// The shapes reach every `attn_decode.comp` build the crate has, static and replayed, and in
/// each reach the key loop's tail after a pipelined trip. Every head width has a ring shape,
/// whose ring has wrapped and holds its window. Some row-split run with the packed combine, over
/// more than one kv head, lays its partials out by another stride than the recorded chunks.
#[test]
fn the_decode_shapes_name_every_attn_decode_build() {
    let min_chunk: usize = DECODE_TUNE[0].1.parse().expect("a chunk floor");
    let all = shapes();
    let named = |keep: &dyn Fn(&Shape, CallPath, Pipeline, bool) -> bool| -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        for s in &all {
            for run in s.runs() {
                let decode = run.setting.family == Family::Decode;
                if decode && keep(s, run.path, run.setting.pipeline, run.setting.g4_rowsplit) {
                    names.insert(s.kernel(run));
                }
            }
        }
        names
    };
    let built = built_decode();
    assert!(!built.is_empty(), "no attn_decode build");
    assert_eq!(named(&|_, _, _, _| true), built);
    assert_eq!(
        named(&|s, path, pipeline, g4_rowsplit| {
            s.runs_the_tail_after_a_trip(min_chunk, path, pipeline, g4_rowsplit)
        }),
        built
    );
    for s in all.iter().filter(|s| s.ring > 0) {
        assert!(
            s.ring >= s.keys && s.kv_len() > s.ring,
            "{}: the ring is shorter than its window, or never wraps",
            s.label()
        );
    }
    for hd in [64, 128, 256, 512] {
        assert!(
            all.iter().any(|s| s.hd == hd && s.ring > 0),
            "no ring shape at head dim {hd}"
        );
    }
    assert!(
        all.iter().any(|s| {
            let chunk = s.recorded_chunk(min_chunk);
            let n_chunks = s.keys.div_ceil(chunk);
            s.nkv > 1
                && replay_stride(true, chunk, n_chunks) != n_chunks
                && s.runs()
                    .iter()
                    .any(|run| run.setting.g4_rowsplit && run.setting.combine_fast)
        }),
        "no row-split run over two kv heads packs its partials closer than the recorded chunks"
    );
}
