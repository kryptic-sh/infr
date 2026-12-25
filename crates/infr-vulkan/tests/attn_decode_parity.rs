//! BITWISE parity of the decode-only split-K pass 1 family (`attn_decode.comp`)
//! with the general `attn_partial` builds it specializes.
//!
//! Every member of the family is `attn_partial_bda`'s matching arm with the other arms deleted:
//! `attn_decode` is the hd=128 f16 causal arm (120 → 96 VGPRs and 5120 → 3072 B LDS), and
//! the family adds `-DSWA -DRING` (sliding-window layers and the ring cache they allocate) and
//! `-DDHD4=64/128` (hd 256 / 512) as further build-time specializations — all twelve measured at
//! the same 96 VGPRs / 3072 B LDS, zero spills.
//!
//! Nothing about the arithmetic changes — same key→lane mapping, same software pipeline, same PLAIN
//! `subgroupAdd` — so the output must be identical to the LAST BIT, and this file asserts exactly
//! that: `f32::to_bits()`, no tolerance. Bit-identity is what makes them safe to ship without
//! re-blessing a single golden.
//!
//! The failure mode being guarded is SILENT: a wrong ring row, a dropped key or a mis-derived
//! window floor produces plausible finite numbers, not a crash. So the shape table deliberately
//! includes a ring cache PAST ITS WRAP (`kv_len` several times the ring's row count), windows
//! smaller than / larger than / unaligned to the chunk, ragged last chunks and single-key chunks.
//!
//! Both production call paths are covered, because they select the kernel independently:
//!  * `attn_kv_split_at` — the STATIC push-constant path (`INFR_SEAM_REPLAY=0`, and
//!    small-m callers at rows==1).
//!  * `attn_live_prologue` + `attn_kv_split_dynac_at` — the record-once REPLAY path, which is
//!    what real decode runs. A variant wired only into the static path is a measured no-op.
//!
//! The two legs are run on two backends differing ONLY in the tuning parameter
//! `attn_decode.enabled`, i.e. through the real production selector rather than a test-only
//! entry point. Afterwards `built_kernel_names()` is asserted BOTH ways: the fast leg must have
//! built every expected family member and NO `attn_partial*` kernel at all (one shape quietly
//! falling back would otherwise hide behind another shape that took the fast path), and the
//! reference leg must be the exact mirror.
//!
//! The `attn_split.decode_gqa_heads` builds (`-DGQA_G=2|4`, one workgroup per GQA_G query heads
//! of a kv head) are held to the same standard against the one-head build:
//! [`attn_decode_gqa_heads_are_bit_identical`] runs every hd-128 causal shape with 2 and 4 heads
//! per workgroup and asserts on raw bits, through both call paths, that each grouped build ran.
//!
//! The `attn_decode.short_pipeline` builds (`-DQK_SHORT`, half the keys in registers) are held to
//! the same standard against the build each replaces:
//! [`attn_decode_short_pipeline_is_bit_identical`].
//!
//! Run: `cargo test --release -p infr-vulkan --test attn_decode_parity`
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_vulkan::VulkanBackend;
use std::collections::BTreeSet;
use std::sync::Arc;

/// `n` f16 elements drawn from [-1, 1). SIGNED: a non-negative K/Q makes every score large and
/// positive, which lets one key dominate the softmax and hides disagreement in the rest.
fn f16_data(n: usize, seed: u64) -> Vec<u8> {
    let mut r = rngr::XorShift64::new(seed | 1);
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        out.extend_from_slice(
            &half::f16::from_f32(r.next_f32() * 2.0 - 1.0)
                .to_bits()
                .to_le_bytes(),
        );
    }
    out
}

struct Shape {
    kv_len: usize,
    nh: usize,
    nkv: usize,
    /// 128, 256 or 512 — each has its own build (`-DDHD4=32/64/128`).
    hd: usize,
    /// Static path: the chunk itself. Replay path: the BAKED minimum, from which the kernel's
    /// SELF_CHUNK arm re-derives `max(chunk, min(max(span/32, 64), 512))`.
    chunk: usize,
    /// Caller scale; 0.0 → the kernel's 1/√hd default (which is the shipped decode case).
    scale: f32,
    /// Sliding-window width; 0 = full causal. Nonzero selects the `-DSWA -DRING` build.
    window: usize,
    /// Cache ROW capacity when the layer is a ring (`seam`'s `window + ubatch` sizing). 0 = a
    /// full-context cache of `kv_len` rows. When nonzero and below `kv_len` the ring has WRAPPED,
    /// which is the case that makes `attn_partial`'s `j % rcap` row map observable at all.
    ring_rows: usize,
    /// Push a nonzero planar-Q8 `cap` for a FULL-CONTEXT cache. It is otherwise dead for an f16
    /// cache except that `attn_partial` derives its ring-row modulo from it — so a nonzero,
    /// full-context `cap` is what proves the causal builds' host-gate row bound is right rather
    /// than merely untested. Ignored (forced on) when `ring_rows` is set, since a real ring layer
    /// always pushes its capacity.
    cap_elems: bool,
    label: &'static str,
}

const SHAPES: &[Shape] = &[
    // ── hd 128, full causal ────────────────────────────────────
    // The decode shape, scaled down: GQA g=8, four full chunks.
    Shape {
        kv_len: 2048,
        nh: 32,
        nkv: 4,
        hd: 128,
        chunk: 512,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd128 gqa8 kv2048 c512",
    },
    // Ragged last chunk (1000 = 3*256 + 232) — exercises the un-pipelined key tail.
    Shape {
        kv_len: 1000,
        nh: 32,
        nkv: 4,
        hd: 128,
        chunk: 256,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd128 gqa8 kv1000 c256 ragged",
    },
    // A chunk holding a SINGLE key (513 = 512 + 1): that workgroup's 4-key pipelined loop never
    // runs and only one of the two waves has a key at all.
    Shape {
        kv_len: 513,
        nh: 16,
        nkv: 2,
        hd: 128,
        chunk: 512,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd128 gqa8 kv513 c512 single-key chunk",
    },
    // Two query heads per kv head (Qwen3-1.7B's 16 over 8): `attn_split.decode_gqa_heads = 4`
    // narrows to 2 here. Ragged (3000 = 11*256 + 184).
    Shape {
        kv_len: 3000,
        nh: 16,
        nkv: 8,
        hd: 128,
        chunk: 256,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd128 gqa2 kv3000 c256 ragged",
    },
    // MHA (g == 1, nh == nkv) — the other end of the workgroup → (head, chunk) decomposition.
    Shape {
        kv_len: 1024,
        nh: 8,
        nkv: 8,
        hd: 128,
        chunk: 512,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd128 mha kv1024 c512",
    },
    // kv_len below one chunk: fewer keys than one pipelined iteration covers (8 per workgroup).
    Shape {
        kv_len: 40,
        nh: 8,
        nkv: 2,
        hd: 128,
        chunk: 32,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd128 kv40 c32 sub-chunk",
    },
    // Caller-supplied scale (gemma4's 1.0) instead of the 1/√hd default — a different branch of
    // the `pc.scale > 0` select, and the multiply that every score passes through.
    Shape {
        kv_len: 1500,
        nh: 16,
        nkv: 4,
        hd: 128,
        chunk: 256,
        scale: 1.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd128 gqa4 kv1500 c256 scale=1.0",
    },
    // Nonzero `cap` (a full-context cache): `attn_partial` computes RROW(j) = j % kv_len, which is
    // the identity here — the condition the host gate checks as `pos < cap/(nkv*hd)`.
    Shape {
        kv_len: 1200,
        nh: 16,
        nkv: 4,
        hd: 128,
        chunk: 256,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: true,
        label: "hd128 gqa4 kv1200 c256 cap>0",
    },
    // The BENCHMARKED shapes, so no timed configuration goes unverified. `adaptive_chunk` picks
    // 256 at d8192 and 512 at d32768.
    Shape {
        kv_len: 8192,
        nh: 32,
        nkv: 4,
        hd: 128,
        chunk: 256,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd128 gqa8 kv8192 c256 (benched)",
    },
    Shape {
        kv_len: 32768,
        nh: 32,
        nkv: 4,
        hd: 128,
        chunk: 512,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd128 gqa8 kv32768 c512 (benched)",
    },
    // Qwen3-8B's decode shape at depth: four query heads per kv head, so `decode_gqa_heads` = 4
    // takes `attn_decode_g4` here, the build a `2@0;4@4` ladder reaches at 32k.
    Shape {
        kv_len: 32768,
        nh: 32,
        nkv: 8,
        hd: 128,
        chunk: 512,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd128 gqa4 kv32768 c512 (Qwen3-8B at depth)",
    },
    // Past the 16k (16384 + 32 = 16416) SELF_CHUNK boundary with GQA_G=2: guards against
    // `attn_decode.comp`'s `sc[GQA_G * 512]` OOB write when `span / 32 = 513 > SC_MAX`.
    // `chunk = 64` keeps `n_chunks = 257 <= ATTN_MAX_CHUNKS` on the static path while replay's
    // `SELF_CHUNK` clamps `16416 / 32 = 513` to `512`.
    Shape {
        kv_len: 16416,
        nh: 4,
        nkv: 2,
        hd: 128,
        chunk: 64,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd128 gqa2 kv16416 c64 past-16k",
    },
    // ── hd 128, sliding window (`-DSWA -DRING`) ────────────────────────────────────
    // THE ring case: a 1024-row ring four wraps deep. Every attended position j in
    // [kv_len-512, kv_len) maps to row j % 1024, and three quarters of the cache's rows hold data
    // that must NOT be read. Getting this wrong is silent garbage, so it is the shape the
    // deliberate-break run targets.
    Shape {
        kv_len: 4096,
        nh: 32,
        nkv: 4,
        hd: 128,
        chunk: 256,
        scale: 0.0,
        window: 512,
        ring_rows: 1024,
        cap_elems: false,
        label: "hd128 swa512 kv4096 ring1024 (4 wraps)",
    },
    // Window NOT chunk-aligned (300 vs chunk 256) and a ring that wraps: the window floor
    // `lo = kv_len - window` lands mid-chunk, so `j0 = lo + c*chunk` is unaligned to the ring too.
    Shape {
        kv_len: 2000,
        nh: 16,
        nkv: 4,
        hd: 128,
        chunk: 256,
        scale: 0.0,
        window: 300,
        ring_rows: 768,
        cap_elems: false,
        label: "hd128 swa300 kv2000 ring768 unaligned",
    },
    // Window WIDER than the cache is deep: `lo` folds to 0 and the SWA build must degenerate to
    // the causal one, on a full-context cache (no wrap).
    Shape {
        kv_len: 1000,
        nh: 16,
        nkv: 4,
        hd: 128,
        chunk: 256,
        scale: 0.0,
        window: 4096,
        ring_rows: 0,
        cap_elems: true,
        label: "hd128 swa4096 kv1000 window>kv",
    },
    // Window EXACTLY the depth: `qpos1 > window` is false, so `lo` must fold to 0 — the off-by-one
    // boundary of the window floor, on a full-context cache that still pushes a nonzero `cap`.
    Shape {
        kv_len: 512,
        nh: 16,
        nkv: 2,
        hd: 128,
        chunk: 256,
        scale: 0.0,
        window: 512,
        ring_rows: 0,
        cap_elems: true,
        label: "hd128 swa512 kv512 window==kv boundary",
    },
    // Ragged window span with a single-key last chunk: span 513 over chunk 512.
    Shape {
        kv_len: 3000,
        nh: 16,
        nkv: 4,
        hd: 128,
        chunk: 512,
        scale: 0.0,
        window: 513,
        ring_rows: 1024,
        cap_elems: false,
        label: "hd128 swa513 kv3000 ring1024 single-key chunk",
    },
    // ── hd 256 (`-DDHD4=64`) — gemma3-12b / gemma4 layers ────────────────────────────────────
    Shape {
        kv_len: 2048,
        nh: 16,
        nkv: 8,
        hd: 256,
        chunk: 512,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: true,
        label: "hd256 gqa2 kv2048 c512 causal",
    },
    Shape {
        kv_len: 1000,
        nh: 8,
        nkv: 4,
        hd: 256,
        chunk: 256,
        scale: 1.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd256 gqa2 kv1000 c256 ragged scale=1.0",
    },
    Shape {
        kv_len: 4096,
        nh: 16,
        nkv: 8,
        hd: 256,
        chunk: 256,
        scale: 0.0,
        window: 1024,
        ring_rows: 1536,
        cap_elems: false,
        label: "hd256 swa1024 kv4096 ring1536 (wrapped)",
    },
    Shape {
        kv_len: 1500,
        nh: 8,
        nkv: 4,
        hd: 256,
        chunk: 512,
        scale: 0.0,
        window: 513,
        ring_rows: 1024,
        cap_elems: false,
        label: "hd256 swa513 kv1500 ring1024 single-key chunk",
    },
    // Exact `gemma-3-1b-it` shape at the exact 16k (16384 + 32 = 16416) OOB boundary:
    // `span / 32 = 513` must clamp to `SC_MAX = 512` in replay.
    Shape {
        kv_len: 16416,
        nh: 4,
        nkv: 1,
        hd: 256,
        chunk: 64,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd256 gqa4 kv16416 c64 past-16k",
    },
    // ── hd 512 (`-DDHD4=128`) — gemma4 / qwen3.5 layers ──────────────────────────────────────
    Shape {
        kv_len: 1024,
        nh: 8,
        nkv: 2,
        hd: 512,
        chunk: 256,
        scale: 0.0,
        window: 0,
        ring_rows: 0,
        cap_elems: true,
        label: "hd512 gqa4 kv1024 c256 causal",
    },
    Shape {
        kv_len: 700,
        nh: 8,
        nkv: 2,
        hd: 512,
        chunk: 256,
        scale: 1.0,
        window: 0,
        ring_rows: 0,
        cap_elems: false,
        label: "hd512 gqa4 kv700 c256 ragged scale=1.0",
    },
    Shape {
        kv_len: 2048,
        nh: 8,
        nkv: 2,
        hd: 512,
        chunk: 256,
        scale: 0.0,
        window: 512,
        ring_rows: 1024,
        cap_elems: false,
        label: "hd512 swa512 kv2048 ring1024 (wrapped)",
    },
    Shape {
        kv_len: 1500,
        nh: 8,
        nkv: 2,
        hd: 512,
        chunk: 512,
        scale: 0.0,
        window: 513,
        ring_rows: 1024,
        cap_elems: false,
        label: "hd512 swa513 kv1500 ring1024 single-key chunk",
    },
];

impl Shape {
    /// Window floor for the single decode row at position `kv_len-1` — the shader's
    /// `lo = (window > 0 && qpos1 > window) ? qpos1 - window : 0`, and (at rows == 1) also the
    /// adapter's chunk-grid `swa_base`.
    fn lo(&self) -> usize {
        if self.window > 0 && self.kv_len > self.window {
            self.kv_len - self.window
        } else {
            0
        }
    }
    /// Cache row capacity: a ring's declared rows, else the full context.
    fn rows_alloc(&self) -> usize {
        if self.ring_rows > 0 {
            self.ring_rows
        } else {
            self.kv_len
        }
    }
    /// The planar-Q8 `cap` push constant = total cache ELEMENTS. A ring layer always pushes it
    /// (that is where `rcap` comes from); a full-context layer only when the shape says so.
    fn cap(&self) -> usize {
        if self.ring_rows > 0 || self.cap_elems {
            self.rows_alloc() * self.nkv * self.hd
        } else {
            0
        }
    }
    /// The family member this shape must select, in both form factors.
    fn expect_kernels(&self) -> [String; 2] {
        let hd = match self.hd {
            128 => "",
            256 => "_hd256",
            512 => "_hd512",
            other => panic!("shape {}: unhandled hd {other}", self.label),
        };
        let swa = if self.window > 0 { "_swa" } else { "" };
        [
            format!("attn_decode{hd}{swa}"),
            format!("attn_decode{hd}{swa}_dynac"),
        ]
    }
}

/// One shape's two outputs — the static path and the record-once replay path — as raw f32 bits.
struct Legs {
    stat: Vec<u32>,
    replay: Vec<u32>,
}

fn run_shape(be: &VulkanBackend, s: &Shape) -> Legs {
    let (kv_len, nh, nkv, hd, chunk) = (s.kv_len, s.nh, s.nkv, s.hd, s.chunk);
    let pos = kv_len - 1; // rows == 1: the decode query is position kv_len-1
    let cache_elems = s.rows_alloc() * nkv * hd;
    let cap = s.cap();
    let lo = s.lo();

    let qb = be.alloc(nh * hd * 2, BufferUsage::Activations).unwrap();
    be.upload(qb.as_ref(), &f16_data(nh * hd, 101)).unwrap();
    let kb = be.alloc(cache_elems * 2, BufferUsage::KvCache).unwrap();
    let vb = be.alloc(cache_elems * 2, BufferUsage::KvCache).unwrap();
    be.upload(kb.as_ref(), &f16_data(cache_elems, 11)).unwrap();
    be.upload(vb.as_ref(), &f16_data(cache_elems, 23)).unwrap();
    let ka = kb.device_addr().expect("KvCache K device address");
    let va = vb.device_addr().expect("KvCache V device address");

    // Chunk grid: a sliding-window layer chunks only the union span `[lo, kv_len)`, exactly as
    // `adapter/lower/attention/route.rs`'s `swa_base`/`span` do — the shader derives the same base
    // from pos/window, so a grid over the full cache would launch chunks the kernel never maps. The
    // replay path derives its own (never smaller) chunk from the live kv_len, so its live count is
    // <= this one and the shared pm/pl/pacc stride is safe for both.
    let n_chunks = (kv_len - lo).div_ceil(chunk);
    let pm = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pl = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pacc = be
        .alloc(nh * n_chunks * hd * 4, BufferUsage::Activations)
        .unwrap();
    let o_bytes = nh * hd * 4;
    let bits = |b: &dyn Buffer| -> Vec<u32> {
        let mut out = vec![0u8; o_bytes];
        be.download(b, &mut out).unwrap();
        bytemuck::cast_slice::<u8, u32>(&out).to_vec()
    };

    // ── static path ──────────────────────────────────────────────────────────────────────────
    let o_stat = be.alloc(o_bytes, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.attn_kv_split_at(
        qb.as_ref(),
        kb.as_ref(),
        vb.as_ref(),
        ka,
        va,
        o_stat.as_ref(),
        pm.as_ref(),
        pl.as_ref(),
        pacc.as_ref(),
        1, // rows
        pos,
        kv_len,
        nh,
        nkv,
        hd,
        chunk,
        n_chunks,
        s.scale,
        s.window,
        None,  // canvas_lo
        false, // k f16
        false, // v f16
        cap,
        false, // batched
        None,  // kv_ml
    );
    rec.finish().unwrap();
    let stat = bits(o_stat.as_ref());

    // ── record-once replay path ──────────────────────────────────────────────────────────────
    let params = be.alloc(8, BufferUsage::Activations).unwrap();
    be.upload(
        params.as_ref(),
        bytemuck::cast_slice(&[pos as u32, kv_len as u32]),
    )
    .unwrap();
    let args = be.alloc(16, BufferUsage::Activations).unwrap();
    let o_rep = be.alloc(o_bytes, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    // The prologue's grid is one workgroup per chunk and per GQA_G query heads, as the adapter
    // records it.
    let gqa = rec.attn_split_replay_gqa_heads(kv_len, nh, nkv, hd, chunk, s.window, false, true);
    rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh / gqa, chunk, s.window);
    // SAFETY: the prologue above wrote `args` for this call, the attended span is within
    // `n_chunks * chunk`, and `finish` waits while the buffers are held.
    unsafe {
        rec.attn_kv_split_dynac_at(
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            ka,
            va,
            o_rep.as_ref(),
            pm.as_ref(),
            pl.as_ref(),
            pacc.as_ref(),
            params.as_ref(),
            args.as_ref(),
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            s.scale,
            s.window,
            false, // q8
            cap,
        )
    };
    rec.finish().unwrap();
    let replay = bits(o_rep.as_ref());
    Legs { stat, replay }
}

/// A backend whose config differs from the default in nothing but the fast-path knob, so the two
/// legs go through the production selector rather than a test-only entry point. The device is
/// still the one `INFR_DEV` names. One head per workgroup and the full Q·K loop are pinned, so the
/// fast leg runs the one-head default family on a device whose table row groups heads or takes the
/// short loop; those builds have their own tests against it.
fn backend(attn_decode: bool) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels.vulkan.tune.pin(
        "attn_decode.enabled",
        if attn_decode { "true" } else { "false" },
    );
    cfg.kernels
        .vulkan
        .tune
        .pin("attn_split.decode_gqa_heads", "1");
    cfg.kernels
        .vulkan
        .tune
        .pin("attn_decode.short_pipeline", "off");
    infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg)))
}

fn run_all(attn_decode: bool) -> Option<(Vec<Legs>, Vec<&'static str>)> {
    let be = backend(attn_decode)?;
    let out = SHAPES.iter().map(|s| run_shape(&be, s)).collect();
    Some((out, be.built_kernel_names()))
}

/// The shapes the `-DGQA_G` builds serve: hd 128, no window, at least two query heads per kv head.
fn gqa_shapes() -> Vec<&'static Shape> {
    SHAPES
        .iter()
        .filter(|s| s.hd == 128 && s.window == 0 && (s.nh / s.nkv).is_multiple_of(2))
        .collect()
}

/// The heads per workgroup a shape takes when `attn_split.decode_gqa_heads` asks for `want`: the
/// largest of 4, 2 and 1 at most `want` dividing the heads per kv head.
fn narrowed(want: usize, s: &Shape) -> usize {
    [4, 2]
        .into_iter()
        .find(|&g| g <= want && (s.nh / s.nkv).is_multiple_of(g))
        .unwrap_or(1)
}

/// [`gqa_shapes`] on the default `attn_decode` path with `attn_split.decode_gqa_heads` = `want`.
fn run_gqa(want: usize) -> Option<(Vec<Legs>, Vec<&'static str>)> {
    run_gqa_on(want, gqa_shapes())
}

/// [`run_gqa`] over `shapes` alone, so the kernels the backend built are the ones those shapes
/// dispatched.
fn run_gqa_on(want: usize, shapes: Vec<&'static Shape>) -> Option<(Vec<Legs>, Vec<&'static str>)> {
    run_pipeline_on(want, false, &shapes)
}

/// `shapes` with `attn_split.decode_gqa_heads` = `want` and `attn_decode.short_pipeline` = `short`,
/// and the kernels the backend built for them.
fn run_pipeline_on(
    want: usize,
    short: bool,
    shapes: &[&'static Shape],
) -> Option<(Vec<Legs>, Vec<&'static str>)> {
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels
        .vulkan
        .tune
        .pin("attn_split.decode_gqa_heads", &want.to_string());
    cfg.kernels.vulkan.tune.pin(
        "attn_decode.short_pipeline",
        if short { "all" } else { "off" },
    );
    let be = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg)))?;
    let out = shapes.iter().map(|s| run_shape(&be, s)).collect();
    Some((out, be.built_kernel_names()))
}

/// Non-vacuity: the reference must be finite and mostly non-zero, or "identical" means nothing.
fn assert_real_signal(bits: &[u32], what: &str) {
    let v: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
    assert!(
        v.iter().all(|x| x.is_finite()),
        "{what}: reference output has non-finite values"
    );
    let nz = v.iter().filter(|x| x.abs() > 1e-6).count();
    assert!(
        nz * 4 > v.len() * 3,
        "{what}: reference output is mostly zero ({nz}/{}) — the compare would be vacuous",
        v.len()
    );
}

fn compare(want: &[u32], got: &[u32], hd: usize, what: &str) {
    compare_kernels(want, got, hd, what, "attn_partial", "attn_decode");
}

fn compare_kernels(want: &[u32], got: &[u32], hd: usize, what: &str, wname: &str, gname: &str) {
    assert_eq!(want.len(), got.len(), "{what}: length mismatch");
    let mut ndiff = 0usize;
    let mut first = None;
    for (i, (&w, &g)) in want.iter().zip(got).enumerate() {
        if w != g {
            ndiff += 1;
            first.get_or_insert((i, w, g));
        }
    }
    if let Some((i, w, g)) = first {
        panic!(
            "{what}: {ndiff}/{} outputs differ; first at head {} dim {} — {wname} {:#010x} \
             ({}) vs {gname} {:#010x} ({}). This kernel family is required to be BIT-identical; \
             a tolerance is not the fix.",
            want.len(),
            i / hd,
            i % hd,
            w,
            f32::from_bits(w),
            g,
            f32::from_bits(g)
        );
    }
}

/// The host-only half of [`attn_decode_is_bit_identical_to_attn_partial`], split out so it runs
/// on runners with no device.
#[test]
fn attn_decode_shape_table_exercises_wrapped_rings() {
    // Shape-table sanity, so a typo cannot make a case silently weaker than it reads: every ring
    // shape must actually have WRAPPED, and its row count must cover the window (a ring shorter
    // than its window would be recycling live positions, which is a broken configuration rather
    // than a hard case).
    for s in SHAPES {
        if s.ring_rows > 0 {
            assert!(
                s.kv_len > s.ring_rows,
                "{}: ring_rows {} >= kv_len {} — the ring never wraps, so `j % rcap` is the \
                 identity and this shape proves nothing about the row map",
                s.label,
                s.ring_rows,
                s.kv_len
            );
            assert!(
                s.ring_rows >= s.window,
                "{}: ring_rows {} < window {} — the ring recycles rows the mask still needs",
                s.label,
                s.ring_rows,
                s.window
            );
        }
    }
    // …and every head dim must have at least one WRAPPED ring among its shapes, since the ring row
    // map is per-build code (each `-DDHD4` arm spells its own `RROW(j) * stride` indices).
    for hd in [128usize, 256, 512] {
        assert!(
            SHAPES
                .iter()
                .any(|s| s.hd == hd && s.ring_rows > 0 && s.kv_len > s.ring_rows),
            "no wrapped-ring shape at hd {hd} — that build's row map would go unverified"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_decode_is_bit_identical_to_attn_partial() {
    // Reference FIRST, then drop its backend: each leg allocates a 32768-row f16 KV cache, and
    // holding two devices' worth at once is pure waste when the outputs are plain host Vecs.
    let Some((want, ref_kernels)) = run_all(false) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    let (got, fast_kernels) = run_all(true).expect("second backend");

    // Assert the gate RAN, on BOTH sides. Membership alone is too weak once several shapes map to
    // the same kernel — one shape falling back would hide behind another that did not. The
    // "no attn_partial at all" clause is what makes it per-shape: any fallback anywhere in the
    // table puts an `attn_partial*` name in the fast leg's set.
    let want_fast: BTreeSet<String> = SHAPES.iter().flat_map(|s| s.expect_kernels()).collect();
    let fast: BTreeSet<&str> = fast_kernels.iter().copied().collect();
    for k in &want_fast {
        assert!(
            fast.contains(k.as_str()),
            "the fast path never dispatched {k} (built: {fast_kernels:?}) — the host gate in \
             Recorder rejected a shape, so this test proves less than it claims"
        );
    }
    let leaked: Vec<&str> = fast_kernels
        .iter()
        .copied()
        .filter(|k| k.starts_with("attn_partial"))
        .collect();
    assert!(
        leaked.is_empty(),
        "the fast leg fell back to {leaked:?} for at least one shape — every shape in this table \
         is supposed to be covered by the attn_decode family, and a shape that fell back is \
         compared against ITSELF below"
    );
    let refs: BTreeSet<&str> = ref_kernels.iter().copied().collect();
    for k in &want_fast {
        assert!(
            !refs.contains(k.as_str()),
            "attn_decode.enabled = false did not disable the fast path: the reference leg built {k}"
        );
    }
    for k in ["attn_partial_bda", "attn_partial_dynac_bda"] {
        assert!(
            refs.contains(k),
            "the reference leg never dispatched {k} (built: {ref_kernels:?})"
        );
    }

    for (i, s) in SHAPES.iter().enumerate() {
        assert_real_signal(&want[i].stat, s.label);
        assert_real_signal(&want[i].replay, s.label);
        compare(
            &want[i].stat,
            &got[i].stat,
            s.hd,
            &format!("{} [static]", s.label),
        );
        compare(
            &want[i].replay,
            &got[i].replay,
            s.hd,
            &format!("{} [replay]", s.label),
        );
    }
    eprintln!(
        "attn_decode family == attn_partial_bda bit-for-bit across {} shapes x 2 call paths \
         ({} kernels exercised)",
        SHAPES.len(),
        want_fast.len()
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_decode_gqa_heads_are_bit_identical() {
    let Some((want, one_kernels)) = run_gqa(1) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    let shapes = gqa_shapes();
    assert!(
        shapes.iter().any(|s| narrowed(4, s) == 4) && shapes.iter().any(|s| narrowed(4, s) == 2),
        "the shape table must hold a shape each grouped build serves"
    );
    assert!(
        one_kernels.contains(&"attn_decode") && one_kernels.contains(&"attn_decode_dynac"),
        "the one-head reference never ran attn_decode (built: {one_kernels:?})"
    );
    for g in [2usize, 4] {
        let (got, kernels) = run_gqa(g).expect("second backend");
        // Every shape here has an even number of heads per kv head, so each takes a grouped build:
        // a one-head name in this leg means some shape fell back and is compared with itself.
        for k in ["attn_decode", "attn_decode_dynac"] {
            assert!(
                !kernels.contains(&k),
                "decode_gqa_heads={g}: a shape fell back to {k} (built: {kernels:?})"
            );
        }
        for s in &shapes {
            let n = narrowed(g, s);
            for k in [
                format!("attn_decode_g{n}"),
                format!("attn_decode_g{n}_dynac"),
            ] {
                assert!(
                    kernels.contains(&k.as_str()),
                    "decode_gqa_heads={g}: {} never dispatched {k} (built: {kernels:?})",
                    s.label
                );
            }
        }
        for (i, s) in shapes.iter().enumerate() {
            assert_real_signal(&want[i].stat, s.label);
            assert_real_signal(&want[i].replay, s.label);
            let gname = format!("attn_decode_g{}", narrowed(g, s));
            compare_kernels(
                &want[i].stat,
                &got[i].stat,
                s.hd,
                &format!("{} [static, decode_gqa_heads={g}]", s.label),
                "attn_decode",
                &gname,
            );
            compare_kernels(
                &want[i].replay,
                &got[i].replay,
                s.hd,
                &format!("{} [replay, decode_gqa_heads={g}]", s.label),
                "attn_decode",
                &gname,
            );
        }
    }
    // The aggregate checks above cannot tell which shape built a kernel (the gqa8 shapes build
    // `_g4` too), so Qwen3-8B's depth shape runs on a backend of its own.
    let qwen8b: Vec<&'static Shape> = shapes
        .iter()
        .copied()
        .filter(|s| s.kv_len == 32768 && s.nkv == 8)
        .collect();
    assert_eq!(qwen8b.len(), 1, "the Qwen3-8B depth shape");
    let label = qwen8b[0].label;
    let (_, kernels) = run_gqa_on(4, qwen8b).expect("third backend");
    for k in ["attn_decode_g4", "attn_decode_g4_dynac"] {
        assert!(
            kernels.contains(&k),
            "{label}: never dispatched {k} (built: {kernels:?})"
        );
    }
    eprintln!(
        "attn_decode_g2/_g4 == attn_decode bit-for-bit across {} shapes x 2 call paths",
        shapes.len()
    );
}

/// Shapes for the short pipeline beside [`SHAPES`]: every count of keys a subgroup can have left
/// over when its paired loop ends, in chunks from one key up, causal and windowed over a ring. At
/// hd 256 the leftover key is the one the tail loop has to compute, not the main loop.
fn leftover_shapes() -> Vec<Shape> {
    let mut out = Vec::new();
    for kv_len in 65..=74usize {
        // 33 to 37 keys: a full chunk, then one to five more.
        let window = 33 + kv_len % 5;
        for (hd, window, ring_rows) in [(128, 0, 0), (256, 0, 0), (256, window, 48)] {
            out.push(Shape {
                kv_len,
                nh: 8,
                nkv: 2,
                hd,
                chunk: 32,
                scale: 0.0,
                window,
                ring_rows,
                cap_elems: false,
                label: "leftover keys",
            });
        }
    }
    out
}

/// `attn_decode.short_pipeline` holds half the keys in registers and changes nothing else: every
/// shape that has a `-DQK_SHORT` twin gives the same raw bits through both call paths, at one and
/// two heads per workgroup, and the twins really ran.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_decode_short_pipeline_is_bit_identical() {
    let leftovers: &'static [Shape] = Box::leak(leftover_shapes().into_boxed_slice());
    let mut twins_seen = BTreeSet::new();
    let mut compared = 0;
    for want in [1usize, 2] {
        let shapes: Vec<&'static Shape> = SHAPES
            .iter()
            .chain(leftovers)
            .filter(|s| s.hd == 256 || (s.hd == 128 && s.window == 0 && narrowed(want, s) == 2))
            .collect();
        let Some((full, full_kernels)) = run_pipeline_on(want, false, &shapes) else {
            eprintln!("skip: no Vulkan device");
            return;
        };
        let (short, short_kernels) = run_pipeline_on(want, true, &shapes).expect("second backend");
        assert!(
            full_kernels.iter().all(|k| !k.ends_with("_short")),
            "the default leg ran a short build: {full_kernels:?}"
        );
        let decode = |k: &&&str| k.starts_with("attn_decode") || k.starts_with("attn_partial");
        let fell_back: Vec<_> = short_kernels
            .iter()
            .filter(decode)
            .filter(|k| !k.ends_with("_short"))
            .collect();
        assert!(
            fell_back.is_empty(),
            "decode_gqa_heads={want}: a shape was compared with itself: {fell_back:?}"
        );
        twins_seen.extend(
            short_kernels
                .iter()
                .copied()
                .filter(|k| k.ends_with("_short")),
        );
        for (i, s) in shapes.iter().enumerate() {
            let what = format!(
                "{} hd{} kv{} window {} [decode_gqa_heads={want}]",
                s.label, s.hd, s.kv_len, s.window
            );
            for (path, a, b) in [
                ("static", &full[i].stat, &short[i].stat),
                ("replay", &full[i].replay, &short[i].replay),
            ] {
                assert_real_signal(a, &what);
                compare_kernels(a, b, s.hd, &format!("{what} [{path}]"), "full", "short");
                compared += 1;
            }
        }
    }
    let twins: Vec<_> = twins_seen.iter().copied().collect();
    assert_eq!(
        twins,
        [
            "attn_decode_g2_dynac_short",
            "attn_decode_g2_short",
            "attn_decode_hd256_dynac_short",
            "attn_decode_hd256_short",
            "attn_decode_hd256_swa_dynac_short",
            "attn_decode_hd256_swa_short",
        ]
    );
    eprintln!(
        "attn_decode _short builds == the default ones bit-for-bit in {compared} comparisons \
         ({} kernels exercised)",
        twins.len()
    );
}
