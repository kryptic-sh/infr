//! KV cache formats, KV reuse, int8 prefill and multi-slot prefix sharing.

use super::*;

/// A BIG prompt (~1000+ tokens): large enough that the dense prefill's padded-KV attention reads the
/// padding rows beyond the real tokens. Short prompts don't reproduce the KV-cache bug.
fn repeat_prompt() -> String {
    "Explain how a CPU instruction pipeline works and list its common hazards. ".repeat(90)
}

/// The prompt the KV-format numeric check scores: short, because every format costs a full
/// prefill of it, and repeated, so most rows after the first repetition are copies — an induction
/// task, which is the one a broken quantizer, dequant or K/V mix-up fails first.
fn kv_check_prompt() -> String {
    "Explain how a CPU instruction pipeline works and list its common hazards. ".repeat(6)
}

/// Fewest rows of [`kv_check_prompt`] on which the f32 cache's greedy token must be among a
/// quantized cache's [`KV_TOP_K`] best. Scored per row, so the vocabulary bias every row shares
/// cannot carry it the way it carries a whole-vocab logit cosine: pairing each row with the next
/// one agrees almost never. Counting a pick anywhere in the top few, rather than only as the top
/// one, absorbs the near-tie flips that move with a build's float rounding (an exact-pick count
/// put the lossiest format a handful of rows above this floor), and leaves the floor above the
/// share of rows that are not copies — a cache wrong on the whole first repetition fails it.
const KV_ROW_AGREEMENT_MIN: f64 = 0.8;

/// How many of a quantized cache's best tokens a row's f32 pick may be among (see
/// [`KV_ROW_AGREEMENT_MIN`]).
const KV_TOP_K: usize = 3;

/// What every KV-format check compares against, computed once per test binary: the prompt's
/// tokens, the f32 cache's greedy pick per row, and a digest of the f32 and f16 caches' logits.
/// Digests rather than the logits themselves: a row is a whole vocabulary of floats, and the
/// checks only ask whether two runs produced the same ones.
struct KvReference {
    ids: Vec<u32>,
    picks: Vec<Option<usize>>,
    f32: u64,
    f16: u64,
}

/// A digest of `logits` over each value's bit pattern, so "equal" means bit-for-bit equal.
fn logits_digest(logits: &[f32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for v in logits {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

/// [`kv_check_prompt`] rendered through the model's chat template and tokenized.
fn kv_check_ids(model: &infr_llama::SeamModel) -> Vec<u32> {
    model
        .encode(&model.render_chat(&kv_check_prompt()).expect("render chat"))
        .expect("encode")
}

fn kv_rows(path: &std::path::Path, k: &str, v: &str, ids: &[u32]) -> Vec<f32> {
    model_cfg(path, |c| kv_types(c, k, v))
        .verify_logits_and_h_cpu(ids)
        .expect("all-rows logits")
        .0
}

fn kv_picks(logits: &[f32], rows: usize) -> Vec<Option<usize>> {
    logits
        .chunks(logits.len() / rows)
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
        })
        .collect()
}

/// Each row's [`KV_TOP_K`] highest-scoring token ids.
fn kv_tops(logits: &[f32], rows: usize) -> Vec<Vec<usize>> {
    logits
        .chunks(logits.len() / rows)
        .map(|row| {
            let mut ids: Vec<usize> = (0..row.len()).collect();
            ids.select_nth_unstable_by(KV_TOP_K - 1, |&a, &b| row[b].total_cmp(&row[a]));
            ids.truncate(KV_TOP_K);
            ids
        })
        .collect()
}

fn kv_reference(path: &std::path::Path) -> &'static KvReference {
    static REFERENCE: std::sync::OnceLock<KvReference> = std::sync::OnceLock::new();
    REFERENCE.get_or_init(|| {
        let ids = kv_check_ids(&model_cfg(path, |c| kv_types(c, "f32", "f32")));
        let f32 = kv_rows(path, "f32", "f32", &ids);
        let picks = kv_picks(&f32, ids.len());
        let f32 = logits_digest(&f32);
        let f16 = logits_digest(&kv_rows(path, "f16", "f16", &ids));
        KvReference {
            ids,
            picks,
            f32,
            f16,
        }
    })
}

/// The `(K, V)` cache format `k`, `v` must (a) actually reach the cache — its logits differ from
/// both the f16 cache's and the f32 cache's, so neither default nor a silent fall-back to f32
/// passes — and (b) rank the f32 cache's greedy token in its top [`KV_TOP_K`] on at least
/// [`KV_ROW_AGREEMENT_MIN`] of [`kv_check_prompt`]'s rows, every one of which writes the cache and
/// then attends over it.
fn assert_kv_format_tracks_the_f32_cache(path: &std::path::Path, k: &str, v: &str) {
    let reference = kv_reference(path);
    let rows = reference.ids.len();
    let got = kv_rows(path, k, v, &reference.ids);
    let digest = logits_digest(&got);
    assert!(
        digest != reference.f16,
        "K={k} V={v} produced the f16 cache's logits bit for bit — the dtype never reached the cache"
    );
    assert!(
        digest != reference.f32,
        "K={k} V={v} produced the f32 cache's logits bit for bit — the dtype fell back to f32"
    );
    let tops = kv_tops(&got, rows);
    let agree = tops
        .iter()
        .zip(&reference.picks)
        .filter(|(top, pick)| pick.is_some_and(|p| top.contains(&p)))
        .count();
    eprintln!("KV K={k} V={v}: {agree} of {rows} rows agree with the f32 cache");
    assert!(
        agree as f64 >= KV_ROW_AGREEMENT_MIN * rows as f64,
        "K={k} V={v} agrees with the f32 cache on {agree} of {rows} rows (floor {KV_ROW_AGREEMENT_MIN})"
    );
}

/// How many prefixes of [`kv_check_prompt`] the Vulkan KV-format check scores. The Vulkan seam
/// hands back only the last row's logits, so each prefix is a whole forward: a batched prefill that
/// writes the cache and attends over it, then the prefix's final token through the decode
/// attention, which reads the cache back again. Spread from a quarter of the prompt to its end, so
/// most of them sit inside a repetition the cache has to supply.
#[cfg(not(target_os = "macos"))]
const KV_VULKAN_PREFIXES: usize = 8;

/// Lowest logit cosine, on any scored prefix, between the Vulkan seam and the CPU reference running
/// the SAME cache format, for formats of eight bits or more per element. Measured worst on
/// Qwen3-0.6B (2026-11-13, both the 7900 XTX and the integrated RDNA2 GPU): 0.9963, for K=f16
/// V=q8_0 on the integrated GPU. A GPU row scored against the CPU's PREVIOUS row — a cache that
/// served the wrong position — measured about 0.5 for every format, so the floor sits far from
/// both. A uniform error of a few percent in a stored block scale stays above every floor; the
/// measurements are in `docs/testing/gpu-tolerance.md`, "The exact and cosine GPU tests: what G4
/// did with each".
#[cfg(not(target_os = "macos"))]
const KV_VULKAN_COSINE_MIN: f64 = 0.98;

/// [`KV_VULKAN_COSINE_MIN`] for the 3- to 5-bit formats (the 4- and 5-bit block quants, iq4_nl,
/// turbo3, turbo4). Their GPU and CPU runs round differently into a coarse grid, and on a 0.6B model
/// that moves the logits further: measured worst 0.9722 (K=f16 V=turbo3, 7900 XTX), with iq4_nl at
/// 0.9749 next (integrated GPU).
#[cfg(not(target_os = "macos"))]
const KV_VULKAN_COSINE_MIN_LOW_BIT: f64 = 0.95;

/// [`KV_VULKAN_COSINE_MIN`] for turbo2, the one 2-bit format: measured worst 0.9581 (K=f16
/// V=turbo2, integrated GPU).
#[cfg(not(target_os = "macos"))]
const KV_VULKAN_COSINE_MIN_2BIT: f64 = 0.93;

/// The cosine floor for one `(K, V)` format: the floor of its less precise side. A format with no
/// tier here panics rather than borrowing another format's floor.
#[cfg(not(target_os = "macos"))]
fn kv_vulkan_cosine_floor(k: &str, v: &str) -> f64 {
    let floor = |dt: &str| match dt {
        "f32" | "f16" | "bf16" | "q8_0" => KV_VULKAN_COSINE_MIN,
        "q4_0" | "q4_1" | "q5_0" | "q5_1" | "iq4_nl" | "turbo3" | "turbo4" => {
            KV_VULKAN_COSINE_MIN_LOW_BIT
        }
        "turbo2" => KV_VULKAN_COSINE_MIN_2BIT,
        other => panic!("no Vulkan KV cosine floor for format {other:?}"),
    };
    floor(k).min(floor(v))
}

/// How many of the [`KV_VULKAN_PREFIXES`] scored prefixes may have the CPU's greedy token outside
/// the Vulkan seam's top [`KV_TOP_K`]. One, so a single near-tie flip between backends passes and a
/// second does not; every format measured none (2026-11-13, both GPUs).
#[cfg(not(target_os = "macos"))]
const KV_VULKAN_PICK_MISSES_MAX: usize = 1;

/// What every Vulkan KV-format check compares against, computed once per test binary: the
/// prompt's tokens, the prefixes scored, and the Vulkan seam's own f16-cache logits on them.
#[cfg(not(target_os = "macos"))]
struct VulkanKvReference {
    ids: Vec<u32>,
    prefixes: Vec<usize>,
    f16: Vec<Vec<f32>>,
}

/// The Vulkan seam's last-row logits for each prefix, on a `(K, V)` cache.
///
/// The prefill GEMMs are pinned to f16 activations (`gemm_i8cm_kq.enabled = false`): these
/// checks score the cache format, and the int8 coopmat GEMM's activation rounding would be a
/// second error source under the same floors. `gpu_seam_int8_prefill_tracks_cpu` scores the
/// shipped default instead.
#[cfg(not(target_os = "macos"))]
fn kv_vulkan_rows(
    path: &std::path::Path,
    k: &str,
    v: &str,
    r: &VulkanKvReference,
) -> Vec<Vec<f32>> {
    let model = model_cfg(path, |c| {
        kv_types(c, k, v);
        c.kernels.vulkan.tune.pin("gemm_i8cm_kq.enabled", "false");
    });
    r.prefixes
        .iter()
        .map(|&p| {
            model
                .prefill_logits_vulkan(&r.ids[..p])
                .expect("vulkan logits")
        })
        .collect()
}

#[cfg(not(target_os = "macos"))]
fn kv_vulkan_reference(path: &std::path::Path) -> &'static VulkanKvReference {
    static REFERENCE: std::sync::OnceLock<VulkanKvReference> = std::sync::OnceLock::new();
    REFERENCE.get_or_init(|| {
        let ids = kv_check_ids(&model_default(path));
        let first = ids.len() / 4;
        let prefixes = (0..KV_VULKAN_PREFIXES)
            .map(|i| first + i * (ids.len() - first) / (KV_VULKAN_PREFIXES - 1))
            .collect();
        let mut r = VulkanKvReference {
            ids,
            prefixes,
            f16: Vec::new(),
        };
        r.f16 = kv_vulkan_rows(path, "f16", "f16", &r);
        let floor = kv_vulkan_cosine_floor("f16", "f16");
        assert_vulkan_kv_rows_track_the_cpu(path, "f16", "f16", &r, &r.f16, floor);
        r
    })
}

/// Score Vulkan last-row logits on a `(K, V)` cache against the CPU REFERENCE backend (f32
/// weights, f32 dot — the oracle `seam_vulkan_matches_cpu` uses) running the same format: on every
/// prefix the two must reach the cosine `floor`, and the CPU's greedy token may fall outside the
/// GPU's top [`KV_TOP_K`] on at most [`KV_VULKAN_PICK_MISSES_MAX`] of the prefixes.
#[cfg(not(target_os = "macos"))]
fn assert_vulkan_kv_rows_track_the_cpu(
    path: &std::path::Path,
    k: &str,
    v: &str,
    r: &VulkanKvReference,
    gpu: &[Vec<f32>],
    floor: f64,
) {
    let cpu = model_cfg(path, |c| {
        kv_types(c, k, v);
        c.kernels.cpu.reference = true;
    })
    .verify_logits_and_h_cpu(&r.ids)
    .expect("all-rows logits")
    .0;
    let vocab = cpu.len() / r.ids.len();
    let mut agree = 0;
    let mut worst = f64::INFINITY;
    assert_eq!(gpu.len(), r.prefixes.len(), "one GPU row per prefix");
    for (&p, got) in r.prefixes.iter().zip(gpu) {
        let want = &cpu[(p - 1) * vocab..p * vocab];
        let cos = cosine(got, want);
        worst = worst.min(cos);
        assert!(
            cos >= floor,
            "Vulkan K={k} V={v}: logit cosine {cos:.4} against the CPU on the {p}-token prefix (floor {floor})"
        );
        let pick = kv_picks(want, 1)[0];
        if pick.is_some_and(|p| kv_tops(got, 1)[0].contains(&p)) {
            agree += 1;
        }
    }
    let rows = r.prefixes.len();
    eprintln!(
        "Vulkan KV K={k} V={v}: worst cosine {worst:.4} against the CPU, {agree} of {rows} picks agree"
    );
    assert!(
        rows - agree <= KV_VULKAN_PICK_MISSES_MAX,
        "Vulkan K={k} V={v} misses the CPU's pick on {} of {rows} prefixes (at most {KV_VULKAN_PICK_MISSES_MAX})",
        rows - agree
    );
}

/// The Vulkan twin of [`assert_kv_format_tracks_the_f32_cache`]: every `(K, V)` cache format must
/// (a) actually reach the cache — its logits differ from the Vulkan f16 cache's — and (b) track the
/// CPU reference running the same format (see [`assert_vulkan_kv_rows_track_the_cpu`]).
///
/// The f32 cache is exempt from (a), by design: Vulkan's attention is f16, so it writes K from the
/// f16 rope output and casts the f32 cache back to an f16 scratch before reading it (see
/// `store_kv_dense.comp`). The only rounding an f32 cache would remove — V's cast to f16 — happens
/// at the read instead of the write, so its logits equal the f16 cache's bit for bit. It is still
/// scored on (b).
#[cfg(not(target_os = "macos"))]
fn assert_vulkan_kv_formats_track_the_cpu(path: &std::path::Path, formats: &[(&str, &str)]) {
    let r = kv_vulkan_reference(path);
    let f16 = r
        .f16
        .iter()
        .map(|row| logits_digest(row))
        .collect::<Vec<_>>();
    for &(k, v) in formats {
        let got = kv_vulkan_rows(path, k, v, r);
        if (k, v) != ("f32", "f32") {
            let digests = got.iter().map(|row| logits_digest(row)).collect::<Vec<_>>();
            assert!(
                digests != f16,
                "Vulkan K={k} V={v} produced the f16 cache's logits bit for bit — the dtype never reached the cache"
            );
        }
        assert_vulkan_kv_rows_track_the_cpu(path, k, v, r, &got, kv_vulkan_cosine_floor(k, v));
    }
}

/// REGRESSION (CPU reference backend): the same repeated-forward invariant on the no-GPU
/// compute-graph path. The CPU backend uses host buffers (no recycled-VRAM hazard), so this guards
/// CPU coherence + determinism across repeated big-prompt forwards.
#[test]
fn cpu_no_garbage_on_repeated_forward() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let p = repeat_prompt();
    let g1 = cpu_gen(&model, &p, 20);
    let g2 = cpu_gen(&model, &p, 20);
    let head = |s: &str| s.chars().take(48).collect::<String>();
    assert!(
        !is_degenerate(&g1),
        "1st CPU forward degenerate: {:?}",
        head(&g1)
    );
    assert!(
        !is_degenerate(&g2),
        "2nd CPU forward degenerate: {:?}",
        head(&g2)
    );
    assert_eq!(g1, g2, "repeated CPU forward diverged");
}

/// One `(K, V)` cache format on the CPU reference (one test each, from `kv_format_tests!`):
/// greedy output on a long prompt whose decode reads a deep cache stays coherent
/// (non-degenerate), and the format tracks the f32 cache
/// ([`assert_kv_format_tracks_the_f32_cache`]) unless it is the f32 cache itself.
fn cpu_kv_coherent(k: &str, v: &str) {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    // The format on its own model: the KV dtype is read at graph build, off the config the model
    // was loaded with.
    let model = model_cfg(&path, |c| kv_types(c, k, v));
    let out = cpu_gen(&model, &repeat_prompt(), 24);
    assert!(
        !is_degenerate(&out),
        "KV K={k} V={v} degenerate: {:?}",
        out.chars().take(48).collect::<String>()
    );
    // The f32 cache is the reference itself.
    if (k, v) != ("f32", "f32") {
        assert_kv_format_tracks_the_f32_cache(&path, k, v);
    }
}

/// One test per KV cache format, so the formats run in parallel. The invocation below is the
/// only list of the formats checked.
macro_rules! kv_format_tests {
    ($($test:ident => ($k:literal, $v:literal),)*) => {
        $(
            #[doc = concat!("[`cpu_kv_coherent`] with K=`", $k, "` and V=`", $v, "`.")]
            #[test]
            fn $test() {
                cpu_kv_coherent($k, $v);
            }
        )*
    };
}

kv_format_tests! {
    // KV-cache Q8_0 quantization: the KV cache stores Q8_0 blocks (34 B / 32 elems)
    // INDEPENDENTLY for K and V (`INFR_KV_TYPE_K` / `INFR_KV_TYPE_V` ∈ {f16, q8_0}). Q8 KV shifts
    // the numerics, so it won't match the f16 golden hash — but a correct per-block
    // quantize/dequant must still yield coherent (non-degenerate) greedy output on a long prompt
    // whose decode reads a deep cache. All three quantized combos (q8/q8, q8/f16, f16/q8) prove K
    // and V decouple.
    cpu_kv_q8_q8_coherent => ("q8_0", "q8_0"),
    cpu_kv_q8_f16_coherent => ("q8_0", "f16"),
    cpu_kv_f16_q8_coherent => ("f16", "q8_0"),
    // TurboQuant KV cache: WHT-rotated 2/3/4-bit PolarQuant, 128-elem blocks. The per-vector
    // error (turbo2 ~30%, turbo3 ~20%, turbo4 ~12%) is what V tolerates but K does not
    // (llama.cpp: "keep K at higher precision than V"), so the coherent config is K=f16 with
    // V=turbo*. Exercises the full quantize (WriteKv) + dequant-with-inverse-WHT (Attention) path
    // for every width; a broken WHT / centroid table / packing / norm-correction would garble
    // even the V-only cache.
    cpu_kv_turbo2_coherent => ("f16", "turbo2"),
    cpu_kv_turbo3_coherent => ("f16", "turbo3"),
    cpu_kv_turbo4_coherent => ("f16", "turbo4"),
    // Mainline llama.cpp KV cache types: f32/bf16 (dense) + the low-bit round quants
    // q4_0/q4_1/q5_0/q5_1 and the non-linear iq4_nl, quantized on the fly per 32-elem block on
    // write and dequantized via the shared GGUF path on read. f32/bf16 run coupled; the low-bit
    // quants run on V (K=f16) since K needs higher precision. Every config must stay coherent.
    cpu_kv_f32_coherent => ("f32", "f32"),
    cpu_kv_bf16_coherent => ("bf16", "bf16"),
    cpu_kv_q4_0_coherent => ("f16", "q4_0"),
    cpu_kv_q4_1_coherent => ("f16", "q4_1"),
    cpu_kv_q5_0_coherent => ("f16", "q5_0"),
    cpu_kv_q5_1_coherent => ("f16", "q5_1"),
    cpu_kv_iq4_nl_coherent => ("f16", "iq4_nl"),
}

/// Persistent-session KV reuse on the Vulkan seam: turn 2 extends turn 1's prompt, so the session
/// must (a) generate EXACTLY what a fresh full-prefill of the same prompt generates, and (b)
/// prefill only the un-cached suffix (stats.n_prompt ≪ the full prompt length).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_kv_reuse_matches_fresh() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "Qwen3-0.6B");
    let model = model_default(&path);
    let mut sess = model.vulkan_session(512).expect("session");

    let p1 = "The capital of France is";
    let mut t1 = String::new();
    let s1 = model
        .generate_vulkan_session(&mut sess, p1, 8, None, |p| t1.push_str(p))
        .expect("turn 1");
    assert!(s1.n_prompt > 0);

    let p2 = format!("{p1}{t1} And the capital of Germany is");
    let mut t2 = String::new();
    let s2 = model
        .generate_vulkan_session(&mut sess, &p2, 8, None, |p| t2.push_str(p))
        .expect("turn 2");
    // The fresh run is compared on its text alone, so the session's backend is freed before the
    // fresh one opens: on a small card the two do not fit side by side.
    drop(sess);
    settle_freed_vram(None);

    // (a) same output as a fresh full prefill of the identical prompt
    let fresh = model.generate_dense_vulkan(&p2, 8).expect("fresh gen");
    assert_eq!(
        t2.trim(),
        fresh.trim(),
        "session (suffix prefill) diverged from a fresh full prefill"
    );
    // (b) the session only prefilled the suffix — far fewer tokens than the whole prompt
    let full_len = s1.n_prompt + t1.split_whitespace().count(); // lower bound on p2's tokens
    assert!(
        s2.n_prompt < full_len,
        "turn 2 prefilled {} tokens — KV reuse didn't kick in",
        s2.n_prompt
    );
}

/// Q8_0 KV cache on the Vulkan seam, scored numerically by
/// [`assert_vulkan_kv_formats_track_the_cpu`]. COUPLED K==V==q8 decode rides the record-once replay
/// (store_q8_dyn planar write + attn_partial_dynac_q8 / attn_kv_dyn_q8 planar read), the
/// prefill the static store_q8 + flash dequant; each DECOUPLED side forces per-execute static
/// decode (per-side attn_partial_{k,v}q8 kernels reading one Q8 side and one f16 side). Every
/// scored prefix ends in a decode step, so each of those kernels reads the cache the prefill wrote.
/// A broken quantize/dequant, a mis-gated kernel or a wrong planar scales base (`cap`) moves the
/// logits off the CPU's.
///
/// The session path (a q8_0 pair through `generate_vulkan_session`) keeps a text check: q8 tracks
/// the CPU closely enough that a collapsed generation there is a bug, not a near-tie.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_kv_q8_tracks_cpu() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    assert_vulkan_kv_formats_track_the_cpu(
        &path,
        &[("q8_0", "q8_0"), ("q8_0", "f16"), ("f16", "q8_0")],
    );

    let model = model_cfg(&path, |c| kv_types(c, "q8_0", "q8_0"));
    let mut sess = model.vulkan_session(512).expect("q8 session");
    let mut out = String::new();
    model
        .generate_vulkan_session(&mut sess, &kv_check_prompt(), 24, None, |p| out.push_str(p))
        .expect("q8 session gen");
    assert!(
        !is_degenerate(&out),
        "Q8 session Vulkan output degenerate: {:?}",
        out.chars().take(64).collect::<String>()
    );
}

/// The other KV cache formats on the Vulkan seam, scored numerically by
/// [`assert_vulkan_kv_formats_track_the_cpu`]: the low-bit block quants q4_0/q4_1/q5_0/q5_1/iq4_nl
/// (a quantizing WriteKv, quant_kv, plus a dequant→f16 prepass, dequant_kv_f16, feeding the f16
/// attention), the dense f32/bf16 caches (coupled), and the TurboQuant widths (quant_turbo plus
/// dequant_turbo_f16). The quantized ones run on V with K=f16, since K needs higher precision.
///
/// No text assertion: greedy text on a 0.6B model with a 2-bit V cache sits close enough to a tie
/// that it degenerated on the 7900 XTX and not on an integrated GPU (2026-11-13) while the logits
/// tracked the CPU equally well on both.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_kv_formats_track_cpu() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    assert_vulkan_kv_formats_track_the_cpu(
        &path,
        &[
            ("f16", "q4_0"),
            ("f16", "q4_1"),
            ("f16", "q5_0"),
            ("f16", "q5_1"),
            ("f16", "iq4_nl"),
            ("f32", "f32"),
            ("bf16", "bf16"),
            ("f16", "turbo2"),
            ("f16", "turbo3"),
            ("f16", "turbo4"),
        ],
    );
}

/// [`gpu_seam_int8_prefill_tracks_cpu`]'s floor: the shipped prefill (the int8 coopmat GEMM, f16
/// KV) against the CPU reference on the KV-format test's prompt and prefixes. Measured worst
/// 0.9984 on the 7900 XTX (2026-11-15; 0.9996 with the GEMM pinned to f16 activations); a
/// prefill whose GEMM misreads its weights measures far below.
#[cfg(not(target_os = "macos"))]
const VULKAN_INT8_PREFILL_COSINE_MIN: f64 = 0.995;

/// The shipped Vulkan prefill — the int8 coopmat K-quant GEMM where the device runs it, f16 KV —
/// scored against the CPU reference on the KV-format test's prompt and prefixes, which pin the
/// GEMM to f16 activations to isolate the cache. Its logits must differ from that pinned path's
/// (or the int8 GEMM never ran) and stay above [`VULKAN_INT8_PREFILL_COSINE_MIN`].
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_int8_prefill_tracks_cpu() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    // The same config the model below loads with, so a forced wave64 run (no coopmat) skips here.
    let armed = infr_testkit::gpu_or_skip(infr_vulkan::VulkanBackend::new_with(
        std::sync::Arc::new(env_cfg()),
    ))
    .is_some_and(|vk| vk.int8_coopmat_prefill());
    if !armed {
        infr_testkit::note_skip(
            &"gpu_seam_int8_prefill_tracks_cpu: no int8 coopmat prefill GEMM on this device",
        );
        return;
    }
    let r = kv_vulkan_reference(&path);
    let model = model_cfg(&path, |c| kv_types(c, "f16", "f16"));
    let rows: Vec<Vec<f32>> = r
        .prefixes
        .iter()
        .map(|&p| {
            model
                .prefill_logits_vulkan(&r.ids[..p])
                .expect("vulkan logits")
        })
        .collect();
    let digests = |rs: &[Vec<f32>]| rs.iter().map(|row| logits_digest(row)).collect::<Vec<_>>();
    assert!(
        digests(&rows) != digests(&r.f16),
        "the default prefill produced the f16-activation GEMM's logits bit for bit — the int8 coopmat GEMM never ran"
    );
    assert_vulkan_kv_rows_track_the_cpu(
        &path,
        "f16",
        "f16",
        r,
        &rows,
        VULKAN_INT8_PREFILL_COSINE_MIN,
    );
}

/// Multi-slot KV prefix sharing: two INTERLEAVED conversations with a common long prefix (a
/// "system prompt"). Conversation B must (a) generate exactly what a fresh full prefill does,
/// (b) prefill only past the shared prefix (its slot was SEEDED by a device-side KV copy from
/// A's slot), and (c) not evict A — A's next turn still extends its own slot cheaply.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_multi_slot_prefix_sharing() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "Qwen3-0.6B");
    let model = model_default(&path);
    let mut sess = model.vulkan_session(512).expect("session");

    // A long shared prefix (stands in for a system prompt) + two different questions.
    let sys = "You are a terse geography assistant. Answer in one word only, no punctuation, \
               no explanations, never refuse, always answer with just the single word asked for. ";
    let pa = format!("{sys}The capital of France is");
    let pb = format!("{sys}The capital of Germany is");

    let mut ta = String::new();
    let sa = model
        .generate_vulkan_session(&mut sess, &pa, 8, None, |p| ta.push_str(p))
        .expect("conv A");
    assert!(sa.n_prompt > 0);

    // Conversation B: different question, same system prefix → new slot seeded from A's.
    let mut tb = String::new();
    let sb = model
        .generate_vulkan_session(&mut sess, &pb, 8, None, |p| tb.push_str(p))
        .expect("conv B");
    // The shared prefix must NOT have been re-prefilled (only B's short suffix).
    assert!(
        sb.n_prompt < sa.n_prompt / 2,
        "conv B prefilled {} tokens (conv A: {}) — prefix seeding didn't kick in",
        sb.n_prompt,
        sa.n_prompt
    );

    // Conversation A continues — its slot must still be intact (suffix-only prefill again).
    let pa2 = format!("{pa}{ta} And the capital of Spain is");
    let mut ta2 = String::new();
    let sa2 = model
        .generate_vulkan_session(&mut sess, &pa2, 8, None, |p| ta2.push_str(p))
        .expect("conv A turn 2");
    // The fresh runs are compared on their text alone and touch no slot of the session, so the
    // session's backend is freed before they open theirs: on a small card the two do not fit side
    // by side.
    drop(sess);
    settle_freed_vram(None);

    let fresh_b = model.generate_dense_vulkan(&pb, 8).expect("fresh B");
    assert_eq!(
        tb.trim(),
        fresh_b.trim(),
        "seeded-slot generation diverged from a fresh full prefill"
    );
    settle_freed_vram(None);
    let fresh_a2 = model.generate_dense_vulkan(&pa2, 8).expect("fresh A2");
    assert_eq!(
        ta2.trim(),
        fresh_a2.trim(),
        "conv A slot was clobbered by B"
    );
    assert!(
        sa2.n_prompt < sa.n_prompt / 2,
        "conv A turn 2 prefilled {} tokens — its slot was evicted",
        sa2.n_prompt
    );
}
