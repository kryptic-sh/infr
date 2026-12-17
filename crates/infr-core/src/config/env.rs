//! The `INFR_*` environment layer — the ONLY place in the engine that reads a knob out of the
//! process environment once the campaign lands (R3).
//!
//! [`parse`] takes an INJECTED reader (`Fn(&str) -> Option<String>`) rather than calling
//! `std::env::var` itself. That is the whole point: a test drives it with a `HashMap`, never
//! mutates the process environment, and therefore never races another test in the same binary
//! (which is the bug the deleted `infr_core::test_env::EnvGuard` existed to work around).
//! `ConfigLayer::env()` is the thin impure wrapper that passes `|k| std::env::var(k).ok()`.
//!
//! **R5 — no behaviour here.** This module turns strings into `Option<T>` and nothing else. No
//! clamping, no defaulting, no policy; a numeric value that does not parse is an error, never a
//! fallback. The only "logic" is per-KEY grammar (presence vs `presence-inv` vs `flag_from` vs an
//! exact string literal), which IS the string→value step, and the keys that reject a bad value
//! LOUDLY (every numeric, size and MiB knob among them).
//!
//! Polarity: a config field is named for the thing being ENABLED. An `INFR_NO_*` key therefore
//! emits `Some(false)` when it is PRESENT and `None` when it is absent — never `Some(true)`. Note
//! `INFR_NO_FOO=0` still turns the feature OFF: only presence matters. The
//! `budget::flag_from` keys are the exception, where `"0"` and `""` mean off.

use std::path::PathBuf;

use super::{ConfigError, PartialConfig};
use crate::{DType, SizeSpec};

/// An environment reader: variable name → value, `None` when unset. An empty value is
/// `Some("")` — "set to the empty string" is DISTINCT from "unset" for every presence knob.
pub type Get<'a> = &'a dyn Fn(&str) -> Option<String>;

// ── per-grammar readers ──────────────────────────────────────────────────────

/// `presence`: set to anything (including empty) ⇒ the feature is ON.
fn presence(get: Get, key: &str) -> Option<bool> {
    get(key).map(|_| true)
}

/// `presence-inv`: the key's PRESENCE disables a feature whose field is positive.
fn presence_inv(get: Get, key: &str) -> Option<bool> {
    get(key).map(|_| false)
}

/// `budget::flag_from`: set and neither `""` nor `"0"` ⇒ on. NOT the same as `presence`.
fn flag(get: Get, key: &str) -> Option<bool> {
    get(key).map(|v| crate::budget::flag_from(Some(&v)))
}

/// Set AND `!= "0"` ⇒ the (positive) field is true.
fn set_not_zero(get: Get, key: &str) -> Option<bool> {
    get(key).map(|v| v != "0")
}

/// Set AND `!= "0"` ⇒ the (positive) field is FALSE — the `INFR_CPU_NO_SPINPOOL` spelling.
fn set_not_zero_inv(get: Get, key: &str) -> Option<bool> {
    get(key).map(|v| v == "0")
}

/// The error for a numeric knob that is set but does not parse. Naming the variable and the
/// value is the point: a typo in a safety limit must not leave the default in place unannounced.
fn bad_number(key: &'static str, expected: &str, got: &str) -> ConfigError {
    ConfigError::Env {
        key,
        message: format!("expected {expected}, got {got:?}"),
    }
}

/// A numeric knob: unset ⇒ `None` (this layer says nothing), set but unparseable ⇒ an error.
fn num<T: std::str::FromStr>(get: Get, key: &'static str) -> Result<Option<T>, ConfigError> {
    get(key)
        .map(|v| v.parse().map_err(|_| bad_number(key, "a number", &v)))
        .transpose()
}

/// [`num`] for the knobs where `0` is never meant (a chunk of zero rows, zero slots): `0` is
/// refused like garbage rather than dropped, since elsewhere `0` often means "off".
fn num_pos(get: Get, key: &'static str) -> Result<Option<usize>, ConfigError> {
    let n = num::<usize>(get, key)?;
    if n == Some(0) {
        return Err(bad_number(key, "a number above zero", "0"));
    }
    Ok(n)
}

/// A numeric knob behind an `Option<T>` FIELD (partial = `Option<Option<T>>`).
fn opt_num<T: std::str::FromStr>(
    get: Get,
    key: &'static str,
) -> Result<Option<Option<T>>, ConfigError> {
    Ok(num::<T>(get, key)?.map(Some))
}

/// A MiB-valued knob: trimmed, then a plain `u64` count — so a float, a negative or an empty value
/// is an error. Stored in MiB; the byte conversion belongs to the accessor
/// ([`crate::budget::mib_bytes`], R5).
fn opt_mib(get: Get, key: &'static str) -> Result<Option<Option<u64>>, ConfigError> {
    get(key)
        .map(|v| {
            v.trim()
                .parse::<u64>()
                .map(Some)
                .map_err(|_| bad_number(key, "a whole number of MiB", &v))
        })
        .transpose()
}

/// The shared size/count grammar (`crate::parse_size`) behind an `Option<SizeSpec>` field.
fn opt_size(get: Get, key: &'static str) -> Result<Option<Option<SizeSpec>>, ConfigError> {
    get(key)
        .map(|v| {
            crate::parse_size(&v)
                .map(Some)
                .ok_or_else(|| bad_number(key, "a size or count like 8192, 256k, 4g or 50%", &v))
        })
        .transpose()
}

/// The smallest BDA chunk cap: below it a chunk can never fit one row.
const MIN_CHUNK_CAP: u64 = 2;

/// A BDA chunk cap: trimmed `u64`, at least [`MIN_CHUNK_CAP`].
fn chunk_cap(get: Get, key: &'static str) -> Result<Option<Option<u64>>, ConfigError> {
    let Some(v) = get(key) else {
        return Ok(None);
    };
    let n = v
        .trim()
        .parse::<u64>()
        .map_err(|_| bad_number(key, "a whole number", &v))?;
    if n < MIN_CHUNK_CAP {
        return Err(bad_number(
            key,
            &format!("a cap of at least {MIN_CHUNK_CAP}"),
            &v,
        ));
    }
    Ok(Some(Some(n)))
}

/// A free-string knob behind an `Option<String>` field.
fn opt_text(get: Get, key: &str) -> Option<Option<String>> {
    get(key).map(Some)
}

/// A filesystem-path knob behind an `Option<PathBuf>` field.
fn opt_path(get: Get, key: &str) -> Option<Option<PathBuf>> {
    get(key).map(|v| Some(PathBuf::from(v)))
}

/// A KV format name behind an `Option<DType>` field. An unrecognized name still COUNTS as
/// specified (the caller records that separately) but yields no dtype — today's asymmetry.
fn opt_kv_dtype(get: Get, key: &str) -> Option<Option<DType>> {
    get(key).map(|v| crate::budget::parse_kv_dtype(&v))
}

/// A multi-GPU device list. Its keys are among those the manifest marks `BadValue::Error`
/// ([`super::manifest::KEYS`]), so the error propagates out of the layer instead of falling back. The per-knob minimum device counts
/// differ (2 / 2 / 1) and are passed straight through to the shared parser.
///
/// The grammar itself is [`super::parse_device_spec`] — the ONE copy, shared with the
/// `--set`/TOML value grammar and with what used to be `infr_llama::seam::parse_device_spec`.
fn device_list(
    get: Get,
    key: &'static str,
    min: usize,
) -> Result<Option<Option<Vec<usize>>>, ConfigError> {
    let Some(spec) = get(key) else {
        return Ok(None);
    };
    let devs = super::parse_device_spec(&spec, min)
        .map_err(|message| ConfigError::Env { key, message })?;
    Ok(Some(Some(devs)))
}

// ── the layer ────────────────────────────────────────────────────────────────

/// Read every `INFR_*` knob through `get` and return what this layer specifies.
///
/// Absent keys leave their field `None`, so the fold never lets the environment clobber a config
/// file or a CLI flag it did not actually mention.
#[allow(clippy::too_many_lines)] // one straight-line statement per knob; splitting it hides keys
pub fn parse(get: Get) -> Result<PartialConfig, ConfigError> {
    let mut p = PartialConfig::default();

    // ── device ───────────────────────────────────────────────────────────────
    // The raw spec, unfiltered: the CLI's `.filter(|s| !s.trim().is_empty())` is that consumer's
    // policy and stays at its site, and `resolve_infr_dev_index` tolerates an empty value.
    p.device.dev = opt_text(get, "INFR_DEV");
    p.device.ctx = opt_size(get, "INFR_CTX")?;
    // The VALUE (`>0`, else fall through) and the PRESENCE (the placement sweeps' "the user
    // pinned a height") are recorded separately — `INFR_UBATCH=0` is specified-but-unusable.
    p.device.ubatch = num::<usize>(get, "INFR_UBATCH")?
        .filter(|&v| v > 0)
        .map(Some);
    p.device.ubatch_specified = presence(get, "INFR_UBATCH");
    p.device.ubatch_parallel = num_pos(get, "INFR_UBATCH_PARALLEL")?;
    // Rejects a bad value LOUDLY today (`VulkanBackend::new` returns an error) — keep erroring.
    if let Some(v) = get("INFR_SUBMIT_DISPATCHES") {
        let n = v.parse::<usize>().map_err(|e| ConfigError::Env {
            key: "INFR_SUBMIT_DISPATCHES",
            message: format!("expected a dispatch count (0 = never split): {e}"),
        })?;
        p.device.submit_dispatches = Some(Some(n));
    }
    // A safety bound: a typo meant to change it must not silently leave the default in place.
    if let Some(v) = get("INFR_GPU_WAIT_TIMEOUT_MS") {
        let ms = v.parse::<u64>().map_err(|e| ConfigError::Env {
            key: "INFR_GPU_WAIT_TIMEOUT_MS",
            message: format!("expected milliseconds (0 = wait forever): {e}"),
        })?;
        p.device.gpu_wait_timeout_ms = Some(Some(ms));
    }

    // ── sampling ─────────────────────────────────────────────────────────────
    p.sampling.temp = num(get, "INFR_TEMP")?;
    p.sampling.top_k = num(get, "INFR_TOP_K")?;
    p.sampling.top_p = num(get, "INFR_TOP_P")?;
    p.sampling.seed = opt_num(get, "INFR_SEED")?;
    p.sampling.max_new = num(get, "INFR_MAX_NEW")?;
    p.sampling.ignore_eos = presence(get, "INFR_IGNORE_EOS");
    p.sampling.no_think = set_not_zero(get, "INFR_NO_THINK");

    // ── kv ───────────────────────────────────────────────────────────────────
    // An unparseable name still counts as SPECIFIED (the SWA ring gate reads it) while yielding no
    // dtype (the runner falls through to f16). Both halves are recorded.
    p.kv.type_k = opt_kv_dtype(get, "INFR_KV_TYPE_K");
    p.kv.type_k_specified = presence(get, "INFR_KV_TYPE_K");
    p.kv.type_v = opt_kv_dtype(get, "INFR_KV_TYPE_V");
    p.kv.type_v_specified = presence(get, "INFR_KV_TYPE_V");
    p.kv.slots = num_pos(get, "INFR_KV_SLOTS")?;
    p.kv.ring = presence_inv(get, "INFR_NO_KV_RING");
    p.kv.inline_decode = presence(get, "INFR_KV_INLINE");
    p.kv.overflow = flag(get, "INFR_KV_OVERFLOW");
    p.kv.overflow_vram_mb = opt_mib(get, "INFR_KV_OVERFLOW_VRAM_MB")?;
    p.kv.overflow_reserve_mb = opt_mib(get, "INFR_KV_OVERFLOW_RESERVE_MB")?;

    // ── paging ───────────────────────────────────────────────────────────────
    p.paging.cache = opt_size(get, "INFR_CACHE")?;
    p.paging.ring = opt_size(get, "INFR_PAGER_RING")?;
    p.paging.dram = opt_size(get, "INFR_DRAM_CACHE")?;
    p.paging.dram_bypass = flag(get, "INFR_DRAM_BYPASS");
    p.paging.stats = presence(get, "INFR_PAGER_STATS");
    p.paging.trace = opt_path(get, "INFR_PAGER_TRACE");
    // Tri-state: "0" ⇒ force chunk-major, any other value ⇒ force layer-major, unset ⇒ decide
    // from the placement (see `PagingCfg::layer_major`).
    p.paging.layer_major = get("INFR_LAYER_MAJOR").map(|s| Some(s != "0"));

    // ── kernels.vulkan ───────────────────────────────────────────────────────
    let v = &mut p.kernels.vulkan;
    v.coopmat = presence_inv(get, "INFR_NO_COOPMAT");
    v.f8_prepack = presence(get, "INFR_F8_PREPACK");
    v.i8_row_scale = presence(get, "INFR_I8_ROW_SCALE");
    v.f16 = presence_inv(get, "INFR_NO_F16");
    v.i8_dot = presence_inv(get, "INFR_NO_I8DOT");
    v.force_wave64 = presence(get, "INFR_FORCE_WAVE64");

    v.gemm_warp = presence_inv(get, "INFR_NO_GEMM_WARP");
    v.mmq_fallback = presence_inv(get, "INFR_NO_MMQ_FALLBACK");
    v.mmv = presence_inv(get, "INFR_NO_MMV");
    v.mmv_decode = presence(get, "INFR_MMV_DECODE");
    v.mmv_m4 = presence_inv(get, "INFR_NO_MMV_M4");
    v.mmv_o4 = presence_inv(get, "INFR_NO_MMV_O4");
    v.mrow = presence_inv(get, "INFR_NO_MROW");
    v.mrow16 = presence_inv(get, "INFR_NO_MROW16");
    v.f32_mrow = presence_inv(get, "INFR_NO_F32_MROW");
    v.f32_v4 = presence_inv(get, "INFR_NO_F32_V4");

    v.nc_fa = presence_inv(get, "INFR_NO_NC_FA");
    v.no_attn_hd_spec = presence(get, "INFR_NO_ATTN_HD");

    v.delta_strided = presence(get, "INFR_DELTA_STRIDED");
    v.push_desc = presence_inv(get, "INFR_NO_PUSH_DESC");
    v.pipeline_cache_disk = presence_inv(get, "INFR_NO_PIPELINE_CACHE");
    v.no_vram_guard = presence(get, "INFR_NO_VRAM_GUARD");
    // A limit that silently fell back to none would run a pressure test against the whole device.
    // Zero is refused too: elsewhere "0" often means "off", and a limit of nothing is never meant.
    if let Some(s) = get("INFR_VRAM_LIMIT") {
        let limit = crate::parse_size(&s)
            .filter(|l| *l != SizeSpec::Bytes(0))
            .ok_or_else(|| ConfigError::Env {
                key: "INFR_VRAM_LIMIT",
                message: format!(
                    "expected a size above zero (`4g`, `1536m`, `50%`; unset for no limit), \
                     got {s:?}"
                ),
            })?;
        v.vram_limit = Some(Some(limit));
    }
    v.act_recycle_mb = opt_mib(get, "INFR_ACT_RECYCLE_MB")?.flatten();
    v.no_moe_sm_pool = presence(get, "INFR_NO_MOE_SM_POOL");
    v.no_replay = presence(get, "INFR_SEAM_NO_REPLAY");
    v.gpu_pos = presence_inv(get, "INFR_NO_GPU_POS");
    v.fuse_add = presence_inv(get, "INFR_NO_FUSE_ADD");

    // A cap below `MIN_CHUNK_CAP` is refused like garbage.
    v.bda_chunk_elems = chunk_cap(get, "INFR_BDA_CHUNK_ELEMS")?;
    v.bda_chunk_bytes = chunk_cap(get, "INFR_BDA_CHUNK_BYTES")?;

    // ── kernels.vulkan.tuning / tune ─────────────────────────────────────────
    v.tuning.file = opt_path(get, "INFR_TUNE_FILE");
    v.tuning.rows = presence_inv(get, "INFR_TUNE_NO_ROWS");
    v.tuning.disable = get("INFR_TUNE_DISABLE")
        .map(|s| <Vec<String> as super::ConfigValue>::parse_set(&s).unwrap_or_default());
    // A tuning setting is a typed user value: a malformed one is refused loudly, like every
    // tuning value the backend later finds out of range.
    if let Some(raw) = get("INFR_TUNE") {
        let entries = super::tune::parse_list(&raw).map_err(|message| ConfigError::Env {
            key: "INFR_TUNE",
            message,
        })?;
        v.tune = Some(super::TuneMap { entries });
    }

    // ── kernels.metal ────────────────────────────────────────────────────────
    let m = &mut p.kernels.metal;
    m.f16_native = presence_inv(get, "INFR_METAL_NO_F16_NATIVE");
    m.f32_native = presence_inv(get, "INFR_METAL_NO_F32_NATIVE");
    m.bf16_native = presence_inv(get, "INFR_METAL_NO_BF16_NATIVE");
    m.f16_cmm = presence_inv(get, "INFR_METAL_NO_F16_CMM");
    m.bf16_cmm = presence_inv(get, "INFR_METAL_NO_BF16_CMM");
    m.f32_cmm = presence_inv(get, "INFR_METAL_NO_F32_CMM");
    m.f16_rt = presence_inv(get, "INFR_METAL_NO_F16_RT");
    m.bf16_rt = presence_inv(get, "INFR_METAL_NO_BF16_RT");
    m.f32_rt = presence_inv(get, "INFR_METAL_NO_F32_RT");
    m.kquant_native = presence_inv(get, "INFR_METAL_NO_KQUANT_NATIVE");
    m.q5k_rt = presence_inv(get, "INFR_METAL_NO_Q5K_RT");
    m.rmsnorm_vec4 = presence_inv(get, "INFR_METAL_NO_RMSNORM_VEC4");
    m.conv1d_par = presence_inv(get, "INFR_METAL_NO_CONV1D_PAR");
    m.dn_gate_prep = presence_inv(get, "INFR_METAL_NO_DN_GATE_PREP");
    m.dn_norm_prep = presence_inv(get, "INFR_METAL_NO_DN_NORM_PREP");
    m.lmhead_mrv_uncapped = presence(get, "INFR_METAL_LMHEAD_MRV");
    m.deltanet = presence_inv(get, "INFR_METAL_NODELTA");
    m.moe = presence_inv(get, "INFR_METAL_NOMOE");

    // ── kernels.cpu ──────────────────────────────────────────────────────────
    p.kernels.cpu.spin = num(get, "INFR_CPU_SPIN")?;
    p.kernels.cpu.spinpool = set_not_zero_inv(get, "INFR_CPU_NO_SPINPOOL");
    p.kernels.cpu.repack_mb = num(get, "INFR_CPU_REPACK_MB")?;
    p.kernels.cpu.prefill_rows = opt_num(get, "INFR_CPU_PREFILL_ROWS")?;
    p.kernels.cpu.prefill_tokens = opt_num(get, "INFR_CPU_PREFILL_TOKENS")?;
    p.kernels.cpu.prefill_span = opt_num(get, "INFR_CPU_PREFILL_SPAN")?;
    // A debug switch whose whole point is the tier it names: a misspelt one is refused rather
    // than silently running the default.
    if let Some(raw) = get("INFR_CPU_MAX_TIER") {
        let tier = <crate::simd::SimdTier as super::partial::ConfigValue>::parse_set(&raw)
            .map_err(|message| ConfigError::Env {
                key: "INFR_CPU_MAX_TIER",
                message,
            })?;
        p.kernels.cpu.max_tier = Some(Some(tier));
    }

    // ── kernels (graph shape, `infr-llama`) ──────────────────────────────────
    p.kernels.qkv_fuse = presence_inv(get, "INFR_NO_QKV_FUSE");
    p.kernels.gated_rmsnorm = presence_inv(get, "INFR_NO_GATED_RMSNORM");

    // ── spec ─────────────────────────────────────────────────────────────────
    // The EXACT string "1"; `INFR_MTP=true` does nothing today.
    p.spec.mtp = get("INFR_MTP").map(|s| s == "1");
    p.spec.mtp_ckpt = presence_inv(get, "INFR_NO_MTP_CKPT");
    p.spec.mtp_reprime = presence_inv(get, "INFR_NO_MTP_REPRIME");
    p.spec.mtp_draft_chain = presence_inv(get, "INFR_NO_MTP_DRAFT_CHAIN");
    p.spec.draft = opt_path(get, "INFR_SPEC_DRAFT");
    p.spec.k = num(get, "INFR_SPEC_K")?;
    p.spec.debug = presence(get, "INFR_SPEC_DEBUG");
    p.spec.decode_chain = num(get, "INFR_DECODE_CHAIN")?;
    p.spec.gpu_draft_prob = presence_inv(get, "INFR_NO_GPU_DRAFT_PROB");
    p.spec.gpu_mtp_accept = presence_inv(get, "INFR_NO_GPU_MTP_ACCEPT");
    p.spec.gpu_argmax = presence_inv(get, "INFR_NO_GPU_ARGMAX");
    p.spec.gpu_sample = presence_inv(get, "INFR_NO_GPU_SAMPLE");
    p.spec.gpu_embed = presence_inv(get, "INFR_NO_GPU_EMBED");

    // ── multi ────────────────────────────────────────────────────────────────
    p.multi.pipeline = device_list(get, "INFR_PIPELINE", 2)?;
    p.multi.tensor_parallel = device_list(get, "INFR_TENSOR_PARALLEL", 2)?;
    p.multi.expert_parallel = device_list(get, "INFR_EXPERT_PARALLEL", 1)?;
    p.multi.pipeline_p2p = presence_inv(get, "INFR_PIPELINE_HOST");
    p.multi.tp_p2p = presence_inv(get, "INFR_TP_HOST");
    p.multi.ep_p2p = presence_inv(get, "INFR_EP_HOST");

    // ── prof ─────────────────────────────────────────────────────────────────
    // Every key is `INFR_PROF_*`. The old spellings (INFR_PROF, INFR_PROF2, INFR_PROF2_SHAPES,
    // INFR_PROF_DEC, INFR_PROF_PF, INFR_PROFILE_OUT, INFR_VRAM_LOG, INFR_MTP_TIME,
    // INFR_DIFFUSION_TIME, INFR_EB_TRACE, INFR_METAL_PROFILE, INFR_METAL_PROF_DEBUG) are dropped
    // CLEANLY per the project's env policy — no aliases, no warnings, they simply stop being read.
    p.prof.ops = presence(get, "INFR_PROF_OPS");
    p.prof.op_shapes = presence(get, "INFR_PROF_OP_SHAPES");
    p.prof.stages = presence(get, "INFR_PROF_STAGES");
    p.prof.vram = presence(get, "INFR_PROF_VRAM");
    p.prof.diffusion_trace = presence(get, "INFR_PROF_DIFFUSION_TRACE");
    p.prof.out = opt_path(get, "INFR_PROF_OUT");
    // Unlike its predecessor's exact-literal `"2"`/`"3"` compare, an unrecognized mode here falls
    // back to the default rather than silently meaning "on, level unrecognized".
    p.prof.metal_device_time = opt_text(get, "INFR_PROF_METAL_DEVICE_TIME")
        .flatten()
        .and_then(|s| s.parse::<super::MetalDeviceTime>().ok());
    p.prof.metal_debug = presence(get, "INFR_PROF_METAL_DEBUG");

    // ── debug ────────────────────────────────────────────────────────────────
    p.debug.bda_chunk = presence(get, "INFR_DEBUG_BDA_CHUNK");
    p.debug.coopmat = presence(get, "INFR_DEBUG_COOPMAT");
    p.debug.wide_dispatch = presence(get, "INFR_DEBUG_WIDE_DISPATCH");
    p.debug.chat = presence(get, "INFR_DEBUG_CHAT");
    p.debug.moe_counts = presence(get, "INFR_MOE_COUNTS_DEBUG");
    p.debug.moe_counts_dump = presence(get, "INFR_MOE_COUNTS_DUMP");
    p.debug.cpu_op_hash = opt_path(get, "INFR_CPU_OP_HASH");
    p.debug.poison_uninit = presence(get, "INFR_POISON_UNINIT");
    p.debug.no_barrier = presence(get, "INFR_NOBARRIER");
    p.debug.full_barrier = presence(get, "INFR_FULLBARRIER");

    // ── serve ────────────────────────────────────────────────────────────────
    // The `--set` list grammar, as for the host list below: a value with no names in it (``, ` `,
    // `,`, `none`) means "no auth", not "unset".
    p.serve.api_keys = get("INFR_API_KEYS").map(|v| {
        <Option<Vec<String>> as super::partial::ConfigValue>::parse_set(&v)
            .ok()
            .flatten()
            .filter(|list| !list.is_empty())
    });
    p.serve.prefix_cache_per_key = flag(get, "INFR_SERVE_PREFIX_CACHE_PER_KEY");
    p.serve.max_tokens_cap = num::<u32>(get, "INFR_MAX_TOKENS_CAP")?;
    if p.serve.max_tokens_cap == Some(0) {
        return Err(bad_number("INFR_MAX_TOKENS_CAP", "a cap above zero", "0"));
    }
    // NO `> 0` filter here, unlike the cap above: `0` is a MEANINGFUL value for this knob ("no
    // deadline"), not a bad one. Dropping it would make `INFR_REQUEST_TIMEOUT_SECS=0` mean "the
    // layer said nothing", so it could not turn a deadline back OFF over a config file that set one.
    p.serve.request_timeout_secs = num::<u64>(get, "INFR_REQUEST_TIMEOUT_SECS")?;
    // Ditto: `0` is a VALUE ("no idle exit"), a value the operator may need to set OVER a config
    // file that enabled it, so it must survive this layer rather than be filtered as junk.
    p.serve.idle_timeout_secs = num::<u64>(get, "INFR_SERVE_IDLE_SECS")?;
    // Ditto: `0` means "no periodic throughput line", a value the operator may need to set OVER a
    // config file that enabled it, so it must survive this layer rather than be filtered as junk.
    p.serve.stats_interval_secs = num::<u64>(get, "INFR_SERVE_STATS_SECS")?;
    // The `--set` list grammar; a value with no names in it (``, ` `, `,`, `none`) is "unset",
    // the default policy, as the server reads an empty list from any layer.
    p.serve.allowed_hosts = get("INFR_SERVE_ALLOWED_HOSTS").map(|v| {
        <Option<Vec<String>> as super::partial::ConfigValue>::parse_set(&v)
            .ok()
            .flatten()
            .filter(|list| !list.is_empty())
    });
    // `0` is a VALUE here too: it turns the keep-alive off.
    p.serve.sse_keepalive_secs = num::<u64>(get, "INFR_SERVE_SSE_KEEPALIVE_SECS")?;
    // A zero body limit would refuse every request, so it is junk, like a zero token cap.
    p.serve.max_body_bytes = num::<u64>(get, "INFR_SERVE_MAX_BODY_BYTES")?;
    if p.serve.max_body_bytes == Some(0) {
        return Err(bad_number(
            "INFR_SERVE_MAX_BODY_BYTES",
            "a size above zero",
            "0",
        ));
    }

    // ── hub ──────────────────────────────────────────────────────────────────
    // NO `> 0` filter: `0` is a MEANINGFUL value ("fetch strictly one file at a time"), so it must
    // survive this layer to be able to turn concurrency back off over a config file that raised it.
    p.hub.pull_jobs = num::<usize>(get, "INFR_PULL_JOBS")?;

    // ── rope ─────────────────────────────────────────────────────────────────
    // All three refuse a bad value: a typo that left the file's rope in place would run a
    // different model than the one asked for.
    if let Some(v) = get("INFR_ROPE_SCALING") {
        p.rope.scaling = Some(v.parse().map_err(|()| ConfigError::Env {
            key: "INFR_ROPE_SCALING",
            message: format!("expected file or yarn, got {v:?}"),
        })?);
    }
    if let Some(v) = get("INFR_ROPE_SCALE") {
        let scale = v.trim().parse::<f32>().map_err(|e| ConfigError::Env {
            key: "INFR_ROPE_SCALE",
            message: format!("expected a YaRN factor above 1: {e}"),
        })?;
        p.rope.scale = Some(Some(scale));
    }
    if let Some(v) = get("INFR_ROPE_YARN_ORIG_CTX") {
        let n = v.trim().parse::<usize>().map_err(|e| ConfigError::Env {
            key: "INFR_ROPE_YARN_ORIG_CTX",
            message: format!("expected a context length in tokens: {e}"),
        })?;
        p.rope.yarn_orig_ctx = Some(Some(n));
    }

    super::tune::stamp_layer(&mut p, super::TuneLevel::Env);
    Ok(p)
}
