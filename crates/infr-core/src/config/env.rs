//! The `INFR_*` environment layer — the only code that turns an environment variable into a
//! setting.
//!
//! [`parse`] takes an INJECTED reader (`Fn(&str) -> Option<String>`) rather than calling
//! `std::env::var` itself. That is the whole point: a test drives it with a `HashMap`, never
//! mutates the process environment, and therefore never races another test in the same binary.
//! `ConfigLayer::env()` is the thin impure wrapper that passes `std::env::var`, and refuses a
//! value that is not UTF-8.
//!
//! **No behaviour here.** This module turns strings into `Option<T>` and nothing else: no
//! clamping, no defaulting, no policy. A value that does not parse is an error, except for the
//! keys the manifest marks `BadValue::Ignored`.
//!
//! **Booleans.** A config field is named for the thing being ENABLED, and so is its variable.
//! Every boolean variable reads one grammar ([`crate::budget::parse_switch`]): unset leaves the
//! field to the layers below, a word for off or on sets it, and anything else is refused.

use std::path::PathBuf;

use super::{
    ConfigError, PartialChatCfg, PartialConfig, PartialCpuCfg, PartialDebugCfg, PartialDeviceCfg,
    PartialHubCfg, PartialKernelCfg, PartialKvCfg, PartialMetalCfg, PartialMultiCfg,
    PartialPagingCfg, PartialProfCfg, PartialRopeCfg, PartialSamplingCfg, PartialServeCfg,
    PartialSpecCfg, PartialVulkanCfg,
};
use crate::{DType, SizeSpec};

/// An environment reader: variable name → value, `None` when unset. An empty value is
/// `Some("")` — "set to the empty string" is DISTINCT from "unset".
pub type Get<'a> = &'a dyn Fn(&str) -> Option<String>;

// ── per-grammar readers ──────────────────────────────────────────────────────

/// Whether the variable is set at all: what the `*_specified` fields record.
fn presence(get: Get, key: &str) -> Option<bool> {
    get(key).map(|_| true)
}

/// A boolean knob ([`crate::budget::parse_switch`]): unset ⇒ `None`, another word ⇒ an error.
fn switch(get: Get, key: &'static str) -> Result<Option<bool>, ConfigError> {
    get(key)
        .map(|v| {
            crate::budget::parse_switch(&v)
                .ok_or_else(|| bad_value(key, crate::budget::SWITCH_WORDS, &v))
        })
        .transpose()
}

/// The error for a knob that is set but does not parse. Naming the variable and the
/// value is the point: a typo in a safety limit must not leave the default in place unannounced.
fn bad_value(key: &'static str, expected: &str, got: &str) -> ConfigError {
    ConfigError::Env {
        key,
        message: format!("expected {expected}, got {got:?}"),
    }
}

/// A numeric knob: unset ⇒ `None` (this layer says nothing), set but unparseable ⇒ an error.
fn num<T: std::str::FromStr>(get: Get, key: &'static str) -> Result<Option<T>, ConfigError> {
    get(key)
        .map(|v| v.parse().map_err(|_| bad_value(key, "a number", &v)))
        .transpose()
}

/// [`num`] for the knobs where `0` is never meant: `0` is refused, as not `expected`, rather
/// than dropped, since elsewhere `0` often means "off".
fn above_zero<T>(get: Get, key: &'static str, expected: &str) -> Result<Option<T>, ConfigError>
where
    T: std::str::FromStr + Default + PartialEq,
{
    let n = num::<T>(get, key)?;
    if n == Some(T::default()) {
        return Err(bad_value(key, expected, "0"));
    }
    Ok(n)
}

/// [`above_zero`] for a count: a chunk of zero rows, zero slots.
fn num_pos(get: Get, key: &'static str) -> Result<Option<usize>, ConfigError> {
    above_zero(get, key, "a number above zero")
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
/// ([`crate::budget::mib_bytes`]).
fn opt_mib(get: Get, key: &'static str) -> Result<Option<Option<u64>>, ConfigError> {
    get(key)
        .map(|v| {
            v.trim()
                .parse::<u64>()
                .map(Some)
                .map_err(|_| bad_value(key, "a whole number of MiB", &v))
        })
        .transpose()
}

/// The shared size/count grammar (`crate::parse_size`) behind an `Option<SizeSpec>` field.
fn opt_size(get: Get, key: &'static str) -> Result<Option<Option<SizeSpec>>, ConfigError> {
    get(key)
        .map(|v| {
            crate::parse_size(&v)
                .map(Some)
                .ok_or_else(|| bad_value(key, "a size or count like 8192, 256k, 4g or 50%", &v))
        })
        .transpose()
}

/// A BDA chunk cap: trimmed `u64`, at least [`super::MIN_BDA_CHUNK_SIZE`].
fn chunk_cap(get: Get, key: &'static str) -> Result<Option<Option<u64>>, ConfigError> {
    let Some(v) = get(key) else {
        return Ok(None);
    };
    let n = v
        .trim()
        .parse::<u64>()
        .map_err(|_| bad_value(key, "a whole number", &v))?;
    if n < super::MIN_BDA_CHUNK_SIZE {
        return Err(bad_value(
            key,
            &format!("a cap of at least {}", super::MIN_BDA_CHUNK_SIZE),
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

/// A comma-separated list behind an `Option<Vec<String>>` field, in the `--set` list grammar. A
/// value with no names in it (``, ` `, `,`, `none`) is the empty setting, `Some(None)`.
fn opt_list(get: Get, key: &str) -> Option<Option<Vec<String>>> {
    get(key).map(|v| {
        <Option<Vec<String>> as super::partial::ConfigValue>::parse_set(&v)
            .ok()
            .flatten()
            .filter(|list| !list.is_empty())
    })
}

/// `v` parsed, or the error `expected <expected>: <cause>`. Whether `v` is trimmed is the
/// caller's choice.
fn parsed<T>(key: &'static str, expected: &str, v: &str) -> Result<T, ConfigError>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    v.parse().map_err(|e| ConfigError::Env {
        key,
        message: format!("expected {expected}: {e}"),
    })
}

/// A KV format name behind an `Option<DType>` field. An unrecognized name still COUNTS as
/// specified (the caller records that separately) but yields no dtype.
fn opt_kv_dtype(get: Get, key: &str) -> Option<Option<DType>> {
    get(key).map(|v| crate::budget::parse_kv_dtype(&v))
}

/// A multi-GPU device list. Its keys are among those the manifest marks `BadValue::Error`
/// ([`super::manifest::KEYS`]), so the error propagates out of the layer instead of falling back.
/// The minimum device count differs per key and goes straight to the shared parser.
///
/// The grammar itself is [`super::parse_device_spec`], shared with the `--set`/TOML value
/// grammar.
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
pub fn parse(get: Get) -> Result<PartialConfig, ConfigError> {
    let mut p = PartialConfig::default();
    device(get, &mut p.device)?;
    sampling(get, &mut p.sampling)?;
    kv(get, &mut p.kv)?;
    paging(get, &mut p.paging)?;
    vulkan(get, &mut p.kernels.vulkan)?;
    metal(get, &mut p.kernels.metal)?;
    cpu(get, &mut p.kernels.cpu)?;
    graph_shape(get, &mut p.kernels)?;
    spec(get, &mut p.spec)?;
    multi(get, &mut p.multi)?;
    prof(get, &mut p.prof)?;
    debug(get, &mut p.debug)?;
    serve(get, &mut p.serve)?;
    hub(get, &mut p.hub)?;
    rope(get, &mut p.rope)?;
    chat(get, &mut p.chat);
    super::tune::stamp_layer(&mut p, super::TuneLevel::Env);
    Ok(p)
}

fn device(get: Get, p: &mut PartialDeviceCfg) -> Result<(), ConfigError> {
    // The raw spec, unfiltered: the CLI's `.filter(|s| !s.trim().is_empty())` is that consumer's
    // policy and stays at its site, and `resolve_infr_dev_index` tolerates an empty value.
    p.dev = opt_text(get, "INFR_DEV");
    p.ctx = opt_size(get, "INFR_CTX")?;
    // The VALUE (`>0`, else fall through) and the PRESENCE (the placement sweeps' "the user
    // pinned a height") are recorded separately — `INFR_UBATCH=0` is specified-but-unusable.
    p.ubatch = num::<usize>(get, "INFR_UBATCH")?
        .filter(|&v| v > 0)
        .map(Some);
    p.ubatch_specified = presence(get, "INFR_UBATCH");
    p.ubatch_parallel = num_pos(get, "INFR_UBATCH_PARALLEL")?;
    // A safety bound: a typo meant to change it must not silently leave the default in place.
    if let Some(v) = get("INFR_GPU_WAIT_TIMEOUT_MS") {
        let expected = "milliseconds (0 = wait forever)";
        let ms = parsed("INFR_GPU_WAIT_TIMEOUT_MS", expected, &v)?;
        p.gpu_wait_timeout_ms = Some(Some(ms));
    }
    Ok(())
}

fn sampling(get: Get, p: &mut PartialSamplingCfg) -> Result<(), ConfigError> {
    p.temp = num(get, "INFR_TEMP")?;
    p.top_k = num(get, "INFR_TOP_K")?;
    p.top_p = num(get, "INFR_TOP_P")?;
    p.min_p = num(get, "INFR_MIN_P")?;
    p.repeat_penalty = num(get, "INFR_REPEAT_PENALTY")?;
    p.repeat_last_n = num(get, "INFR_REPEAT_LAST_N")?;
    p.frequency_penalty = num(get, "INFR_FREQUENCY_PENALTY")?;
    p.presence_penalty = num(get, "INFR_PRESENCE_PENALTY")?;
    p.seed = opt_num(get, "INFR_SEED")?;
    p.max_new = num(get, "INFR_MAX_NEW")?;
    p.ignore_eos = switch(get, "INFR_IGNORE_EOS")?;
    p.think = switch(get, "INFR_THINK")?;
    Ok(())
}

fn kv(get: Get, p: &mut PartialKvCfg) -> Result<(), ConfigError> {
    // An unparseable name still counts as SPECIFIED (the SWA ring gate reads it) while yielding no
    // dtype (the runner falls through to f16). Both halves are recorded.
    p.type_k = opt_kv_dtype(get, "INFR_KV_TYPE_K");
    p.type_k_specified = presence(get, "INFR_KV_TYPE_K");
    p.type_v = opt_kv_dtype(get, "INFR_KV_TYPE_V");
    p.type_v_specified = presence(get, "INFR_KV_TYPE_V");
    p.slots = num_pos(get, "INFR_KV_SLOTS")?;
    p.ring = switch(get, "INFR_KV_RING")?;
    p.overflow = switch(get, "INFR_KV_OVERFLOW")?;
    p.overflow_vram_mib = opt_mib(get, "INFR_KV_OVERFLOW_VRAM_MIB")?;
    p.overflow_reserve_mib = opt_mib(get, "INFR_KV_OVERFLOW_RESERVE_MIB")?;
    Ok(())
}

fn paging(get: Get, p: &mut PartialPagingCfg) -> Result<(), ConfigError> {
    p.cache = opt_size(get, "INFR_CACHE")?;
    p.ring = opt_size(get, "INFR_PAGER_RING")?;
    p.dram = opt_size(get, "INFR_DRAM_CACHE")?;
    p.dram_bypass = switch(get, "INFR_DRAM_BYPASS")?;
    p.stats = switch(get, "INFR_PAGER_STATS")?;
    p.trace = opt_path(get, "INFR_PAGER_TRACE");
    // Unset decides from the placement (see `PagingCfg::layer_major`).
    p.layer_major = switch(get, "INFR_LAYER_MAJOR")?.map(Some);
    Ok(())
}

fn vulkan(get: Get, v: &mut PartialVulkanCfg) -> Result<(), ConfigError> {
    v.coopmat = switch(get, "INFR_COOPMAT")?;
    v.f8_prepack = switch(get, "INFR_F8_PREPACK")?;
    v.i8_row_scale = switch(get, "INFR_I8_ROW_SCALE")?;
    v.f16 = switch(get, "INFR_F16")?;
    v.i8_dot = switch(get, "INFR_I8_DOT")?;
    v.force_wave64 = switch(get, "INFR_FORCE_WAVE64")?;
    if let Some(s) = get("INFR_SUBGROUP_WIDTH") {
        let width = s
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|w| super::VALID_SUBGROUP_WIDTHS.contains(w))
            .ok_or_else(|| bad_value("INFR_SUBGROUP_WIDTH", "one of 4, 8, 16, 32, 64", &s))?;
        v.subgroup_width = Some(Some(width));
    }

    v.mmv = switch(get, "INFR_MMV")?;
    v.mrow = switch(get, "INFR_MROW")?;

    v.delta_strided = switch(get, "INFR_DELTA_STRIDED")?;
    v.push_desc = switch(get, "INFR_PUSH_DESC")?;
    v.pipeline_cache_disk = switch(get, "INFR_PIPELINE_CACHE")?;
    v.vram_guard = switch(get, "INFR_VRAM_GUARD")?;
    // A limit that silently fell back to none would run a pressure test against the whole device.
    // Zero is refused too: elsewhere "0" often means "off", and a limit of nothing is never meant.
    if let Some(s) = get("INFR_MAX_VRAM") {
        let limit = crate::parse_size(&s)
            .filter(|l| *l != SizeSpec::Bytes(0))
            .ok_or_else(|| {
                let expected = "a size above zero (`4g`, `1536m`, `50%`; unset for no limit)";
                bad_value("INFR_MAX_VRAM", expected, &s)
            })?;
        v.max_vram = Some(Some(limit));
    }
    v.moe_sm_pool = switch(get, "INFR_MOE_SM_POOL")?;
    v.replay = switch(get, "INFR_SEAM_REPLAY")?;
    v.gpu_pos = switch(get, "INFR_GPU_POS")?;
    v.fuse_add = switch(get, "INFR_FUSE_ADD")?;
    v.fuse_softcap = switch(get, "INFR_FUSE_SOFTCAP")?;

    // A cap below `MIN_BDA_CHUNK_SIZE` is refused like garbage.
    v.bda_chunk_elems = chunk_cap(get, "INFR_BDA_CHUNK_ELEMS")?;
    v.bda_chunk_bytes = chunk_cap(get, "INFR_BDA_CHUNK_BYTES")?;

    // ── kernels.vulkan.tuning / tune ─────────────────────────────────────────
    v.tuning.file = opt_path(get, "INFR_TUNE_FILE");
    v.tuning.rows = switch(get, "INFR_TUNE_ROWS")?;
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
    Ok(())
}

fn metal(get: Get, m: &mut PartialMetalCfg) -> Result<(), ConfigError> {
    m.f16_native = switch(get, "INFR_METAL_F16_NATIVE")?;
    m.f32_native = switch(get, "INFR_METAL_F32_NATIVE")?;
    m.bf16_native = switch(get, "INFR_METAL_BF16_NATIVE")?;
    m.f16_cmm = switch(get, "INFR_METAL_F16_CMM")?;
    m.bf16_cmm = switch(get, "INFR_METAL_BF16_CMM")?;
    m.f32_cmm = switch(get, "INFR_METAL_F32_CMM")?;
    m.f16_rt = switch(get, "INFR_METAL_F16_RT")?;
    m.bf16_rt = switch(get, "INFR_METAL_BF16_RT")?;
    m.f32_rt = switch(get, "INFR_METAL_F32_RT")?;
    m.kquant_native = switch(get, "INFR_METAL_KQUANT_NATIVE")?;
    m.q5k_rt = switch(get, "INFR_METAL_Q5K_RT")?;
    m.smm = switch(get, "INFR_METAL_SMM")?;
    m.rmsnorm_vec4 = switch(get, "INFR_METAL_RMSNORM_VEC4")?;
    m.conv1d_par = switch(get, "INFR_METAL_CONV1D_PAR")?;
    m.dn_gate_prep = switch(get, "INFR_METAL_DN_GATE_PREP")?;
    m.dn_norm_prep = switch(get, "INFR_METAL_DN_NORM_PREP")?;
    m.lmhead_mrv = switch(get, "INFR_METAL_LMHEAD_MRV")?;
    m.deltanet = switch(get, "INFR_METAL_DELTANET")?;
    m.moe = switch(get, "INFR_METAL_MOE")?;
    Ok(())
}

fn cpu(get: Get, p: &mut PartialCpuCfg) -> Result<(), ConfigError> {
    p.max_spins = num(get, "INFR_CPU_MAX_SPINS")?;
    p.spinpool = switch(get, "INFR_CPU_SPINPOOL")?;
    p.fuse = switch(get, "INFR_CPU_FUSE")?;
    p.repack_mib = num(get, "INFR_CPU_REPACK_MIB")?;
    p.prefill_rows = opt_num(get, "INFR_CPU_PREFILL_ROWS")?;
    p.prefill_tokens = opt_num(get, "INFR_CPU_PREFILL_TOKENS")?;
    p.prefill_span_tokens = opt_num(get, "INFR_CPU_PREFILL_SPAN_TOKENS")?;
    // A debug switch whose whole point is the tier it names: a misspelt one is refused rather
    // than silently running the default.
    if let Some(raw) = get("INFR_CPU_MAX_TIER") {
        let tier = <crate::simd::SimdTier as super::partial::ConfigValue>::parse_set(&raw)
            .map_err(|message| ConfigError::Env {
                key: "INFR_CPU_MAX_TIER",
                message,
            })?;
        p.max_tier = Some(Some(tier));
    }
    Ok(())
}

/// The graph-shape gates, read by `infr-llama`.
fn graph_shape(get: Get, p: &mut PartialKernelCfg) -> Result<(), ConfigError> {
    p.qkv_fuse = switch(get, "INFR_QKV_FUSE")?;
    p.gated_rmsnorm = switch(get, "INFR_GATED_RMSNORM")?;
    p.exp_sparse_sc = switch(get, "INFR_EXP_SPARSE_SC")?;
    p.exp_device_step_loop = switch(get, "INFR_EXP_DEVICE_STEP_LOOP")?;
    Ok(())
}

fn spec(get: Get, p: &mut PartialSpecCfg) -> Result<(), ConfigError> {
    p.mtp = switch(get, "INFR_MTP")?;
    p.mtp_ckpt = switch(get, "INFR_MTP_CKPT")?;
    p.mtp_reprime = switch(get, "INFR_MTP_REPRIME")?;
    p.mtp_draft_chain = switch(get, "INFR_MTP_DRAFT_CHAIN")?;
    p.draft = opt_path(get, "INFR_SPEC_DRAFT");
    p.k = num(get, "INFR_SPEC_K")?;
    p.ngram = switch(get, "INFR_SPEC_NGRAM")?;
    p.ngram_min = num(get, "INFR_SPEC_NGRAM_MIN")?;
    p.ngram_max = num(get, "INFR_SPEC_NGRAM_MAX")?;
    p.debug = switch(get, "INFR_SPEC_DEBUG")?;
    p.decode_chain = num(get, "INFR_DECODE_CHAIN")?;
    p.gpu_draft_prob = switch(get, "INFR_GPU_DRAFT_PROB")?;
    p.gpu_mtp_accept = switch(get, "INFR_GPU_MTP_ACCEPT")?;
    p.gpu_argmax = switch(get, "INFR_GPU_ARGMAX")?;
    p.gpu_sample = switch(get, "INFR_GPU_SAMPLE")?;
    p.gpu_embed = switch(get, "INFR_GPU_EMBED")?;
    Ok(())
}

fn multi(get: Get, p: &mut PartialMultiCfg) -> Result<(), ConfigError> {
    p.pipeline = device_list(get, "INFR_PIPELINE", 2)?;
    p.tensor_parallel = device_list(get, "INFR_TENSOR_PARALLEL", 2)?;
    p.expert_parallel = device_list(get, "INFR_EXPERT_PARALLEL", 1)?;
    if let Some(v) = get("INFR_MULTI_EP_SPLIT") {
        p.expert_parallel_split = Some(v.parse::<super::ExpertParallelSplit>().map_err(
            |message| ConfigError::Env {
                key: "INFR_MULTI_EP_SPLIT",
                message,
            },
        )?);
    }
    p.pipeline_p2p = switch(get, "INFR_PIPELINE_P2P")?;
    p.tp_p2p = switch(get, "INFR_TP_P2P")?;
    p.ep_p2p = switch(get, "INFR_EP_P2P")?;
    if let Some(v) = get("INFR_MULTI_ALLREDUCE_DTYPE") {
        p.allreduce_dtype = Some(
            v.parse::<super::AllReduceDType>()
                .map_err(|()| bad_value("INFR_MULTI_ALLREDUCE_DTYPE", "f32, f16 or bf16", &v))?,
        );
    }
    Ok(())
}

fn prof(get: Get, p: &mut PartialProfCfg) -> Result<(), ConfigError> {
    p.ops = switch(get, "INFR_PROF_OPS")?;
    p.op_shapes = switch(get, "INFR_PROF_OP_SHAPES")?;
    p.stages = switch(get, "INFR_PROF_STAGES")?;
    p.vram = switch(get, "INFR_PROF_VRAM")?;
    p.diffusion_trace = switch(get, "INFR_PROF_DIFFUSION_TRACE")?;
    p.out = opt_path(get, "INFR_PROF_OUT");
    // An unrecognized mode leaves the setting to the layers below.
    p.metal_device_time = opt_text(get, "INFR_PROF_METAL_DEVICE_TIME")
        .flatten()
        .and_then(|s| s.parse::<super::MetalDeviceTime>().ok());
    p.metal_debug = switch(get, "INFR_PROF_METAL_DEBUG")?;
    Ok(())
}

fn debug(get: Get, p: &mut PartialDebugCfg) -> Result<(), ConfigError> {
    p.bda_chunk = switch(get, "INFR_DEBUG_BDA_CHUNK")?;
    p.coopmat = switch(get, "INFR_DEBUG_COOPMAT")?;
    p.wide_dispatch = switch(get, "INFR_DEBUG_WIDE_DISPATCH")?;
    p.chat = switch(get, "INFR_DEBUG_CHAT")?;
    p.moe_counts = switch(get, "INFR_MOE_COUNTS_DEBUG")?;
    p.moe_counts_dump = switch(get, "INFR_MOE_COUNTS_DUMP")?;
    p.cpu_op_hash = opt_path(get, "INFR_CPU_OP_HASH");
    p.poison_uninit = switch(get, "INFR_POISON_UNINIT")?;
    p.barrier = switch(get, "INFR_BARRIER")?;
    p.full_barrier = switch(get, "INFR_FULL_BARRIER")?;
    Ok(())
}

fn serve(get: Get, p: &mut PartialServeCfg) -> Result<(), ConfigError> {
    // The `--set` list grammar, as for the host list below: a value with no names in it (``, ` `,
    // `,`, `none`) means "no auth", not "unset".
    p.api_keys = opt_list(get, "INFR_API_KEYS");
    p.prefix_cache_per_key = switch(get, "INFR_SERVE_PREFIX_CACHE_PER_KEY")?.map(Some);
    p.max_reply_tokens = above_zero(get, "INFR_SERVE_MAX_REPLY_TOKENS", "a cap above zero")?;
    // NO `> 0` filter here, unlike the cap above: `0` is a MEANINGFUL value for this knob ("no
    // deadline"), not a bad one. Dropping it would make `INFR_REQUEST_TIMEOUT_SECS=0` mean "the
    // layer said nothing", so it could not turn a deadline back OFF over a config file that set one.
    p.request_timeout_secs = num::<u64>(get, "INFR_REQUEST_TIMEOUT_SECS")?;
    // `0` means "do not exit when idle", and it has to beat a file that set a timeout.
    p.idle_exit_secs = num::<u64>(get, "INFR_SERVE_IDLE_EXIT_SECS")?;
    // Ditto: `0` means "no periodic throughput line", a value the operator may need to set OVER a
    // config file that enabled it, so it must survive this layer rather than be filtered as junk.
    p.stats_interval_secs = num::<u64>(get, "INFR_SERVE_STATS_SECS")?;
    // The `--set` list grammar; a value with no names in it (``, ` `, `,`, `none`) is "unset",
    // the default policy, as the server reads an empty list from any layer.
    p.allowed_hosts = opt_list(get, "INFR_SERVE_ALLOWED_HOSTS");
    // `0` is a VALUE here too: it turns the keep-alive off.
    p.sse_keepalive_secs = num::<u64>(get, "INFR_SERVE_SSE_KEEPALIVE_SECS")?;
    // A zero body limit would refuse every request, so it is junk, like a zero token cap.
    p.max_body_bytes = above_zero(get, "INFR_SERVE_MAX_BODY_BYTES", "a size above zero")?;
    Ok(())
}

fn hub(get: Get, p: &mut PartialHubCfg) -> Result<(), ConfigError> {
    // NO `> 0` filter: `0` is a MEANINGFUL value ("fetch strictly one file at a time"), so it must
    // survive this layer to be able to turn concurrency back off over a config file that raised it.
    p.pull_jobs = num::<usize>(get, "INFR_PULL_JOBS")?;
    Ok(())
}

fn rope(get: Get, p: &mut PartialRopeCfg) -> Result<(), ConfigError> {
    // All three refuse a bad value: a typo that left the file's rope in place would run a
    // different model than the one asked for.
    if let Some(v) = get("INFR_ROPE_SCALING") {
        p.scaling = Some(
            v.parse()
                .map_err(|()| bad_value("INFR_ROPE_SCALING", "file or yarn", &v))?,
        );
    }
    if let Some(v) = get("INFR_ROPE_SCALE") {
        let expected = "a YaRN factor above 1";
        let scale = parsed("INFR_ROPE_SCALE", expected, v.trim())?;
        p.scale = Some(Some(scale));
    }
    if let Some(v) = get("INFR_ROPE_YARN_ORIG_CTX") {
        let expected = "a context length in tokens";
        let n = parsed("INFR_ROPE_YARN_ORIG_CTX", expected, v.trim())?;
        p.yarn_orig_ctx = Some(Some(n));
    }
    Ok(())
}

fn chat(get: Get, p: &mut PartialChatCfg) {
    p.template_file = opt_path(get, "INFR_CHAT_TEMPLATE_FILE");
}
