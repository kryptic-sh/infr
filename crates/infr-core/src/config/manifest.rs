//! The checked-in `INFR_*` key table: env name → config path → grammar → `migrated`.
//!
//! This is the authority on what the campaign had to move, because the compiler and the tests
//! read it. It was seeded from this command (the plan doc it was drafted against was deleted at
//! `3010e45`, once the migration landed):
//!
//! ```bash
//! grep -rhoE '"INFR_[A-Z_0-9]*"' crates/*/src crates/*/tests crates/*/build.rs crates/*/build | tr -d '"' | sort -u \
//!   | grep -vE '_TEST_|^INFR_(TP|EP|CPU|METAL)$'
//! ```
//!
//! which yields **177** keys at `2dd0c5a`: [`KEYS`]'s 174 plus [`NOT_MIGRATED`]'s 3. (A naive
//! `grep 'env::var("INFR_'` found only 153 of them — 205 literal call sites — because ~27 reads
//! went through a helper that took the key name as a `&str`: `budget::env_flag`/`env_mib`/
//! `overflow_vram_reserve`, `pager::ring_bytes_policy`, `tier::EnvRows::get`, `fusion`'s
//! `disable_env`, `seam::parse_device_list`, `recorder::GemvKnobs::resolve` and
//! `recorder::cap_from_env`. Any inventory built from that one grep is wrong by ~15%. All of
//! those wrapper functions are gone now, folded into typed accessors as each crate moved onto
//! `Config`.)
//!
//! Three things read this table:
//! - `config::tests::env_layer_reads_every_key` — set each key through the injected reader
//!   and assert the layer noticed. This is what stops a knob being silently dropped mid-campaign.
//! - `config::tests::manifest_matches_the_tree` — a new `INFR_*` literal in `crates/*/src` or
//!   `crates/*/tests` with no entry here fails the build's tests, so a feature branch cannot
//!   re-introduce an ungoverned knob.
//!
//! A slice flips its knobs' `pending` → `migrated` as it moves their read sites.

/// How an env VALUE maps onto its config field. This is the per-KEY grammar; the per-TYPE
/// spelling used by the TOML file and `--set` lives in [`super::ConfigValue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grammar {
    /// Set to anything (including empty) ⇒ the field is `true`.
    Presence,
    /// `budget::flag_from`: set and neither `""` nor `"0"` ⇒ `true`.
    Flag,
    /// `"0"` ⇒ `Some(false)`, any other value ⇒ `Some(true)`, unset ⇒ `None`.
    TriState,
    /// An integer.
    Int,
    /// A float.
    Float,
    /// A free string.
    Text,
    /// A filesystem path.
    Path,
    /// The shared size/count grammar (`crate::parse_size`).
    Size,
    /// A MiB count.
    Mib,
    /// A KV format name (`budget::parse_kv_dtype`).
    Dtype,
    /// A multi-GPU device list (`Vulkan0,Vulkan1,…`).
    DeviceList,
    /// Compared against an exact string literal, NOT parsed.
    Literal,
}

/// What a BAD value does in the ENVIRONMENT layer.
///
/// Every value-carrying grammar (numbers, sizes, MiB counts, device lists, and the typed
/// `INFR_TUNE` / `INFR_CPU_MAX_TIER` / `INFR_MAX_VRAM`) errors out of `ConfigLayer::env()`, so a
/// typo in a limit cannot silently leave the default in place. What stays `Ignored` has no bad
/// value to reject (a presence or flag key accepts anything) or deliberately reads leniently (a
/// free string, a path, a KV dtype name). The FILE layer is strict for everyone: a value that does
/// not parse into a known key's type is a hard error there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BadValue {
    /// A value that does not parse is dropped. The layer reports "not specified".
    Ignored,
    /// Errors out of `ConfigLayer::env()`.
    Error,
}

/// One `INFR_*` knob.
#[derive(Debug, Clone, Copy)]
pub struct KnobKey {
    /// The environment variable.
    pub env: &'static str,
    /// The dotted config path it lands on. Checked against `Config::all_paths()` by a test, so it
    /// cannot drift from the TOML schema or from `--set`'s path set.
    pub path: &'static str,
    /// How the env VALUE maps onto the field.
    pub grammar: Grammar,
    /// What a bad value does in the env layer.
    pub bad_value: BadValue,
    /// A value that provably makes the env layer specify this knob — used by
    /// `env_layer_reads_every_key` to prove it does.
    pub sample: &'static str,
    /// Has the read site moved onto `Config` yet? Flipped by the slice that migrates it.
    pub migrated: bool,
}

macro_rules! knobs {
    (@mig pending) => { false };
    (@mig migrated) => { true };
    ($($env:literal => $path:literal, $g:ident, $bv:ident, $sample:literal, $mig:ident;)*) => {
        /// Every `INFR_*` knob that becomes configuration. See [`NOT_MIGRATED`] for the rest.
        pub const KEYS: &[KnobKey] = &[$(
            KnobKey {
                env: $env,
                path: $path,
                grammar: Grammar::$g,
                bad_value: BadValue::$bv,
                sample: $sample,
                migrated: knobs!(@mig $mig),
            }
        ),*];
    };
}

// Row layout: `env => path, grammar, bad_value, sample, migrated;`.
// The `sample` column (4th field after `=>`) is `KnobKey::sample` — a valid parseable input for
// env-layer tests (`env_layer_reads_every_key`), NOT the knob's default value (defaults live in
// `Config::default()` and `docs/config.md`).
knobs! {
    // ── device ───────────────────────────────────────────────────────────────
    "INFR_DEV"                 => "device.dev",                 Text, Ignored, "vulkan0", migrated;
    "INFR_CTX"                 => "device.ctx",                 Size, Error,   "32k",     migrated;
    "INFR_UBATCH"              => "device.ubatch",              Int,  Error,   "512",     migrated;
    "INFR_UBATCH_PARALLEL"     => "device.ubatch_parallel",     Int,  Error,   "128",     migrated;
    "INFR_SUBMIT_DISPATCHES"   => "device.submit_dispatches",   Int,  Error,   "64",      migrated;
    "INFR_GPU_WAIT_TIMEOUT_MS" => "device.gpu_wait_timeout_ms", Int,  Error,   "30000",   migrated;

    // ── sampling ─────────────────────────────────────────────────────────────
    "INFR_TEMP"       => "sampling.temp",       Float,    Error,   "0.6", migrated;
    "INFR_TOP_K"      => "sampling.top_k",      Int,      Error,   "40",  migrated;
    "INFR_TOP_P"      => "sampling.top_p",      Float,    Error,   "0.9", migrated;
    "INFR_SEED"       => "sampling.seed",       Int,      Error,   "42",  migrated;
    "INFR_MAX_NEW"    => "sampling.max_new",    Int,      Error,   "256", migrated;
    "INFR_IGNORE_EOS" => "sampling.ignore_eos", Presence, Ignored, "1",   migrated;
    "INFR_THINK"      => "sampling.think",      Flag,     Ignored, "1",   migrated;

    // ── kv ───────────────────────────────────────────────────────────────────
    "INFR_KV_TYPE_K"              => "kv.type_k",              Dtype,    Ignored, "q8_0", migrated;
    "INFR_KV_TYPE_V"              => "kv.type_v",              Dtype,    Ignored, "q8_0", migrated;
    "INFR_KV_SLOTS"               => "kv.slots",               Int,      Error,   "8",    migrated;
    "INFR_KV_RING"                => "kv.ring",                Flag,     Ignored, "1",    migrated;
    "INFR_KV_INLINE"              => "kv.inline_decode",       Presence, Ignored, "1",    migrated;
    "INFR_KV_OVERFLOW"            => "kv.overflow",            Flag,     Ignored, "1",    migrated;
    "INFR_KV_OVERFLOW_VRAM_MB"    => "kv.overflow_vram_mb",    Mib,      Error,   "512",  migrated;
    "INFR_KV_OVERFLOW_RESERVE_MB" => "kv.overflow_reserve_mb", Mib,      Error,   "128",  migrated;

    // ── paging ───────────────────────────────────────────────────────────────
    "INFR_CACHE"       => "paging.cache",       Size,     Error,   "8g",           migrated;
    "INFR_PAGER_RING"  => "paging.ring",        Size,     Error,   "1g",           migrated;
    "INFR_PAGER_STATS" => "paging.stats",       Presence, Ignored, "1",            migrated;
    "INFR_PAGER_TRACE" => "paging.trace",       Path,     Ignored, "/tmp/p.trace", migrated;
    "INFR_DRAM_CACHE"  => "paging.dram",        Size,     Error,   "8g",           migrated;
    "INFR_DRAM_BYPASS" => "paging.dram_bypass", Flag,     Ignored, "1",            migrated;
    "INFR_LAYER_MAJOR" => "paging.layer_major", TriState, Ignored, "1",            migrated;

    // ── kernels.vulkan — coopmat / capability masking ────────────────────────
    "INFR_COOPMAT"      => "kernels.vulkan.coopmat",      Flag,     Ignored, "1", migrated;
    "INFR_F8_PREPACK"   => "kernels.vulkan.f8_prepack",   Presence, Ignored, "1", migrated;
    "INFR_I8_ROW_SCALE" => "kernels.vulkan.i8_row_scale", Presence, Ignored, "1", migrated;
    "INFR_F16"          => "kernels.vulkan.f16",          Flag,     Ignored, "1", migrated;
    "INFR_I8_DOT"       => "kernels.vulkan.i8_dot",       Flag,     Ignored, "1", migrated;
    "INFR_FORCE_WAVE64" => "kernels.vulkan.force_wave64", Presence, Ignored, "1", migrated;

    // ── kernels.vulkan — GEMM / GEMV tiers ───────────────────────────────────
    "INFR_GEMM_WARP"    => "kernels.vulkan.gemm_warp",    Flag,     Ignored, "1", migrated;
    "INFR_MMQ_FALLBACK" => "kernels.vulkan.mmq_fallback", Flag,     Ignored, "1", migrated;
    "INFR_MMV"          => "kernels.vulkan.mmv",          Flag,     Ignored, "1", migrated;
    "INFR_MMV_DECODE"   => "kernels.vulkan.mmv_decode",   Presence, Ignored, "1", migrated;
    "INFR_MMV_M4"       => "kernels.vulkan.mmv_m4",       Flag,     Ignored, "1", migrated;
    "INFR_MMV_O4"       => "kernels.vulkan.mmv_o4",       Flag,     Ignored, "1", migrated;
    "INFR_MROW"         => "kernels.vulkan.mrow",         Flag,     Ignored, "1", migrated;
    "INFR_MROW16"       => "kernels.vulkan.mrow16",       Flag,     Ignored, "1", migrated;
    "INFR_F32_MROW"     => "kernels.vulkan.f32_mrow",     Flag,     Ignored, "1", migrated;
    "INFR_F32_V4"       => "kernels.vulkan.f32_v4",       Flag,     Ignored, "1", migrated;

    // ── kernels.vulkan — attention ───────────────────────────────────────────
    "INFR_NC_FA"        => "kernels.vulkan.nc_fa",        Flag, Ignored, "1", migrated;
    "INFR_ATTN_HD_SPEC" => "kernels.vulkan.attn_hd_spec", Flag, Ignored, "1", migrated;

    // ── kernels.vulkan — DeltaNet + misc ─────────────────────────────────────
    "INFR_DELTA_STRIDED"  => "kernels.vulkan.delta_strided",       Presence, Ignored, "1",   migrated;
    "INFR_PUSH_DESC"      => "kernels.vulkan.push_desc",           Flag,     Ignored, "1",   migrated;
    "INFR_PIPELINE_CACHE" => "kernels.vulkan.pipeline_cache_disk", Flag,     Ignored, "1",   migrated;
    "INFR_VRAM_GUARD"     => "kernels.vulkan.vram_guard",          Flag,     Ignored, "1",   migrated;
    "INFR_MAX_VRAM"       => "kernels.vulkan.max_vram",            Size,     Error,   "4g",  migrated;
    "INFR_ACT_RECYCLE_MB" => "kernels.vulkan.act_recycle_mb",      Mib,      Error,   "128", migrated;
    "INFR_MOE_SM_POOL"    => "kernels.vulkan.moe_sm_pool",         Flag,     Ignored, "1",   migrated;
    "INFR_SEAM_REPLAY"    => "kernels.vulkan.replay",              Flag,     Ignored, "1",   migrated;
    "INFR_GPU_POS"        => "kernels.vulkan.gpu_pos",             Flag,     Ignored, "1",   migrated;
    "INFR_FUSE_ADD"       => "kernels.vulkan.fuse_add",            Flag,     Ignored, "1",   migrated;

    // ── kernels.vulkan — BDA chunk caps ──────────────────────────────────────
    "INFR_BDA_CHUNK_ELEMS" => "kernels.vulkan.bda_chunk_elems", Int, Error, "1024", migrated;
    "INFR_BDA_CHUNK_BYTES" => "kernels.vulkan.bda_chunk_bytes", Int, Error, "4096", migrated;

    // ── kernels.vulkan.tuning / tune ─────────────────────────────────────────
    // The per-device tuning table's user layer (`infr-vulkan`'s `tuning` module). `INFR_TUNE` is
    // a typed user value, so a malformed one is refused loudly.
    "INFR_TUNE"         => "kernels.vulkan.tune",           Text, Error,   "gemv_sg.rows=4",          migrated;
    "INFR_TUNE_FILE"    => "kernels.vulkan.tuning.file",    Path, Ignored, "/tmp/tune.toml",          migrated;
    "INFR_TUNE_ROWS"    => "kernels.vulkan.tuning.rows",    Flag, Ignored, "1",                       migrated;
    "INFR_TUNE_DISABLE" => "kernels.vulkan.tuning.disable", Text, Ignored, "amd-proprietary-split-k", migrated;

    // ── kernels.metal ────────────────────────────────────────────────────────
    "INFR_METAL_F16_NATIVE"    => "kernels.metal.f16_native",    Flag,     Ignored, "1", migrated;
    "INFR_METAL_F32_NATIVE"    => "kernels.metal.f32_native",    Flag,     Ignored, "1", migrated;
    "INFR_METAL_BF16_NATIVE"   => "kernels.metal.bf16_native",   Flag,     Ignored, "1", migrated;
    "INFR_METAL_F16_CMM"       => "kernels.metal.f16_cmm",       Flag,     Ignored, "1", migrated;
    "INFR_METAL_BF16_CMM"      => "kernels.metal.bf16_cmm",      Flag,     Ignored, "1", migrated;
    "INFR_METAL_F32_CMM"       => "kernels.metal.f32_cmm",       Flag,     Ignored, "1", migrated;
    "INFR_METAL_F16_RT"        => "kernels.metal.f16_rt",        Flag,     Ignored, "1", migrated;
    "INFR_METAL_BF16_RT"       => "kernels.metal.bf16_rt",       Flag,     Ignored, "1", migrated;
    "INFR_METAL_F32_RT"        => "kernels.metal.f32_rt",        Flag,     Ignored, "1", migrated;
    "INFR_METAL_KQUANT_NATIVE" => "kernels.metal.kquant_native", Flag,     Ignored, "1", migrated;
    "INFR_METAL_Q5K_RT"        => "kernels.metal.q5k_rt",        Flag,     Ignored, "1", migrated;
    "INFR_METAL_RMSNORM_VEC4"  => "kernels.metal.rmsnorm_vec4",  Flag,     Ignored, "1", migrated;
    "INFR_METAL_CONV1D_PAR"    => "kernels.metal.conv1d_par",    Flag,     Ignored, "1", migrated;
    "INFR_METAL_DN_GATE_PREP"  => "kernels.metal.dn_gate_prep",  Flag,     Ignored, "1", migrated;
    "INFR_METAL_DN_NORM_PREP"  => "kernels.metal.dn_norm_prep",  Flag,     Ignored, "1", migrated;
    "INFR_METAL_LMHEAD_MRV"    => "kernels.metal.lmhead_mrv",    Presence, Ignored, "1", migrated;
    "INFR_METAL_DELTANET"      => "kernels.metal.deltanet",      Flag,     Ignored, "1", migrated;
    "INFR_METAL_MOE"           => "kernels.metal.moe",           Flag,     Ignored, "1", migrated;

    // ── kernels.cpu ──────────────────────────────────────────────────────────
    "INFR_CPU_MAX_SPINS"           => "kernels.cpu.max_spins",           Int,  Error,   "4096",   migrated;
    "INFR_CPU_SPINPOOL"            => "kernels.cpu.spinpool",            Flag, Ignored, "1",      migrated;
    "INFR_CPU_REPACK_MB"           => "kernels.cpu.repack_mb",           Int,  Error,   "1024",   migrated;
    "INFR_CPU_PREFILL_ROWS"        => "kernels.cpu.prefill_rows",        Int,  Error,   "64",     migrated;
    "INFR_CPU_PREFILL_TOKENS"      => "kernels.cpu.prefill_tokens",      Int,  Error,   "32",     migrated;
    "INFR_CPU_PREFILL_SPAN_TOKENS" => "kernels.cpu.prefill_span_tokens", Int,  Error,   "512",    migrated;
    "INFR_CPU_MAX_TIER"            => "kernels.cpu.max_tier",            Text, Error,   "scalar", migrated;

    // ── kernels — graph shape, `infr-llama` ──────────────────────────────────
    "INFR_QKV_FUSE"      => "kernels.qkv_fuse",      Flag, Ignored, "1", migrated;
    "INFR_GATED_RMSNORM" => "kernels.gated_rmsnorm", Flag, Ignored, "1", migrated;

    // ── spec ─────────────────────────────────────────────────────────────────
    "INFR_MTP"             => "spec.mtp",             Literal,  Ignored, "1",           migrated;
    "INFR_MTP_CKPT"        => "spec.mtp_ckpt",        Flag,     Ignored, "1",           migrated;
    "INFR_MTP_REPRIME"     => "spec.mtp_reprime",     Flag,     Ignored, "1",           migrated;
    "INFR_MTP_DRAFT_CHAIN" => "spec.mtp_draft_chain", Flag,     Ignored, "1",           migrated;
    "INFR_SPEC_DRAFT"      => "spec.draft",           Path,     Ignored, "/tmp/d.gguf", migrated;
    "INFR_SPEC_K"          => "spec.k",               Int,      Error,   "4",           migrated;
    "INFR_SPEC_DEBUG"      => "spec.debug",           Presence, Ignored, "1",           migrated;
    "INFR_DECODE_CHAIN"    => "spec.decode_chain",    Int,      Error,   "4",           migrated;
    "INFR_GPU_DRAFT_PROB"  => "spec.gpu_draft_prob",  Flag,     Ignored, "1",           migrated;
    "INFR_GPU_MTP_ACCEPT"  => "spec.gpu_mtp_accept",  Flag,     Ignored, "1",           migrated;
    "INFR_GPU_ARGMAX"      => "spec.gpu_argmax",      Flag,     Ignored, "1",           migrated;
    "INFR_GPU_SAMPLE"      => "spec.gpu_sample",      Flag,     Ignored, "1",           migrated;
    "INFR_GPU_EMBED"       => "spec.gpu_embed",       Flag,     Ignored, "1",           migrated;

    // ── multi ────────────────────────────────────────────────────────────────
    "INFR_PIPELINE"        => "multi.pipeline",        DeviceList, Error,   "0,1", migrated;
    "INFR_TENSOR_PARALLEL" => "multi.tensor_parallel", DeviceList, Error,   "0,1", migrated;
    "INFR_EXPERT_PARALLEL" => "multi.expert_parallel", DeviceList, Error,   "0",   migrated;
    "INFR_PIPELINE_P2P"    => "multi.pipeline_p2p",    Flag,       Ignored, "1",   migrated;
    "INFR_TP_P2P"          => "multi.tp_p2p",          Flag,       Ignored, "1",   migrated;
    "INFR_EP_P2P"          => "multi.ep_p2p",          Flag,       Ignored, "1",   migrated;

    // ── prof ─────────────────────────────────────────────────────────────────
    // One `INFR_PROF_*` prefix, and each name says what it does. Thirteen keys became eight: the
    // per-op profile had four (INFR_PROF2 / INFR_PROF_OPS / INFR_PROF2_SHAPES / INFR_METAL_PROFILE)
    // and host-side stage timing had five, one per pipeline (INFR_PROF, INFR_PROF_DEC,
    // INFR_PROF_PF, INFR_MTP_TIME, INFR_DIFFUSION_TIME). Old spellings are dropped CLEANLY.
    "INFR_PROF_OPS"               => "prof.ops",               Presence, Ignored, "1",           migrated;
    "INFR_PROF_OP_SHAPES"         => "prof.op_shapes",         Presence, Ignored, "1",           migrated;
    "INFR_PROF_STAGES"            => "prof.stages",            Presence, Ignored, "1",           migrated;
    "INFR_PROF_VRAM"              => "prof.vram",              Presence, Ignored, "1",           migrated;
    "INFR_PROF_DIFFUSION_TRACE"   => "prof.diffusion_trace",   Presence, Ignored, "1",           migrated;
    "INFR_PROF_OUT"               => "prof.out",               Path,     Ignored, "/tmp/p.json", migrated;
    "INFR_PROF_METAL_DEVICE_TIME" => "prof.metal_device_time", Text,     Ignored, "counters",    migrated;
    "INFR_PROF_METAL_DEBUG"       => "prof.metal_debug",       Presence, Ignored, "1",           migrated;

    // ── debug ────────────────────────────────────────────────────────────────
    "INFR_DEBUG_BDA_CHUNK"     => "debug.bda_chunk",       Presence, Ignored, "1",          migrated;
    "INFR_DEBUG_COOPMAT"       => "debug.coopmat",         Presence, Ignored, "1",          migrated;
    "INFR_DEBUG_WIDE_DISPATCH" => "debug.wide_dispatch",   Presence, Ignored, "1",          migrated;
    "INFR_DEBUG_CHAT"          => "debug.chat",            Presence, Ignored, "1",          migrated;
    "INFR_MOE_COUNTS_DEBUG"    => "debug.moe_counts",      Presence, Ignored, "1",          migrated;
    "INFR_MOE_COUNTS_DUMP"     => "debug.moe_counts_dump", Presence, Ignored, "1",          migrated;
    "INFR_POISON_UNINIT"       => "debug.poison_uninit",   Presence, Ignored, "1",          migrated;
    "INFR_BARRIER"             => "debug.barrier",         Flag,     Ignored, "1",          migrated;
    "INFR_FULL_BARRIER"        => "debug.full_barrier",    Presence, Ignored, "1",          migrated;
    "INFR_CPU_OP_HASH"         => "debug.cpu_op_hash",     Path,     Ignored, "/tmp/h.txt", migrated;

    // ── serve ────────────────────────────────────────────────────────────────
    // A comma-separated list, as `INFR_SERVE_ALLOWED_HOSTS` below; an empty value means no auth.
    "INFR_API_KEYS"                   => "serve.api_keys",             Text, Ignored, "hunter2,swordfish", migrated;
    "INFR_SERVE_PREFIX_CACHE_PER_KEY" => "serve.prefix_cache_per_key", Flag, Ignored, "1",                 migrated;
    "INFR_SERVE_MAX_REPLY_TOKENS"     => "serve.max_reply_tokens",     Int,  Error,   "4096",              migrated;
    // `0`/unset = no deadline, so the env layer does NOT refuse `0` the way
    // `INFR_SERVE_MAX_REPLY_TOKENS` does — see `ServeCfg::request_timeout_secs`.
    "INFR_REQUEST_TIMEOUT_SECS" => "serve.request_timeout_secs", Int, Error, "300", migrated;
    // Same "`0` is a VALUE, not a bad one" grammar as the deadline above: `0` disables the periodic
    // throughput line, so the env layer must not refuse it.
    "INFR_SERVE_STATS_SECS" => "serve.stats_interval_secs", Int, Error, "10", migrated;
    // `*` disables the Host check; an empty value leaves the default policy, as `--set` does.
    // See `ServeCfg::allowed_hosts`.
    "INFR_SERVE_ALLOWED_HOSTS" => "serve.allowed_hosts", Text, Ignored, "llm.example.com", migrated;
    // `0` turns the keep-alive off, so the env layer keeps it.
    "INFR_SERVE_SSE_KEEPALIVE_SECS" => "serve.sse_keepalive_secs", Int, Error, "30",      migrated;
    "INFR_SERVE_MAX_BODY_BYTES"     => "serve.max_body_bytes",     Int, Error, "8388608", migrated;

    // ── hub ──────────────────────────────────────────────────────────────────
    // Same "`0` is a VALUE" grammar as the two `serve` knobs above: `0` means "one connection",
    // so the env layer must not refuse it.
    "INFR_PULL_JOBS" => "hub.pull_jobs", Int, Error, "4", migrated;

    // ── rope ─────────────────────────────────────────────────────────────────
    // Run-time YaRN. A bad value is refused: a typo would otherwise load the file's own rope.
    "INFR_ROPE_SCALING"       => "rope.scaling",       Text,  Error, "yarn", migrated;
    "INFR_ROPE_SCALE"         => "rope.scale",         Float, Error, "4",    migrated;
    "INFR_ROPE_YARN_ORIG_CTX" => "rope.yarn_orig_ctx", Int,   Error, "8192", migrated;
}

/// `INFR_*` keys that exist in `crates/*/src`, `crates/*/tests` (or a build script) and
/// deliberately do NOT become configuration. Listed here so the drift test can tell "excluded on
/// purpose" from "someone added a knob and forgot the manifest".
pub const NOT_MIGRATED: &[(&str, &str)] = &[
    (
        "INFR_BUILD_SHA",
        "build-time constant, not a runtime knob: `infr-cli/build.rs` sets it from git for rustc \
         and `infr-cli/src/compare/` reads it with `env!`, to record which build produced a \
         `compare --standard` figure.",
    ),
    (
        "INFR_LLAMA_DIFFUSION_CLI",
        "test/dev fixture: points at a llama.cpp binary on disk (cli/main.rs).",
    ),
    (
        "INFR_LLAMA_FIXTURE_OUT",
        "test/dev fixture: the directory the llama.cpp fixture regenerators write into \
         (infr-testkit/src/llama_cpp.rs); unset, they only compare.",
    ),
    (
        "INFR_EXL3_DUMP",
        "test/dev fixture: the ExLlamaV3 last-row logits dump (`<stem>.bin`, with \
         `<stem>-tokens.bin` beside it) the EXL3 CPU oracle test scores against, skipped when \
         unset (infr-llama/tests/cpu_act_quant.rs).",
    ),
    (
        "INFR_EXL3_DUMP_MODEL",
        "test/dev fixture: the EXL3 model directory (turboderp/Qwen3-0.6B-exl3 at 3.0bpw) the \
         model-backed EXL3 tests read, skipped when unset (infr-gguf/src/hf/exl3_tests.rs, \
         infr-llama/tests/cpu_act_quant.rs).",
    ),
    (
        "INFR_EXL3_TENSOR_DUMP",
        "test/dev fixture: the directory scripts/exl3_dump_tensors.py wrote ExLlamaV3's \
         reconstructed tensors into, which the EXL3 dequant test compares against, skipped when \
         unset (infr-gguf/src/exl3/tests.rs).",
    ),
    (
        "INFR_DECODE_DUMP_DIR",
        "test/dev knob: where the ignored decode output dump writes each case's raw output \
         (infr-vulkan/tests/decode_output_dump.rs).",
    ),
    (
        "INFR_DECODE_DUMP_GEMM",
        "test/dev knob: whether the ignored decode output dump runs its coopmat GEMM cases \
         (infr-vulkan/tests/decode_output_dump.rs).",
    ),
    (
        "INFR_UMA_PROBE_MIB",
        "test/dev knob: the ignored UMA placement probe's bytes per arm \
         (infr-vulkan/src/uma_probe.rs).",
    ),
    (
        "INFR_UMA_PROBE_ROUNDS",
        "test/dev knob: the ignored UMA placement probe's timed rounds \
         (infr-vulkan/src/uma_probe.rs).",
    ),
    (
        "INFR_UMA_PROBE_DIR",
        "test/dev knob: where the ignored UMA placement probe writes its file arm's bytes \
         (infr-vulkan/src/uma_probe.rs).",
    ),
    (
        "INFR_WDDM_PROBE_MIB",
        "test/dev knob: the ignored WDDM budget probe's total load bytes \
         (infr-vulkan/src/wddm_probe.rs).",
    ),
    (
        "INFR_WDDM_PROBE_STEP_MIB",
        "test/dev knob: the ignored WDDM budget probe's bytes per load step \
         (infr-vulkan/src/wddm_probe.rs).",
    ),
    (
        "INFR_WDDM_PROBE_HOLD_SECS",
        "test/dev knob: the ignored WDDM budget probe's steady interval in seconds \
         (infr-vulkan/src/wddm_probe.rs).",
    ),
    (
        "INFR_WDDM_PROBE_WAIT_SECS",
        "test/dev knob: the ignored WDDM budget probe's notification window in seconds \
         (infr-vulkan/src/wddm_probe.rs).",
    ),
    (
        "INFR_WDDM_PROBE_RESERVE_FILL",
        "test/dev knob: non-zero makes the ignored WDDM budget probe hold a reservation during \
         its over-budget step (infr-vulkan/src/wddm_probe.rs).",
    ),
    (
        "INFR_MATH_BENCH_CPU_ELEMENTS",
        "test/dev knob: the ignored CPU math benchmark's inputs per case \
         (infr-core/tests/math_bench.rs).",
    ),
    (
        "INFR_MATH_BENCH_CPU_REPS",
        "test/dev knob: the ignored CPU math benchmark's timed reps per arm \
         (infr-core/tests/math_bench.rs).",
    ),
    (
        "INFR_ACC_MODEL",
        "int8 prefill accuracy measurement: the GGUF it scores (infr-llama/tests/int8_prefill_accuracy.rs).",
    ),
    (
        "INFR_ACC_LLAMA",
        "int8 prefill accuracy measurement: the llama.cpp logits dumps to score against, as `vulkan=<dump>,cpu=<dump>` (infr-llama/tests/int8_prefill_accuracy.rs).",
    ),
    (
        "INFR_AQ_MODELS",
        "CPU activation-quantization measurement: which cached models it scores (infr-llama/tests/cpu_act_quant.rs).",
    ),
    (
        "INFR_AQ_SCHEMES",
        "CPU activation-quantization measurement: the activation schemes it simulates (infr-llama/tests/cpu_act_quant.rs).",
    ),
    (
        "INFR_AQ_SIM32",
        "CPU activation-quantization measurement: the scheme that simulates weights production feeds 32-element activation blocks (infr-llama/tests/cpu_act_quant.rs).",
    ),
    (
        "INFR_AQ_UBATCH",
        "CPU activation-quantization measurement: the prefill chunk height (infr-llama/tests/cpu_act_quant.rs).",
    ),
    (
        "INFR_AQ_DETAIL",
        "CPU activation-quantization measurement: prints per-position KL lines (infr-llama/tests/cpu_act_quant.rs).",
    ),
    (
        "INFR_AQ_SEQ",
        "CPU activation-quantization measurement: which prompt, or `bench`, it scores (infr-llama/tests/cpu_act_quant.rs).",
    ),
    (
        "INFR_AQ_SEQS",
        "CPU activation-quantization measurement: which sequences it scores (infr-llama/tests/cpu_act_quant.rs).",
    ),
    (
        "INFR_AQ_ROWS",
        "CPU activation-quantization measurement: the row counts it scores (infr-llama/tests/cpu_act_quant.rs).",
    ),
    (
        "INFR_BLESS",
        "test/dev knob: makes the CPU golden tests print their hashes and text instead of asserting them (infr-llama/tests/cpu_backend/main.rs).",
    ),
    (
        "INFR_DSV4_GGUF_DIR",
        "test/dev knob: the directory the ignored DeepSeek-V4 test writes its oracle GGUFs into (infr-llama/tests/synthetic_deepseek4_llama_cpp.rs).",
    ),
    (
        "INFR_DSV4_MOE_BENCH",
        "test/dev knob: turns on the ignored DeepSeek-V4 CPU expert-layer bench (infr-llama/tests/dsv4_cpu_bench.rs).",
    ),
    (
        "INFR_L4_N",
        "test/dev knob: tokens the ignored Llama 4 Scout CPU test generates (infr-llama/tests/cpu_backend/llama4.rs).",
    ),
    (
        "INFR_L4_BOS",
        "test/dev knob: `0` drops the BOS token from the ignored Llama 4 Scout CPU test's prompt (infr-llama/tests/cpu_backend/llama4.rs).",
    ),
    (
        "INFR_L4_PROMPT",
        "test/dev knob: the prompt of the ignored Llama 4 Scout CPU test (infr-llama/tests/cpu_backend/llama4.rs).",
    ),
    (
        "INFR_LLAMA_DEBUG",
        "test/dev fixture: the llama-debug binary the llama.cpp fixture regenerators run; unset, they only compare (infr-llama/tests/synthetic_*.rs).",
    ),
    (
        "INFR_LLAMA_DUMP",
        "test/dev fixture: a llama.cpp logits dump the ignored oracle tests score against (infr-llama/tests/cpu_backend/llama_dump.rs, cpu_act_quant.rs).",
    ),
    (
        "INFR_LLAMA_DUMP_MODEL",
        "test/dev fixture: the GGUF `INFR_LLAMA_DUMP` was made from (infr-llama/tests/cpu_backend/llama_dump.rs, cpu_act_quant.rs).",
    ),
    (
        "INFR_LLAMA_DUMP_GEN",
        "test/dev knob: tokens the llama.cpp dump test generates greedily beyond the prompt (infr-llama/tests/cpu_backend/llama_dump.rs).",
    ),
    (
        "INFR_METAL_MOE_ROWS",
        "test/dev knob: the row count of the ignored Metal MoE layer wall probe (infr-metal/tests/moe_bw.rs).",
    ),
    (
        "INFR_METAL_MOE_REPS",
        "test/dev knob: the ignored Metal MoE layer wall probe's timed reps (infr-metal/tests/moe_bw.rs).",
    ),
    (
        "INFR_OP_HASH_BLESS",
        "test/dev knob: makes the CPU op-hash test print its hashes instead of asserting them (infr-cpu/tests/op_hashes.rs).",
    ),
    (
        "INFR_PRECISION_MODELS",
        "tolerance gate: the models `measure_precision` scores (infr-llama/tests/gpu_tolerance.rs).",
    ),
    (
        "INFR_TOL_MODELS",
        "tolerance gate: the models `measure_gpu_tolerance` scores (infr-llama/tests/gpu_tolerance.rs).",
    ),
    (
        "INFR_TOL_ONLY",
        "tolerance gate: restricts the measurement to the named configurations (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_PROMPTS",
        "tolerance gate: restricts the measurement to the listed prompts (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_SUBMIT",
        "tolerance gate: the submit splitter's cap for the measured run (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_UBATCH",
        "tolerance gate: the prefill chunk height of the measured run (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_HEAD",
        "tolerance gate: which prefill rows get the harness's head, `last` or `off` (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_REPLAY",
        "tolerance gate: `0` runs the Vulkan decode on the per-token static path instead of a replay (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_ROWS",
        "tolerance gate: prints per-row comparison lines (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_SPLIT",
        "tolerance gate: ends the prompt after this many tokens, keeping the reference's sequence (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_DEPTH",
        "tolerance gate: runs (`gate_deep`) and measures (`measure`) the deep case at this depth (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_DEEP_EMULATE",
        "tolerance gate: opts `gate_deep` into running the emulated CPU reference and S7/S9 shadow gate on deep cases (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_OWN_ROUTING",
        "tolerance gate: leaves the Vulkan run on its own MoE routers instead of the reference's (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_REFCACHE",
        "tolerance gate: the CPU-reference cache mode, `on`, `off`, `verify`, `refresh` or `clear` (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_UPDATE_OFFSETS",
        "tolerance offset report generator: writes `crates/infr-llama/src/tolerance/offsets.toml` when set to `1` (infr-llama/tests/tolerance_offsets.rs).",
    ),
    (
        "INFR_PROBE_ROWS",
        "test/dev knob: the ignored Vulkan dispatch-budget probe's rows in the heavy op (infr-vulkan/tests/dispatch_budget_probe.rs).",
    ),
    (
        "INFR_PROBE_PIECES",
        "test/dev knob: the ignored Vulkan dispatch-budget probe's dispatch count for those rows (infr-vulkan/tests/dispatch_budget_probe.rs).",
    ),
    (
        "INFR_PROBE_ITERS",
        "test/dev knob: the ignored Vulkan dispatch-budget probe's timed iterations (infr-vulkan/tests/dispatch_budget_probe.rs).",
    ),
    (
        "INFR_PROBE_CHAIN",
        "test/dev knob: the ignored Vulkan dispatch-budget probe's switch to chain its pieces with barriers (infr-vulkan/tests/dispatch_budget_probe.rs).",
    ),
    (
        "INFR_TUNING_SNAPSHOT_UPDATE",
        "test/dev knob: regenerates the checked-in tuning snapshots instead of asserting them (infr-vulkan/src/tuning/tests.rs).",
    ),
    (
        "INFR_REFCACHE_CODE_FINGERPRINT",
        "build-time, not a runtime knob: infr-llama/build.rs hashes the code the CPU reference runs and hands it to the tolerance reference cache's key through `option_env!` (infr-llama/src/tolerance/oracle.rs).",
    ),
    (
        "INFR_REFCACHE_CODE_CRATES",
        "build-time, not a runtime knob: the crates infr-llama/build.rs hashed into `INFR_REFCACHE_CODE_FINGERPRINT`, read with `env!` by the oracle's own test (infr-llama/src/tolerance/oracle/tests.rs).",
    ),
    (
        "INFR_LOGITS_TAIL_N",
        "test/dev knob: the vocabulary size of the ignored Vulkan logits-tail timing (infr-vulkan/tests/logits_tail.rs).",
    ),
    (
        "INFR_MATH_HARD_OUT",
        "test/dev knob: a file the ignored exhaustive math test appends its nearest-rounding-boundary inputs to (infr-core/tests/math.rs).",
    ),
    (
        "INFR_BW_SCAN_MIB",
        "test/dev knob: the source size in MiB of the ignored Vulkan bandwidth scan (infr-vulkan/tests/bw_scan.rs).",
    ),
    (
        "INFR_DIFFUSION_VISUAL",
        "CLI presentation only, NOT a Config field: it is `infr run --diffusion-visual`, \
         a plain clap flag whose `env =` fallback keeps the old spelling working. The literal that \
         remains in `cli/cli.rs` is that clap attribute, not a `std::env::var` read.",
    ),
];

/// `INFR_*` spellings that the derivation command's filter (module docs, above) drops and that
/// are NOT knobs at all.
///
/// - `INFR_*_TEST_*` — `#[cfg(test)]` fixtures that exist only to prove a wrapper reads its own
///   variable; they vanish with the wrapper.
/// - `INFR_TP` / `INFR_EP` — `label` strings passed to `parse_device_spec` for error messages, not
///   variables. The real keys are `INFR_TENSOR_PARALLEL` / `INFR_EXPERT_PARALLEL`.
/// - `INFR_CPU` / `INFR_METAL` — DEAD. Removed as backend selectors; the only references left are
///   `cli/backend_tests.rs`'s `legacy_metal_cpu_flags_are_no_longer_read` regression test and doc
///   comments.
///   Do not add them to `Config`; do not remove that test.
/// - `INFR_CPU_MATH_TIER` — DEAD, never released: `kernels.cpu.max_tier` (`INFR_CPU_MAX_TIER`)
///   replaced it. The only reference left is `config::tests::removed_math_tier_env_is_not_read`,
///   which holds it unread. Do not add it to `Config`.
/// - `INFR_NO_DP4A_KQ` — DEAD, never released: the Vulkan tuning parameter `gemm.dp4a_kq`
///   (`INFR_TUNE=gemm.dp4a_kq=false`) replaced it and `kernels.vulkan.dp4a_kq`. The only reference
///   left is `config::tests::removed_dp4a_kq_spellings_are_not_read`, which holds both unread. Do
///   not add either to `Config`.
/// - `INFR_NO_I8CM_KQ`, `INFR_KQ_FMA_GEMV`, `INFR_MMV_Q4K_META`, `INFR_GFX_QUEUE` — DEAD, never
///   released: aliases of the Vulkan tuning parameters `gemm_i8cm_kq.enabled`, `gemv.kq_fma`,
///   `mmv_mrow.q4k_packed_meta` and `queue.family`, removed with their `kernels.vulkan.*` keys
///   (`i8cm_kq`, `kq_fma_gemv`, `mmv_q4k_meta`, `gfx_queue`). The only reference left is
///   `config::tests::removed_unreleased_tuning_aliases_are_not_read`, which holds them unread. Do
///   not add them to `Config`.
/// - `INFR_MMV_MW_WARPS` — DEAD, removed after v0.3.0: the alias of the Vulkan tuning parameter
///   `mmv_mw.warps` (itself removed since), removed with `kernels.vulkan.mmv_mw_warps`. The only
///   reference left is `config::tests::removed_mmv_mw_warps_spellings_are_not_read`, which holds
///   both unread. Do not add either to `Config`.
/// - `INFR_MMV_MW` — DEAD, removed after v0.3.0: the switch of the int8 decode GEMV set, removed
///   with `kernels.vulkan.mmv_mw`; the Vulkan tuning parameter `mmv_mw.decode_int8@<format>`
///   replaced both (`INFR_TUNE=mmv_mw.decode_int8=false` for every format). The only reference
///   left is `config::tests::removed_mmv_mw_spellings_are_not_read`, which holds both unread. Do
///   not add either to `Config`.
/// - `INFR_SG`, `INFR_NO_GEMV_RM`, `INFR_GEMV_RM`, `INFR_GEMV_RM_MAXOUT`, `INFR_GEMV_RM_MINOUT`,
///   `INFR_NO_GEMV_SG`, `INFR_NO_GEMV_ID_SG`, `INFR_GEMV_SG_MINOUT`, `INFR_GEMV_SG_MAXOUT`,
///   `INFR_GEMV_SG_NR`, `INFR_NO_GEMV_REG`, `INFR_GEMV_VARIANT`, `INFR_MOE_SMALL_M`,
///   `INFR_CANVAS_CHUNK_N`, `INFR_FLASH_SPLITS`, `INFR_FLASH_BM`, `INFR_FLASH_MIN_ROWS`,
///   `INFR_PV_SPLITS` — DEAD, removed after v0.3.0: aliases of Vulkan tuning parameters, removed
///   with their config keys (`device.subgroup_pref`, the `[kernels.vulkan.gemv]` group,
///   `kernels.vulkan.moe_small_m`, `canvas_chunk_n`, `flash_splits`, `flash_bm32`,
///   `flash_min_rows`, `pv_splits`). The only reference left is
///   `config::tests::removed_shipped_tuning_aliases_are_not_read`, which holds them unread. Do not
///   add them to `Config`.
/// - `INFR_KV_Q8` — DEAD, removed after v0.3.0: a q8_0 fallback for each KV side `kv.type_k` /
///   `kv.type_v` left unnamed, removed with its config key `kv.force_q8`. The only reference
///   left is `config::tests::removed_kv_force_q8_spellings_are_not_read`, which holds both
///   unread. Do not add either to `Config`.
/// - `INFR_I8_COOPMAT`, `INFR_MMV_FUSE_QUANT` — DEAD, removed after v0.4.0: the opt-ins of the
///   int8 cooperative-matrix Q8_0 prefill GEMM and the fused-quantization int8 decode GEMV,
///   removed with `kernels.vulkan.i8_coopmat` and `kernels.vulkan.mmv_fuse_quant`; the Vulkan
///   tuning parameters `gemm.i8_coopmat_q8` and `mmv_mw.fuse_quant` replaced them. The only
///   reference left is `config::tests::removed_i8_coopmat_and_mmv_fuse_quant_spellings_are_not_read`,
///   which holds them unread. Do not add them to `Config`.
/// - `INFR_DN_CHUNK_SCAN`, `INFR_NO_DN_CHUNK`, `INFR_NO_DN_SPLIT` — DEAD, removed after v0.4.0:
///   the DeltaNet prefill kernel switches, removed with `kernels.vulkan.dn_chunk_scan`,
///   `dn_chunk` and `dn_split`; the Vulkan tuning parameter `deltanet.prefill_mode` replaced all
///   six. The only reference left is `config::tests::removed_dn_switch_spellings_are_not_read`,
///   which holds them unread. Do not add them to `Config`.
/// - `INFR_GEMM_WIDE_TILE`, `INFR_GEMM_DIRECT_A`, `INFR_NO_SMALL_BM`, `INFR_NO_BM16`,
///   `INFR_FLASH_STAGE`, `INFR_FLASH_DEQUANT`, `INFR_NO_FLASH_WARP`, `INFR_NO_QK_WARP`,
///   `INFR_NO_PV_WARP`, `INFR_NO_MLA_SG`, `INFR_KV_COOPMAT_BDA` — DEAD, shipped since v0.1.0 and
///   removed after v0.4.0: kernel switches kept beside the Vulkan tuning parameters that replaced
///   them (`gemm_warp.wide_tile`, `gemm_warp.direct_a`, `gemm_warp.bm32_max_m = 0`,
///   `gemm_warp.bm16_max_m = 0`, `attn_flash.stage`, `attn_flash.dequant`, `attn_flash.warp`,
///   `attn_nonfa.qk_warp`, `attn_nonfa.pv_warp`, `mla.sg_enabled`, `attn_flash.kv_bda`), removed
///   with their config keys (`kernels.vulkan.gemm_wide_tile`, `gemm_direct_a`, `small_bm`, `bm16`,
///   `flash_stage`, `flash_dequant`, `flash_warp`, `qk_warp`, `pv_warp`, `mla_sg`, and
///   `kv.coopmat_bda`). The only reference left is
///   `config::tests::removed_tuned_kernel_switch_spellings_are_not_read`, which holds them unread.
///   Do not add them to `Config`.
/// - `INFR_NO_ATTN_DECODE`, `INFR_NO_MROWS_ATTN`, `INFR_MROWS_ATTN` — DEAD, shipped since v0.1.0
///   and removed after v0.4.0. `INFR_NO_ATTN_DECODE` turned the decode-only split-K pass 1 off
///   and went with `kernels.vulkan.attn_decode`, replaced by the Vulkan tuning parameter
///   `attn_decode.enabled`; the asymmetric `INFR_NO_MROWS_ATTN` / `INFR_MROWS_ATTN` pair went with
///   `kernels.vulkan.mrows_attn`, replaced by `attn_mrows.mode`. The only reference left is
///   `config::tests::removed_attn_decode_and_mrows_spellings_are_not_read`, which holds them
///   unread. Do not add them to `Config`.
/// - `INFR_CM_8X8` — DEAD, shipped since v0.1.0 and removed after v0.4.0: the opt-in of the
///   8x8x16 f16 cooperative-matrix tile (Intel Arc XMX), removed with
///   `kernels.vulkan.coopmat_8x8`; the Vulkan tuning parameter `gemm.cm8` replaced it. The only
///   reference left is `config::tests::removed_coopmat_8x8_spellings_are_not_read`, which holds
///   both unread. Do not add either to `Config`.
/// - `INFR_NO_*`, `INFR_NOBARRIER`, `INFR_METAL_NODELTA`, `INFR_METAL_NOMOE`, `INFR_FULLBARRIER`,
///   `INFR_L4_NOBOS`, `INFR_TOL_NO_REPLAY`, `INFR_SEAM_NO_REPLAY`, `INFR_TUNE_NO_ROWS` — DEAD,
///   removed after v0.9.1: the switches' negative spellings, replaced by positive ones. Held
///   unread by `config::tests::removed_negative_switch_spellings_are_not_read`. Do not add
///   them to `Config`.
/// - `INFR_VRAM_LIMIT`, `INFR_MAX_TOKENS_CAP`, `INFR_CPU_SPIN`, `INFR_CPU_PREFILL_SPAN`,
///   `INFR_WDDM_PROBE_HOLD_S`, `INFR_WDDM_PROBE_WAIT_S` — DEAD, removed after v0.9.1: The names
///   that lacked a unit or did not say they were ceilings. Held unread by
///   `config::tests::removed_unit_and_ceiling_spellings_are_not_read`. Do not add them to `Config`.
/// - `INFR_PIPELINE_HOST`, `INFR_TP_HOST`, `INFR_EP_HOST`
///   — DEAD, removed after v0.9.1: The transport variables that named the host path their value
///   turned on. Held unread by `config::tests::removed_host_transport_spellings_are_not_read`. Do
///   not add them to `Config`.
pub const NOT_KNOBS: &[&str] = &[
    "INFR_TP",
    "INFR_EP",
    "INFR_CPU",
    "INFR_METAL",
    "INFR_CPU_MATH_TIER",
    "INFR_NO_DP4A_KQ",
    "INFR_NO_I8CM_KQ",
    "INFR_KQ_FMA_GEMV",
    "INFR_MMV_Q4K_META",
    "INFR_GFX_QUEUE",
    "INFR_MMV_MW_WARPS",
    "INFR_MMV_MW",
    "INFR_SG",
    "INFR_NO_GEMV_RM",
    "INFR_GEMV_RM",
    "INFR_GEMV_RM_MAXOUT",
    "INFR_GEMV_RM_MINOUT",
    "INFR_NO_GEMV_SG",
    "INFR_NO_GEMV_ID_SG",
    "INFR_GEMV_SG_MINOUT",
    "INFR_GEMV_SG_MAXOUT",
    "INFR_GEMV_SG_NR",
    "INFR_NO_GEMV_REG",
    "INFR_GEMV_VARIANT",
    "INFR_MOE_SMALL_M",
    "INFR_CANVAS_CHUNK_N",
    "INFR_FLASH_SPLITS",
    "INFR_FLASH_BM",
    "INFR_FLASH_MIN_ROWS",
    "INFR_PV_SPLITS",
    "INFR_KV_Q8",
    "INFR_I8_COOPMAT",
    "INFR_MMV_FUSE_QUANT",
    "INFR_DN_CHUNK_SCAN",
    "INFR_NO_DN_CHUNK",
    "INFR_NO_DN_SPLIT",
    "INFR_GEMM_WIDE_TILE",
    "INFR_GEMM_DIRECT_A",
    "INFR_NO_SMALL_BM",
    "INFR_NO_BM16",
    "INFR_FLASH_STAGE",
    "INFR_FLASH_DEQUANT",
    "INFR_NO_FLASH_WARP",
    "INFR_NO_QK_WARP",
    "INFR_NO_PV_WARP",
    "INFR_NO_MLA_SG",
    "INFR_KV_COOPMAT_BDA",
    "INFR_NO_ATTN_DECODE",
    "INFR_NO_MROWS_ATTN",
    "INFR_MROWS_ATTN",
    "INFR_CM_8X8",
    "INFR_NO_COOPMAT",
    "INFR_NO_F16",
    "INFR_NO_GEMM_WARP",
    "INFR_NO_MMQ_FALLBACK",
    "INFR_NO_MMV",
    "INFR_NO_MMV_M4",
    "INFR_NO_MMV_O4",
    "INFR_NO_MROW",
    "INFR_NO_MROW16",
    "INFR_NO_F32_MROW",
    "INFR_NO_F32_V4",
    "INFR_NO_NC_FA",
    "INFR_NO_PUSH_DESC",
    "INFR_NO_PIPELINE_CACHE",
    "INFR_NO_GPU_POS",
    "INFR_NO_FUSE_ADD",
    "INFR_NO_KV_RING",
    "INFR_NO_QKV_FUSE",
    "INFR_NO_GATED_RMSNORM",
    "INFR_NO_MTP_CKPT",
    "INFR_NO_MTP_REPRIME",
    "INFR_NO_MTP_DRAFT_CHAIN",
    "INFR_NO_GPU_DRAFT_PROB",
    "INFR_NO_GPU_MTP_ACCEPT",
    "INFR_NO_GPU_ARGMAX",
    "INFR_NO_GPU_SAMPLE",
    "INFR_NO_GPU_EMBED",
    "INFR_NO_THINK",
    "INFR_NO_VRAM_GUARD",
    "INFR_NO_MOE_SM_POOL",
    "INFR_METAL_NO_F16_NATIVE",
    "INFR_METAL_NO_F32_NATIVE",
    "INFR_METAL_NO_BF16_NATIVE",
    "INFR_METAL_NO_F16_CMM",
    "INFR_METAL_NO_BF16_CMM",
    "INFR_METAL_NO_F32_CMM",
    "INFR_METAL_NO_F16_RT",
    "INFR_METAL_NO_BF16_RT",
    "INFR_METAL_NO_F32_RT",
    "INFR_METAL_NO_KQUANT_NATIVE",
    "INFR_METAL_NO_Q5K_RT",
    "INFR_METAL_NO_RMSNORM_VEC4",
    "INFR_METAL_NO_CONV1D_PAR",
    "INFR_METAL_NO_DN_GATE_PREP",
    "INFR_METAL_NO_DN_NORM_PREP",
    "INFR_NO_I8DOT",
    "INFR_NO_ATTN_HD",
    "INFR_METAL_NODELTA",
    "INFR_METAL_NOMOE",
    "INFR_CPU_NO_SPINPOOL",
    "INFR_TUNE_NO_ROWS",
    "INFR_SEAM_NO_REPLAY",
    "INFR_NOBARRIER",
    "INFR_TOL_NO_REPLAY",
    "INFR_L4_NOBOS",
    "INFR_FULLBARRIER",
    "INFR_VRAM_LIMIT",
    "INFR_MAX_TOKENS_CAP",
    "INFR_CPU_SPIN",
    "INFR_CPU_PREFILL_SPAN",
    "INFR_WDDM_PROBE_HOLD_S",
    "INFR_WDDM_PROBE_WAIT_S",
    "INFR_PIPELINE_HOST",
    "INFR_TP_HOST",
    "INFR_EP_HOST",
];
