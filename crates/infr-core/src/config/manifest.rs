//! The checked-in `INFR_*` key table: env name → config path → grammar.
//!
//! This is the authority on which `INFR_*` variables exist. It is checked against the literals
//! in the tree, which this command lists:
//!
//! ```bash
//! grep -rhoE '"INFR_[A-Z_0-9]*"' crates/*/src crates/*/tests crates/*/build.rs crates/*/build | tr -d '"' | sort -u \
//!   | grep -vE '_TEST_|^INFR_(CPU|METAL)$'
//! ```
//!
//! What reads the table:
//! - `config::tests::env_layer_reads_every_key` — sets each [`KEYS`] entry through the injected
//!   reader and asserts the layer noticed, so a knob cannot be dropped silently.
//! - `config::tests::manifest_matches_the_tree` — a new `INFR_*` literal in a crate's sources,
//!   tests or build script with no entry here fails the tests, and so does a [`NOT_MIGRATED`] or
//!   [`NOT_KNOBS`] entry that none of them spells.
//! - `ConfigLayer::env` — warns about a set `INFR_*` variable that neither [`KEYS`] nor
//!   [`NOT_MIGRATED`] names.

/// How an env VALUE maps onto its config field. This is the per-KEY grammar; the per-TYPE
/// spelling used by the TOML file and `--set` lives in [`super::ConfigValue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grammar {
    /// A boolean, in the words of `budget::parse_switch`.
    Switch,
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
}

/// What a BAD value does in the ENVIRONMENT layer.
///
/// Every value-carrying grammar (booleans, numbers, sizes, MiB counts, device lists, and the typed
/// `INFR_TUNE` / `INFR_CPU_MAX_TIER` / `INFR_MAX_VRAM`) errors out of `ConfigLayer::env()`, so a
/// typo in a limit cannot silently leave the default in place. What stays `Ignored` has no bad
/// value to reject or deliberately reads leniently (a
/// free string, a path, a KV dtype name). The FILE layer is strict for everyone: a value that does
/// not parse into a known key's type is a hard error there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BadValue {
    /// A value that does not parse is not an error. The layer reports the setting as not
    /// specified, except for the KV dtype names: a junk one still counts as specified
    /// (`kv.type_k_specified`, `kv.type_v_specified`) and clears the dtype a lower layer set.
    Ignored,
    /// Errors out of `ConfigLayer::env()`.
    Error,
}

/// Config paths that hold credentials and must have their values redacted from run records and
/// command-line logs. Every entry must exist in `Config::all_paths()`, verified by a test.
pub const SECRET_KEYS: &[&str] = &["serve.api_keys"];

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
}

macro_rules! knobs {
    ($($env:literal => $path:literal, $g:ident, $bv:ident, $sample:literal;)*) => {
        /// Every `INFR_*` knob that is configuration. See [`NOT_MIGRATED`] for the rest.
        pub const KEYS: &[KnobKey] = &[$(
            KnobKey {
                env: $env,
                path: $path,
                grammar: Grammar::$g,
                bad_value: BadValue::$bv,
                sample: $sample,
            }
        ),*];
    };
}

// Row layout: `env => path, grammar, bad_value, sample;`.
// The `sample` column (4th field after `=>`) is `KnobKey::sample` — a valid parseable input for
// env-layer tests (`env_layer_reads_every_key`), NOT the knob's default value (defaults live in
// `Config::default()` and `docs/config.md`).
knobs! {
    // ── device ───────────────────────────────────────────────────────────────
    "INFR_DEV"                 => "device.dev",                 Text, Ignored, "vulkan0";
    "INFR_CTX"                 => "device.ctx",                 Size, Error,   "32k";
    "INFR_UBATCH"              => "device.ubatch",              Int,  Error,   "512";
    "INFR_UBATCH_PARALLEL"     => "device.ubatch_parallel",     Int,  Error,   "128";
    "INFR_GPU_WAIT_TIMEOUT_MS" => "device.gpu_wait_timeout_ms", Int,  Error,   "30000";

    // ── sampling ─────────────────────────────────────────────────────────────
    "INFR_TEMP"              => "sampling.temp",              Float,  Error, "0.6";
    "INFR_TOP_K"             => "sampling.top_k",             Int,    Error, "40";
    "INFR_TOP_P"             => "sampling.top_p",             Float,  Error, "0.9";
    "INFR_MIN_P"             => "sampling.min_p",             Float,  Error, "0.05";
    "INFR_REPEAT_PENALTY"    => "sampling.repeat_penalty",    Float,  Error, "1.1";
    "INFR_REPEAT_LAST_N"     => "sampling.repeat_last_n",     Int,    Error, "32";
    "INFR_FREQUENCY_PENALTY" => "sampling.frequency_penalty", Float,  Error, "0.5";
    "INFR_PRESENCE_PENALTY"  => "sampling.presence_penalty",  Float,  Error, "0.5";
    "INFR_SEED"              => "sampling.seed",              Int,    Error, "42";
    "INFR_MAX_NEW"           => "sampling.max_new",           Int,    Error, "256";
    "INFR_IGNORE_EOS"        => "sampling.ignore_eos",        Switch, Error, "1";
    "INFR_THINK"             => "sampling.think",             Switch, Error, "1";

    // ── kv ───────────────────────────────────────────────────────────────────
    "INFR_KV_TYPE_K"               => "kv.type_k",               Dtype,  Ignored, "q8_0";
    "INFR_KV_TYPE_V"               => "kv.type_v",               Dtype,  Ignored, "q8_0";
    "INFR_KV_SLOTS"                => "kv.slots",                Int,    Error,   "8";
    "INFR_KV_RING"                 => "kv.ring",                 Switch, Error,   "1";
    "INFR_KV_OVERFLOW"             => "kv.overflow",             Switch, Error,   "1";
    "INFR_KV_OVERFLOW_VRAM_MIB"    => "kv.overflow_vram_mib",    Mib,    Error,   "512";
    "INFR_KV_OVERFLOW_RESERVE_MIB" => "kv.overflow_reserve_mib", Mib,    Error,   "128";

    // ── paging ───────────────────────────────────────────────────────────────
    "INFR_CACHE"       => "paging.cache",       Size,   Error,   "8g";
    "INFR_PAGER_RING"  => "paging.ring",        Size,   Error,   "1g";
    "INFR_PAGER_STATS" => "paging.stats",       Switch, Error,   "1";
    "INFR_PAGER_TRACE" => "paging.trace",       Path,   Ignored, "/tmp/p.trace";
    "INFR_DRAM_CACHE"  => "paging.dram",        Size,   Error,   "8g";
    "INFR_DRAM_BYPASS" => "paging.dram_bypass", Switch, Error,   "1";
    "INFR_LAYER_MAJOR" => "paging.layer_major", Switch, Error,   "1";

    // ── kernels.vulkan — coopmat / capability masking ────────────────────────
    "INFR_COOPMAT"      => "kernels.vulkan.coopmat",      Switch, Error, "1";
    "INFR_F8_PREPACK"   => "kernels.vulkan.f8_prepack",   Switch, Error, "1";
    "INFR_I8_ROW_SCALE" => "kernels.vulkan.i8_row_scale", Switch, Error, "1";
    "INFR_F16"          => "kernels.vulkan.f16",          Switch, Error, "1";
    "INFR_I8_DOT"       => "kernels.vulkan.i8_dot",       Switch, Error, "1";
    "INFR_FORCE_WAVE64"   => "kernels.vulkan.force_wave64",   Switch, Error, "1";
    "INFR_SUBGROUP_WIDTH" => "kernels.vulkan.subgroup_width", Int,    Error, "32";

    // ── kernels.vulkan — GEMV tiers ──────────────────────────────────────────
    "INFR_MMV"          => "kernels.vulkan.mmv",          Switch, Error, "1";
    "INFR_MROW"         => "kernels.vulkan.mrow",         Switch, Error, "1";

    // ── kernels.vulkan — DeltaNet + misc ─────────────────────────────────────
    "INFR_DELTA_STRIDED"   => "kernels.vulkan.delta_strided",       Switch, Error, "1";
    "INFR_PUSH_DESC"       => "kernels.vulkan.push_desc",           Switch, Error, "1";
    "INFR_PIPELINE_CACHE"  => "kernels.vulkan.pipeline_cache_disk", Switch, Error, "1";
    "INFR_VRAM_GUARD"      => "kernels.vulkan.vram_guard",          Switch, Error, "1";
    "INFR_MAX_VRAM"        => "kernels.vulkan.max_vram",            Size,   Error, "4g";
    "INFR_MOE_SM_POOL"     => "kernels.vulkan.moe_sm_pool",         Switch, Error, "1";
    "INFR_SEAM_REPLAY"     => "kernels.vulkan.replay",              Switch, Error, "1";
    "INFR_GPU_POS"         => "kernels.vulkan.gpu_pos",             Switch, Error, "1";
    "INFR_FUSE_ADD"        => "kernels.vulkan.fuse_add",            Switch, Error, "1";
    "INFR_FUSE_SOFTCAP"    => "kernels.vulkan.fuse_softcap",        Switch, Error, "1";

    // ── kernels.vulkan — BDA chunk caps ──────────────────────────────────────
    "INFR_BDA_CHUNK_ELEMS" => "kernels.vulkan.bda_chunk_elems", Int, Error, "1024";
    "INFR_BDA_CHUNK_BYTES" => "kernels.vulkan.bda_chunk_bytes", Int, Error, "4096";

    // ── kernels.vulkan.tuning / tune ─────────────────────────────────────────
    // The per-device tuning table's user layer (`infr-vulkan`'s `tuning` module). `INFR_TUNE` is
    // a typed user value, so a malformed one is refused loudly.
    "INFR_TUNE"         => "kernels.vulkan.tune",           Text,   Error,   "gemv_sg.rows=4";
    "INFR_TUNE_FILE"    => "kernels.vulkan.tuning.file",    Path,   Ignored, "/tmp/tune.toml";
    "INFR_TUNE_ROWS"    => "kernels.vulkan.tuning.rows",    Switch, Error,   "1";
    "INFR_TUNE_DISABLE" => "kernels.vulkan.tuning.disable", Text,   Ignored, "amd-proprietary-split-k";

    // ── kernels.metal ────────────────────────────────────────────────────────
    "INFR_METAL_F16_NATIVE"    => "kernels.metal.f16_native",    Switch, Error, "1";
    "INFR_METAL_F32_NATIVE"    => "kernels.metal.f32_native",    Switch, Error, "1";
    "INFR_METAL_BF16_NATIVE"   => "kernels.metal.bf16_native",   Switch, Error, "1";
    "INFR_METAL_F16_CMM"       => "kernels.metal.f16_cmm",       Switch, Error, "1";
    "INFR_METAL_BF16_CMM"      => "kernels.metal.bf16_cmm",      Switch, Error, "1";
    "INFR_METAL_F32_CMM"       => "kernels.metal.f32_cmm",       Switch, Error, "1";
    "INFR_METAL_F16_RT"        => "kernels.metal.f16_rt",        Switch, Error, "1";
    "INFR_METAL_BF16_RT"       => "kernels.metal.bf16_rt",       Switch, Error, "1";
    "INFR_METAL_F32_RT"        => "kernels.metal.f32_rt",        Switch, Error, "1";
    "INFR_METAL_KQUANT_NATIVE" => "kernels.metal.kquant_native", Switch, Error, "1";
    "INFR_METAL_Q5K_RT"        => "kernels.metal.q5k_rt",        Switch, Error, "1";
    "INFR_METAL_SMM"           => "kernels.metal.smm",           Switch, Error, "1";
    "INFR_METAL_RMSNORM_VEC4"  => "kernels.metal.rmsnorm_vec4",  Switch, Error, "1";
    "INFR_METAL_CONV1D_PAR"    => "kernels.metal.conv1d_par",    Switch, Error, "1";
    "INFR_METAL_DN_GATE_PREP"  => "kernels.metal.dn_gate_prep",  Switch, Error, "1";
    "INFR_METAL_DN_NORM_PREP"  => "kernels.metal.dn_norm_prep",  Switch, Error, "1";
    "INFR_METAL_LMHEAD_MRV"    => "kernels.metal.lmhead_mrv",    Switch, Error, "1";
    "INFR_METAL_DELTANET"      => "kernels.metal.deltanet",      Switch, Error, "1";
    "INFR_METAL_MOE"           => "kernels.metal.moe",           Switch, Error, "1";

    // ── kernels.cpu ──────────────────────────────────────────────────────────
    "INFR_CPU_MAX_SPINS"           => "kernels.cpu.max_spins",           Int,    Error, "4096";
    "INFR_CPU_SPINPOOL"            => "kernels.cpu.spinpool",            Switch, Error, "1";
    "INFR_CPU_FUSE"                => "kernels.cpu.fuse",                Switch, Error, "1";
    "INFR_CPU_REPACK_MIB"          => "kernels.cpu.repack_mib",          Int,    Error, "1024";
    "INFR_CPU_PREFILL_ROWS"        => "kernels.cpu.prefill_rows",        Int,    Error, "64";
    "INFR_CPU_PREFILL_TOKENS"      => "kernels.cpu.prefill_tokens",      Int,    Error, "32";
    "INFR_CPU_PREFILL_SPAN_TOKENS" => "kernels.cpu.prefill_span_tokens", Int,    Error, "512";
    "INFR_CPU_MAX_TIER"            => "kernels.cpu.max_tier",            Text,   Error, "scalar";

    // ── kernels — graph shape, `infr-llama` ──────────────────────────────────
    "INFR_QKV_FUSE"      => "kernels.qkv_fuse",      Switch, Error, "1";
    "INFR_GATED_RMSNORM" => "kernels.gated_rmsnorm", Switch, Error, "1";
    "INFR_EXP_SPARSE_SC" => "kernels.exp_sparse_sc", Switch, Error, "0";
    "INFR_EXP_DEVICE_STEP_LOOP" => "kernels.exp_device_step_loop", Switch, Error, "0";

    // ── spec ─────────────────────────────────────────────────────────────────
    "INFR_MTP"             => "spec.mtp",             Switch, Error,   "1";
    "INFR_MTP_CKPT"        => "spec.mtp_ckpt",        Switch, Error,   "1";
    "INFR_MTP_REPRIME"     => "spec.mtp_reprime",     Switch, Error,   "1";
    "INFR_MTP_DRAFT_CHAIN" => "spec.mtp_draft_chain", Switch, Error,   "1";
    "INFR_SPEC_DRAFT"      => "spec.draft",           Path,   Ignored, "/tmp/d.gguf";
    "INFR_SPEC_K"          => "spec.k",               Int,    Error,   "4";
    "INFR_SPEC_NGRAM"      => "spec.ngram",           Switch, Error,   "1";
    "INFR_SPEC_NGRAM_MIN"  => "spec.ngram_min",       Int,    Error,   "3";
    "INFR_SPEC_NGRAM_MAX"  => "spec.ngram_max",       Int,    Error,   "5";
    "INFR_SPEC_DEBUG"      => "spec.debug",           Switch, Error,   "1";
    "INFR_DECODE_CHAIN"    => "spec.decode_chain",    Int,    Error,   "4";
    "INFR_GPU_DRAFT_PROB"  => "spec.gpu_draft_prob",  Switch, Error,   "1";
    "INFR_GPU_MTP_ACCEPT"  => "spec.gpu_mtp_accept",  Switch, Error,   "1";
    "INFR_GPU_ARGMAX"      => "spec.gpu_argmax",      Switch, Error,   "1";
    "INFR_GPU_SAMPLE"      => "spec.gpu_sample",      Switch, Error,   "1";
    "INFR_GPU_EMBED"       => "spec.gpu_embed",       Switch, Error,   "1";

    // ── multi ────────────────────────────────────────────────────────────────
    "INFR_PIPELINE"              => "multi.pipeline",              DeviceList, Error, "0,1";
    "INFR_TENSOR_PARALLEL"       => "multi.tensor_parallel",       DeviceList, Error, "0,1";
    "INFR_EXPERT_PARALLEL"       => "multi.expert_parallel",       DeviceList, Error, "0";
    "INFR_MULTI_EP_SPLIT"        => "multi.expert_parallel_split", Text,       Error, "auto";
    "INFR_PIPELINE_P2P"          => "multi.pipeline_p2p",          Switch,     Error, "1";
    "INFR_TP_P2P"                => "multi.tp_p2p",                Switch,     Error, "1";
    "INFR_EP_P2P"                => "multi.ep_p2p",                Switch,     Error, "1";
    "INFR_MULTI_ALLREDUCE_DTYPE" => "multi.allreduce_dtype",       Text,       Error, "f16";

    // ── prof ─────────────────────────────────────────────────────────────────
    // One `INFR_PROF_*` prefix, and each name says what it does.
    "INFR_PROF_OPS"               => "prof.ops",               Switch, Error,   "1";
    "INFR_PROF_OP_SHAPES"         => "prof.op_shapes",         Switch, Error,   "1";
    "INFR_PROF_STAGES"            => "prof.stages",            Switch, Error,   "1";
    "INFR_PROF_VRAM"              => "prof.vram",              Switch, Error,   "1";
    "INFR_PROF_DIFFUSION_TRACE"   => "prof.diffusion_trace",   Switch, Error,   "1";
    "INFR_PROF_OUT"               => "prof.out",               Path,   Ignored, "/tmp/p.json";
    "INFR_PROF_METAL_DEVICE_TIME" => "prof.metal_device_time", Text,   Ignored, "counters";
    "INFR_PROF_METAL_DEBUG"       => "prof.metal_debug",       Switch, Error,   "1";

    // ── debug ────────────────────────────────────────────────────────────────
    "INFR_DEBUG_BDA_CHUNK"     => "debug.bda_chunk",       Switch, Error,   "1";
    "INFR_DEBUG_COOPMAT"       => "debug.coopmat",         Switch, Error,   "1";
    "INFR_DEBUG_WIDE_DISPATCH" => "debug.wide_dispatch",   Switch, Error,   "1";
    "INFR_DEBUG_CHAT"          => "debug.chat",            Switch, Error,   "1";
    "INFR_MOE_COUNTS_DEBUG"    => "debug.moe_counts",      Switch, Error,   "1";
    "INFR_MOE_COUNTS_DUMP"     => "debug.moe_counts_dump", Switch, Error,   "1";
    "INFR_POISON_UNINIT"       => "debug.poison_uninit",   Switch, Error,   "1";
    "INFR_BARRIER"             => "debug.barrier",         Switch, Error,   "1";
    "INFR_FULL_BARRIER"        => "debug.full_barrier",    Switch, Error,   "1";
    "INFR_CPU_OP_HASH"         => "debug.cpu_op_hash",     Path,   Ignored, "/tmp/h.txt";

    // ── serve ────────────────────────────────────────────────────────────────
    // A comma-separated list, as `INFR_SERVE_ALLOWED_HOSTS` below; an empty value means no auth.
    "INFR_API_KEYS"                   => "serve.api_keys",             Text,   Ignored, "hunter2,swordfish";
    "INFR_SERVE_PREFIX_CACHE_PER_KEY" => "serve.prefix_cache_per_key", Switch, Error,   "1";
    "INFR_SERVE_MAX_REPLY_TOKENS"     => "serve.max_reply_tokens",     Int,    Error,   "4096";
    // `0`/unset = no deadline, so the env layer does NOT refuse `0` the way
    // `INFR_SERVE_MAX_REPLY_TOKENS` does — see `ServeCfg::request_timeout_secs`.
    "INFR_REQUEST_TIMEOUT_SECS" => "serve.request_timeout_secs", Int, Error, "300";
    // `0` means "do not exit when idle". Not `INFR_SERVE_IDLE_SECS`: that name reads as the SSE
    // keep-alive, which is `INFR_SERVE_SSE_KEEPALIVE_SECS`.
    "INFR_SERVE_IDLE_EXIT_SECS" => "serve.idle_exit_secs", Int, Error, "600";
    // Same "`0` is a VALUE, not a bad one" grammar as the deadline above: `0` disables the periodic
    // throughput line, so the env layer must not refuse it.
    "INFR_SERVE_STATS_SECS" => "serve.stats_interval_secs", Int, Error, "10";
    // `*` disables the Host check; an empty value leaves the default policy, as `--set` does.
    // See `ServeCfg::allowed_hosts`.
    "INFR_SERVE_ALLOWED_HOSTS" => "serve.allowed_hosts", Text, Ignored, "llm.example.com";
    // `0` turns the keep-alive off, so the env layer keeps it.
    "INFR_SERVE_SSE_KEEPALIVE_SECS" => "serve.sse_keepalive_secs", Int, Error, "30";
    "INFR_SERVE_MAX_BODY_BYTES"     => "serve.max_body_bytes",     Int, Error, "8388608";

    // ── hub ──────────────────────────────────────────────────────────────────
    // Same "`0` is a VALUE" grammar as the `serve` knobs above: `0` means "one connection",
    // so the env layer must not refuse it.
    "INFR_PULL_JOBS" => "hub.pull_jobs", Int, Error, "4";

    // ── rope ─────────────────────────────────────────────────────────────────
    // Run-time YaRN. A bad value is refused: a typo would otherwise load the file's own rope.
    "INFR_ROPE_SCALING"       => "rope.scaling",       Text,  Error, "yarn";
    "INFR_ROPE_SCALE"         => "rope.scale",         Float, Error, "4";
    "INFR_ROPE_YARN_ORIG_CTX" => "rope.yarn_orig_ctx", Int,   Error, "8192";

    // ── chat ─────────────────────────────────────────────────────────────────
    "INFR_CHAT_TEMPLATE_FILE" => "chat.template_file", Path, Ignored, "chat.jinja";
}

/// `INFR_*` keys that exist in `crates/*/src`, `crates/*/tests` (or a build script) and
/// are deliberately not configuration. Listed here so the drift test can tell "excluded on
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
        "test/dev fixture: points at a llama.cpp binary on disk (compare/diffusion.rs).",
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
         unset (infr-gguf/src/exl3/exl3_tests.rs).",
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
        "tolerance gate: the models `measure_gpu_tolerance` and `measure_metal_tolerance` score (infr-llama/tests/gpu_tolerance.rs, infr-llama/tests/support/metal.rs).",
    ),
    (
        "INFR_TOL_ONLY",
        "tolerance gate: restricts the measurement to the named configurations (infr-llama/tests/support/measure.rs).",
    ),
    (
        "INFR_TOL_PROMPTS",
        "tolerance gate: restricts the measurement to the listed prompts (infr-llama/tests/support/measure.rs).",
    ),
    (
        "INFR_TOL_SUBMIT",
        "tolerance gate: the submit splitter's cap for the measured run (infr-llama/tests/support/measure.rs).",
    ),
    (
        "INFR_TOL_UBATCH",
        "tolerance gate: the prefill chunk height of the measured run (infr-llama/tests/support/measure.rs).",
    ),
    (
        "INFR_TOL_HEAD",
        "tolerance gate: which prefill rows get the harness's head, `last` or `off` (infr-llama/tests/support/measure.rs).",
    ),
    (
        "INFR_TOL_REPLAY",
        "tolerance gate: `0` runs the Vulkan decode on the per-token static path instead of a replay (infr-llama/tests/support/measure.rs).",
    ),
    (
        "INFR_TOL_ROWS",
        "tolerance gate: prints per-row comparison lines (infr-llama/tests/support/measure.rs).",
    ),
    (
        "INFR_TOL_SPLIT",
        "tolerance gate: ends the prompt after this many tokens, keeping the reference's sequence (infr-llama/tests/support/measure.rs).",
    ),
    (
        "INFR_TOL_DEPTH",
        "tolerance gate: runs (`gate_deep`) and measures (`measure`) the deep case at this depth (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_DEEP_EMULATE",
        "tolerance gate: opts `gate_deep` into running the emulated CPU reference and its shadow gate on deep cases (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_OWN_ROUTING",
        "tolerance gate: leaves the Vulkan run on its own MoE routers instead of the reference's (infr-llama/tests/support/measure.rs).",
    ),
    (
        "INFR_TOL_REFCACHE",
        "tolerance gate: the CPU-reference cache mode, `on`, `off`, `verify`, `refresh` or `clear` (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_RESIDENT",
        "tolerance gate: model residency mode across runs, `off`, `on` or `verify` (infr-llama/tests/support/forced.rs).",
    ),
    (
        "INFR_TOL_STEP",
        "tolerance gate: the step of a gate split in three, `prepare`, `run` or `score`, unset for one step; read by the test harness before any configuration exists (infr-llama/tests/support/step.rs).",
    ),
    (
        "INFR_TOL_RUN",
        "tolerance gate: the name of the saved run a step of a split gate belongs to (infr-llama/tests/support/step.rs).",
    ),
    (
        "INFR_UPDATE_OFFSETS",
        "tolerance offset report generator: writes `crates/infr-llama/src/tolerance/offsets.toml` when set to `1` (infr-llama/tests/tolerance_offsets.rs).",
    ),
    (
        "INFR_MEASURE",
        "test/dev knob: makes the ignored tests take their timings, read by `infr-testkit`'s `measure_requested` (infr-testkit/src/measure.rs).",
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
    (
        "INFR_LAUNCH_BIN",
        "CLI-only, NOT a Config field: the `infr launch --bin` flag's clap `env =` fallback \
         names the harness binary `infr launch` runs (infr-cli/src/cli.rs).",
    ),
    (
        "INFR_API_KEY",
        "exported child-harness env, NOT a Config field: `infr launch` passes the resolved API \
         key to child harnesses (`pi`, `omp`, `crush`, `vibe`) in \
         `infr-cli/src/cmd/launch/harnesses.rs`.",
    ),
    (
        "INFR_BASE_URL",
        "exported child-harness env, NOT a Config field: `infr launch` exports the local server \
         base URL to `exec` child processes in `infr-cli/src/cmd/launch/harnesses.rs`.",
    ),
    (
        "INFR_MODEL",
        "exported child-harness env, NOT a Config field: `infr launch` exports the served model \
         id to `exec` child processes in `infr-cli/src/cmd/launch/harnesses.rs`.",
    ),
];

/// `INFR_*` spellings the tree may name that are NOT knobs at all. A name containing `_TEST_`
/// is a test fixture, which the tree scan skips, so it is not listed.
///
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
/// - `INFR_NC_FA` — DEAD, shipped since v0.1.0 and removed after v0.9.1: enabled the
///   non-coopmat flash attention tier (`attn_nc_fa`), removed with `kernels.vulkan.nc_fa`; the
///   Vulkan tuning parameter `attn_nc_fa.enabled` replaced it. The only reference left is
///   `config::tests::removed_nc_fa_spellings_are_not_read`, which holds both unread. Do not add
///   either to `Config`.
/// - `INFR_MMV_O4`, `INFR_MMV_M4`, `INFR_MROW16`, `INFR_MMV_DECODE` — DEAD, shipped since v0.1.0
///   and removed after v0.9.1: `INFR_MMV_O4` (`kernels.vulkan.mmv_o4`) was superseded by
///   `mmv_mrow.o4_max_in_f` and `mmv_mrow.o4_all_widths`; `INFR_MMV_M4` (`kernels.vulkan.mmv_m4`)
///   moved to `mmv_mrow.m4`; `INFR_MROW16` (`kernels.vulkan.mrow16`) moved to `mmv_mrow.m16`; and
///   `INFR_MMV_DECODE` (`kernels.vulkan.mmv_decode`, default off) folded into
///   `mmv_decode.enabled` (now default `false`). Held unread by
///   `config::tests::removed_mmv_mrow_and_o4_spellings_are_not_read`. Do not add any of them to
///   `Config`.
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
/// - `INFR_KV_OVERFLOW_VRAM_MB`, `INFR_KV_OVERFLOW_RESERVE_MB`, `INFR_ACT_RECYCLE_MB`,
///   `INFR_CPU_REPACK_MB` — DEAD, removed after v0.9.1: The settings that held MiB under an `_mb`
///   name. Held unread by `config::tests::removed_mb_spellings_are_not_read`. Do not add them to
///   `Config`.
/// - `INFR_ATTN_HD_SPEC`, `INFR_KV_INLINE` — DEAD, shipped since v0.1.0 and removed after
///   v0.9.1: `INFR_ATTN_HD_SPEC` (`kernels.vulkan.attn_hd_spec`) moved to `attn_split.hd_spec`
///   and `INFR_KV_INLINE` (`kv.inline_decode`) moved to the Vulkan tuning parameter
///   `kv.inline_decode`. Held unread by
///   `config::tests::removed_attn_hd_spec_and_kv_inline_spellings_are_not_read`. Do not add either
///   to `Config`.
/// - `INFR_SUBMIT_DISPATCHES` — DEAD, shipped since v0.1.0 and removed after v0.9.1:
///   `device.submit_dispatches` folded into the Vulkan tuning parameter
///   `submit.initial_dispatches` (where an explicit `0` is the kill switch). Held unread by
///   `config::tests::removed_submit_dispatches_spellings_are_not_read`. Do not add either to
///   `Config`.
/// - `INFR_GEMM_WARP`, `INFR_MMQ_FALLBACK`, `INFR_F32_MROW`, `INFR_F32_V4` — DEAD, shipped since
///   v0.1.0 (`INFR_F32_V4` since v0.4.0) and removed after v0.9.1: `kernels.vulkan.gemm_warp` moved
///   to `gemm_warp.enabled`, `kernels.vulkan.mmq_fallback` moved to `gemm.mmq_fallback`,
///   `kernels.vulkan.f32_mrow` moved to `gemv_f32.mrow`, and `kernels.vulkan.f32_v4` moved to
///   `gemv_f32.v4`. Held unread by
///   `config::tests::removed_gemm_warp_mmq_fallback_and_f32_gemv_spellings_are_not_read`. Do not add
///   any of them to `Config`.
pub const NOT_KNOBS: &[&str] = &[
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
    "INFR_NC_FA",
    "INFR_MMV_O4",
    "INFR_MMV_M4",
    "INFR_MROW16",
    "INFR_MMV_DECODE",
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
    "INFR_KV_OVERFLOW_VRAM_MB",
    "INFR_KV_OVERFLOW_RESERVE_MB",
    "INFR_ACT_RECYCLE_MB",
    "INFR_CPU_REPACK_MB",
    "INFR_ATTN_HD_SPEC",
    "INFR_KV_INLINE",
    "INFR_SUBMIT_DISPATCHES",
    "INFR_GEMM_WARP",
    "INFR_MMQ_FALLBACK",
    "INFR_F32_MROW",
    "INFR_F32_V4",
];
