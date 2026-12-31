//! The context a session gets: chunking by backend class, caps and the KV allocation.
use super::harness::{
    Q35_FIRST, Q35_VOCAB, gemma3_gguf, lfm3_gguf, llama_gguf, open_synthetic, qwen35_gguf,
};
use super::{Config, EngineConfig, Gguf, SeamKv};
use crate::seam::TokenEmbd;
use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};

/// The CPU backend reporting another device class, counting its executes.
struct ClassedCpu {
    cpu: infr_cpu::CpuBackend,
    integrated: bool,
    executes: std::sync::atomic::AtomicUsize,
}

impl infr_core::backend::Backend for ClassedCpu {
    fn name(&self) -> &str {
        self.cpu.name()
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        infr_core::backend::Capabilities {
            integrated: self.integrated,
            compute_units: 2,
            ..self.cpu.capabilities()
        }
    }
    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        None
    }
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.cpu.alloc(bytes, usage)
    }
    fn alloc_uninit(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.cpu.alloc_uninit(bytes, usage)
    }
    fn upload(
        &self,
        dst: &dyn infr_core::backend::Buffer,
        src: &[u8],
    ) -> infr_core::error::Result<()> {
        self.cpu.upload(dst, src)
    }
    fn download(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &mut [u8],
    ) -> infr_core::error::Result<()> {
        self.cpu.download(src, dst)
    }
    fn copy_buffer(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &dyn infr_core::backend::Buffer,
        bytes: usize,
    ) -> infr_core::error::Result<()> {
        self.cpu.copy_buffer(src, dst, bytes)
    }
    fn compile(
        &self,
        graph: &infr_core::graph::Graph,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Plan>> {
        self.cpu.compile(graph)
    }
    fn execute(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> infr_core::error::Result<()> {
        self.executes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.cpu.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::error::Result<()> {
        self.cpu.sync()
    }
}

/// The multi-device one-shot sizes its prefill chunk from the backend it runs on, not from the
/// class of whichever device the process opened first: a backend reporting an integrated
/// device prefills a prompt longer than the integrated chunk in more steps than one reporting
/// a discrete device, on the same model and prompt.
#[cfg(vulkan_backend)]
#[test]
fn multi_device_oneshot_chunks_by_the_backends_class() {
    let (g, cfg) = open_synthetic("llama-chunk-class", &llama_gguf("llama", None));
    let rows = infr_core::integrated_ubatch_rows(2);
    let prompt: Vec<u32> = (0..rows as u32 + 8)
        .map(|i| (i * 5 + 3) % Q35_VOCAB as u32)
        .collect();
    let executes = |integrated: bool| {
        let be = ClassedCpu {
            cpu: infr_cpu::CpuBackend::new(),
            integrated,
            executes: 0.into(),
        };
        let embd = std::sync::OnceLock::new();
        crate::seam::run_dense_oneshot(
            &be,
            &crate::seam::cpu_upload_bind(&be.cpu),
            &g,
            &cfg,
            &EngineConfig::default(),
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &prompt,
            1,
            |_| {},
        )
        .expect("synthetic one-shot");
        be.executes.into_inner()
    };
    let (discrete, igpu) = (executes(false), executes(true));
    assert_eq!(
        igpu,
        discrete + 1,
        "a {}-token prompt takes one more prefill step at the integrated chunk ({rows} rows)",
        prompt.len()
    );
}

/// A one-shot of `prompt` on a [`ClassedCpu`] of the given class through the single-device
/// runner, in the scope `enter_backend_scope` gives it when `scoped`; returns how many
/// executes it took.
fn classed_oneshot_executes(
    g: &Gguf,
    cfg: &Config,
    prompt: &[u32],
    integrated: bool,
    scoped: bool,
) -> usize {
    let be = ClassedCpu {
        cpu: infr_cpu::CpuBackend::new(),
        integrated,
        executes: 0.into(),
    };
    let _scope = scoped.then(|| crate::seam::enter_backend_scope(&be));
    let embd = std::sync::OnceLock::new();
    super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.cpu),
        g,
        cfg,
        &EngineConfig::default(),
        TokenEmbd::new(&embd, g, cfg),
        None,
        prompt,
        1,
        |_| {},
        &mut None,
        prompt.len() + 2,
        super::ForwardJob::default(),
    )
    .expect("synthetic one-shot");
    be.executes.into_inner()
}

/// Two backends of different classes in one process each prefill at their own default chunk,
/// in either order: each one-shot runs in a scope made for its own backend
/// (`enter_backend_scope`), not at one taken from whichever device the process opened first.
#[test]
fn single_device_oneshot_chunks_by_the_backends_class() {
    let (g, cfg) = open_synthetic("llama-chunk-class-1dev", &llama_gguf("llama", None));
    let rows = infr_core::integrated_ubatch_rows(2);
    let prompt: Vec<u32> = (0..rows as u32 + 8)
        .map(|i| (i * 5 + 3) % Q35_VOCAB as u32)
        .collect();
    let run = |integrated| classed_oneshot_executes(&g, &cfg, &prompt, integrated, true);
    let igpu_first = run(true);
    let discrete = run(false);
    let igpu_again = run(true);
    assert_eq!(
        (igpu_first, igpu_again),
        (discrete + 1, discrete + 1),
        "a {}-token prompt takes one more prefill step at the integrated chunk ({rows} rows), \
         whichever class ran first",
        prompt.len()
    );
}

/// The runner's check holds an integrated backend to pins made for its class: run on the
/// process fallback (no scope, the CPU's class) it fails in a debug build instead of
/// prefilling at the discrete chunk, which on a real integrated GPU can trip the watchdog.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "made for another backend class")]
fn an_integrated_backend_outside_its_scope_is_caught() {
    let (g, cfg) = open_synthetic("llama-chunk-unscoped", &llama_gguf("llama", None));
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    classed_oneshot_executes(&g, &cfg, &prompt, true, false);
}

/// A context larger than `Config::faithful_ctx_limit` — even one the caller pinned — gets a KV
/// cache of only the faithful length, so no position past it can be computed.
#[test]
fn llama4_context_is_capped_at_the_faithful_limit() {
    let (g, cfg) = open_synthetic("llama4-ctx-cap", &llama_gguf("llama4", None));
    let limit = cfg.faithful_ctx_limit().expect("chunked llama4 is capped");
    let be = infr_cpu::CpuBackend::new();
    let embd = std::sync::OnceLock::new();
    let mut slot = None;
    super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &EngineConfig::default(),
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[1, 2, 3],
        1,
        |_| {},
        &mut slot,
        limit + 1000,
        super::ForwardJob::default(),
    )
    .expect("llama4 synthetic generation");
    assert_eq!(slot.expect("slot initialized").max_ctx, limit);
}

/// A synthetic llama4 whose file claims a context far past the faithful cap, with a byte-level
/// vocabulary so `SeamModel::load_with` can build its tokenizer.
fn llama4_session_model() -> (TempGguf, crate::SeamModel) {
    let mut m = llama_gguf("llama4", None);
    for (k, v) in &mut m.meta {
        if k == "llama4.context_length" {
            *v = Meta::U32(1 << 20);
        }
    }
    m.meta.extend([
        ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr((0..Q35_VOCAB).map(|i| format!("t{i}")).collect()),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
    ]);
    let tmp = TempGguf::write("llama4-session-ctx", &m);
    let model = crate::SeamModel::load_with(
        tmp.path(),
        None,
        std::sync::Arc::new(EngineConfig::default()),
    )
    .expect("synthetic llama4 load");
    (tmp, model)
}

/// Every way a session's context is asked for resolves through `SeamModel::session_ctx`, so
/// an explicit, a default (the file's trained context) and a huge fraction-of-VRAM request all
/// land on the cap; `n_ctx_train` itself stays the file's value.
#[test]
fn llama4_session_ctx_resolves_to_the_cap() {
    let (_tmp, model) = llama4_session_model();
    let limit = model
        .config()
        .faithful_ctx_limit()
        .expect("chunked llama4 is capped");
    assert_eq!(model.config().n_ctx_train, 1 << 20);
    assert_eq!(model.session_ctx(1_000_000), limit, "explicit");
    assert_eq!(
        model.session_ctx(model.config().n_ctx_train),
        limit,
        "default"
    );
    assert_eq!(
        model.session_ctx(limit - 1),
        limit - 1,
        "below the cap: untouched"
    );
}

/// The Vulkan session constructors themselves — explicit (`--ctx`), default and fraction
/// (`INFR_CTX=N%`) — hand back the capped window, and `--ctx 1000000` on this tiny model is
/// neither refused nor pushed to a q8 cache (it is judged at the cap).
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn llama4_vulkan_sessions_open_at_the_cap() {
    if infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()).is_none() {
        return;
    }
    let (_tmp, model) = llama4_session_model();
    let limit = model.config().faithful_ctx_limit().expect("capped");
    let explicit = model
        .vulkan_session(1_000_000)
        .expect("explicit ctx session");
    assert_eq!(explicit.max_ctx, limit, "explicit");
    drop(explicit);
    let default = model.vulkan_session_default().expect("default ctx session");
    assert_eq!(default.max_ctx, limit, "default");
    drop(default);
    let frac = model
        .vulkan_session_frac(0.5)
        .expect("fraction ctx session");
    assert_eq!(frac.max_ctx, limit, "fraction");
}

/// At the cap, a reply that would cross it is trimmed to the room left — the same budget a
/// session's `reply_budget` applies — instead of failing as a context overflow, while a
/// prompt that by itself fills the window still overflows.
#[test]
fn a_reply_at_the_context_cap_is_trimmed() {
    let (g, mut cfg) = open_synthetic("llama-cap-trim", &llama_gguf("llama", None));
    // A small cap stands in for llama4's, so the trim is reachable on a short prompt.
    let cap = 24;
    cfg.ctx_limit = Some(cap);
    let be = infr_cpu::CpuBackend::new();
    let embd = std::sync::OnceLock::new();
    let run = |prompt: &[u32], max_new: usize| {
        let mut n = 0usize;
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &EngineConfig::default(),
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            prompt,
            max_new,
            |_| n += 1,
            &mut None,
            prompt.len() + max_new + 1,
            super::ForwardJob::default(),
        )
        .map(|_| n)
    };
    let prompt: Vec<u32> = (0..10u32).map(|i| i % 4).collect();
    let max_new = 3 * cap;
    let n = run(&prompt, max_new).expect("a reply past the cap is trimmed, not refused");
    assert!(n > 0, "the trimmed reply still generates");
    assert!(
        prompt.len() + n < cap,
        "{n} tokens after a {}-token prompt overran the {cap}-token window",
        prompt.len()
    );
    let long: Vec<u32> = (0..cap as u32).map(|i| i % 4).collect();
    let err = run(&long, 1).expect_err("a prompt that fills the window must overflow");
    assert!(
        err.downcast_ref::<crate::ContextOverflow>().is_some(),
        "{err}"
    );
}

/// Delegates to the CPU backend under the backend name `name`, summing the bytes of every
/// `KvCache` allocation it is asked for.
struct CountKv<'a> {
    cpu: &'a infr_cpu::CpuBackend,
    name: &'a str,
    kv_bytes: std::sync::atomic::AtomicUsize,
}

impl CountKv<'_> {
    fn count(&self, bytes: usize, usage: infr_core::backend::BufferUsage) {
        if usage == infr_core::backend::BufferUsage::KvCache {
            self.kv_bytes
                .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl infr_core::backend::Backend for CountKv<'_> {
    fn name(&self) -> &str {
        self.name
    }
    fn deltanet_strided(&self) -> bool {
        self.cpu.deltanet_strided()
    }

    fn attn_strided(&self) -> bool {
        self.cpu.attn_strided()
    }

    fn rope_kv_bias(&self) -> bool {
        self.cpu.rope_kv_bias()
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        self.cpu.capabilities()
    }
    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        None
    }
    fn kv_row_align(&self) -> infr_core::KvRowAlign {
        self.cpu.kv_row_align()
    }
    fn kv_alloc_cost(&self) -> infr_core::backend::KvAllocCost {
        self.cpu.kv_alloc_cost()
    }
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.count(bytes, usage);
        self.cpu.alloc(bytes, usage)
    }
    fn alloc_uninit(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.count(bytes, usage);
        self.cpu.alloc_uninit(bytes, usage)
    }
    fn upload(
        &self,
        dst: &dyn infr_core::backend::Buffer,
        src: &[u8],
    ) -> infr_core::error::Result<()> {
        self.cpu.upload(dst, src)
    }
    fn download(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &mut [u8],
    ) -> infr_core::error::Result<()> {
        self.cpu.download(src, dst)
    }
    fn compile(
        &self,
        graph: &infr_core::graph::Graph,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Plan>> {
        self.cpu.compile(graph)
    }
    fn execute(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> infr_core::error::Result<()> {
        self.cpu.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::error::Result<()> {
        self.cpu.sync()
    }
    fn host_streams(
        &self,
        weights: &mut dyn Iterator<Item = &dyn infr_core::backend::Buffer>,
    ) -> bool {
        self.cpu.host_streams(weights)
    }
}

/// Runs each synthetic model once on the CPU behind a [`CountKv`] and hands `check` the
/// counting backend, the real CPU backend, the slot the run left and the model's config. Covers
/// a model with recurrent and attention layers (qwen35), a short convolution beside a window
/// layer (LFM3), a plain attention model and a sliding-window cache ringed below its context
/// (gemma3).
fn for_each_counted_cpu_run(
    mut check: impl FnMut(&str, &CountKv<'_>, &infr_cpu::CpuBackend, &mut SeamKv, &Config),
) {
    let ringed = {
        let mut ec = EngineConfig::default();
        ec.device.ubatch = Some(8);
        ec
    };
    let cases: [(&str, SyntheticModel, EngineConfig, usize); 4] = [
        ("qwen35", qwen35_gguf(true), EngineConfig::default(), 32),
        ("lfm3", lfm3_gguf(), EngineConfig::default(), 32),
        (
            "llama",
            llama_gguf("llama", None),
            EngineConfig::default(),
            64,
        ),
        ("gemma3", gemma3_gguf(), ringed, 256),
    ];
    for (name, model, ec, ctx) in cases {
        let (g, cfg) = open_synthetic(&format!("kv-count-{name}"), &model);
        let cpu = infr_cpu::CpuBackend::new();
        let be = CountKv {
            cpu: &cpu,
            name: infr_core::backend::Backend::name(&cpu),
            kv_bytes: 0.into(),
        };
        let embd = std::sync::OnceLock::new();
        let mut slot = None;
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&cpu),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &Q35_FIRST,
            1,
            |_| {},
            &mut slot,
            ctx,
            super::ForwardJob::default(),
        )
        .expect("synthetic generation");
        let kv = slot.as_mut().expect("slot initialized");
        assert_eq!(kv.max_ctx, ctx, "{name}: the slot holds the asked context");
        // Only gemma3's chunk is short enough for its ring to hold fewer rows than the context.
        assert_eq!(
            kv.window_ring_rows(&be, &cfg)
                .is_some_and(|rows| rows < ctx),
            name == "gemma3",
            "{name}: a ring shorter than the context"
        );
        assert_eq!(
            cfg.has_recurrent_state(),
            matches!(name, "qwen35" | "lfm3"),
            "{name}: recurrent layers"
        );
        check(name, &be, &cpu, kv, &cfg);
    }
}

/// The bytes a slot's KV estimate prices, at the slot's own context, ring, chunk and formats,
/// rounded as `cpu` (the real CPU backend, not the wrapper) rounds.
fn slot_estimate(kv: &SeamKv, cfg: &Config, cpu: &infr_cpu::CpuBackend) -> usize {
    crate::seam::kv_bytes_estimate_fmt(
        cfg,
        kv.max_ctx,
        kv.kv_ring,
        kv.ubatch,
        crate::seam::KvAlign::of(cpu),
        kv.k_fmt,
        kv.v_fmt,
    ) as usize
}

/// A CPU run's cold init asks its backend for exactly the KV estimate less the recurrent-state
/// snapshot, which a CPU decode never takes. The CPU backend rounds its cache neither way,
/// which is what lets `cpu_committed_bytes` price it with no backend at hand.
#[test]
fn cpu_kv_alloc_is_the_estimate_without_the_snapshot() {
    assert_eq!(
        crate::seam::KvAlign::of(&infr_cpu::CpuBackend::new()),
        crate::seam::KvAlign::NONE,
        "the CPU backend pads no row and rounds no buffer"
    );
    for_each_counted_cpu_run(|name, be, cpu, kv, cfg| {
        let snapshot: usize = (0..cfg.n_layer)
            .filter_map(|l| cfg.recurrent_state_elems(l))
            .map(|(k, v)| (k + v) * 4)
            .sum();
        assert_eq!(
            be.kv_bytes.load(std::sync::atomic::Ordering::Relaxed) + snapshot,
            slot_estimate(kv, cfg, cpu),
            "{name}: the cold init's KV bytes and the snapshot against the estimate"
        );
    });
}

/// A run allocates the KV pair the placement estimates price for its backend: the runner
/// resolves the pair for its own backend's name, as `kv_fit_fmts` (Vulkan) and the CPU arena's
/// `kv_ladder_fmts` on `cpu` do. A CPU run under the name `vulkan` stands in for a Vulkan
/// session. With no KV format set the pair is f16 on both names (the precision is never
/// lowered on its own); a user-set q8_0 is taken on both. Checked on the formats the slot
/// holds and on the bytes the run asked for.
#[test]
fn runner_allocates_the_kv_pair_the_fit_prices() {
    use infr_core::backend::Backend as _;
    use infr_core::tensor::DType;
    let (g, cfg) = open_synthetic("kv-fmt-runner", &llama_gguf("llama", None));
    let unset = EngineConfig::default();
    let mut user_q8 = EngineConfig::default();
    user_q8.kv.type_k = Some(DType::Q8_0);
    user_q8.kv.type_k_specified = true;
    user_q8.kv.type_v = Some(DType::Q8_0);
    user_q8.kv.type_v_specified = true;
    let ctx = 64;
    let cpu = infr_cpu::CpuBackend::new();
    for (name, user, want) in [
        ("vulkan", false, DType::F16),
        ("vulkan", true, DType::Q8_0),
        ("cpu", false, DType::F16),
        ("cpu", true, DType::Q8_0),
    ] {
        let ec = if user { &user_q8 } else { &unset };
        let _scope = crate::seam::PlacementScope::enter(std::sync::Arc::new(
            crate::seam::PlacementPins::for_caps(&cpu.capabilities()),
        ));
        let priced = if name == "vulkan" {
            crate::seam::kv_fit_fmts(&cfg, ec)
        } else {
            crate::seam::kv_ladder_fmts(&cfg, ec, "cpu")
        };
        assert_eq!(
            priced,
            (want, want),
            "{name} user_q8={user}: the priced pair"
        );
        let be = CountKv {
            cpu: &cpu,
            name,
            kv_bytes: 0.into(),
        };
        let embd = std::sync::OnceLock::new();
        let mut slot = None;
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&cpu),
            &g,
            &cfg,
            ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &Q35_FIRST,
            1,
            |_| {},
            &mut slot,
            ctx,
            super::ForwardJob::default(),
        )
        .expect("synthetic generation");
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(
            (kv.k_fmt, kv.v_fmt),
            priced,
            "{name} user_q8={user}: the pair the runner allocated"
        );
        assert_eq!(
            be.kv_bytes.load(std::sync::atomic::Ordering::Relaxed) as u64,
            crate::seam::kv_bytes_estimate_fmt(
                &cfg,
                kv.max_ctx,
                kv.kv_ring,
                kv.ubatch,
                crate::seam::KvAlign::NONE,
                priced.0,
                priced.1,
            ),
            "{name} user_q8={user}: the bytes the runner allocated against the priced pair"
        );
    }
}

/// The buffers a slot adds later are the ones the estimate already counts: its recurrent-state
/// snapshot (taken here by hand, as MTP rollback and the decode loop's prefill boundary do)
/// brings the slot's KV bytes to the estimate, and a fork of the slot, snapshot included,
/// allocates the estimate again.
#[test]
fn kv_snapshot_and_fork_allocate_what_the_estimate_counts() {
    use std::sync::atomic::Ordering::Relaxed;
    for_each_counted_cpu_run(|name, be, cpu, kv, cfg| {
        let estimate = slot_estimate(kv, cfg, cpu);
        let live = be.kv_bytes.load(Relaxed);
        assert!(live > 0, "{name}: the run allocated no KV cache");
        kv.mtp_snapshot_delta(be, cfg).expect("snapshot");
        assert_eq!(
            be.kv_bytes.load(Relaxed) > live,
            cfg.has_recurrent_state(),
            "{name}: the snapshot's own allocation"
        );
        assert_eq!(
            be.kv_bytes.load(Relaxed),
            estimate,
            "{name}: the slot's KV bytes, snapshot included, against the estimate"
        );
        let mut fork = kv.fork(be, cfg).expect("fork");
        fork.mtp_snapshot_delta(be, cfg).expect("fork snapshot");
        assert_eq!(
            be.kv_bytes.load(Relaxed),
            2 * estimate,
            "{name}: a forked slot allocates the estimate again"
        );
    });
}

/// Cold-init `reclamp_ctx_to_live_room` shrinking `want_ctx` must trim `max_new` to the
/// reclamped window instead of raising a spurious `ContextOverflow` when the prompt fits, while
/// still returning `ContextOverflow` when the prompt itself exceeds the reclamped window.
#[test]
fn cold_init_reclamp_trims_reply_instead_of_spurious_context_overflow() {
    use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
    use infr_core::graph::Graph;
    use infr_core::tensor::DType;
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};

    struct RoomCpuBackend {
        inner: infr_cpu::CpuBackend,
        room: u64,
    }
    impl Backend for RoomCpuBackend {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn eb_sample_stats(&self) -> bool {
            self.inner.eb_sample_stats()
        }
        fn capabilities(&self) -> Capabilities {
            self.inner.capabilities()
        }
        fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
            Some(self)
        }
        fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
            self.inner.alloc(bytes, usage)
        }
        fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
            self.inner.upload(dst, src)
        }
        fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
            self.inner.download(src, dst)
        }
        fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
            self.inner.compile(graph)
        }
        fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
            self.inner.execute(plan, bindings)
        }
        fn sync(&self) -> infr_core::Result<()> {
            self.inner.sync()
        }
    }
    impl infr_core::backend::DeviceMemory for RoomCpuBackend {
        fn alloc_room(&self) -> u64 {
            self.room
        }
        fn reclaimable(&self) -> u64 {
            0
        }
        fn release_reclaimable(&self) {}
        fn live_budget(&self) -> bool {
            false
        }
        fn post_kv_reserve(&self) -> u64 {
            crate::seam::POST_KV_DEVICE_RESERVE
        }
        fn activation_peak(&self) -> u64 {
            0
        }
        fn kv_spill_armed(&self) -> bool {
            false
        }
        fn set_kv_spill_reserve(&self, _bytes: u64) {}
        fn moe_paged_layers(&self) -> Vec<infr_core::backend::PagedMoeLayer> {
            Vec::new()
        }
        fn promote_paged_moe_layer(
            &self,
            _layer: usize,
            _buf_ids: &[usize],
        ) -> infr_core::Result<()> {
            Ok(())
        }
    }

    // Build a synthetic llama model with `context_length = 4096`.
    const NE: usize = 64;
    const NFF: usize = 128;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 32;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let model = SyntheticModel {
        meta: vec![
            (
                "general.architecture".to_string(),
                Meta::Str("llama".to_string()),
            ),
            u("block_count", 1),
            u("context_length", 4096),
            u("embedding_length", NE),
            u("feed_forward_length", NFF),
            u("attention.head_count", N_HEAD),
            u("attention.head_count_kv", N_KV),
            u("rope.dimension_count", HD),
            (k("rope.freq_base"), Meta::F32(1.0e4)),
            (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        ],
        tensors: vec![
            TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(1.0)),
            TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
            TensorSpec::new("blk.0.attn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("blk.0.ffn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new(
                "blk.0.attn_q.weight",
                vec![NE, N_HEAD * HD],
                Fill::Rand(0.3),
            ),
            TensorSpec::new("blk.0.attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new(
                "blk.0.attn_output.weight",
                vec![N_HEAD * HD, NE],
                Fill::Rand(0.3),
            ),
            TensorSpec::new("blk.0.ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.ffn_up.weight", vec![NE, NFF], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.ffn_down.weight", vec![NFF, NE], Fill::Rand(0.3)),
        ],
    };
    let (g, cfg) = open_synthetic("cold-init-reclamp-trim", &model);
    let mut ec = EngineConfig::default();
    ec.device.ubatch = Some(64);
    let cpu = infr_cpu::CpuBackend::new();
    let align = crate::seam::KvAlign::of(&cpu);

    // Binary-search a live `room` that makes `kv_fit_ctx_in_budget` land between
    // `MIN_SESSION_CTX` (1024) and `want_ctx` (4096).
    let want_ctx = 4096usize;
    let target_ctx = 1536usize;
    let mut lo = 0u64;
    let mut hi = 512 * 1024 * 1024u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let fit =
            crate::seam::kv_fit_ctx_in_budget(&cfg, &ec, mid, &[64], align, DType::F16, DType::F16)
                .unwrap_or(0);
        if fit < target_ctx {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let room = crate::seam::POST_KV_DEVICE_RESERVE + lo;
    let be = RoomCpuBackend { inner: cpu, room };
    let live =
        crate::seam::reclamp_ctx_to_live_room(&be, &cfg, &ec, want_ctx, DType::F16, DType::F16)
            .expect("reclamp succeeds");
    assert!(
        live.ctx >= crate::seam::MIN_SESSION_CTX && live.ctx < want_ctx,
        "expected reclamped ctx in [MIN_SESSION_CTX, want_ctx), got {}",
        live.ctx
    );

    // 1. Prompt fits inside `live.ctx`, while `max_new` exceeds `live.ctx` (the pre-clamp
    //    caller computed `budget` against `want_ctx = 4096`). Cold init must trim `max_new`
    //    to `live.ctx` instead of throwing a spurious `ContextOverflow`.
    let embd = std::sync::OnceLock::new();
    let mut state = None;
    // Use a prompt of length `live.ctx - 3` so the trimmed reply is at most 2 tokens (fast on
    // CPU!).
    let prompt: Vec<u32> = (0..(live.ctx - 3)).map(|i| (i % 16) as u32).collect();
    let pre_clamp_budget = crate::seam::model::reply_budget(500, want_ctx, prompt.len());
    assert!(
        prompt.len() + pre_clamp_budget + 1 > live.ctx,
        "pre-clamp budget must exceed live.ctx to exercise the bug"
    );
    let (ids, _stats) = super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.inner),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &prompt,
        pre_clamp_budget,
        |_| {},
        &mut state,
        want_ctx,
        super::ForwardJob::default(),
    )
    .expect("cold-init reclamp must trim max_new, not raise spurious ContextOverflow");
    let kv = state.as_ref().expect("slot initialized");
    assert_eq!(kv.max_ctx(), live.ctx);
    assert!(
        ids.len() <= crate::seam::model::reply_budget(pre_clamp_budget, live.ctx, prompt.len()),
        "generated {} tokens past trimmed budget",
        ids.len()
    );

    // 2. Prompt that itself exceeds `live.ctx` still returns `ContextOverflow` AND leaves
    //    `state` initialized at `live.ctx` so callers can refresh `session.max_ctx`.
    let mut state2 = None;
    let too_long: Vec<u32> = (0..live.ctx).map(|i| (i % 16) as u32).collect();
    let err = super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.inner),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &too_long,
        10,
        |_| {},
        &mut state2,
        want_ctx,
        super::ForwardJob::default(),
    )
    .expect_err("prompt filling live.ctx must still overflow");
    assert!(
        err.downcast_ref::<crate::ContextOverflow>().is_some(),
        "{err:#}"
    );
    assert_eq!(
        state2.as_ref().expect("cold init stored SeamKv").max_ctx(),
        live.ctx
    );
}

/// Any `max_new` past the window is an overflow, the largest included: the check of the room
/// does not add it to the prompt.
#[test]
fn the_largest_reply_budget_is_an_overflow() {
    let (_g, cfg) = open_synthetic("llama-largest-reply", &llama_gguf("llama", None));
    let err = super::reply_room(&cfg, &[1, 2, 3], usize::MAX, 64, false, false)
        .expect_err("a reply that cannot fit");
    assert!(err.is::<crate::ContextOverflow>(), "{err}");
}

/// A one-shot's reply, by a session's rule: the budget left in the context, `ctx_full` when the
/// context and not the caller ended it, and a prompt that fills the context refused.
#[test]
fn a_one_shot_budgets_a_reply_as_a_session_does() {
    const TRAINED: usize = 24;
    let (g, mut cfg) = open_synthetic("llama-one-shot-rule", &llama_gguf("llama", None));
    cfg.n_ctx_train = TRAINED;
    let prompt_of = |n: usize| (0..n as u32).map(|i| i % 4).collect::<Vec<u32>>();
    // `ctx` is `--ctx`, `limit` the model's faithful one; `Ok` holds the reply's length and
    // `ctx_full`, `Err` the context the overflow names.
    type Want = Result<(usize, bool), usize>;
    // A name, `ctx`, `limit`, the prompt's length, `max_new` and what comes of them.
    type Case = (&'static str, Option<u64>, Option<usize>, usize, usize, Want);
    let cases: [Case; 14] = [
        ("fits", None, None, 10, 5, Ok((5, false))),
        ("fills exactly", None, None, 10, 13, Ok((13, false))),
        ("one over", None, None, 10, 14, Ok((13, true))),
        ("no reply asked", None, None, 10, 0, Ok((0, false))),
        (
            "the largest ask",
            None,
            None,
            10,
            usize::MAX,
            Ok((13, true)),
        ),
        ("--ctx below", Some(16), None, 10, 100, Ok((5, true))),
        ("--ctx above, fits", Some(40), None, 10, 20, Ok((20, false))),
        ("--ctx above, cut", Some(40), None, 10, 100, Ok((29, true))),
        (
            "prompt one short",
            None,
            None,
            TRAINED - 1,
            5,
            Ok((0, true)),
        ),
        ("prompt at", None, None, TRAINED, 5, Err(TRAINED)),
        ("prompt past", None, None, TRAINED + 6, 5, Err(TRAINED)),
        ("prompt past --ctx", Some(8), None, 10, 5, Err(8)),
        ("faithful limit", Some(40), Some(20), 10, 100, Ok((9, true))),
        ("prompt at the limit", None, Some(20), 20, 100, Err(20)),
    ];
    for (name, ctx, limit, prompt_len, max_new, want) in cases {
        let mut cfg = cfg.clone();
        cfg.ctx_limit = limit;
        let mut ec = EngineConfig::default();
        ec.device.ctx = ctx.map(infr_core::SizeSpec::Bytes);
        let mut res = crate::seam::CpuResident::open(infr_cpu::CpuBackend::new(), &ec, &g, &cfg)
            .expect("open");
        let embd = std::sync::OnceLock::new();
        let got = crate::seam::generate_dense_cpu(
            &mut res,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &prompt_of(prompt_len),
            max_new,
            None,
            |_| {},
        );
        match (got, want) {
            (Ok((out, stats)), Ok(want)) => {
                assert_eq!((out.len(), stats.ctx_full), want, "{name}");
            }
            (Err(err), Err(max_ctx)) => assert_eq!(
                err.downcast_ref::<crate::ContextOverflow>(),
                Some(&crate::ContextOverflow {
                    prompt: prompt_len,
                    r#gen: 0,
                    max_ctx,
                }),
                "{name}: {err}"
            ),
            (got, want) => panic!("{name}: got {got:?}, want {want:?}"),
        }
    }
}
