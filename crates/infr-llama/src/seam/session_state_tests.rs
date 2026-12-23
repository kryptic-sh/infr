use crate::seam::{kv_fmt_bytes, kv_side_bytes};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::graph::{AttnMask, Graph, Op};
use infr_core::tensor::{DType, TensorDesc};

const N_HEAD: usize = 2;
const N_KV: usize = 2;
const HEAD_DIM: usize = 64;
/// One cache row: `N_KV * HEAD_DIM`, a whole 128-element turbo block.
const ROW: usize = N_KV * HEAD_DIM;
/// Rows the cache is sized for, and the shared prefix seeded out of it.
const CAP_ROWS: usize = 8;
const PREFIX: usize = 3;

/// Every KV cache format a session can run with.
const KV_FORMATS: [DType; 12] = [
    DType::F32,
    DType::F16,
    DType::Bf16,
    DType::Q8_0,
    DType::Q4_0,
    DType::Q4_1,
    DType::Q5_0,
    DType::Q5_1,
    DType::Iq4Nl,
    DType::Turbo2,
    DType::Turbo3,
    DType::Turbo4,
];

fn values(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 7 + salt * 13) % 23) as f32 - 11.0) * 0.1 * (1.0 + salt as f32))
        .collect()
}

fn cache(be: &dyn Backend, fmt: DType) -> Box<dyn Buffer> {
    be.alloc(kv_side_bytes(fmt, CAP_ROWS * ROW), BufferUsage::KvCache)
        .expect("alloc KV side")
}

/// Write `rows` rows of `src` into `cache` from row 0 with the backend's own `WriteKv`.
fn write_rows(be: &dyn Backend, fmt: DType, cache: &dyn Buffer, src: &[f32], rows: usize) {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows * ROW], DType::F32));
    let c = g.input(TensorDesc::new(vec![CAP_ROWS * ROW], fmt));
    g.push(Op::WriteKv {
        src: x,
        cache: c,
        rows: rows as u32,
        row_stride: ROW as u32,
        pos: 0,
    });
    let plan = be.compile(&g).expect("compile WriteKv");
    let xb = be
        .alloc(src.len() * 4, BufferUsage::Activations)
        .expect("alloc src");
    be.upload(xb.as_ref(), bytemuck::cast_slice(src))
        .expect("upload src");
    let mut b = Bindings::new();
    b.bind(x, xb.as_ref()).bind(c, cache);
    be.execute(plan.as_ref(), &b).expect("execute WriteKv");
}

/// One decode row of attention over the first `PREFIX` rows of `k`/`v`, as the backend
/// decodes them.
fn attend(be: &dyn Backend, fmt: DType, k: &dyn Buffer, v: &dyn Buffer) -> Vec<f32> {
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![N_HEAD * HEAD_DIM], DType::F32));
    let kc = g.input(TensorDesc::new(vec![CAP_ROWS * ROW], fmt));
    let vc = g.input(TensorDesc::new(vec![CAP_ROWS * ROW], fmt));
    let dst = g.output(TensorDesc::new(vec![N_HEAD * HEAD_DIM], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: 1,
        kv_len: PREFIX as u32,
        n_head: N_HEAD as u32,
        n_kv: N_KV as u32,
        head_dim: HEAD_DIM as u32,
        scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: (PREFIX - 1) as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let plan = be.compile(&g).expect("compile Attention");
    let qb = be
        .alloc(N_HEAD * HEAD_DIM * 4, BufferUsage::Activations)
        .expect("alloc q");
    be.upload(
        qb.as_ref(),
        bytemuck::cast_slice(&values(N_HEAD * HEAD_DIM, 5)),
    )
    .expect("upload q");
    let ob = be
        .alloc(N_HEAD * HEAD_DIM * 4, BufferUsage::Readback)
        .expect("alloc out");
    let mut b = Bindings::new();
    b.bind(q, qb.as_ref())
        .bind(kc, k)
        .bind(vc, v)
        .bind(dst, ob.as_ref());
    be.execute(plan.as_ref(), &b).expect("execute Attention");
    let mut out = vec![0f32; N_HEAD * HEAD_DIM];
    be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
        .expect("download out");
    out
}

/// For every KV format: seed a slot that holds another conversation's rows (different values,
/// so different block scales) from a source slot's `PREFIX` rows, and check attention over the
/// prefix reads the same thing from both. Returns the formats that differ.
fn seeded_prefix_mismatches(be: &dyn Backend) -> Vec<String> {
    let mut bad = Vec::new();
    for fmt in KV_FORMATS {
        let (src_k, src_v, dst_k, dst_v) = (
            cache(be, fmt),
            cache(be, fmt),
            cache(be, fmt),
            cache(be, fmt),
        );
        write_rows(be, fmt, src_k.as_ref(), &values(PREFIX * ROW, 1), PREFIX);
        write_rows(be, fmt, src_v.as_ref(), &values(PREFIX * ROW, 2), PREFIX);
        write_rows(
            be,
            fmt,
            dst_k.as_ref(),
            &values(CAP_ROWS * ROW, 3),
            CAP_ROWS,
        );
        write_rows(
            be,
            fmt,
            dst_v.as_ref(),
            &values(CAP_ROWS * ROW, 4),
            CAP_ROWS,
        );
        let before = attend(be, fmt, dst_k.as_ref(), dst_v.as_ref());
        for (src, dst) in [(&src_k, &dst_k), (&src_v, &dst_v)] {
            be.copy_kv_prefix(
                src.as_ref(),
                dst.as_ref(),
                fmt,
                PREFIX * ROW,
                CAP_ROWS * ROW,
            )
            .expect("seed KV side");
        }
        let want = attend(be, fmt, src_k.as_ref(), src_v.as_ref());
        let got = attend(be, fmt, dst_k.as_ref(), dst_v.as_ref());
        assert_ne!(
            want, before,
            "{fmt:?}: the two conversations attend alike, so a missed copy would not show"
        );
        if got != want {
            let err = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            bad.push(format!("{fmt:?} (max abs diff {err})"));
        }
    }
    bad
}

/// The CPU cache stores every format in element order, so a seed moves the byte prefix
/// [`kv_fmt_bytes`] covers and not one byte more.
#[test]
fn cpu_kv_seed_copies_only_the_byte_prefix() {
    let be = infr_cpu::CpuBackend::new();
    for fmt in KV_FORMATS {
        let (src, dst) = (cache(&be, fmt), cache(&be, fmt));
        write_rows(&be, fmt, src.as_ref(), &values(CAP_ROWS * ROW, 1), CAP_ROWS);
        write_rows(&be, fmt, dst.as_ref(), &values(CAP_ROWS * ROW, 2), CAP_ROWS);
        let read = |b: &dyn Buffer| {
            let mut v = vec![0u8; b.len_bytes()];
            be.download(b, &mut v).expect("download KV side");
            v
        };
        let (src_bytes, dst_before) = (read(src.as_ref()), read(dst.as_ref()));
        be.copy_kv_prefix(
            src.as_ref(),
            dst.as_ref(),
            fmt,
            PREFIX * ROW,
            CAP_ROWS * ROW,
        )
        .expect("seed KV side");
        let dst_after = read(dst.as_ref());
        let n = kv_fmt_bytes(fmt, PREFIX * ROW);
        assert_eq!(dst_after[..n], src_bytes[..n], "{fmt:?}: prefix not copied");
        assert_ne!(
            dst_before[n..],
            src_bytes[n..],
            "{fmt:?}: the two caches agree past the prefix, so an over-copy would not show"
        );
        assert_eq!(
            dst_after[n..],
            dst_before[n..],
            "{fmt:?}: the seed copied past the {n}-byte prefix"
        );
    }
}

#[test]
fn seeded_kv_prefix_decodes_like_its_source_cpu() {
    let bad = seeded_prefix_mismatches(&infr_cpu::CpuBackend::new());
    assert!(
        bad.is_empty(),
        "seeded prefix differs from the source: {bad:?}"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn seeded_kv_prefix_decodes_like_its_source_vulkan() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    eprintln!("vulkan device: {}", vk.capabilities().name);
    let bad = seeded_prefix_mismatches(&vk);
    assert!(
        bad.is_empty(),
        "seeded prefix differs from the source: {bad:?}"
    );
}

/// Delegating `CpuBackend` wrapper that fails `copy_kv_prefix` on the Nth call (1-based),
/// simulating a mid-layer GPU copy failure after earlier layers were already overwritten.
struct FailingKvCopyBackend {
    inner: infr_cpu::CpuBackend,
    fail_on_call: usize,
    calls: std::sync::atomic::AtomicUsize,
}

impl FailingKvCopyBackend {
    fn new(fail_on_call: usize) -> Self {
        Self {
            inner: infr_cpu::CpuBackend::new(),
            fail_on_call,
            calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl Backend for FailingKvCopyBackend {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        self.inner.capabilities()
    }
    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        None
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
    fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn infr_core::backend::Plan>> {
        self.inner.compile(graph)
    }
    fn execute(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &Bindings,
    ) -> infr_core::Result<()> {
        self.inner.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::Result<()> {
        self.inner.sync()
    }
    fn copy_kv_prefix(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        dtype: DType,
        elems: usize,
        cap: usize,
    ) -> infr_core::Result<()> {
        let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        if n == self.fail_on_call {
            return Err(infr_core::Error::backend(format!(
                "injected copy_kv_prefix failure on call {n}"
            )));
        }
        self.inner.copy_kv_prefix(src, dst, dtype, elems, cap)
    }
}

/// Build a minimal 2-layer synthetic llama GGUF + loaded `(Gguf, Config)` for `SeamKv` tests.
fn two_layer_llama(tag: &str) -> (infr_testkit::gguf::TempGguf, infr_gguf::Gguf, crate::Config) {
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
    const NE: usize = 64;
    const NFF: usize = 128;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 32;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(1.0)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
    ];
    for l in 0..2 {
        tensors.extend([
            TensorSpec::new(format!("blk.{l}.attn_norm.weight"), vec![NE], Fill::Gain),
            TensorSpec::new(format!("blk.{l}.ffn_norm.weight"), vec![NE], Fill::Gain),
            TensorSpec::new(
                format!("blk.{l}.attn_q.weight"),
                vec![NE, N_HEAD * HD],
                Fill::Rand(0.3),
            ),
            TensorSpec::new(
                format!("blk.{l}.attn_k.weight"),
                vec![NE, N_KV * HD],
                Fill::Rand(0.3),
            ),
            TensorSpec::new(
                format!("blk.{l}.attn_v.weight"),
                vec![NE, N_KV * HD],
                Fill::Rand(0.3),
            ),
            TensorSpec::new(
                format!("blk.{l}.attn_output.weight"),
                vec![N_HEAD * HD, NE],
                Fill::Rand(0.3),
            ),
            TensorSpec::new(
                format!("blk.{l}.ffn_gate.weight"),
                vec![NE, NFF],
                Fill::Rand(0.3),
            ),
            TensorSpec::new(
                format!("blk.{l}.ffn_up.weight"),
                vec![NE, NFF],
                Fill::Rand(0.3),
            ),
            TensorSpec::new(
                format!("blk.{l}.ffn_down.weight"),
                vec![NFF, NE],
                Fill::Rand(0.3),
            ),
        ]);
    }
    let model = SyntheticModel {
        meta: vec![
            (
                "general.architecture".to_string(),
                Meta::Str("llama".to_string()),
            ),
            u("block_count", 2),
            u("context_length", 64),
            u("embedding_length", NE),
            u("feed_forward_length", NFF),
            u("attention.head_count", N_HEAD),
            u("attention.head_count_kv", N_KV),
            u("rope.dimension_count", HD),
            (k("rope.freq_base"), Meta::F32(1.0e4)),
            (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        ],
        tensors,
    };
    let tmp = TempGguf::write(tag, &model);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic gguf");
    let cfg = crate::Config::from_gguf(&g).expect("parse synthetic cfg");
    (tmp, g, cfg)
}

/// If `SeamKv::seed_from` fails after copying layer 0 (e.g. on layer 1), layer 0's KV rows
/// have already been overwritten, so `dst` must be left cleanly empty (`cached.is_empty()` and
/// `written_end == 0`) rather than advertising its old pre-seed tokens on fallback.
#[test]
fn seed_from_clears_dst_state_on_mid_layer_copy_error() {
    let (_tmp, g, cfg) = two_layer_llama("seed-from-mid-layer-err");
    // Fail on the 3rd `copy_kv_prefix` call: layer 0 K (call 1) + layer 0 V (call 2) succeed,
    // then layer 1 K (call 3) fails after layer 0 was overwritten.
    let be = FailingKvCopyBackend::new(3);
    let ec = crate::EngineConfig::default();
    let embd = std::sync::OnceLock::new();
    let mut src_slot = None;
    crate::seam::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.inner),
        &g,
        &cfg,
        &ec,
        crate::seam::TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[1, 2, 3, 4],
        1,
        |_| {},
        &mut src_slot,
        32,
        crate::seam::ForwardJob::default(),
    )
    .expect("populate src slot");
    let src = src_slot.expect("src initialized");
    assert!(src.cached.len() >= 3);

    let mut dst = src.fork(&be, &cfg).expect("fork dst slot");
    dst.cached = vec![9, 10, 11, 12];
    dst.written_end = 4;

    let err = dst
        .seed_from(&be, &cfg, &src, 3)
        .expect_err("layer 1 copy must fail");
    assert!(
        format!("{err:#}").contains("injected copy_kv_prefix failure on call 3"),
        "{err:#}"
    );
    assert_eq!(
        be.calls.load(std::sync::atomic::Ordering::SeqCst),
        3,
        "layer 0 K+V must have run before layer 1 K failed"
    );
    assert!(
        dst.cached.is_empty(),
        "dst.cached must be empty after mid-layer seed failure, got {:?}",
        dst.cached
    );
    assert_eq!(
        dst.written_end, 0,
        "dst.written_end must be 0 after mid-layer seed failure"
    );
}
