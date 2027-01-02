//! The trunk the MTP loop builds against the one plain generation builds: the prompt's rows are
//! computed as plain prefill computes them, and generated rows as plain decode does.

use super::*;
use crate::mtp::generate_mtp_spec_cpu_timed;
use crate::mtp::tests::tiny_qwen35_mtp_model_of;
use crate::sampling::{RequestCtx, RequestSampling};
use crate::seam::SeamKv;
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
use infr_core::graph::{Graph, Op, TensorKind};
use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The prefill chunk height of these runs, so that a prompt of a few tens of tokens spans
/// several.
const UBATCH: usize = 24;
const MAX_CTX: usize = 96;

/// The tiny MTP model with a full-attention trunk layer `blk.1` between the DeltaNet layer and
/// the head, and with `quant` every matrix over the residual stream in Q4_K (whose block of 256
/// the width is).
fn two_layer_trunk(quant: bool) -> SyntheticModel {
    let mut model = tiny_qwen35_mtp_model_of(256, 2, 2, 128, 128);
    for (key, value) in &mut model.meta {
        match key.as_str() {
            "qwen35.block_count" => *value = infr_testkit::gguf::Meta::U32(3),
            "qwen35.full_attention_interval" => *value = infr_testkit::gguf::Meta::U32(2),
            _ => {}
        }
    }
    let mut trunk_attention = Vec::new();
    for spec in &mut model.tensors {
        if let Some(rest) = spec.name.strip_prefix("blk.1.") {
            if !rest.starts_with("nextn.") {
                let mut layer = spec.clone();
                layer.name = format!("blk.1.{rest}");
                trunk_attention.push(layer);
            }
            spec.name = format!("blk.2.{rest}");
        }
    }
    model.tensors.extend(trunk_attention);
    if quant {
        for spec in &mut model.tensors {
            if spec.shape.len() == 2 && spec.shape[0] == 256 && spec.name != "token_embd.weight" {
                spec.fill = Fill::Quant(infr_core::tensor::DType::Q4K);
            }
        }
    }
    model
}

/// [`two_layer_trunk`] with the DeltaNet layer replaced by a second attention layer, so that the
/// trunk's state rewinds.
fn dense_trunk() -> SyntheticModel {
    let mut model = two_layer_trunk(false);
    for (key, value) in &mut model.meta {
        if *key == "qwen35.full_attention_interval" {
            *value = infr_testkit::gguf::Meta::U32(1);
        }
    }
    model
        .tensors
        .retain(|spec| !spec.name.starts_with("blk.0."));
    let attention: Vec<_> = model
        .tensors
        .iter()
        .filter_map(|spec| {
            let rest = spec.name.strip_prefix("blk.1.")?;
            let mut layer = spec.clone();
            layer.name = format!("blk.0.{rest}");
            Some(layer)
        })
        .collect();
    model.tensors.extend(attention);
    model
}

struct Loaded {
    _tmp: TempGguf,
    model: crate::SeamModel,
    head: MtpHeadWeights,
}

fn load(tag: &str, quant: bool, ckpt: bool) -> Loaded {
    load_model(tag, &two_layer_trunk(quant), |ec| ec.spec.mtp_ckpt = ckpt)
}

fn load_model(
    tag: &str,
    synthetic: &SyntheticModel,
    edit: impl FnOnce(&mut crate::EngineConfig),
) -> Loaded {
    let tmp = TempGguf::write(tag, synthetic);
    let mut ec = crate::EngineConfig::default();
    ec.sampling.temp = 0.0;
    ec.sampling.ignore_eos = true;
    ec.device.ubatch = Some(UBATCH);
    // Plain generation replays one decode plan where it can and MTP builds static graphs
    // (`docs/backlog/mtp-verify-bit-identity.md`): these tests compare static against static.
    ec.kernels.vulkan.replay = false;
    edit(&mut ec);
    let model = crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec)).expect("load");
    let head = load_mtp_head(model.gguf(), model.config()).expect("head");
    Loaded {
        _tmp: tmp,
        model,
        head,
    }
}

fn prompt(model: &crate::SeamModel, len: usize) -> Vec<u32> {
    let text: String = (0..len)
        .map(|i| char::from(b'a' + (i * 7 % 13) as u8))
        .collect();
    let tokens = model.encode(&text).expect("encode");
    assert_eq!(tokens.len(), len);
    tokens
}

/// One plain turn: prefill `tokens` and sample one token as the configuration says.
fn plain_turn(
    be: &dyn Backend,
    bind: &BindWeightFn,
    model: &crate::SeamModel,
    tokens: &[u32],
    state: &mut Option<SeamKv>,
) -> u32 {
    let (ids, _) = crate::seam::generate_dense_backend(
        be,
        bind,
        model.gguf(),
        model.config(),
        model.engine_cfg(),
        model.embd(),
        None,
        tokens,
        1,
        |_| {},
        state,
        MAX_CTX,
        crate::seam::ForwardJob::default(),
    )
    .expect("plain turn");
    assert_eq!(ids.len(), 1);
    ids[0]
}

/// What one MTP turn's prime keeps for the next turn.
struct PrimeRun<'a> {
    cx: SpecCx<'a>,
    head_sess: MtpHeadSession<'a>,
    head_state: MtpDraftState,
}

impl<'a> PrimeRun<'a> {
    /// The trunk on `be`; the head on `head_be`, so that `be` sees the trunk's work alone.
    fn new(
        be: &'a dyn Backend,
        bind: &'a BindWeightFn<'a>,
        head_be: &'a infr_cpu::CpuBackend,
        loaded: &'a Loaded,
    ) -> Self {
        let model = &loaded.model;
        let (cfg, ec) = (model.config(), model.engine_cfg());
        let head_sess = MtpHeadSession::new_cpu(
            head_be,
            model.gguf(),
            cfg,
            ec,
            &loaded.head,
            model.token_embd().expect("embd"),
            MAX_CTX,
        )
        .expect("head session");
        let cx = SpecCx {
            be,
            bind,
            prebound: None,
            model,
            cfg,
            ec,
            req: None,
            max_ctx: MAX_CTX,
            max_new: 1,
            sampler: crate::sampling::Sampler::resolve(None, &ec.sampling),
            stochastic: false,
            need_host_logits: false,
            check_tight_margin: false,
            logprobs_top_n: None,
            ne: cfg.n_embd,
            ignore_eos: true,
            mtp_ckpt: true,
            mtp_reprime: true,
            time_mtp: false,
        };
        Self {
            cx,
            head_sess,
            head_state: MtpDraftState::default(),
        }
    }

    fn prime(&mut self, tokens: &[u32], state: &mut Option<SeamKv>) {
        let (_, _, primed) = prime(
            &self.cx,
            &mut self.head_sess,
            &mut self.head_state,
            tokens,
            None,
            state,
        )
        .expect("prime");
        // The bookkeeping of a cycle that committed nothing past the prompt: the head covers
        // every row the trunk holds, so the next turn may keep both.
        let primed = primed.expect("not aborted");
        self.head_state.cached = tokens.to_vec();
        self.head_state.pending_h = primed.leading.h;
    }
}

/// The turns the prime is compared over: one cold turn per length of prompt (a lone token, a
/// suffix too short to batch, prefixes of 2 to 8, of 9 to 16 and of over 16 rows, and one past a
/// ubatch), and warm turns that extend the turn before by a short and by a longer suffix.
const TURNS: &[&[usize]] = &[
    &[1],
    &[2],
    &[6],
    &[13],
    &[22],
    &[3 * UBATCH - 5],
    &[12, 14],
    &[12, 30],
];

/// One graph a forward ran.
#[derive(Clone, Debug)]
struct Ran {
    mtp_verify: bool,
    /// Each op, its tensor ids blanked: they shift with the outputs a build declares.
    ops: Vec<String>,
    /// The first position and the row count of the attention layer's KV write.
    kv: Option<(usize, usize)>,
    /// No output tensor: a prefill chunk that reads nothing back.
    headless: bool,
}

fn blank_ids(op: &Op) -> String {
    let text = format!("{op:?}");
    let mut parts = text.split("TensorId(");
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        out.push_str("TensorId(");
        out.push_str(part.trim_start_matches(|c: char| c.is_ascii_digit()));
    }
    out
}

/// What a test runs as each graph is compiled.
type Hook = Box<dyn FnMut(&Ran) + Send>;

/// The CPU backend, keeping what every graph it ran was.
struct Recording {
    cpu: infr_cpu::CpuBackend,
    compiled: Mutex<Vec<Ran>>,
    hook: Mutex<Option<Hook>>,
}

impl Recording {
    fn new() -> Self {
        Self {
            cpu: infr_cpu::CpuBackend::new(),
            compiled: Mutex::new(Vec::new()),
            hook: Mutex::new(None),
        }
    }

    fn on_compile(&self, hook: impl FnMut(&Ran) + Send + 'static) {
        *self.hook.lock().expect("lock") = Some(Box::new(hook));
    }

    fn take(&self) -> Vec<Ran> {
        std::mem::take(&mut *self.compiled.lock().expect("lock"))
    }
}

impl Backend for Recording {
    fn name(&self) -> &str {
        self.cpu.name()
    }
    fn capabilities(&self) -> Capabilities {
        self.cpu.capabilities()
    }
    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        None
    }
    fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
        self.cpu.alloc(bytes, usage)
    }
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
        self.cpu.upload(dst, src)
    }
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
        self.cpu.download(src, dst)
    }
    fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
        let ran = Ran {
            mtp_verify: graph.mtp_verify,
            ops: graph.ops.iter().map(blank_ids).collect(),
            kv: graph.ops.iter().find_map(|op| match *op {
                Op::WriteKv { pos, rows, .. } => Some((pos as usize, rows as usize)),
                _ => None,
            }),
            headless: !graph.tensors.iter().any(|t| t.kind == TensorKind::Output),
        };
        if let Some(hook) = self.hook.lock().expect("lock").as_mut() {
            hook(&ran);
        }
        self.compiled.lock().expect("lock").push(ran);
        self.cpu.compile(graph)
    }
    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
        self.cpu.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::Result<()> {
        self.cpu.sync()
    }
}

fn upload_to(be: &dyn Backend) -> Box<BindWeightFn<'_>> {
    Box::new(move |_name, tb, dt, _n| {
        let bytes = tb.materialize();
        let buf = be.alloc(bytes.len().max(1), BufferUsage::Weights)?;
        be.upload(buf.as_ref(), &bytes)?;
        Ok((buf, dt))
    })
}

/// `mtp` ran `plain`'s ops in `plain`'s order, and beside them only what reads the head input out.
fn assert_same_forward(plain: &Ran, mtp: &Ran, what: &str) {
    assert_eq!(mtp.mtp_verify, plain.mtp_verify, "{what}: mtp_verify");
    let mut wanted = plain.ops.iter().peekable();
    for op in &mtp.ops {
        if wanted.next_if(|w| *w == op).is_none() {
            assert!(
                op.starts_with("RmsNorm") || op.starts_with("Copy "),
                "{what}: an op plain prefill does not run: {op}"
            );
        }
    }
    assert_eq!(
        wanted.next(),
        None,
        "{what}: an op of plain prefill is missing"
    );
}

#[test]
fn the_mtp_prime_runs_plain_prefills_forwards_and_leaves_its_state() {
    let loaded = load("mtp-prime-cpu", false, true);
    for turns in TURNS {
        let plain_be = Recording::new();
        let plain_bind = upload_to(&plain_be);
        let mtp_be = Recording::new();
        let mtp_bind = upload_to(&mtp_be);
        let head_be = infr_cpu::CpuBackend::new();
        let mut run = PrimeRun::new(&mtp_be, &*mtp_bind, &head_be, &loaded);
        let (mut plain_state, mut mtp_state) = (None, None);
        for &len in *turns {
            let tokens = prompt(&loaded.model, len);
            plain_turn(
                &plain_be,
                &*plain_bind,
                &loaded.model,
                &tokens,
                &mut plain_state,
            );
            run.prime(&tokens, &mut mtp_state);
            let (plain, mtp) = (plain_be.take(), mtp_be.take());
            let what = format!("turns {turns:?} at {len}");
            assert_eq!(mtp.len(), plain.len(), "{what}: forwards");
            for (plain, mtp) in plain.iter().zip(&mtp) {
                assert_same_forward(plain, mtp, &what);
            }
            let plain_kv = plain_state.as_ref().expect("plain state");
            let mtp_kv = mtp_state.as_ref().expect("mtp state");
            assert_eq!(mtp_kv.cached_len(), plain_kv.cached_len(), "{what}");
            assert!(
                mtp_kv.state_bytes(&mtp_be).expect("read")
                    == plain_kv.state_bytes(&plain_be).expect("read"),
                "{what}: the KV and recurrent state differ"
            );
        }
    }
}

/// A whole run over a prompt of two prefill chunks (the prime, the verifies, and with a
/// checkpoint the re-primes, without one the rebuilds from position 0), which rejects some drafts.
/// Returns the prompt prefill's length and each batched forward as `(pos, rows, mtp_verify,
/// headless)`.
fn batched_forwards_of_a_run(ckpt: bool) -> (usize, Vec<(usize, usize, bool, bool)>) {
    let loaded = load("mtp-prime-rows", false, ckpt);
    let model = &loaded.model;
    let tokens = prompt(model, 2 * UBATCH);
    let be = Recording::new();
    let bind = upload_to(&be);
    let head_be = infr_cpu::CpuBackend::new();
    let mut head_sess = MtpHeadSession::new_cpu(
        &head_be,
        model.gguf(),
        model.config(),
        model.engine_cfg(),
        &loaded.head,
        model.token_embd().expect("embd"),
        MAX_CTX,
    )
    .expect("head session");
    let (_, timing) = generate_mtp_spec_core(
        &be,
        &*bind,
        model,
        &mut head_sess,
        &mut None,
        MtpBudget::with_ctx(24, 24, MAX_CTX),
        &tokens,
        None,
        |_| {},
    )
    .expect("mtp run");
    assert!(timing.total_accepted < timing.total_drafted, "{timing:?}");
    let prefilled = tokens.len() - 1;
    let batched: Vec<(usize, usize, bool, bool)> = be
        .take()
        .iter()
        .filter_map(|r| {
            r.kv.map(|(pos, rows)| (pos, rows, r.mtp_verify, r.headless))
        })
        .filter(|&(_, rows, ..)| rows > 1)
        .collect();
    assert!(batched.iter().any(|&(pos, ..)| pos >= prefilled));
    (prefilled, batched)
}

/// Rows of the prompt are computed by plain generation's prefill and rows after it by its decode:
/// a batched forward carries `mtp_verify` exactly where it is past the prompt prefill.
fn assert_decode_kernels_past(prefilled: usize, batched: &[(usize, usize, bool, bool)]) {
    for &(pos, rows, mtp_verify, _) in batched {
        assert!(
            (mtp_verify && pos >= prefilled) || (!mtp_verify && pos + rows <= prefilled),
            "rows {pos}..{} with mtp_verify {mtp_verify}, prompt prefill ends at {prefilled}",
            pos + rows
        );
    }
}

#[test]
fn an_mtp_run_with_a_checkpoint_takes_decode_kernels_past_the_prompt_prefill_only() {
    let (prefilled, batched) = batched_forwards_of_a_run(true);
    assert!(
        batched
            .iter()
            .any(|&(_, _, mtp_verify, headless)| mtp_verify && headless),
        "no batched re-prime ran: {batched:?}"
    );
    assert_decode_kernels_past(prefilled, &batched);
}

#[test]
fn an_mtp_run_without_a_checkpoint_takes_decode_kernels_past_the_prompt_prefill_only() {
    let (prefilled, batched) = batched_forwards_of_a_run(false);
    let prompt_prefills = batched
        .iter()
        .filter(|&&(pos, _, mtp_verify, _)| pos == 0 && !mtp_verify)
        .count();
    assert!(prompt_prefills > 1, "no rebuild ran: {batched:?}");
    assert_decode_kernels_past(prefilled, &batched);
}

/// Re-verify the last of `tokens` on `state`, as a cycle or a re-prime does.
fn reverify(
    be: &Recording,
    model: &crate::SeamModel,
    tokens: &[u32],
    prompt_len: usize,
    boundary: usize,
    state: &mut Option<SeamKv>,
    req: Option<&RequestCtx>,
) -> Result<()> {
    let bind = upload_to(be);
    run_m1_reverify(
        be,
        &*bind,
        None,
        model.gguf(),
        model.config(),
        model.engine_cfg(),
        model.embd(),
        tokens,
        prompt_len,
        boundary,
        state,
        MAX_CTX,
        req,
    )?;
    Ok(())
}

/// The state and rows after priming `tokens`, with the graphs of the prime dropped.
fn primed(be: &Recording, loaded: &Loaded, tokens: &[u32]) -> Option<SeamKv> {
    let bind = upload_to(be);
    let head_be = infr_cpu::CpuBackend::new();
    let mut state = None;
    PrimeRun::new(be, &*bind, &head_be, loaded).prime(tokens, &mut state);
    be.take();
    state
}

#[test]
fn a_dense_reverifys_batched_catch_up_takes_decode_kernels() {
    let loaded = load_model("mtp-reverify-dense", &dense_trunk(), |_| {});
    let model = &loaded.model;
    assert!(!model.config().has_unrewindable_state());
    let tokens = prompt(model, 18);
    let be = Recording::new();
    let mut state = primed(&be, &loaded, &tokens[..12]);
    reverify(&be, model, &tokens, 12, 12, &mut state, None).expect("reverify");
    let batched: Vec<Ran> = be
        .take()
        .into_iter()
        .filter(|r| r.kv.is_some_and(|(_, rows)| rows > 1))
        .collect();
    assert!(!batched.is_empty());
    assert!(batched.iter().all(|r| r.mtp_verify), "{batched:?}");
}

#[test]
fn a_reverify_on_a_reset_state_with_a_one_token_prompt_feeds_one_row_at_a_time() {
    let loaded = load("mtp-reverify-reset", false, false);
    let model = &loaded.model;
    let tokens = prompt(model, 6);
    let be = Recording::new();
    // The state holds all six, which a recurrent state cannot rewind from.
    let mut state = primed(&be, &loaded, &tokens);
    reverify(&be, model, &tokens, 1, 4, &mut state, None).expect("reverify");
    let rows: Vec<usize> = be
        .take()
        .iter()
        .filter_map(|r| r.kv.map(|(_, rows)| rows))
        .collect();
    assert_eq!(rows, vec![1; tokens.len()]);
}

#[test]
fn a_cancel_inside_a_reverifys_per_token_rebuild_is_a_cancel() {
    let loaded = load("mtp-reverify-cancel", false, false);
    let model = &loaded.model;
    let tokens = prompt(model, 6);
    let be = Recording::new();
    let cancel = Arc::new(AtomicBool::new(false));
    let req = RequestCtx::new(RequestSampling::default()).with_cancel(cancel.clone());
    // A prompt of two: its prefill is one row, fed by the per-token loop. The loop stops short
    // without an error; `restore_prompt` and `run_prime_last` each turn that into one, so this
    // test fails only without both.
    be.on_compile(move |_| cancel.store(true, Ordering::Relaxed));
    let err = reverify(&be, model, &tokens, 2, 4, &mut None, Some(&req))
        .expect_err("the rebuild was cut short");
    assert!(err.is::<infr_core::RequestCancelled>(), "{err:#}");
    assert_eq!(be.take().len(), 1, "a forward ran after the cancel");
}

#[test]
fn a_cancel_inside_a_mid_reply_prompt_rebuild_ends_the_reply() {
    let loaded = load("mtp-rebuild-cancel", false, false);
    let model = &loaded.model;
    // Two chunks of prefill, so that a poll falls between them.
    let tokens = prompt(model, 2 * UBATCH);
    let be = Recording::new();
    let bind = upload_to(&be);
    let cancel = Arc::new(AtomicBool::new(false));
    let replied = Arc::new(AtomicBool::new(false));
    let req = RequestCtx::new(RequestSampling::default()).with_cancel(cancel.clone());
    let (seen, stop) = (replied.clone(), cancel.clone());
    be.on_compile(move |ran| {
        let rebuild = !ran.mtp_verify && ran.kv.is_some_and(|(pos, rows)| pos == 0 && rows > 1);
        if rebuild && seen.load(Ordering::Relaxed) {
            stop.store(true, Ordering::Relaxed);
        }
    });
    let head_be = infr_cpu::CpuBackend::new();
    let mut head_sess = MtpHeadSession::new_cpu(
        &head_be,
        model.gguf(),
        model.config(),
        model.engine_cfg(),
        &loaded.head,
        model.token_embd().expect("embd"),
        MAX_CTX,
    )
    .expect("head session");
    let (stats, _) = generate_mtp_spec_core(
        &be,
        &*bind,
        model,
        &mut head_sess,
        &mut None,
        MtpBudget::with_ctx(24, 24, MAX_CTX),
        &tokens,
        Some(&req),
        |_| replied.store(true, Ordering::Relaxed),
    )
    .expect("a cancel after output ends the reply");
    assert!(
        cancel.load(Ordering::Relaxed),
        "no rebuild followed the reply"
    );
    assert!(stats.n_gen > 0 && stats.n_gen < 24, "{}", stats.n_gen);
}

#[test]
fn a_temperature_zero_request_over_a_configured_temperature_takes_the_argmax() {
    let configured = |temp: f32, seed: u64| {
        load_model("mtp-temp-zero", &two_layer_trunk(false), |ec| {
            ec.sampling.temp = temp;
            ec.sampling.seed = Some(seed);
        })
    };
    // The id plain generation samples for a request that sets nothing.
    let drawn = |loaded: &Loaded| {
        let be = Recording::new();
        let bind = upload_to(&be);
        let tokens = loaded.model.encode("a").expect("encode");
        plain_turn(&be, &*bind, &loaded.model, &tokens, &mut None)
    };
    let reply = |loaded: &Loaded| {
        let req = RequestCtx::new(RequestSampling {
            temp: Some(0.0),
            ..Default::default()
        });
        let mut out = String::new();
        generate_mtp_spec_cpu_timed(&loaded.model, &loaded.head, "a", 1, Some(&req), |piece| {
            out.push_str(piece);
        })
        .expect("mtp");
        out
    };
    let greedy = configured(0.0, 1);
    let argmax = drawn(&greedy);
    let seed = (1..=64)
        .find(|&seed| drawn(&configured(100.0, seed)) != argmax)
        .expect("a seed that draws another token than the argmax");
    assert_eq!(
        reply(&configured(100.0, seed)),
        reply(&greedy),
        "seed {seed}"
    );
}

/// On a GPU, where `mtp_verify` picks other kernels: the prime dispatches exactly the linear and
/// attention kernels plain generation does, as often, and leaves its bits in the KV and state.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "needs a GPU"]
fn the_mtp_prime_dispatches_plain_prefills_kernels_and_leaves_its_bits() {
    let loaded = load("mtp-prime-gpu", true, true);
    let model = &loaded.model;
    let device = || {
        let vk = infr_vulkan::VulkanBackend::new_with(model.engine_cfg().clone()).expect("vulkan");
        vk.record_precision();
        vk
    };
    let mut wrong = Vec::new();
    for turns in TURNS {
        let (plain_vk, mtp_vk) = (device(), device());
        let _scope = crate::seam::enter_model_scope(&plain_vk, model.config(), model.gguf());
        let plain_bind = crate::seam::vulkan_upload_bind(&plain_vk, model.gguf(), model.config());
        let mtp_bind = crate::seam::vulkan_upload_bind(&mtp_vk, model.gguf(), model.config());
        let head_be = infr_cpu::CpuBackend::new();
        let mut run = PrimeRun::new(&mtp_vk, &*mtp_bind, &head_be, &loaded);
        let (mut plain_state, mut mtp_state) = (None, None);
        for &len in *turns {
            let tokens = prompt(model, len);
            plain_turn(&plain_vk, &*plain_bind, model, &tokens, &mut plain_state);
            run.prime(&tokens, &mut mtp_state);
            let (plain, mtp) = (plain_vk.precision(), mtp_vk.precision());
            // By op and kernel: a site also names its graph, whose id the `h` read-out changes.
            let linears_and_attention = |r: &infr_core::precision::PrecisionReport| {
                [&r.prefill.dispatched, &r.decode.dispatched].map(|sites| {
                    let mut counts = std::collections::BTreeMap::new();
                    for (site, n) in sites {
                        *counts.entry((site.op, site.kernel)).or_insert(0u64) += n;
                    }
                    counts
                })
            };
            let (plain, mtp) = (linears_and_attention(&plain), linears_and_attention(&mtp));
            assert!(plain.iter().any(|d| !d.is_empty()));
            let state =
                |s: &Option<SeamKv>, vk| s.as_ref().expect("state").state_bytes(vk).expect("read");
            let kernels = mtp == plain;
            let bits = state(&mtp_state, &mtp_vk) == state(&plain_state, &plain_vk);
            if !kernels {
                println!("turns {turns:?} at {len}\n plain {plain:?}\n mtp {mtp:?}");
            }
            if !(kernels && bits) {
                wrong.push((turns, len, kernels, bits));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "(turns, length, same kernels, same bits): {wrong:?}"
    );
}
