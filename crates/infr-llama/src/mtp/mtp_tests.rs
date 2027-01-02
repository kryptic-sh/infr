use super::spec::trunk::run_prime_last;
use super::{
    BindWeightFn, DEFAULT_N_MAX, MtpBudget, MtpGate, MtpHeadSession, generate_mtp_spec_core,
    generate_mtp_spec_cpu_timed, load_mtp_head, nonleading_base,
};
use crate::interrupted_backend::{Interrupted, Then};
use crate::sampling::{RequestCtx, RequestSampling};
use infr_core::backend::{Backend, BufferUsage};
use infr_core::shutdown::is_shutdown_abort;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Deterministic values in `[base - 0.5, base + 0.5)` from a 64-bit LCG.
pub(super) fn synth_values(n: usize, seed: u64, base: f32) -> Vec<f32> {
    let mut rng = rngr::Lcg64::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    (0..n)
        .map(|_| base + ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
        .collect()
}

/// Tiny synthetic qwen35 (1 DeltaNet trunk layer `blk.0` + 1 MTP head layer `blk.1`) with a
/// GPT-2 byte-level tokenizer, small enough to run full MTP CPU cycles in milliseconds in
/// debug mode. When `lead_byte_tail` is true, tokens `1..VOCAB` are incomplete UTF-8 lead
/// bytes (`0xE0..`) and `output.weight` ensures argmax picks token 1 or 2 (never token 0 `"a"`).
pub(super) fn tiny_qwen35_mtp_model(lead_byte_tail: bool) -> SyntheticModel {
    qwen35_mtp_model_with(32, 2, 2, 16, 16, lead_byte_tail)
}

/// [`tiny_qwen35_mtp_model`] at other widths.
pub(super) fn tiny_qwen35_mtp_model_of(
    ne: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    rope_dim: usize,
) -> SyntheticModel {
    qwen35_mtp_model_with(ne, n_head, n_kv, hd, rope_dim, false)
}

fn qwen35_mtp_model_with(
    ne: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    rope_dim: usize,
    lead_byte_tail: bool,
) -> SyntheticModel {
    const VOCAB: usize = 16;
    const NFF: usize = 32;
    const D_CONV: usize = 4;
    const D_STATE: usize = 16;
    const N_GROUP: usize = 2;
    const DT_RANK: usize = 2;
    const D_INNER: usize = 16;
    const CC: usize = D_INNER + 2 * N_GROUP * D_STATE;
    const HEAD_V: usize = D_INNER / DT_RANK;

    let tokens: Vec<String> = if lead_byte_tail {
        std::iter::once("a".to_string())
            .chain((1..VOCAB).map(|i| char::from(0xE0 + (i - 1) as u8).to_string()))
            .collect()
    } else {
        (0..VOCAB)
            .map(|i| char::from(b'a' + i as u8).to_string())
            .collect()
    };

    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("qwen35".to_string()),
        ),
        // `block_count` includes the trailing MTP head layer (`blk.1`).
        ("qwen35.block_count".to_string(), Meta::U32(2)),
        ("qwen35.nextn_predict_layers".to_string(), Meta::U32(1)),
        ("qwen35.full_attention_interval".to_string(), Meta::U32(4)),
        ("qwen35.context_length".to_string(), Meta::U32(128)),
        ("qwen35.embedding_length".to_string(), Meta::U32(ne as u32)),
        (
            "qwen35.feed_forward_length".to_string(),
            Meta::U32(NFF as u32),
        ),
        (
            "qwen35.attention.head_count".to_string(),
            Meta::U32(n_head as u32),
        ),
        (
            "qwen35.attention.head_count_kv".to_string(),
            Meta::U32(n_kv as u32),
        ),
        (
            "qwen35.ssm.conv_kernel".to_string(),
            Meta::U32(D_CONV as u32),
        ),
        (
            "qwen35.ssm.state_size".to_string(),
            Meta::U32(D_STATE as u32),
        ),
        (
            "qwen35.ssm.inner_size".to_string(),
            Meta::U32(D_INNER as u32),
        ),
        (
            "qwen35.ssm.group_count".to_string(),
            Meta::U32(N_GROUP as u32),
        ),
        (
            "qwen35.ssm.time_step_rank".to_string(),
            Meta::U32(DT_RANK as u32),
        ),
        (
            "qwen35.rope.dimension_sections".to_string(),
            Meta::U32Arr(crate::config::qwen35_text_sections(rope_dim / 2).to_vec()),
        ),
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        ("tokenizer.ggml.tokens".to_string(), Meta::StrArr(tokens)),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_string(),
            Meta::U32((VOCAB - 1) as u32),
        ),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            Meta::Bool(false),
        ),
    ];
    if hd * n_head != ne {
        meta.push((
            "qwen35.attention.key_length".to_string(),
            Meta::U32(hd as u32),
        ));
        meta.push((
            "qwen35.attention.value_length".to_string(),
            Meta::U32(hd as u32),
        ));
    }
    if rope_dim != hd {
        meta.push((
            "qwen35.rope.dimension_count".to_string(),
            Meta::U32(rope_dim as u32),
        ));
    }

    let raw = vec![
        // Global
        ("token_embd.weight", vec![ne, VOCAB], 0.0f32),
        ("output_norm.weight", vec![ne], 1.0),
        ("output.weight", vec![ne, VOCAB], 0.0),
        // Trunk blk.0 (DeltaNet + FFN)
        ("blk.0.attn_norm.weight", vec![ne], 1.0),
        ("blk.0.attn_qkv.weight", vec![ne, CC], 0.0),
        ("blk.0.attn_gate.weight", vec![ne, D_INNER], 0.0),
        ("blk.0.ssm_conv1d.weight", vec![D_CONV, CC], 0.0),
        ("blk.0.ssm_alpha.weight", vec![ne, DT_RANK], 0.0),
        ("blk.0.ssm_beta.weight", vec![ne, DT_RANK], 0.0),
        ("blk.0.ssm_a", vec![DT_RANK], -1.0),
        ("blk.0.ssm_dt.bias", vec![DT_RANK], 0.0),
        ("blk.0.ssm_norm.weight", vec![HEAD_V], 1.0),
        ("blk.0.ssm_out.weight", vec![D_INNER, ne], 0.0),
        ("blk.0.post_attention_norm.weight", vec![ne], 1.0),
        ("blk.0.ffn_gate.weight", vec![ne, NFF], 0.0),
        ("blk.0.ffn_up.weight", vec![ne, NFF], 0.0),
        ("blk.0.ffn_down.weight", vec![NFF, ne], 0.0),
        // MTP head blk.1 (full attention + FFN + NextN bridge)
        ("blk.1.attn_norm.weight", vec![ne], 1.0),
        ("blk.1.attn_q.weight", vec![ne, hd * n_head * 2], 0.0),
        ("blk.1.attn_k.weight", vec![ne, n_kv * hd], 0.0),
        ("blk.1.attn_v.weight", vec![ne, n_kv * hd], 0.0),
        ("blk.1.attn_q_norm.weight", vec![hd], 1.0),
        ("blk.1.attn_k_norm.weight", vec![hd], 1.0),
        ("blk.1.attn_output.weight", vec![hd * n_head, ne], 0.0),
        ("blk.1.post_attention_norm.weight", vec![ne], 1.0),
        ("blk.1.ffn_gate.weight", vec![ne, NFF], 0.0),
        ("blk.1.ffn_up.weight", vec![ne, NFF], 0.0),
        ("blk.1.ffn_down.weight", vec![NFF, ne], 0.0),
        ("blk.1.nextn.eh_proj.weight", vec![2 * ne, ne], 0.0),
        ("blk.1.nextn.enorm.weight", vec![ne], 1.0),
        ("blk.1.nextn.hnorm.weight", vec![ne], 1.0),
    ];

    let tensors = raw
        .into_iter()
        .enumerate()
        .map(|(i, (name, shape, base))| {
            let values = if lead_byte_tail && name == "output.weight" {
                // Column 1 = +1, column 2 = -1, all other columns = 0: for any hidden row with
                // non-zero sum, argmax picks either token 1 (`0xE0`) or token 2 (`0xE1`), both
                // incomplete UTF-8 lead bytes.
                let mut w = vec![0.0f32; ne * VOCAB];
                for v in &mut w[ne..2 * ne] {
                    *v = 1.0;
                }
                for v in &mut w[2 * ne..3 * ne] {
                    *v = -1.0;
                }
                w
            } else {
                synth_values(shape.iter().product(), i as u64 + 1, base)
            };
            TensorSpec::new(name, shape, Fill::Exact(values))
        })
        .collect();

    SyntheticModel { meta, tensors }
}

pub(super) fn load_tiny_mtp(
    tag: &str,
    lead_byte_tail: bool,
) -> (TempGguf, crate::SeamModel, super::MtpHeadWeights) {
    let tmp = TempGguf::write(tag, &tiny_qwen35_mtp_model(lead_byte_tail));
    let mut ec = crate::EngineConfig::default();
    ec.sampling.temp = 0.0;
    ec.sampling.ignore_eos = true;
    let model = crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec))
        .expect("load synthetic MTP SeamModel");
    let head = load_mtp_head(model.gguf(), model.config()).expect("load synthetic MTP head");
    (tmp, model, head)
}

/// The non-leading `base = m - (cand.len()+1)` subtraction must return an `Err` (not
/// wrap `usize` and panic on the subsequent slice) when the trunk hands back too few rows.
#[test]
fn nonleading_base_guards_underflow() {
    // Normal cycle-2+ shape: m = cand.len() + 1 (leading row + the drafted rows).
    assert_eq!(nonleading_base(7, 6).unwrap(), 0);
    // Re-prefilled window: extra committed rows precede the leading row.
    assert_eq!(nonleading_base(13, 6).unwrap(), 6);
    assert_eq!(nonleading_base(1, 0).unwrap(), 0);
    // Underflow edge (m < cand.len()+1) -> Err, NOT a wrapped huge index / slice panic.
    assert!(nonleading_base(6, 6).is_err());
    assert!(nonleading_base(0, 0).is_err());
    assert!(nonleading_base(3, 6).is_err());
}

/// A pre-cancelled `RequestCtx` returns cleanly with 0 tokens and zero speculative work
/// (neither the prime nor a draft runs).
#[test]
fn mtp_cpu_pre_cancelled_request_returns_zero_tokens() {
    let (_tmp, model, head) = load_tiny_mtp("mtp-pre-cancel", false);
    let cancel = Arc::new(AtomicBool::new(true));
    let req = RequestCtx::new(RequestSampling::default())
        .with_cancel(cancel)
        .with_tail_flush(true);
    let mut emitted = String::new();
    let (stats, timing) = generate_mtp_spec_cpu_timed(&model, &head, "ab", 32, Some(&req), |p| {
        emitted.push_str(p);
    })
    .expect("pre-cancelled MTP returns Ok");
    assert_eq!(stats.n_gen, 0, "pre-cancelled request must emit 0 tokens");
    assert_eq!(stats.n_prompt, 0, "pre-cancelled request must skip prime");
    assert_eq!(timing.total_drafted, 0);
    assert_eq!(timing.total_accepted, 0);
    assert!(emitted.is_empty());
}

/// Setting the cancel latch inside `on_piece` stops MTP generation immediately rather than
/// running to `max_new`.
#[test]
fn mtp_cpu_cancel_during_on_piece_stops_before_max_new() {
    let (_tmp, model, head) = load_tiny_mtp("mtp-mid-cancel", false);
    let cancel = Arc::new(AtomicBool::new(false));
    let req = RequestCtx::new(RequestSampling::default()).with_cancel(cancel.clone());
    let mut pieces = Vec::new();
    let (stats, timing) = generate_mtp_spec_cpu_timed(&model, &head, "ab", 32, Some(&req), |p| {
        pieces.push(p.to_string());
        cancel.store(true, Ordering::Relaxed);
    })
    .expect("cancelled MTP returns Ok");
    assert_eq!(
        stats.n_gen, 1,
        "cancelling on first piece must stop immediately instead of running to max_new=32"
    );
    assert_eq!(pieces.len(), 1);
    assert!(
        timing.total_drafted <= DEFAULT_N_MAX,
        "only the first cycle should draft (got {})",
        timing.total_drafted
    );
}

/// An uncancelled `RequestCtx` generates normally and honours `with_tail_flush` on a reply
/// cut off inside a multi-byte UTF-8 character.
#[test]
fn mtp_cpu_uncancelled_generates_and_flushes_tail_on_request() {
    let (_tmp, model, head) = load_tiny_mtp("mtp-normal", false);
    let req = RequestCtx::new(RequestSampling::default()).with_tail_flush(true);
    let mut out = String::new();
    let (stats, _) = generate_mtp_spec_cpu_timed(&model, &head, "ab", 8, Some(&req), |p| {
        out.push_str(p);
    })
    .expect("uncancelled MTP generates");
    assert_eq!(stats.n_gen, 8);
    assert_eq!(out.len(), 8);

    let (_tmp_tail, tail_model, tail_head) = load_tiny_mtp("mtp-tail-flush", true);
    let run_tail = |req: Option<&RequestCtx>| {
        let mut s = String::new();
        let (st, _) = generate_mtp_spec_cpu_timed(&tail_model, &tail_head, "a", 1, req, |p| {
            s.push_str(p);
        })
        .expect("tail-flush MTP");
        assert_eq!(st.n_gen, 1);
        s
    };
    let flush_on = RequestCtx::new(RequestSampling::default()).with_tail_flush(true);
    let flush_off = RequestCtx::new(RequestSampling::default()).with_tail_flush(false);
    assert_eq!(run_tail(Some(&flush_on)), "\u{FFFD}");
    assert_eq!(run_tail(Some(&flush_off)), "");
    assert_eq!(run_tail(None), "");

    // Mid-stream abort after token 0 (the incomplete UTF-8 lead byte) is generated and held:
    // generation stops before `max_new = 2` and `tail_flush(req)` suppresses the U+FFFD flush
    // even though `with_tail_flush(true)` was set.
    let mid_abort = RequestCtx::new(RequestSampling::default())
        .with_tail_flush(true)
        .abort_at_poll(7);
    let mut aborted_out = String::new();
    let (st, _) =
        generate_mtp_spec_cpu_timed(&tail_model, &tail_head, "a", 2, Some(&mid_abort), |p| {
            aborted_out.push_str(p);
        })
        .expect("mid-stream aborted tail-flush MTP");
    assert_eq!(
        st.n_gen, 1,
        "abort after token 0 must stop before max_new=2"
    );
    assert_eq!(
        aborted_out, "",
        "an aborted request must not flush its held incomplete UTF-8 tail"
    );
}

/// `load_mtp_head` routes every required and optional MTP tensor through `wshape::check_weight_shape`:
/// trailing unit dims are accepted (as in GGML), while any off-by-one required or optional
/// tensor is refused naming the tensor and both shapes.
#[test]
fn load_mtp_head_validates_required_and_optional_shapes() {
    let ne = 32usize;

    // Optional `nextn.shared_head_norm.weight` with a trailing size-1 dim loads cleanly.
    let mut with_unit = tiny_qwen35_mtp_model(false);
    with_unit.tensors.push(TensorSpec::new(
        "blk.1.nextn.shared_head_norm.weight",
        vec![ne, 1],
        Fill::Exact(vec![1.0; ne]),
    ));
    let tmp = TempGguf::write("mtp-shape-unit", &with_unit);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open GGUF");
    let cfg = crate::Config::from_gguf(&g).expect("parse config");
    let head = load_mtp_head(&g, &cfg).expect("trailing unit dim must load");
    assert!(head.shared_head_norm.is_some());

    // A mis-shaped required tensor is refused by name.
    let mut bad_req = tiny_qwen35_mtp_model(false);
    let eh = bad_req
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.1.nextn.eh_proj.weight")
        .expect("eh_proj");
    eh.shape[0] += 1;
    eh.fill = Fill::Exact(vec![0.0; eh.shape.iter().product()]);
    let tmp = TempGguf::write("mtp-shape-bad-req", &bad_req);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open GGUF");
    let cfg = crate::Config::from_gguf(&g).expect("parse config");
    let err = load_mtp_head(&g, &cfg)
        .err()
        .expect("mis-shaped required MTP tensor must be refused")
        .to_string();
    assert!(
        err.contains("weight blk.1.nextn.eh_proj.weight has shape")
            && err.contains("metadata implies"),
        "{err}"
    );

    // A mis-shaped optional tensor is refused by name too.
    let mut bad_opt = tiny_qwen35_mtp_model(false);
    bad_opt.tensors.push(TensorSpec::new(
        "blk.1.nextn.shared_head_norm.weight",
        vec![ne + 1],
        Fill::Exact(vec![1.0; ne + 1]),
    ));
    let tmp = TempGguf::write("mtp-shape-bad-opt", &bad_opt);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open GGUF");
    let cfg = crate::Config::from_gguf(&g).expect("parse config");
    let err = load_mtp_head(&g, &cfg)
        .err()
        .expect("mis-shaped optional MTP tensor must be refused")
        .to_string();
    assert!(
        err.contains("weight blk.1.nextn.shared_head_norm.weight has shape")
            && err.contains("metadata implies"),
        "{err}"
    );
}

/// The gate asks `should_use_mtp` before it loads: a model whose head loads, on a configuration
/// that did not ask for MTP, gets a no and no head.
#[test]
fn an_mtp_gate_leaves_a_head_bearing_model_alone_when_mtp_is_off() {
    let (_tmp, model, _head) = load_tiny_mtp("mtp-gate-off", false);
    assert!(!model.engine_cfg().spec.mtp);
    let mut gate: MtpGate = MtpGate::default();
    assert!(!gate.wants(&model).expect("the gate answers"));
    assert!(gate.head().is_none());
}

/// The embedding table has one row per vocabulary id, and a tokenizer can carry more ids than
/// that, so a forward refuses an id past the table.
#[test]
fn a_head_forward_refuses_a_token_past_the_embedding_table() {
    let (_tmp, model, head) = load_tiny_mtp("mtp-token-past-table", false);
    let cfg = model.config();
    let cpu = infr_cpu::CpuBackend::new();
    let mut sess = super::MtpHeadSession::new_cpu(
        &cpu,
        model.gguf(),
        cfg,
        model.engine_cfg(),
        &head,
        model.token_embd().expect("token_embd"),
        8,
    )
    .expect("head session");
    let h = vec![0.0; cfg.n_embd];
    let past = cfg.vocab as u32;
    for draft in [false, true] {
        let why = if draft {
            sess.forward_draft(past, &h, 0).map(drop)
        } else {
            sess.forward(&[past], &h, 0, false).map(drop)
        }
        .expect_err("past the table")
        .to_string();
        assert!(why.contains("has no embedding row"), "{why}");
    }
}

/// A reply budget far past the context is held to it, and the reply says the context cut it.
#[test]
fn a_huge_mtp_reply_budget_is_held_to_the_context() {
    let (_tmp, model, head) = load_tiny_mtp("mtp-huge-budget", false);
    let (stats, _) =
        generate_mtp_spec_cpu_timed(&model, &head, "a", usize::MAX, None, |_| {}).expect("runs");
    assert!(stats.n_gen > 0, "{stats:?}");
    assert!(
        stats.n_prompt + stats.n_gen <= model.config().n_ctx_train,
        "{stats:?}"
    );
    assert!(stats.ctx_full, "{stats:?}");
}

#[test]
fn an_mtp_prompt_past_the_context_is_an_overflow() {
    let (_tmp, model, head) = load_tiny_mtp("mtp-long-prompt", false);
    let prompt = "a".repeat(model.config().n_ctx_train);
    let error = generate_mtp_spec_cpu_timed(&model, &head, &prompt, 4, None, |_| {})
        .expect_err("the prompt fills the context");
    let overflow = error
        .downcast_ref::<crate::ContextOverflow>()
        .unwrap_or_else(|| panic!("untyped: {error:#}"));
    assert_eq!(overflow.max_ctx, model.config().n_ctx_train);
}

#[test]
fn a_context_set_below_the_trained_one_holds_an_mtp_reply() {
    const CTX: usize = 64;
    let tmp = TempGguf::write("mtp-set-ctx", &tiny_qwen35_mtp_model(false));
    let mut ec = crate::EngineConfig::default();
    ec.sampling.temp = 0.0;
    ec.sampling.ignore_eos = true;
    ec.device.ctx = Some(infr_core::SizeSpec::Bytes(CTX as u64));
    let model = crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec))
        .expect("load synthetic MTP SeamModel");
    let head = load_mtp_head(model.gguf(), model.config()).expect("load synthetic MTP head");
    assert!(CTX < model.config().n_ctx_train);
    let (stats, _) =
        generate_mtp_spec_cpu_timed(&model, &head, "a", usize::MAX, None, |_| {}).expect("runs");
    assert!(stats.n_prompt + stats.n_gen <= CTX, "{stats:?}");
    assert!(stats.ctx_full, "{stats:?}");
}

/// Variant of [`tiny_qwen35_mtp_model`] whose trunk always predicts `eos_token_id` (`VOCAB - 1`):
/// zeroing `blk.0`'s residual projections keeps the trunk hidden equal to the all-`+1` embedding,
/// and placing `+1` only in the EOS column of `output.weight` makes EOS the strict argmax.
fn tiny_qwen35_mtp_eos_model() -> SyntheticModel {
    const NE: usize = 32;
    const VOCAB: usize = 16;
    let mut m = tiny_qwen35_mtp_model(false);
    for t in &mut m.tensors {
        let len: usize = t.shape.iter().product();
        match t.name.as_str() {
            "token_embd.weight" => t.fill = Fill::Exact(vec![1.0; len]),
            "blk.0.ssm_out.weight" | "blk.0.ffn_down.weight" => {
                t.fill = Fill::Exact(vec![0.0; len]);
            }
            "output.weight" => {
                let mut w = vec![0.0f32; NE * VOCAB];
                w[(VOCAB - 1) * NE..VOCAB * NE].fill(1.0);
                t.fill = Fill::Exact(w);
            }
            _ => {}
        }
    }
    m
}

fn load_tiny_mtp_eos(
    tag: &str,
    ctx_override: Option<usize>,
) -> (TempGguf, crate::SeamModel, super::MtpHeadWeights) {
    let tmp = TempGguf::write(tag, &tiny_qwen35_mtp_eos_model());
    let mut ec = crate::EngineConfig::default();
    ec.sampling.temp = 0.0;
    ec.sampling.ignore_eos = false;
    ec.device.ctx = ctx_override.map(|n| infr_core::SizeSpec::Bytes(n as u64));
    let model = crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec))
        .expect("load synthetic EOS MTP SeamModel");
    let head = load_mtp_head(model.gguf(), model.config()).expect("load synthetic EOS MTP head");
    (tmp, model, head)
}

#[test]
fn mtp_cpu_eos_before_budget_sets_natural_stop_without_ctx_full() {
    let (_tmp, model, head) = load_tiny_mtp_eos("mtp-eos-before-budget", None);
    let mut emitted = String::new();
    let (stats, _) = generate_mtp_spec_cpu_timed(&model, &head, "ab", 16, None, |p| {
        emitted.push_str(p);
    })
    .expect("runs");
    assert_eq!(stats.n_gen, 1, "{stats:?}");
    assert!(stats.natural_stop, "{stats:?}");
    assert!(!stats.ctx_full, "{stats:?}");
    assert!(emitted.is_empty(), "EOS token must not be streamed");
}

#[test]
fn mtp_cpu_eos_on_last_context_position_sets_natural_stop_without_ctx_full() {
    const CTX: usize = 16;
    let (_tmp, model, head) = load_tiny_mtp_eos("mtp-eos-last-ctx", Some(CTX));
    // Prompt of CTX - 2 leaves room for exactly one generated token under `reply_budget`.
    let prompt = "a".repeat(CTX - 2);
    let (stats, _) =
        generate_mtp_spec_cpu_timed(&model, &head, &prompt, 100, None, |_| {}).expect("runs");
    assert_eq!(stats.n_gen, 1, "{stats:?}");
    assert!(stats.natural_stop, "{stats:?}");
    assert!(!stats.ctx_full, "{stats:?}");
}

#[test]
fn mtp_cpu_budget_exhaustion_without_eos_leaves_natural_stop_false() {
    let (_tmp, model, head) = load_tiny_mtp("mtp-budget-exhausted", false);
    let (stats, _) =
        generate_mtp_spec_cpu_timed(&model, &head, "ab", 4, None, |_| {}).expect("runs");
    assert_eq!(stats.n_gen, 4, "{stats:?}");
    assert!(!stats.natural_stop, "{stats:?}");
    assert!(!stats.ctx_full, "{stats:?}");
}

/// A budget that ends on the context's last row is the limit, not the context; one token more is
/// the context.
#[test]
fn an_mtp_reply_budget_that_just_fits_is_not_cut_by_the_context() {
    const CTX: usize = 64;
    let tmp = TempGguf::write("mtp-exact-ctx", &tiny_qwen35_mtp_model(false));
    let mut ec = crate::EngineConfig::default();
    ec.sampling.temp = 0.0;
    ec.sampling.ignore_eos = true;
    ec.device.ctx = Some(infr_core::SizeSpec::Bytes(CTX as u64));
    let model = crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec))
        .expect("load synthetic MTP SeamModel");
    let head = load_mtp_head(model.gguf(), model.config()).expect("load synthetic MTP head");
    let room = CTX - model.encode("a").expect("encode").len() - 1;
    for (max_new, cut) in [(room, false), (room + 1, true)] {
        let (stats, _) =
            generate_mtp_spec_cpu_timed(&model, &head, "a", max_new, None, |_| {}).expect("runs");
        assert_eq!(
            (stats.n_gen, stats.ctx_full),
            (room, cut),
            "max_new {max_new}"
        );
    }
}

/// Every token of a reply, speculative or not, is told to the request with the bytes of text it
/// completed, and the first one is timed.
#[test]
fn a_generated_reply_tells_the_request_of_every_token() {
    use crate::sampling::{RequestCtx, RequestSampling};
    const MAX_NEW: usize = 6;
    let tmp = TempGguf::write("mtp-token-tap", &tiny_qwen35_mtp_model(false));
    let mut ec = crate::EngineConfig::default();
    ec.sampling.temp = 0.0;
    ec.sampling.ignore_eos = true;
    let model = crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec))
        .expect("load synthetic MTP SeamModel");
    let head = load_mtp_head(model.gguf(), model.config()).expect("load synthetic MTP head");
    for speculative in [false, true] {
        let req = RequestCtx::new(RequestSampling::default()).with_reply_tokens();
        assert_eq!(req.first_token(), None);
        let mut text = String::new();
        let on_piece = |p: &str| text.push_str(p);
        let stats = if speculative {
            generate_mtp_spec_cpu_timed(&model, &head, "a", MAX_NEW, Some(&req), on_piece)
                .expect("runs")
                .0
        } else {
            model
                .generate_cpu("a", MAX_NEW, Some(&req), on_piece)
                .expect("runs")
        };
        let tokens = req.take_reply_tokens();
        assert_eq!(tokens.len(), stats.n_gen, "speculative {speculative}");
        assert_eq!(
            tokens.iter().sum::<usize>(),
            text.len(),
            "speculative {speculative}"
        );
        assert!(req.first_token().is_some(), "speculative {speculative}");
    }
}

/// The binder for an [`Interrupted`] backend's weights.
fn upload_to(be: &Interrupted) -> Box<BindWeightFn<'_>> {
    Box::new(move |_name, tb, dt, _n| {
        let bytes = tb.materialize();
        let buf = be.cpu.alloc(bytes.len().max(1), BufferUsage::Weights)?;
        be.cpu.upload(buf.as_ref(), &bytes)?;
        Ok((buf, dt))
    })
}

/// The tokens [`stopped_spec_run`] asks for: more than its first cycle can commit.
const SPEC_ASKED: usize = 16;

/// One speculative run with the trunk on `trunk` and the head on `head_be`, so each has its own
/// count of forwards. Each forward of the head is one of the prime's catch-up, a drafted token or
/// a cycle's catch-up; each of the trunk, one of the prime's prefill or last row, or a cycle's
/// verify. `on_first` runs as the first piece of the reply arrives, inside the first cycle's
/// commit. Returns the run, the pieces streamed and the request.
fn stopped_spec_run(
    tag: &str,
    trunk: &Interrupted,
    head_be: &Interrupted,
    on_first: impl Fn(),
) -> (anyhow::Result<crate::GenStats>, usize, RequestCtx) {
    let (_tmp, model, head) = load_tiny_mtp(tag, false);
    let prompt_tokens = model.encode("ab").expect("encode");
    let budget = MtpBudget::of(&model, prompt_tokens.len(), SPEC_ASKED);
    let mut head_sess = MtpHeadSession::build(
        head_be,
        &*upload_to(head_be),
        model.gguf(),
        model.config(),
        model.engine_cfg(),
        &head,
        model.token_embd().expect("embedding table"),
        budget.max_ctx,
    )
    .expect("head session");
    let req = RequestCtx::new(RequestSampling::default());
    let mut pieces = 0;
    let mut trunk_state = None;
    let stats = generate_mtp_spec_core(
        trunk,
        &*upload_to(trunk),
        &model,
        &mut head_sess,
        &mut trunk_state,
        budget,
        &prompt_tokens,
        Some(&req),
        |_| {
            if pieces == 0 {
                on_first();
            }
            pieces += 1;
        },
    )
    .map(|(stats, _)| stats);
    (stats, pieces, req)
}

/// The reply a stop inside a forward of the second cycle leaves: what the first one streamed.
fn assert_the_reply_was_kept(run: (anyhow::Result<crate::GenStats>, usize, RequestCtx)) {
    let (stats, pieces, req) = run;
    let stats = stats.expect("a stopped generation returns what it had");
    assert!(infr_core::shutdown::shutdown_requested(), "no stop arrived");
    assert!(stats.n_gen > 0 && stats.n_gen < SPEC_ASKED, "{stats:?}");
    assert_eq!(stats.n_gen, pieces);
    assert!(req.cut_by_shutdown());
}

#[test]
fn a_stop_inside_an_mtp_draft_keeps_the_reply() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_inside_an_mtp_draft_keeps_the_reply",
        || {
            let trunk = Interrupted::new(Then::Aborts, usize::MAX);
            let head = Interrupted::new(Then::Aborts, usize::MAX);
            assert_the_reply_was_kept(stopped_spec_run("mtp-stop-draft", &trunk, &head, || {
                head.arm();
            }));
        },
    );
}

#[test]
fn a_stop_inside_an_mtp_verify_keeps_the_reply() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_inside_an_mtp_verify_keeps_the_reply",
        || {
            let trunk = Interrupted::new(Then::Aborts, usize::MAX);
            let head = Interrupted::new(Then::Aborts, usize::MAX);
            assert_the_reply_was_kept(stopped_spec_run("mtp-stop-verify", &trunk, &head, || {
                trunk.arm();
            }));
        },
    );
}

#[test]
fn a_stop_inside_an_mtp_catch_up_keeps_the_reply() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_inside_an_mtp_catch_up_keeps_the_reply",
        || {
            let trunk = Interrupted::new(Then::Aborts, usize::MAX);
            let head = Interrupted::new(Then::Aborts, usize::MAX);
            assert_the_reply_was_kept(stopped_spec_run("mtp-stop-catch-up", &trunk, &head, || {
                // The CPU backend drafts a token per forward, and the catch-up follows.
                head.arm_nth(DEFAULT_N_MAX + 1);
            }));
        },
    );
}

#[test]
fn a_stop_inside_the_mtp_prime_is_an_abort() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_inside_the_mtp_prime_is_an_abort",
        || {
            // The head's first forward is the prime's catch-up.
            let trunk = Interrupted::new(Then::Aborts, usize::MAX);
            let head = Interrupted::new(Then::Aborts, 1);
            let (stats, pieces, _) = stopped_spec_run("mtp-stop-prime", &trunk, &head, || {});
            let err = stats.expect_err("no token came");
            assert!(is_shutdown_abort(&*err), "{err:#}");
            assert_eq!(pieces, 0);
        },
    );
}

#[test]
fn an_mtp_forward_that_fails_while_the_server_stops_is_still_a_failure() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "an_mtp_forward_that_fails_while_the_server_stops_is_still_a_failure",
        || {
            let trunk = Interrupted::new(Then::Fails, usize::MAX);
            let head = Interrupted::new(Then::Aborts, usize::MAX);
            let (stats, pieces, _) =
                stopped_spec_run("mtp-stop-failure", &trunk, &head, || trunk.arm());
            assert!(pieces > 0, "the failure came after the first tokens");
            let err = stats.expect_err("the device was lost");
            assert!(!is_shutdown_abort(&*err), "{err:#}");
        },
    );
}

/// The reprime decodes one token past a prefill, so a stop during the prefill leaves it none.
#[test]
fn a_stop_during_an_mtp_reprimes_prefill_is_an_abort() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_during_an_mtp_reprimes_prefill_is_an_abort",
        || {
            let (_tmp, model, _) = load_tiny_mtp("mtp-stop-reprime", false);
            let be = Interrupted::new(Then::Finishes, 1);
            let tokens = model.encode("abcde").expect("encode");
            let err = run_prime_last(
                &be,
                &*upload_to(&be),
                None,
                model.gguf(),
                model.config(),
                model.engine_cfg(),
                model.embd(),
                &tokens,
                &mut None,
                64,
                false,
                None,
            )
            .expect_err("no token came");
            assert!(is_shutdown_abort(&*err), "{err:#}");
        },
    );
}

/// Recorded inputs of one `MtpHeadSession::forward` / `forward_draft` execution.
struct RecordedHeadCall {
    positions: Vec<i32>,
    e_raw: Vec<f32>,
    h_in: Vec<f32>,
    want_logits: bool,
}

/// CPU backend wrapper that records every `(positions, e_raw, h_in, want_logits)` passed to
/// `MtpHeadSession`'s graph before executing it on `CpuBackend`.
struct RecordingHeadBackend {
    cpu: infr_cpu::CpuBackend,
    calls: std::sync::Mutex<Vec<RecordedHeadCall>>,
}

impl RecordingHeadBackend {
    fn new() -> Self {
        Self {
            cpu: infr_cpu::CpuBackend::new(),
            calls: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn take_calls(&self) -> Vec<RecordedHeadCall> {
        std::mem::take(&mut *self.calls.lock().expect("lock calls"))
    }
}

impl Backend for RecordingHeadBackend {
    fn name(&self) -> &str {
        self.cpu.name()
    }
    fn eb_sample_stats(&self) -> bool {
        self.cpu.eb_sample_stats()
    }
    fn capabilities(&self) -> infr_core::backend::Capabilities {
        self.cpu.capabilities()
    }
    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        None
    }
    fn alloc(
        &self,
        bytes: usize,
        usage: BufferUsage,
    ) -> infr_core::Result<Box<dyn infr_core::backend::Buffer>> {
        self.cpu.alloc(bytes, usage)
    }
    fn upload(&self, dst: &dyn infr_core::backend::Buffer, src: &[u8]) -> infr_core::Result<()> {
        self.cpu.upload(dst, src)
    }
    fn download(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &mut [u8],
    ) -> infr_core::Result<()> {
        self.cpu.download(src, dst)
    }
    fn compile(
        &self,
        graph: &infr_core::graph::Graph,
    ) -> infr_core::Result<Box<dyn infr_core::backend::Plan>> {
        self.cpu.compile(graph)
    }
    fn execute(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> infr_core::Result<()> {
        use infr_core::tensor::TensorId;
        // `build_mtp_graph` always declares `e_raw = TensorId(0)`, `h_in = TensorId(1)`,
        // `positions = TensorId(2)`, and binds `TensorId(22)` iff `want_logits` is true
        // (`logits = 21`, `h_mtp = 22`; KV-only catch-up has `h_mtp = 21` and no `22`).
        let e_buf = bindings.get(TensorId(0)).expect("e_raw bound");
        let h_buf = bindings.get(TensorId(1)).expect("h_in bound");
        let p_buf = bindings.get(TensorId(2)).expect("positions bound");
        let mut e_raw = vec![0f32; e_buf.len_bytes() / 4];
        let mut h_in = vec![0f32; h_buf.len_bytes() / 4];
        let mut positions = vec![0i32; p_buf.len_bytes() / 4];
        self.cpu
            .download(e_buf, bytemuck::cast_slice_mut(&mut e_raw))?;
        self.cpu
            .download(h_buf, bytemuck::cast_slice_mut(&mut h_in))?;
        self.cpu
            .download(p_buf, bytemuck::cast_slice_mut(&mut positions))?;
        let want_logits = bindings.get(TensorId(22)).is_some();
        self.calls
            .lock()
            .expect("lock calls")
            .push(RecordedHeadCall {
                positions,
                e_raw,
                h_in,
                want_logits,
            });
        self.cpu.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::Result<()> {
        self.cpu.sync()
    }
}

fn upload_to_recording(be: &RecordingHeadBackend) -> Box<BindWeightFn<'_>> {
    Box::new(move |_name, tb, dt, _n| {
        let bytes = tb.materialize();
        let buf = be.cpu.alloc(bytes.len().max(1), BufferUsage::Weights)?;
        be.cpu.upload(buf.as_ref(), &bytes)?;
        Ok((buf, dt))
    })
}

fn decode_embd_token(e_row: &[f32], table: &[f32], ne: usize) -> u32 {
    table
        .chunks_exact(ne)
        .position(|row| row == e_row)
        .expect("e_raw must match an exact embedding table row") as u32
}

fn assert_slice_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() <= 1e-4,
            "{label}: element {i} mismatch: actual={a}, expected={b}"
        );
    }
}

/// Prime, cycle 1, cycle 2+, and reprime must feed `(t[pos], h[pos - 1])` at `pos` with
/// `n_past = committed.len() - 1`, matching `speculative-simple.cpp` with zero duplicate KV writes.
#[test]
fn mtp_draft_and_catchup_align_token_h_pos_across_prime_cycles_and_reprime() {
    let (_tmp, model, head) = load_tiny_mtp("mtp-align-cycles", false);
    let cfg = model.config();
    let ne = cfg.n_embd;
    let embd = model.token_embd().expect("token_embd");

    // Multi-token prompt (`p = 3`) with enough tokens (`max_new = 24`) to exercise prime,
    // cycle 1, cycle 2+, and at least one reprime (when rollback window + DEFAULT_N_MAX > 16).
    let prompt_tokens = model.encode("abc").expect("encode");
    let p = prompt_tokens.len();
    assert_eq!(p, 3);
    let max_new = 24;

    let cpu = infr_cpu::CpuBackend::new_with(model.engine_cfg().clone());
    let head_be = RecordingHeadBackend::new();
    let budget = MtpBudget::of(&model, p, max_new);
    let mut head_sess = MtpHeadSession::build(
        &head_be,
        &*upload_to_recording(&head_be),
        model.gguf(),
        cfg,
        model.engine_cfg(),
        &head,
        embd,
        budget.max_ctx,
    )
    .expect("head session");

    let trunk_bind: &BindWeightFn = &|_name, tb, dt, _n| match tb {
        crate::seam::WBytes::Mmap(tb) => Ok((cpu.map_weight(tb), dt)),
        other => {
            let v = other.materialize();
            let buf = cpu
                .alloc(v.len().max(1), BufferUsage::Weights)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            cpu.upload(buf.as_ref(), &v)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok((buf, dt))
        }
    };

    let mut out_text = String::new();
    let mut trunk_state = None;
    let (stats, _) = generate_mtp_spec_core(
        &cpu,
        trunk_bind,
        &model,
        &mut head_sess,
        &mut trunk_state,
        budget,
        &prompt_tokens,
        None,
        |piece| out_text.push_str(piece),
    )
    .expect("MTP core");
    assert_eq!(stats.n_gen, max_new);

    let mut ref_text = String::new();
    model
        .generate_cpu("abc", max_new, None, |piece| ref_text.push_str(piece))
        .expect("ref decode");
    assert_eq!(out_text, ref_text, "MTP must match target-only greedy");

    // Re-encode the full committed sequence and extract exact ground-truth target hidden states.
    let full: Vec<u32> = prompt_tokens
        .iter()
        .copied()
        .chain(model.encode(&out_text).expect("encode out"))
        .collect();
    assert_eq!(full.len(), p + max_new);
    let mut ref_state = None;
    let (_, h_tgt) = super::spec::trunk::run_verify(
        &cpu,
        trunk_bind,
        None,
        model.gguf(),
        cfg,
        model.engine_cfg(),
        model.embd(),
        &full,
        &mut ref_state,
        budget.max_ctx,
        None,
    )
    .expect("ground-truth target h");

    let calls = head_be.take_calls();
    assert!(calls.len() > 2, "expected prime + multiple cycles");

    // 1. Prime catch-up covers ONLY `0..p - 1` (`[0, 1]`), leaving `prompt[p - 1]` for cycle 1.
    let prime_call = &calls[0];
    assert!(!prime_call.want_logits, "call 0 must be prime catch_up");
    assert_eq!(
        prime_call.positions,
        vec![0, 1],
        "prime catch_up must cover 0..p-1, not 0..p"
    );
    assert_eq!(
        decode_embd_token(&prime_call.e_raw[..ne], embd, ne),
        full[0]
    );
    assert_slice_close(&prime_call.h_in[..ne], &vec![0.0; ne], "prime row 0 h");
    assert_eq!(
        decode_embd_token(&prime_call.e_raw[ne..2 * ne], embd, ne),
        full[1]
    );
    assert_slice_close(&prime_call.h_in[ne..2 * ne], &h_tgt[..ne], "prime row 1 h");

    // 2. Walk every cycle's draft block and optional catch-up.
    let mut idx = 1;
    let mut expected_pos0 = p - 1;
    let mut cycle_count = 0usize;
    while idx < calls.len() {
        cycle_count += 1;
        let step0 = &calls[idx];
        assert!(
            step0.want_logits,
            "cycle {cycle_count}: first call must be draft step 0"
        );
        assert_eq!(
            step0.positions,
            vec![expected_pos0 as i32],
            "cycle {cycle_count}: draft step 0 must start at committed.len() - 1 = {expected_pos0}"
        );
        assert_eq!(
            decode_embd_token(&step0.e_raw, embd, ne),
            full[expected_pos0],
            "cycle {cycle_count}: draft step 0 token must be committed[n_past]"
        );
        assert_slice_close(
            &step0.h_in,
            &h_tgt[(expected_pos0 - 1) * ne..expected_pos0 * ne],
            &format!("cycle {cycle_count} draft step 0 h"),
        );

        // Consume remaining self-chained draft steps of this cycle.
        let mut s = 1usize;
        while idx + s < calls.len()
            && calls[idx + s].want_logits
            && calls[idx + s].positions == vec![(expected_pos0 + s) as i32]
        {
            s += 1;
        }
        idx += s;

        // Optional catch-up (only present when accepted > 0).
        if idx < calls.len() && !calls[idx].want_logits {
            let cu = &calls[idx];
            let accepted = cu.positions.len();
            assert!(accepted > 0);
            let expected_cu_pos: Vec<i32> = (expected_pos0 + 1..=expected_pos0 + accepted)
                .map(|q| q as i32)
                .collect();
            assert_eq!(
                cu.positions, expected_cu_pos,
                "cycle {cycle_count}: catch_up must overwrite only accepted drafts at n_past+1..=n_past+accepted"
            );
            for (j, &pos_i32) in cu.positions.iter().enumerate() {
                let pos = pos_i32 as usize;
                assert_eq!(
                    decode_embd_token(&cu.e_raw[j * ne..(j + 1) * ne], embd, ne),
                    full[pos],
                    "cycle {cycle_count} catch_up row {j} token"
                );
                assert_slice_close(
                    &cu.h_in[j * ne..(j + 1) * ne],
                    &h_tgt[(pos - 1) * ne..pos * ne],
                    &format!("cycle {cycle_count} catch_up row {j} h"),
                );
            }
            expected_pos0 += accepted + 1;
            idx += 1;
        } else {
            // accepted == 0: no catch_up call, next cycle starts at expected_pos0 + 1.
            expected_pos0 += 1;
        }
    }
    assert!(
        cycle_count >= 12,
        "expected >= 12 cycles so reprime is exercised (got {cycle_count})"
    );

    // 3. Single-token prompt (`p = 1`): prime must skip catch_up, and cycle 1 draft step 0
    //    must start at `pos = 0` with `(t_0, zeros)`.
    let prompt1 = model.encode("a").expect("encode");
    assert_eq!(prompt1.len(), 1);
    let head_be1 = RecordingHeadBackend::new();
    let budget1 = MtpBudget::of(&model, 1, 4);
    let mut head_sess1 = MtpHeadSession::build(
        &head_be1,
        &*upload_to_recording(&head_be1),
        model.gguf(),
        cfg,
        model.engine_cfg(),
        &head,
        embd,
        budget1.max_ctx,
    )
    .expect("head session p=1");
    let mut trunk_state1 = None;
    generate_mtp_spec_core(
        &cpu,
        trunk_bind,
        &model,
        &mut head_sess1,
        &mut trunk_state1,
        budget1,
        &prompt1,
        None,
        |_| {},
    )
    .expect("MTP core p=1");
    let calls1 = head_be1.take_calls();
    assert!(
        calls1[0].want_logits,
        "p=1 must skip prime catch_up and start directly with draft step 0"
    );
    assert_eq!(calls1[0].positions, vec![0]);
    assert_eq!(decode_embd_token(&calls1[0].e_raw, embd, ne), prompt1[0]);
    assert_slice_close(&calls1[0].h_in, &vec![0.0; ne], "p=1 draft step 0 h");
}

/// When a GGUF ships `nextn.embed_tokens.weight`, `MtpHeadSession` must resolve and use it on
/// host-path `forward`/`catch_up`/`draft`/`draft_stochastic` instead of the fallback `token_embd`,
/// and fall back to `token_embd` when `nextn.embed_tokens.weight` is absent.
#[test]
fn mtp_head_session_prefers_own_embed_tokens_and_falls_back_to_token_embd() {
    const NE: usize = 32;
    const VOCAB: usize = 16;

    // 1. Model WITH distinct `blk.1.nextn.embed_tokens.weight`.
    let mut with_own = tiny_qwen35_mtp_model(false);
    let own_values = synth_values(NE * VOCAB, 999, 2.0);
    with_own.tensors.push(TensorSpec::new(
        "blk.1.nextn.embed_tokens.weight",
        vec![NE, VOCAB],
        Fill::Exact(own_values.clone()),
    ));
    let tmp = TempGguf::write("mtp-own-embed", &with_own);
    let mut ec = crate::EngineConfig::default();
    ec.sampling.temp = 0.0;
    ec.sampling.ignore_eos = true;
    let model =
        crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec)).expect("load own-embed model");
    let head = load_mtp_head(model.gguf(), model.config()).expect("load own-embed head");
    assert!(head.embed_tokens.is_some());

    let resolved = super::resolve_own_embed_table(model.gguf(), &head)
        .expect("resolve_own_embed_table")
        .expect("own table present");
    assert_eq!(resolved, own_values);
    let trunk_embd = model.token_embd().expect("token_embd");
    assert_ne!(resolved, trunk_embd);

    let cpu = infr_cpu::CpuBackend::new();
    let cfg = model.config();
    let poisoned_fallback = vec![0.0f32; NE * VOCAB];

    // Two sessions: one passed `token_embd`, one passed a zeroed fallback. Both must resolve
    // `nextn.embed_tokens` and produce bit-identical `catch_up`, `draft`, and `draft_stochastic`.
    let mut s_main = MtpHeadSession::new_cpu(
        &cpu,
        model.gguf(),
        cfg,
        model.engine_cfg(),
        &head,
        trunk_embd,
        16,
    )
    .expect("session with trunk fallback");
    let mut s_poison = MtpHeadSession::new_cpu(
        &cpu,
        model.gguf(),
        cfg,
        model.engine_cfg(),
        &head,
        &poisoned_fallback,
        16,
    )
    .expect("session with poisoned fallback");

    let h0 = synth_values(NE, 77, 0.5);
    super::catch_up(&mut s_main, &[0], &h0, 0).expect("catch_up main");
    super::catch_up(&mut s_poison, &[0], &h0, 0).expect("catch_up poison");
    let d_main = super::draft(&mut s_main, 1, &h0, 1, super::DEFAULT_P_MIN, 3).expect("draft");
    let d_poison =
        super::draft(&mut s_poison, 1, &h0, 1, super::DEFAULT_P_MIN, 3).expect("draft poison");
    assert_eq!(
        d_main, d_poison,
        "host draft must use nextn.embed_tokens, ignoring fallback token_embd"
    );

    let sampler = crate::sampling::Sampler {
        temp: 0.7,
        top_k: 8,
        top_p: 0.95,
        min_p: 0.0,
    };
    let mut rng_a = 12345u64;
    let mut rng_b = 12345u64;
    let ds_main = super::draft_stochastic(&mut s_main, 1, &h0, 1, 3, sampler, None, &mut rng_a)
        .expect("draft_stochastic main");
    let ds_poison = super::draft_stochastic(&mut s_poison, 1, &h0, 1, 3, sampler, None, &mut rng_b)
        .expect("draft_stochastic poison");
    assert_eq!(
        ds_main, ds_poison,
        "host draft_stochastic must use nextn.embed_tokens, ignoring fallback token_embd"
    );

    // Confirm the exact `e_raw` bytes uploaded to the head graph are from `nextn.embed_tokens`.
    let rec = RecordingHeadBackend::new();
    let mut s_rec = MtpHeadSession::build(
        &rec,
        &*upload_to_recording(&rec),
        model.gguf(),
        cfg,
        model.engine_cfg(),
        &head,
        trunk_embd,
        16,
    )
    .expect("recording session");
    super::catch_up(&mut s_rec, &[2], &h0, 0).expect("catch_up rec");
    let calls = rec.take_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].e_raw,
        own_values[2 * NE..3 * NE],
        "head must upload nextn.embed_tokens row, not trunk token_embd"
    );

    // When a Vulkan device is available, also verify host-path `draft` and device-path
    // `draft_chain` agree on `nextn.embed_tokens`.
    #[cfg(vulkan_backend)]
    if let Ok(vk) = infr_vulkan::VulkanBackend::new() {
        let mut vk_draft = MtpHeadSession::new_vulkan(
            &vk,
            model.gguf(),
            cfg,
            model.engine_cfg(),
            &head,
            &poisoned_fallback,
            16,
        )
        .expect("vk draft session");
        if vk_draft.can_draft_chain() {
            let mut vk_chain = MtpHeadSession::new_vulkan(
                &vk,
                model.gguf(),
                cfg,
                model.engine_cfg(),
                &head,
                &poisoned_fallback,
                16,
            )
            .expect("vk chain session");
            super::catch_up(&mut vk_draft, &[0], &h0, 0).expect("vk catch_up draft");
            super::catch_up(&mut vk_chain, &[0], &h0, 0).expect("vk catch_up chain");
            let host_ids: Vec<u32> =
                super::draft(&mut vk_draft, 1, &h0, 1, super::DEFAULT_P_MIN, 3)
                    .expect("vk host draft")
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect();
            let chain_ids = vk_chain.draft_chain(1, &h0, 1, 3).expect("vk draft_chain");
            assert_eq!(
                host_ids, chain_ids,
                "host draft and device draft_chain must agree when nextn.embed_tokens is present"
            );
        }
    }

    // 2. Model WITHOUT `nextn.embed_tokens.weight`: must fall back to `token_embd`.
    let (_tmp_no, model_no, head_no) = load_tiny_mtp("mtp-fallback-embed", false);
    assert!(head_no.embed_tokens.is_none());
    assert!(
        super::resolve_own_embed_table(model_no.gguf(), &head_no)
            .expect("resolve absent")
            .is_none()
    );
    let embd_no = model_no.token_embd().expect("token_embd no-own");
    let rec_no = RecordingHeadBackend::new();
    let mut s_rec_no = MtpHeadSession::build(
        &rec_no,
        &*upload_to_recording(&rec_no),
        model_no.gguf(),
        model_no.config(),
        model_no.engine_cfg(),
        &head_no,
        embd_no,
        16,
    )
    .expect("recording fallback session");
    super::catch_up(&mut s_rec_no, &[2], &h0, 0).expect("catch_up fallback");
    let calls_no = rec_no.take_calls();
    assert_eq!(calls_no.len(), 1);
    assert_eq!(
        calls_no[0].e_raw,
        embd_no[2 * NE..3 * NE],
        "head must fall back to token_embd when nextn.embed_tokens is absent"
    );
}

/// `RequestCtx` sampling overrides (`logit_bias`, repetition/presence/frequency penalties,
/// `min_p`, `logprobs`, deterministic `seed`, and `natural_stop`) propagate through the MTP
/// draft-verify loop and match target-only CPU decode.
#[test]
fn mtp_request_ctx_penalties_logit_bias_logprobs_and_deterministic_seed() {
    let (_tmp, model, head) = load_tiny_mtp("mtp-req-ctx", false);
    let max_new = 10;

    // 1. `logit_bias` + `logprobs` in greedy mode must match plain target-only CPU decode.
    let bias_sampling = RequestSampling {
        temp: Some(0.0),
        logit_bias: vec![(3, 50.0)],
        logprobs: Some(3),
        ..Default::default()
    };
    let req_ref = RequestCtx::new(bias_sampling.clone());
    let mut ref_out = String::new();
    model
        .generate_cpu("abc", max_new, Some(&req_ref), |p| ref_out.push_str(p))
        .expect("ref logit_bias decode");
    let ref_lps = req_ref.take_logprobs();

    let req_mtp = RequestCtx::new(bias_sampling);
    let mut mtp_out = String::new();
    let (stats, _) =
        generate_mtp_spec_cpu_timed(&model, &head, "abc", max_new, Some(&req_mtp), |p| {
            mtp_out.push_str(p);
        })
        .expect("mtp logit_bias decode");
    let mtp_lps = req_mtp.take_logprobs();
    assert_eq!(stats.n_gen, max_new);
    assert_eq!(mtp_out, ref_out, "MTP must honour RequestCtx logit_bias");
    assert_eq!(
        mtp_lps.len(),
        max_new,
        "MTP must record one logprob per token"
    );
    assert_eq!(mtp_lps.len(), ref_lps.len());
    for (i, (m, r)) in mtp_lps.iter().zip(&ref_lps).enumerate() {
        assert_eq!(m.token, r.token, "logprob[{i}] token mismatch");
        assert!(
            (m.logprob - r.logprob).abs() < 1e-4,
            "logprob[{i}] value mismatch: mtp={} ref={}",
            m.logprob,
            r.logprob
        );
        assert_eq!(m.top.len(), 3, "top_logprobs count");
    }

    // 2. Repetition + presence + frequency penalties in greedy mode must match plain CPU decode.
    let pen_sampling = RequestSampling {
        temp: Some(0.0),
        repeat_penalty: Some(1.5),
        repeat_last_n: Some(16),
        presence_penalty: Some(0.8),
        frequency_penalty: Some(0.4),
        ..Default::default()
    };
    let req_pen_ref = RequestCtx::new(pen_sampling.clone());
    let mut ref_pen = String::new();
    model
        .generate_cpu("abc", max_new, Some(&req_pen_ref), |p| ref_pen.push_str(p))
        .expect("ref penalties decode");

    let req_pen_mtp = RequestCtx::new(pen_sampling);
    let mut mtp_pen = String::new();
    generate_mtp_spec_cpu_timed(&model, &head, "abc", max_new, Some(&req_pen_mtp), |p| {
        mtp_pen.push_str(p);
    })
    .expect("mtp penalties decode");
    assert_eq!(
        mtp_pen, ref_pen,
        "MTP must honour RequestCtx repeat/presence/frequency penalties"
    );

    // 3. Stochastic mode with `temp > 0`, `min_p`, and fixed `seed` must be deterministic across
    //    repeated runs.
    let stoch_sampling = RequestSampling {
        temp: Some(0.8),
        top_k: Some(8),
        top_p: Some(0.95),
        min_p: Some(0.05),
        seed: Some(4242),
        ..Default::default()
    };
    let mut run_a = String::new();
    let req_a = RequestCtx::new(stoch_sampling.clone());
    generate_mtp_spec_cpu_timed(&model, &head, "abc", max_new, Some(&req_a), |p| {
        run_a.push_str(p);
    })
    .expect("stochastic run A");

    let mut run_b = String::new();
    let req_b = RequestCtx::new(stoch_sampling);
    generate_mtp_spec_cpu_timed(&model, &head, "abc", max_new, Some(&req_b), |p| {
        run_b.push_str(p);
    })
    .expect("stochastic run B");
    assert_eq!(
        run_a, run_b,
        "stochastic MTP with fixed RequestCtx seed must be deterministic"
    );

    // 4. `natural_stop` is `true` when EOS (token 15) is forced via `logit_bias` with
    //    `ignore_eos = false`.
    let tmp_eos = TempGguf::write("mtp-natural-stop", &tiny_qwen35_mtp_model(false));
    let mut ec_eos = crate::EngineConfig::default();
    ec_eos.sampling.temp = 0.0;
    ec_eos.sampling.ignore_eos = false;
    let model_eos = crate::SeamModel::load_with(tmp_eos.path(), None, Arc::new(ec_eos))
        .expect("load eos model");
    let head_eos = load_mtp_head(model_eos.gguf(), model_eos.config()).expect("load eos head");
    let eos_id = model_eos.config().eos.expect("eos id");
    let req_eos = RequestCtx::new(RequestSampling {
        temp: Some(0.0),
        logit_bias: vec![(eos_id, 100.0)],
        ..Default::default()
    });
    let (eos_stats, _) = generate_mtp_spec_cpu_timed(
        &model_eos,
        &head_eos,
        "abc",
        max_new,
        Some(&req_eos),
        |_| {},
    )
    .expect("eos mtp decode");
    assert!(
        eos_stats.natural_stop,
        "hitting EOS must set natural_stop = true"
    );
    assert_eq!(eos_stats.n_gen, 1, "must stop immediately on EOS");
}

/// `kv_bytes_estimate_fmt` includes the MTP head's 1-layer KV cache and `build_embed_chain_buf`,
/// head allocation refusal returns `Err` cleanly, and (when a Vulkan GPU is present) `DenseSeamChat`
/// shares one persistent session across repeated MTP turns and `generate_constrained` without
/// leaking `BdaWeightArena` memory.
#[test]
fn mtp_head_cache_kv_estimate_and_session_reuse() {
    let (_tmp, model, head) = load_tiny_mtp("mtp-cache-est", false);
    let cfg = model.config();

    // `kv_bytes_estimate_fmt` must add both the head's 1-layer f16 KV cache and
    // `mtp_embed_chain_bytes` (`build_embed_chain_buf`) on top of the trunk estimate.
    let mut with_embed_chain = cfg.clone();
    with_embed_chain.mtp_embed_chain_bytes = 4096;
    let mut without_nextn = cfg.clone();
    without_nextn.n_layer_nextn = 0;
    without_nextn.mtp_embed_chain_bytes = 0;
    let want_ctx = 64usize;
    let with_est = crate::seam::kv_bytes_estimate_fmt(
        &with_embed_chain,
        want_ctx,
        false,
        32,
        crate::seam::KvAlign::NONE,
        infr_core::DType::F16,
        infr_core::DType::F16,
    );
    let without_est = crate::seam::kv_bytes_estimate_fmt(
        &without_nextn,
        want_ctx,
        false,
        32,
        crate::seam::KvAlign::NONE,
        infr_core::DType::F16,
        infr_core::DType::F16,
    );
    let expected_delta = (2 * want_ctx * cfg.n_kv * cfg.head_dim * 2
        + with_embed_chain.mtp_embed_chain_bytes) as u64;
    assert_eq!(
        with_est - without_est,
        expected_delta,
        "kv_bytes_estimate_fmt must account for MTP head KV + build_embed_chain_buf"
    );

    // Allocation refusal during head build returns an Err cleanly (no panic).
    struct RefusingAllocBackend;
    impl Backend for RefusingAllocBackend {
        fn name(&self) -> &'static str {
            "refuse-alloc"
        }
        fn capabilities(&self) -> infr_core::backend::Capabilities {
            infr_core::backend::Capabilities::default()
        }
        fn memory(&self) -> Option<&dyn infr_core::DeviceMemory> {
            None
        }
        fn sync(&self) -> infr_core::Result<()> {
            Ok(())
        }
        fn alloc(
            &self,
            _bytes: usize,
            _usage: BufferUsage,
        ) -> infr_core::Result<Box<dyn infr_core::backend::Buffer>> {
            Err(infr_core::Error::Backend("simulated VRAM refusal".into()))
        }
        fn upload(
            &self,
            _buf: &dyn infr_core::backend::Buffer,
            _data: &[u8],
        ) -> infr_core::Result<()> {
            Ok(())
        }
        fn download(
            &self,
            _buf: &dyn infr_core::backend::Buffer,
            _data: &mut [u8],
        ) -> infr_core::Result<()> {
            Ok(())
        }
        fn compile(
            &self,
            _graph: &infr_core::graph::Graph,
        ) -> infr_core::Result<Box<dyn infr_core::backend::Plan>> {
            Err(infr_core::Error::Backend("unused".into()))
        }
        fn execute(
            &self,
            _plan: &dyn infr_core::backend::Plan,
            _bindings: &infr_core::backend::Bindings<'_>,
        ) -> infr_core::Result<()> {
            Err(infr_core::Error::Backend("unused".into()))
        }
    }
    let refuse_be = RefusingAllocBackend;
    let refuse_bind: &BindWeightFn =
        &|_name, _tb, _dt, _n| Err(anyhow::anyhow!("simulated weight alloc refusal"));
    assert!(
        super::MtpHeadCache::build(&refuse_be, refuse_bind, model.gguf(), cfg, &head, 32).is_err(),
        "head alloc refusal must return Err cleanly"
    );

    // On a Vulkan GPU, verify cached repeated MTP turns and constrained↔MTP switching on
    // `DenseSeamChat` share one backend without leaking weight memory across turns.
    #[cfg(vulkan_backend)]
    if let Ok(vk) = infr_vulkan::VulkanBackend::new() {
        let mut cache = super::MtpVulkanCache::default();
        let prompt = model.encode("abc").expect("encode");
        let mut turn1 = String::new();
        super::generate_mtp_spec_vulkan_timed_on_cached(
            &vk,
            &mut cache,
            &model,
            &head,
            &prompt,
            8,
            None,
            |p| turn1.push_str(p),
        )
        .expect("cached turn 1");
        let mut turn2 = String::new();
        super::generate_mtp_spec_vulkan_timed_on_cached(
            &vk,
            &mut cache,
            &model,
            &head,
            &prompt,
            8,
            None,
            |p| turn2.push_str(p),
        )
        .expect("cached turn 2");
        assert_eq!(turn1, turn2, "cached repeated MTP turns must match");

        // `DenseSeamChat` with `spec.mtp = true`: repeated MTP turns + constrained turn + MTP turn.
        let mut ec_mtp = crate::EngineConfig::default();
        ec_mtp.sampling.temp = 0.0;
        ec_mtp.sampling.ignore_eos = true;
        ec_mtp.spec.mtp = true;
        let tmp_chat = TempGguf::write("mtp-chat-switch", &tiny_qwen35_mtp_model(false));
        let chat_model = crate::SeamModel::load_with(tmp_chat.path(), None, Arc::new(ec_mtp))
            .expect("load mtp chat model");
        let mut chat = crate::chat::DenseSeamChat::new(chat_model);
        let mut a = String::new();
        crate::chat::ChatModel::generate(&mut chat, "abc", 6, None, &mut |p| a.push_str(p))
            .expect("DenseSeamChat MTP turn 1");
        let mut b = String::new();
        crate::chat::ChatModel::generate(&mut chat, "abc", 6, None, &mut |p| b.push_str(p))
            .expect("DenseSeamChat MTP turn 2");
        assert_eq!(a, b, "DenseSeamChat repeated MTP turns must match");
    }
}

/// `mtp_enabled()` is enabled, and token-by-token MTP draft tokens + probabilities agree across
/// CPU and Vulkan (when a GPU is present) and match target-only greedy decode.
#[test]
fn mtp_enabled_and_token_by_token_draft_parity_cpu_and_vulkan() {
    assert!(super::mtp_enabled(), "mtp_enabled() must return true");
    let (_tmp, model, head) = load_tiny_mtp("mtp-draft-parity", false);
    let cfg = model.config();
    let ne = cfg.n_embd;
    let prompt_tokens = model.encode("abc").expect("encode");
    let p = prompt_tokens.len();
    let n_max = 4usize;
    let max_ctx = p + n_max + 8;

    let (_logits, h_rows) = model
        .verify_logits_and_h_cpu(&prompt_tokens)
        .expect("verify_logits_and_h_cpu");
    let mut shifted_h = vec![0f32; (p - 1) * ne];
    if p > 2 {
        shifted_h[ne..].copy_from_slice(&h_rows[..(p - 2) * ne]);
    }
    let id_last = prompt_tokens[p - 1];
    let pending_h = &h_rows[(p - 2) * ne..(p - 1) * ne];

    let cpu = infr_cpu::CpuBackend::new();
    let mut cpu_sess = MtpHeadSession::new_cpu(
        &cpu,
        model.gguf(),
        cfg,
        model.engine_cfg(),
        &head,
        model.token_embd().expect("embd"),
        max_ctx,
    )
    .expect("cpu head session");
    super::catch_up(&mut cpu_sess, &prompt_tokens[..p - 1], &shifted_h, 0).expect("cpu catch_up");
    let cpu_drafted = super::draft(
        &mut cpu_sess,
        id_last,
        pending_h,
        p - 1,
        super::DEFAULT_P_MIN,
        n_max,
    )
    .expect("cpu draft");
    assert_eq!(cpu_drafted.len(), n_max);
    for &(id, prob) in &cpu_drafted {
        assert!((id as usize) < cfg.vocab);
        assert!(prob.is_finite() && (0.0..=1.0).contains(&prob));
    }

    // Synthetic CPU greedy identity against target-only decode.
    let mut ref_cpu = String::new();
    model
        .generate_cpu("abc", 12, None, |piece| ref_cpu.push_str(piece))
        .expect("ref cpu");
    let mut spec_cpu = String::new();
    generate_mtp_spec_cpu_timed(&model, &head, "abc", 12, None, |piece| {
        spec_cpu.push_str(piece);
    })
    .expect("spec cpu");
    assert_eq!(
        spec_cpu, ref_cpu,
        "synthetic CPU MTP must match target-only greedy"
    );

    // When a Vulkan GPU is present, verify token-by-token draft ids + probs and full greedy loop.
    #[cfg(vulkan_backend)]
    if let Ok(vk) = infr_vulkan::VulkanBackend::new() {
        let mut vk_sess = MtpHeadSession::new_vulkan(
            &vk,
            model.gguf(),
            cfg,
            model.engine_cfg(),
            &head,
            model.token_embd().expect("embd"),
            max_ctx,
        )
        .expect("vk head session");
        super::catch_up(&mut vk_sess, &prompt_tokens[..p - 1], &shifted_h, 0).expect("vk catch_up");
        let vk_drafted = super::draft(
            &mut vk_sess,
            id_last,
            pending_h,
            p - 1,
            super::DEFAULT_P_MIN,
            n_max,
        )
        .expect("vk draft");
        assert_eq!(vk_drafted.len(), cpu_drafted.len());
        for (i, (&(cid, cp), &(vid, vp))) in cpu_drafted.iter().zip(&vk_drafted).enumerate() {
            assert_eq!(cid, vid, "draft token[{i}] CPU vs Vulkan mismatch");
            assert!(
                (cp - vp).abs() < 1e-3,
                "draft prob[{i}] CPU={cp} vs Vulkan={vp} mismatch"
            );
        }

        let mut spec_vk = String::new();
        super::generate_mtp_spec_vulkan(&model, &head, "abc", 12, None, |piece| {
            spec_vk.push_str(piece);
        })
        .expect("spec vk");
        assert_eq!(
            spec_vk, ref_cpu,
            "synthetic Vulkan MTP must match target-only greedy"
        );
    }
}

fn assert_step_uses_inplace_qg(ops: &[infr_core::graph::Op], nh: usize, hd: usize, steps: usize) {
    use infr_core::graph::{Activation, Op};

    let qrow = nh * hd;
    let qg_stride = (nh * 2 * hd) as u32;
    let qg_block = (2 * hd) as u32;

    // Only the bridge `[e_norm | h_norm]` concat uses `Op::CopyStrided` (2 ops per step).
    let copy_strided_count = ops
        .iter()
        .filter(|op| matches!(op, Op::CopyStrided { .. }))
        .count();
    assert_eq!(
        copy_strided_count,
        2 * steps,
        "MTP attention must not emit Op::CopyStrided for the qg split"
    );

    let q_proj_dsts: Vec<infr_core::tensor::TensorId> = ops
        .iter()
        .filter_map(|op| match *op {
            Op::Linear { dst, out_f, .. } if out_f == qg_stride => Some(dst),
            _ => None,
        })
        .collect();
    assert_eq!(q_proj_dsts.len(), steps, "expected one w.q Linear per step");

    for op in ops {
        if let Op::CopyStrided { src, .. } = *op {
            assert!(
                !q_proj_dsts.contains(&src),
                "CopyStrided must not read from qg ({src:?})"
            );
        }
    }

    let strided_q_ropes: Vec<_> = ops
        .iter()
        .filter_map(|op| match *op {
            Op::QkNormRope {
                x,
                x_stride,
                x_off,
                x_head_stride,
                n_head,
                head_dim,
                ..
            } if q_proj_dsts.contains(&x) => {
                Some((x_stride, x_off, x_head_stride, n_head, head_dim))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        strided_q_ropes.len(),
        steps,
        "expected one strided QkNormRope reading qg per step"
    );
    for &(x_stride, x_off, x_head_stride, n_head, head_dim) in &strided_q_ropes {
        assert_eq!(n_head, nh as u32);
        assert_eq!(head_dim, hd as u32);
        assert_eq!(x_stride, qg_stride);
        assert_eq!(x_off, 0);
        assert_eq!(x_head_stride, 0);
    }

    let strided_gates: Vec<_> = ops
        .iter()
        .filter_map(|op| match *op {
            Op::GatedAct {
                gate,
                nff,
                act: Activation::Sigmoid,
                up_off,
                up_stride,
                gate_stride,
                gate_block_width,
                ..
            } => Some((gate, nff, up_off, up_stride, gate_stride, gate_block_width)),
            _ => None,
        })
        .collect();
    assert_eq!(
        strided_gates.len(),
        steps,
        "expected one Sigmoid GatedAct per step"
    );
    for (idx, &(gate, nff, up_off, up_stride, gate_stride, gate_block_width)) in
        strided_gates.iter().enumerate()
    {
        assert_eq!(gate, q_proj_dsts[idx]);
        assert_eq!(nff, qrow as u32);
        assert_eq!(up_off, 0);
        assert_eq!(up_stride, 0);
        assert_eq!(gate_stride, qg_stride);
        assert_eq!(gate_block_width, qg_block);
    }
}

/// The MTP head attention graph (`build_mtp_graph` for single/multi-row and
/// `build_mtp_draft_chain_graph` for unrolled drafting) must read `qg` in place via strided
/// `QkNormRope` and `GatedAct` instead of splitting `qg` with per-head `Op::CopyStrided`.
#[test]
fn mtp_attention_reads_qg_in_place_without_copy_strided() {
    let tmp = TempGguf::write(
        "mtp-inplace-qg-graph",
        &qwen35_mtp_model_with(64, 4, 2, 256, 64, false),
    );
    let model =
        crate::SeamModel::load_with(tmp.path(), None, Arc::new(crate::EngineConfig::default()))
            .expect("load gqa mtp");
    let cfg = model.config();
    assert_eq!(
        (cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rope_dim),
        (4, 2, 256, 64)
    );
    let wspecs = [(infr_core::tensor::DType::F32, 32); 16];

    for rows in [1usize, 4usize] {
        let (g, _) = super::build_mtp_graph(cfg, &wspecs, 32, rows, 0, false, true);
        assert_step_uses_inplace_qg(&g.ops, cfg.n_head, cfg.head_dim, 1);
    }
    let (chain, _) =
        super::build_mtp_draft_chain_graph(cfg, &wspecs, infr_core::tensor::DType::F32, 32, 3, 0);
    assert_step_uses_inplace_qg(&chain.ops, cfg.n_head, cfg.head_dim, 3);
}

/// Rewrite a built MTP graph's in-place strided `qg` reads back into the previous explicit
/// per-head `Op::CopyStrided` split (`qg -> q, gate_a`) followed by packed `QkNormRope` and
/// packed `GatedAct`, keeping every other op, tensor, and KV write identical.
fn rewrite_qg_to_split_reference(
    g: &mut infr_core::graph::Graph,
    nh: usize,
    hd: usize,
    rows: usize,
) {
    use infr_core::graph::{Activation, Op};
    use infr_core::tensor::{DType, TensorDesc};

    let qrow = nh * hd;
    let shape = if rows > 1 {
        vec![rows, qrow]
    } else {
        vec![qrow]
    };
    let q_buf = g.internal(TensorDesc::new(shape.clone(), DType::F32));
    let gate_buf = g.internal(TensorDesc::new(shape, DType::F32));

    let old_ops = std::mem::take(&mut g.ops);
    let mut saw_q_rope = false;
    let mut saw_gate_act = false;
    for op in old_ops {
        match op {
            Op::QkNormRope {
                x,
                weight,
                positions,
                dst,
                rows: op_rows,
                n_head,
                head_dim,
                rope_dim,
                theta,
                eps,
                freq_factors,
                x_stride,
                x_off,
                x_head_stride,
            } if x_stride > 0 => {
                assert_eq!(x_stride, (nh * 2 * hd) as u32);
                assert_eq!((x_off, x_head_stride), (0, 0));
                for h in 0..nh {
                    g.push(Op::CopyStrided {
                        src: x,
                        src_off: (h * 2 * hd) as u32,
                        src_stride: (nh * 2 * hd) as u32,
                        dst: q_buf,
                        dst_off: (h * hd) as u32,
                        dst_stride: (nh * hd) as u32,
                        rows: op_rows,
                        n: hd as u32,
                    });
                    g.push(Op::CopyStrided {
                        src: x,
                        src_off: (h * 2 * hd + hd) as u32,
                        src_stride: (nh * 2 * hd) as u32,
                        dst: gate_buf,
                        dst_off: (h * hd) as u32,
                        dst_stride: (nh * hd) as u32,
                        rows: op_rows,
                        n: hd as u32,
                    });
                }
                g.push(Op::QkNormRope {
                    x: q_buf,
                    weight,
                    positions,
                    dst,
                    rows: op_rows,
                    n_head,
                    head_dim,
                    rope_dim,
                    theta,
                    eps,
                    freq_factors,
                    x_stride: 0,
                    x_off: 0,
                    x_head_stride: 0,
                });
                saw_q_rope = true;
            }
            Op::GatedAct {
                up,
                dst,
                rows: op_rows,
                nff,
                act: Activation::Sigmoid,
                up_off,
                up_stride,
                gate_stride,
                gate_block_width,
                swiglu_clamp,
                ..
            } if gate_block_width > 0 => {
                assert_eq!(gate_stride, (nh * 2 * hd) as u32);
                assert_eq!(gate_block_width, (2 * hd) as u32);
                g.push(Op::GatedAct {
                    gate: gate_buf,
                    up,
                    dst,
                    rows: op_rows,
                    nff,
                    act: Activation::Sigmoid,
                    up_off,
                    up_stride,
                    gate_stride: 0,
                    gate_block_width: 0,
                    swiglu_clamp,
                });
                saw_gate_act = true;
            }
            other => g.push(other),
        }
    }
    assert!(
        saw_q_rope && saw_gate_act,
        "expected strided Q ops to rewrite"
    );
}

struct SplitRefHead<'a> {
    be: &'a dyn Backend,
    cfg: &'a crate::Config,
    wbufs: Vec<Box<dyn infr_core::backend::Buffer>>,
    wspecs: Vec<(infr_core::tensor::DType, usize)>,
    k_cache: Box<dyn infr_core::backend::Buffer>,
    v_cache: Box<dyn infr_core::backend::Buffer>,
    max_ctx: usize,
    embed: &'a [f32],
}

impl<'a> SplitRefHead<'a> {
    fn new(
        be: &'a dyn Backend,
        bind_weight: &BindWeightFn,
        model: &'a crate::SeamModel,
        head: &super::MtpHeadWeights,
        max_ctx: usize,
    ) -> Self {
        let cfg = model.config();
        let (wbufs, wspecs, wscales) =
            super::upload_mtp_head_bufs(be, bind_weight, model.gguf(), cfg, head)
                .expect("upload_mtp_head_bufs");
        assert!(
            wscales.iter().all(Option::is_none),
            "synthetic test weights must not carry scale factors"
        );
        let kvrow = cfg.n_kv * cfg.head_dim;
        let k_cache = be
            .alloc(max_ctx * kvrow * 2, BufferUsage::KvCache)
            .expect("k_cache");
        let v_cache = be
            .alloc(max_ctx * kvrow * 2, BufferUsage::KvCache)
            .expect("v_cache");
        Self {
            be,
            cfg,
            wbufs,
            wspecs,
            k_cache,
            v_cache,
            max_ctx,
            embed: model.token_embd().expect("embd"),
        }
    }

    fn forward(&self, tokens: &[u32], h_rows: &[f32], start_pos: usize) -> (Vec<f32>, Vec<f32>) {
        let rows = tokens.len();
        let ne = self.cfg.n_embd;
        let mut e_raw = Vec::with_capacity(rows * ne);
        for &t in tokens {
            e_raw.extend_from_slice(&self.embed[t as usize * ne..(t as usize + 1) * ne]);
        }
        let positions: Vec<i32> = (start_pos as i32..(start_pos + rows) as i32).collect();

        let (mut graph, h) = super::build_mtp_graph(
            self.cfg,
            &self.wspecs,
            self.max_ctx,
            rows,
            start_pos,
            false,
            true,
        );
        rewrite_qg_to_split_reference(&mut graph, self.cfg.n_head, self.cfg.head_dim, rows);
        let plan = self.be.compile(&graph).expect("compile split ref");

        let e_buf = self
            .be
            .alloc(rows * ne * 4, BufferUsage::Staging)
            .expect("e_buf");
        let h_buf = self
            .be
            .alloc(rows * ne * 4, BufferUsage::Staging)
            .expect("h_buf");
        let p_buf = self
            .be
            .alloc(rows * 4, BufferUsage::Staging)
            .expect("p_buf");
        let l_buf = self
            .be
            .alloc(rows * self.cfg.vocab * 4, BufferUsage::Readback)
            .expect("l_buf");
        let hmtp_buf = self
            .be
            .alloc(rows * ne * 4, BufferUsage::Readback)
            .expect("hmtp_buf");
        self.be
            .upload(e_buf.as_ref(), bytemuck::cast_slice(&e_raw))
            .expect("upload e");
        self.be
            .upload(h_buf.as_ref(), bytemuck::cast_slice(h_rows))
            .expect("upload h");
        self.be
            .upload(p_buf.as_ref(), bytemuck::cast_slice(&positions))
            .expect("upload pos");

        let mut b = infr_core::backend::Bindings::new();
        b.bind(h.e_raw, e_buf.as_ref());
        b.bind(h.h_in, h_buf.as_ref());
        b.bind(h.positions, p_buf.as_ref());
        b.bind(h.k_cache, self.k_cache.as_ref());
        b.bind(h.v_cache, self.v_cache.as_ref());
        for (i, wid) in h.weights.iter().enumerate() {
            b.bind(*wid, self.wbufs[i].as_ref());
        }
        b.bind(h.logits.expect("logits output"), l_buf.as_ref());
        b.bind(h.h_mtp, hmtp_buf.as_ref());

        self.be.execute(plan.as_ref(), &b).expect("exec split ref");
        let mut logits = vec![0f32; rows * self.cfg.vocab];
        let mut h_mtp = vec![0f32; rows * ne];
        self.be
            .download(l_buf.as_ref(), bytemuck::cast_slice_mut(&mut logits))
            .expect("dl logits");
        self.be
            .download(hmtp_buf.as_ref(), bytemuck::cast_slice_mut(&mut h_mtp))
            .expect("dl h_mtp");
        (logits, h_mtp)
    }
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}[{i}]: bit mismatch actual={a} ({:#010x}) vs expected={b} ({:#010x})",
            a.to_bits(),
            b.to_bits()
        );
    }
}

#[cfg(vulkan_backend)]
fn assert_max_diff(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let mut max_diff = 0.0f32;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "{label}[{i}] non-finite: {a} vs {b}"
        );
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff <= tol,
        "{label}: max |actual - expected| = {max_diff:e} > {tol:e}"
    );
}

/// MTP head logits and `h_mtp` with `attn_output_gate` reading `qg` in place must match the
/// previous per-head `Op::CopyStrided` split bit-for-bit on both CPU and Vulkan, and Vulkan must
/// agree with CPU within `1e-3` (across both batched `rows > 1` catch-up and single-row
/// `rows == 1` decode, on packed-head and GQA partial-RoPE shapes).
#[test]
fn mtp_head_inplace_qg_logits_match_split_reference_cpu_and_vulkan() {
    let cases = [
        (
            "mtp-qg-parity-tiny",
            qwen35_mtp_model_with(32, 2, 2, 16, 16, false),
        ),
        (
            "mtp-qg-parity-gqa256",
            qwen35_mtp_model_with(64, 4, 2, 256, 64, false),
        ),
    ];

    for (tag, spec) in cases {
        let tmp = TempGguf::write(tag, &spec);
        let mut ec = crate::EngineConfig::default();
        ec.sampling.temp = 0.0;
        let model =
            crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec)).expect("load mtp model");
        let head = load_mtp_head(model.gguf(), model.config()).expect("load mtp head");
        let cfg = model.config();
        let ne = cfg.n_embd;
        let max_ctx = 16usize;

        let prompt_tokens = [1u32, 3, 5];
        let decode_tok = [7u32];
        let h_prefill = synth_values(prompt_tokens.len() * ne, 42, 0.1);
        let h_decode = synth_values(ne, 99, -0.05);

        let cpu = infr_cpu::CpuBackend::new();
        let cpu_bind: Box<BindWeightFn<'_>> = Box::new(|_name, tb, dt, _n| {
            let v = tb.materialize();
            let buf = cpu.alloc(v.len().max(1), BufferUsage::Weights)?;
            cpu.upload(buf.as_ref(), &v)?;
            Ok((buf, dt))
        });

        let mut cpu_sess = MtpHeadSession::new_cpu(
            &cpu,
            model.gguf(),
            cfg,
            model.engine_cfg(),
            &head,
            model.token_embd().expect("embd"),
            max_ctx,
        )
        .expect("cpu sess");
        let cpu_split = SplitRefHead::new(&cpu, &*cpu_bind, &model, &head, max_ctx);

        let (cpu_l3, cpu_h3) = cpu_sess
            .forward(&prompt_tokens, &h_prefill, 0, true)
            .expect("cpu prefill forward");
        let (cpu_ref_l3, cpu_ref_h3) = cpu_split.forward(&prompt_tokens, &h_prefill, 0);
        assert_bits_eq(&cpu_l3, &cpu_ref_l3, &format!("{tag} cpu rows=3 logits"));
        assert_bits_eq(&cpu_h3, &cpu_ref_h3, &format!("{tag} cpu rows=3 h_mtp"));

        let (cpu_l1, cpu_h1) = cpu_sess
            .forward(&decode_tok, &h_decode, prompt_tokens.len(), true)
            .expect("cpu decode forward");
        let (cpu_ref_l1, cpu_ref_h1) =
            cpu_split.forward(&decode_tok, &h_decode, prompt_tokens.len());
        assert_bits_eq(&cpu_l1, &cpu_ref_l1, &format!("{tag} cpu rows=1 logits"));
        assert_bits_eq(&cpu_h1, &cpu_ref_h1, &format!("{tag} cpu rows=1 h_mtp"));

        #[cfg(vulkan_backend)]
        if let Ok(vk) = infr_vulkan::VulkanBackend::new() {
            let mut vk_sess = MtpHeadSession::new_vulkan(
                &vk,
                model.gguf(),
                cfg,
                model.engine_cfg(),
                &head,
                model.token_embd().expect("embd"),
                max_ctx,
            )
            .expect("vk sess");
            let vk_bind = crate::seam::vulkan_upload_bind(&vk, model.gguf(), cfg);
            let vk_split = SplitRefHead::new(&vk, &*vk_bind, &model, &head, max_ctx);

            let (vk_l3, vk_h3) = vk_sess
                .forward(&prompt_tokens, &h_prefill, 0, true)
                .expect("vk prefill forward");
            let (vk_ref_l3, vk_ref_h3) = vk_split.forward(&prompt_tokens, &h_prefill, 0);
            assert_bits_eq(
                &vk_l3,
                &vk_ref_l3,
                &format!("{tag} vk-vs-split rows=3 logits"),
            );
            assert_bits_eq(
                &vk_h3,
                &vk_ref_h3,
                &format!("{tag} vk-vs-split rows=3 h_mtp"),
            );
            assert_max_diff(
                &vk_l3,
                &cpu_ref_l3,
                1e-3,
                &format!("{tag} vk-vs-cpu rows=3 logits"),
            );
            assert_max_diff(
                &vk_h3,
                &cpu_ref_h3,
                1e-3,
                &format!("{tag} vk-vs-cpu rows=3 h_mtp"),
            );

            let (vk_l1, vk_h1) = vk_sess
                .forward(&decode_tok, &h_decode, prompt_tokens.len(), true)
                .expect("vk decode forward");
            let (vk_ref_l1, vk_ref_h1) =
                vk_split.forward(&decode_tok, &h_decode, prompt_tokens.len());
            assert_bits_eq(
                &vk_l1,
                &vk_ref_l1,
                &format!("{tag} vk-vs-split rows=1 logits"),
            );
            assert_bits_eq(
                &vk_h1,
                &vk_ref_h1,
                &format!("{tag} vk-vs-split rows=1 h_mtp"),
            );
            assert_max_diff(
                &vk_l1,
                &cpu_ref_l1,
                1e-3,
                &format!("{tag} vk-vs-cpu rows=1 logits"),
            );
            assert_max_diff(
                &vk_h1,
                &cpu_ref_h1,
                1e-3,
                &format!("{tag} vk-vs-cpu rows=1 h_mtp"),
            );
        }
    }
}

fn load_tiny_mtp_chat(tag: &str, slots: usize) -> (TempGguf, crate::chat::CpuDenseChat) {
    let tmp = TempGguf::write(tag, &tiny_qwen35_mtp_model(false));
    let mut ec = crate::EngineConfig::default();
    ec.sampling.temp = 0.0;
    ec.sampling.ignore_eos = true;
    ec.spec.mtp = true;
    ec.kv.slots = slots;
    let model =
        crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec)).expect("load mtp chat model");
    (tmp, crate::chat::CpuDenseChat::new(model))
}

fn greedy_cpu_baseline(model: &crate::SeamModel, prompt: &str, max_new: usize) -> String {
    let mut out = String::new();
    model
        .generate_cpu(prompt, max_new, None, |p| out.push_str(p))
        .expect("greedy cpu baseline");
    out
}

#[test]
fn cpu_mtp_multi_turn_reuses_prefix_grows_and_matches_baseline() {
    use crate::chat::ChatModel;

    let (_tmp, mut chat) = load_tiny_mtp_chat("cpu-mtp-reuse", 2);

    // Turn 1: cold start prefills the full 3-token prompt and allocates slot 0 + MTP head.
    let p1 = "abc";
    let mut r1 = String::new();
    let s1 = chat
        .generate(p1, 4, None, &mut |p| r1.push_str(p))
        .expect("turn 1");
    assert_eq!(s1.n_cached, 0);
    assert_eq!(s1.n_prompt, 3);
    assert_eq!(s1.n_gen, 4);
    assert_eq!(r1, greedy_cpu_baseline(chat.render_model(), p1, 4));
    let (head_ctx1, head_cached1, head_ptr1) = chat.session().mtp_slots()[0].expect("slot 0 head");
    assert!(head_cached1 > 0);

    // Turn 2: continuing the conversation reuses the kept trunk + head prefix without reloading
    // the head or re-opening the CPU resident.
    let p2 = format!("{p1}{r1}de");
    let p2_len = chat.render_model().encode(&p2).expect("encode p2").len();
    let mut r2 = String::new();
    let s2 = chat
        .generate(&p2, 4, None, &mut |p| r2.push_str(p))
        .expect("turn 2");
    assert!(s2.n_cached > 0, "turn 2 must reuse cached prefix");
    assert_eq!(s2.n_prompt + s2.n_cached, p2_len);
    assert_eq!(s2.n_gen, 4);
    assert_eq!(r2, greedy_cpu_baseline(chat.render_model(), &p2, 4));
    let (head_ctx2, head_cached2, head_ptr2) = chat.session().mtp_slots()[0].expect("slot 0 head");
    assert_eq!(head_ptr2, head_ptr1, "MTP head cache must not reload");
    assert!(head_cached2 > head_cached1);
    assert_eq!(head_ctx2, head_ctx1);

    // Turn 3: ask for enough new tokens to force both `SeamKv::grow` and `MtpHeadCache::ensure_ctx`
    // mid-conversation while still reusing the kept prefix and preserving rollback state.
    let p3 = format!("{p2}{r2}fg");
    let p3_len = chat.render_model().encode(&p3).expect("encode p3").len();
    let mut r3 = String::new();
    let s3 = chat
        .generate(&p3, 24, None, &mut |p| r3.push_str(p))
        .expect("turn 3");
    assert!(s3.n_cached > 0, "turn 3 must reuse prefix across growth");
    assert_eq!(s3.n_prompt + s3.n_cached, p3_len);
    assert_eq!(s3.n_gen, 24);
    assert_eq!(r3, greedy_cpu_baseline(chat.render_model(), &p3, 24));
    let (head_ctx3, head_cached3, head_ptr3) = chat.session().mtp_slots()[0].expect("slot 0 head");
    assert!(head_ctx3 > head_ctx1, "head KV must grow with slot");
    assert_eq!(
        head_ptr3, head_ptr1,
        "MTP head cache must stay in place on growth"
    );
    assert!(head_cached3 > head_cached2);

    // Turn 4: an unrelated prompt opens slot 1 without disturbing slot 0's kept prefix.
    let other = "hijkl";
    let mut r_other = String::new();
    let s_other = chat
        .generate(other, 4, None, &mut |p| r_other.push_str(p))
        .expect("other conv");
    assert_eq!(s_other.n_cached, 0);
    assert_eq!(r_other, greedy_cpu_baseline(chat.render_model(), other, 4));
    assert_eq!(chat.session().mtp_slots().len(), 2);

    // Turn 5: continuing slot 0 with a 1-token extension still reuses slot 0's prefix.
    let p4 = format!("{p3}{r3}h");
    let p4_len = chat.render_model().encode(&p4).expect("encode p4").len();
    let mut r4 = String::new();
    let s4 = chat
        .generate(&p4, 4, None, &mut |p| r4.push_str(p))
        .expect("turn 5");
    assert!(s4.n_cached > 0, "slot 0 must retain its prefix");
    assert_eq!(s4.n_prompt + s4.n_cached, p4_len);
    assert_eq!(r4, greedy_cpu_baseline(chat.render_model(), &p4, 4));

    // Only one CPU resident was opened across the whole session.
    chat.render_model()
        .with_cpu_resident(|_, opened| assert_eq!(opened, 1));

    // Resetting the KV cache clears cached tokens while keeping the head cache in place.
    chat.reset_kv();
    let mut r5 = String::new();
    let s5 = chat
        .generate(&p4, 4, None, &mut |p| r5.push_str(p))
        .expect("turn after reset");
    assert_eq!(s5.n_cached, 0);
    assert_eq!(r5, r4);
}

#[test]
fn cpu_mtp_constrained_turn_and_stochastic_reuse_match_baseline() {
    use crate::chat::ChatModel;

    let (_tmp, mut chat) = load_tiny_mtp_chat("cpu-mtp-constrained", 1);

    // Turn 1: MTP turn.
    let p1 = "abcd";
    let mut r1 = String::new();
    let s1 = chat
        .generate(p1, 4, None, &mut |p| r1.push_str(p))
        .expect("mtp turn 1");
    assert_eq!(s1.n_cached, 0);
    assert_eq!(r1, greedy_cpu_baseline(chat.render_model(), p1, 4));

    // Turn 2: constrained turn advances trunk state without updating the MTP head.
    let env =
        crate::grammar::build_tok_env(chat.render_model().tokenizer(), 16, &[15]).expect("tok env");
    let mut constraint =
        crate::grammar::Constraint::new(env, mskr::Grammar::lark("start: \"efgh\""))
            .expect("constraint");
    let p2 = format!("{p1}{r1}a");
    let mut r2 = String::new();
    let s2 = chat
        .generate_constrained(&p2, 4, &mut constraint, None, &mut |p| r2.push_str(p))
        .expect("constrained turn");
    assert_eq!(r2, "efgh");
    assert!(s2.n_cached > 0, "constrained turn reuses MTP trunk prefix");

    // Turn 3: returning to MTP after constrained decode handles trunk > head safely and still
    // matches target-only greedy output.
    let p3 = format!("{p2}{r2}b");
    let mut r3 = String::new();
    let s3 = chat
        .generate(&p3, 4, None, &mut |p| r3.push_str(p))
        .expect("mtp turn 3");
    assert_eq!(s3.n_gen, 4);
    assert_eq!(r3, greedy_cpu_baseline(chat.render_model(), &p3, 4));

    // Turn 4: continuing from Turn 3 reuses the resynchronized trunk + head prefix again.
    let p4 = format!("{p3}{r3}cd");
    let mut r4 = String::new();
    let s4 = chat
        .generate(&p4, 4, None, &mut |p| r4.push_str(p))
        .expect("mtp turn 4");
    assert!(s4.n_cached > 0, "turn 4 reuses prefix after resync");
    assert_eq!(r4, greedy_cpu_baseline(chat.render_model(), &p4, 4));

    // Turn 5: stochastic MTP turn reusing the kept prefix matches a fresh single-turn
    // stochastic MTP run with the same seed.
    let p5 = format!("{p4}{r4}ef");
    let stoch_req = || {
        RequestCtx::new(RequestSampling {
            temp: Some(0.7),
            top_k: Some(8),
            top_p: Some(0.9),
            seed: Some(42),
            ..Default::default()
        })
    };
    let mut r5 = String::new();
    let s5 = chat
        .generate(&p5, 6, Some(&stoch_req()), &mut |p| r5.push_str(p))
        .expect("stochastic mtp turn 5");
    assert!(s5.n_cached > 0, "stochastic turn 5 reuses prefix");
    let head =
        load_mtp_head(chat.render_model().gguf(), chat.render_model().config()).expect("load head");
    let mut fresh_r5 = String::new();
    generate_mtp_spec_cpu_timed(
        chat.render_model(),
        &head,
        &p5,
        6,
        Some(&stoch_req()),
        |p| fresh_r5.push_str(p),
    )
    .expect("fresh stochastic baseline");
    assert_eq!(r5, fresh_r5);
}

#[test]
fn full_accept_cycle_snapshots_boundary_instead_of_rolling_back() {
    use crate::chat::ChatModel;

    // Construct a tiny qwen35 MTP model whose trunk and head always argmax token 0 ("a"):
    // unit embeddings/norms + zero layer weights keep residual=[1..], and output.weight col 0=1
    // gives token 0 on every step so cycle 1 achieves 6/6 full acceptance with a bonus token
    // (`run.committed.len() == feed.len() + 1`).
    let mut model_spec = tiny_qwen35_mtp_model(false);
    const NE: usize = 32;
    const VOCAB: usize = 16;
    for t in &mut model_spec.tensors {
        let numel: usize = t.shape.iter().product();
        let vals = match t.name.as_str() {
            "token_embd.weight"
            | "output_norm.weight"
            | "blk.0.attn_norm.weight"
            | "blk.0.ssm_norm.weight"
            | "blk.0.post_attention_norm.weight"
            | "blk.1.attn_norm.weight"
            | "blk.1.attn_q_norm.weight"
            | "blk.1.attn_k_norm.weight"
            | "blk.1.post_attention_norm.weight"
            | "blk.1.nextn.eh_proj.weight"
            | "blk.1.nextn.enorm.weight"
            | "blk.1.nextn.hnorm.weight" => vec![1.0f32; numel],
            "output.weight" => {
                let mut w = vec![0.0f32; NE * VOCAB];
                w[..NE].fill(1.0);
                w
            }
            "blk.0.ssm_a" => vec![-1.0f32; numel],
            _ => vec![0.0f32; numel],
        };
        *t = TensorSpec::new(t.name.clone(), t.shape.clone(), Fill::Exact(vals));
    }

    let tmp = TempGguf::write("cpu-mtp-full-accept-snapshot", &model_spec);
    let mut ec = crate::EngineConfig::default();
    ec.sampling.temp = 0.0;
    ec.sampling.ignore_eos = true;
    ec.spec.mtp = true;
    let model =
        crate::SeamModel::load_with(tmp.path(), None, Arc::new(ec)).expect("load full-accept");
    let head = load_mtp_head(model.gguf(), model.config()).expect("load head");

    // 1. Direct `generate_mtp_spec_core` check: p=3, max_new=7 -> 1 cycle (6 accepted + 1 bonus),
    //    feed.len() = 9, committed.len() = 10. Full accept must snapshot boundary at 9.
    let cpu = infr_cpu::CpuBackend::new();
    let bind: &BindWeightFn = &|_name, tb, dt, _n| match tb {
        crate::seam::WBytes::Mmap(tb) => Ok((cpu.map_weight(tb), dt)),
        other => {
            let v = other.materialize();
            let buf = cpu
                .alloc(v.len().max(1), BufferUsage::Weights)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            cpu.upload(buf.as_ref(), &v)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok((buf, dt))
        }
    };
    let prompt_tokens = model.encode("aaa").expect("encode");
    let budget = MtpBudget::of(&model, prompt_tokens.len(), 7);
    let mut head_sess = MtpHeadSession::new_cpu(
        &cpu,
        model.gguf(),
        model.config(),
        model.engine_cfg(),
        &head,
        model.token_embd().expect("embd"),
        budget.max_ctx,
    )
    .expect("head sess");
    let mut trunk_state = None;
    let (stats, timing) = generate_mtp_spec_core(
        &cpu,
        bind,
        &model,
        &mut head_sess,
        &mut trunk_state,
        budget,
        &prompt_tokens,
        None,
        |_| {},
    )
    .expect("run core");
    assert_eq!(stats.n_gen, 7);
    assert_eq!(timing.total_drafted, 6);
    assert_eq!(timing.total_accepted, 6);
    let kv = trunk_state.as_mut().expect("trunk state initialized");
    assert_eq!(
        kv.cached_len(),
        9,
        "full-accept cycle must snapshot at feed.len()=9 rather than rolling back to prime=3"
    );
    kv.mtp_restore_delta(&cpu).expect("restore delta");
    assert_eq!(kv.cached_len(), 9, "snapshot itself must be at 9, not 3");

    // 2. Multi-turn `CpuDenseChat` sees all 9 cached tokens on turn 2.
    let mut chat = crate::chat::CpuDenseChat::new(model);
    let mut r1 = String::new();
    let s1 = chat
        .generate("aaa", 7, None, &mut |p| r1.push_str(p))
        .expect("turn 1");
    assert_eq!(s1.n_gen, 7);
    let p2 = format!("aaa{r1}a");
    let mut r2 = String::new();
    let s2 = chat
        .generate(&p2, 2, None, &mut |p| r2.push_str(p))
        .expect("turn 2");
    assert_eq!(
        s2.n_cached, 9,
        "turn 2 must reuse all 9 snapshotted tokens from turn 1's full-accept cycle"
    );
}
