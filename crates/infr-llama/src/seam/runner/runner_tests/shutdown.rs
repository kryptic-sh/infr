//! What the server's stop does to a generation: between forwards and inside one. A decode loop it
//! ends marks its request, which is how `serve` knows the reply was cut.
use super::harness::{llama_gguf, open_synthetic};
use super::{ForwardJob, SeamKv, generate_dense_backend};
use crate::EngineConfig;
use crate::interrupted_backend::{Interrupted, Then};
use crate::sampling::{RequestCtx, RequestSampling};
use crate::seam::TokenEmbd;
use infr_core::shutdown::is_shutdown_abort;
use std::sync::atomic::Ordering;

/// The tokens the generation asks for.
const ASKED: usize = 8;

#[test]
fn a_decode_stopped_by_the_shutdown_marks_its_request() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_decode_stopped_by_the_shutdown_marks_its_request",
        || {
            let (g, cfg) = open_synthetic("decode-shutdown", &llama_gguf("llama", None));
            let cpu = infr_cpu::CpuBackend::new();
            let embd = std::sync::OnceLock::new();
            let mut ec = EngineConfig::default();
            ec.sampling.ignore_eos = true;
            let req = RequestCtx::new(RequestSampling::default());
            let (out, _) = generate_dense_backend(
                &cpu,
                &crate::seam::cpu_upload_bind(&cpu),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                &[3, 1, 4, 1, 5],
                ASKED,
                |_| {
                    infr_core::shutdown::request_shutdown(15);
                },
                &mut None,
                64,
                ForwardJob {
                    req: Some(&req),
                    ..Default::default()
                },
            )
            .expect("a stopped generation returns what it had");
            assert_eq!(out.len(), 1, "the stop ended the decode");
            assert!(req.cut_by_shutdown());
        },
    );
}

const PROMPT: [u32; 5] = [3, 1, 4, 1, 5];

/// One generation on `be`, which is armed once the reply has `arm_after` tokens: the reply, the
/// slot it leaves and the request.
fn interrupted(
    be: &Interrupted,
    ubatch: Option<usize>,
    arm_after: Option<usize>,
) -> (anyhow::Result<Vec<u32>>, Option<SeamKv>, RequestCtx) {
    let (g, cfg) = open_synthetic("forward-shutdown", &llama_gguf("llama", None));
    let embd = std::sync::OnceLock::new();
    let mut ec = EngineConfig::default();
    ec.sampling.ignore_eos = true;
    ec.device.ubatch = ubatch;
    let req = RequestCtx::new(RequestSampling::default());
    let mut state = None;
    let mut told = 0;
    let out = generate_dense_backend(
        be,
        &crate::seam::cpu_upload_bind(&be.cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &PROMPT,
        ASKED,
        |_| {
            told += 1;
            if Some(told) == arm_after {
                be.arm();
            }
        },
        &mut state,
        64,
        ForwardJob {
            req: Some(&req),
            ..Default::default()
        },
    )
    .map(|(out, _)| out);
    (out, state, req)
}

#[test]
fn a_stop_inside_a_decode_forward_keeps_the_tokens_and_not_the_unfinished_row() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_inside_a_decode_forward_keeps_the_tokens_and_not_the_unfinished_row",
        || {
            let be = Interrupted::new(Then::Aborts, usize::MAX);
            let (out, state, req) = interrupted(&be, None, Some(2));
            let out = out.expect("a stopped generation returns what it had");
            assert_eq!(out.len(), 2);
            assert!(req.cut_by_shutdown());
            // The second token was being fed when its forward stopped.
            assert_eq!(
                state.expect("a slot").cached,
                [&PROMPT[..], &out[..1]].concat()
            );
        },
    );
}

#[test]
fn a_stop_inside_the_first_decode_forward_is_an_abort() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_inside_the_first_decode_forward_is_an_abort",
        || {
            // The first forward is the prompt's chunk.
            let be = Interrupted::new(Then::Aborts, 2);
            let err = interrupted(&be, None, None).0.expect_err("no token came");
            assert!(is_shutdown_abort(&*err), "{err:#}");
            assert_eq!(be.executes.load(Ordering::Relaxed), 2);
        },
    );
}

#[test]
fn a_stop_inside_a_prefill_chunk_is_an_abort() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_inside_a_prefill_chunk_is_an_abort",
        || {
            let be = Interrupted::new(Then::Aborts, 1);
            let err = interrupted(&be, Some(2), None)
                .0
                .expect_err("no token came");
            assert!(is_shutdown_abort(&*err), "{err:#}");
            assert_eq!(be.executes.load(Ordering::Relaxed), 1);
        },
    );
}

#[test]
fn a_stop_between_two_prefill_chunks_is_an_abort() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_between_two_prefill_chunks_is_an_abort",
        || {
            let be = Interrupted::new(Then::Finishes, 1);
            let err = interrupted(&be, Some(2), None)
                .0
                .expect_err("no token came");
            assert!(is_shutdown_abort(&*err), "{err:#}");
            assert_eq!(be.executes.load(Ordering::Relaxed), 1);
        },
    );
}

#[test]
fn a_forward_that_fails_while_the_server_stops_is_still_a_failure() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_forward_that_fails_while_the_server_stops_is_still_a_failure",
        || {
            let be = Interrupted::new(Then::Fails, usize::MAX);
            let err = interrupted(&be, None, Some(2))
                .0
                .expect_err("the device was lost");
            assert!(
                matches!(
                    err.downcast_ref::<infr_core::Error>(),
                    Some(infr_core::Error::Backend(_))
                ),
                "{err:#}"
            );
        },
    );
}
