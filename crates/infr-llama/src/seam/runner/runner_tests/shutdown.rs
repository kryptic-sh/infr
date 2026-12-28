//! A decode loop the server's stop ends marks its request, which is how `serve` knows the reply
//! was cut.
use super::harness::{llama_gguf, open_synthetic};
use super::{ForwardJob, generate_dense_backend};
use crate::EngineConfig;
use crate::sampling::{RequestCtx, RequestSampling};
use crate::seam::TokenEmbd;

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
