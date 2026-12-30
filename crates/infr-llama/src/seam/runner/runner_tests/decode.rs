//! The decode loop: feeds, chains, replay, sampling and what the host reads.
#[cfg(not(target_os = "macos"))]
use super::REPLAY_MIRROR_BYPASS;
#[cfg(not(target_os = "macos"))]
use super::harness::{Hooked, VkHooks, with_vulkan_run};
use super::harness::{Q35_FIRST, Q35_VOCAB, fresh_logits, llama_gguf, open_synthetic, qwen35_gguf};
use super::{Config, EngineConfig, Gguf, SeamKv};
use crate::seam::TokenEmbd;
use infr_core::backend::Backend as _;
use infr_testkit::gguf::Fill;

/// The least gap between a reference's top two logits at which
/// `a_decode_feed_reaches_the_device_vulkan` compares a step's token: a batched prefill and
/// a decode step round differently, and on this model's logits that difference stays far
/// below this.
#[cfg(not(target_os = "macos"))]
const FEED_ARGMAX_MARGIN: f32 = 0.05;

/// How many of that test's steps must be clear of a near tie, so it cannot pass by
/// comparing none.
#[cfg(not(target_os = "macos"))]
const FEED_MIN_COMPARED: usize = 4;

/// The gap between the largest and the second largest of `logits`.
#[cfg(not(target_os = "macos"))]
fn top_two_gap(logits: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in logits {
        if x > a {
            (a, b) = (x, a);
        } else if x > b {
            b = x;
        }
    }
    a - b
}

/// The Vulkan half of `a_decode_feed_replaces_the_sampled_tokens`: each fed step's sampled
/// token is the device's greedy answer to the prompt and the feed before it, so the device
/// consumed the fed ids (the slot's record alone is the host's). A chain feeds each step the
/// id the device sampled, so a fed decode must not chain. Run on the replayed decode and on the
/// static one (`kernels.vulkan.replay` off), which uploads its own fed id each step.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_decode_feed_reaches_the_device_vulkan() {
    for static_decode in [false, true] {
        let mut ec = infr_core::config::Config::load_from_layers(&[
            infr_core::config::ConfigLayer::env().expect("env layer"),
        ]);
        ec.kernels.vulkan.replay = !static_decode;
        ec.sampling.ignore_eos = true;
        let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(
            std::sync::Arc::new(ec.clone()),
        )) else {
            return;
        };
        eprintln!("static_decode = {static_decode}");
        with_vulkan_run(
            &vk,
            "qwen35-feed",
            &qwen35_gguf(true),
            ec,
            32,
            |cfg| assert!(cfg.is_qwen35_attn_layer(1)),
            |vk, run| {
                let first = Q35_FIRST;
                let n = 6;
                let (plain, stats) = run(vk, &first, n, &mut None, None, None);
                assert_eq!(plain.len(), n);
                let chains = infr_core::backend::Backend::max_decode_chain(vk) >= 2;
                if chains && !static_decode {
                    assert!(stats.n_chained > 0, "the plain decode did not chain");
                }
                // Differs from what the model samples at every step.
                let feed: Vec<u32> = plain.iter().map(|&t| (t + 7) % Q35_VOCAB as u32).collect();
                let req = crate::sampling::RequestCtx::new(Default::default())
                    .with_decode_feed(feed.clone());
                let mut slot = None;
                let (out, stats) = run(vk, &first, n, &mut slot, Some(&req), None);
                assert_eq!(out.len(), n);
                assert_eq!(stats.n_chained, 0, "a fed decode chained");
                let kv = slot.as_ref().expect("slot initialized");
                assert_eq!(kv.cached, [&first[..], &feed[..n - 1]].concat());
                // The reference prefills where the fed decode stepped, so the two may round
                // differently: a step is compared only where the reference's top two logits
                // are further apart than that rounding could close.
                let mut compared = 0;
                for i in 0..n {
                    let seen = [&first[..], &feed[..i]].concat();
                    let mut logits = Vec::new();
                    let (fresh, _) = run(vk, &seen, 1, &mut None, None, Some(&mut logits));
                    let gap = top_two_gap(&logits);
                    eprintln!("step {i}: reference top-1/top-2 gap {gap}");
                    if gap <= FEED_ARGMAX_MARGIN {
                        continue;
                    }
                    compared += 1;
                    assert_eq!(
                        out[i], fresh[0],
                        "step {i} did not answer the fed sequence on the device"
                    );
                }
                assert!(
                    compared >= FEED_MIN_COMPARED,
                    "only {compared} of {n} steps were clear of a near tie"
                );
            },
        );
    }
}

/// Vulkan hooks (run as [`Hooked`], which says what reaches the device) reporting `max_chain`
/// as the decode chain whatever the device's own, and counting each `execute_chain` call in
/// `chains`. `run_steps` decides what a chain does: 0 declines it (no step runs), and `k` runs
/// the first `k` of the `n` steps asked for on the device and returns their ids, counting in
/// `cut` each call that returned fewer than `n`.
#[cfg(not(target_os = "macos"))]
struct ChainProbe<'a> {
    vk: &'a infr_vulkan::VulkanBackend,
    max_chain: usize,
    run_steps: usize,
    chains: std::sync::atomic::AtomicUsize,
    cut: std::sync::atomic::AtomicUsize,
}

#[cfg(not(target_os = "macos"))]
impl<'a> ChainProbe<'a> {
    fn new(vk: &'a infr_vulkan::VulkanBackend, max_chain: usize, run_steps: usize) -> Hooked<Self> {
        Hooked(Self {
            vk,
            max_chain,
            run_steps,
            chains: 0.into(),
            cut: 0.into(),
        })
    }
}

#[cfg(not(target_os = "macos"))]
impl VkHooks for ChainProbe<'_> {
    fn vk(&self) -> &infr_vulkan::VulkanBackend {
        self.vk
    }
    fn execute_chain(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
        n: usize,
    ) -> infr_core::error::Result<Option<Vec<u32>>> {
        use std::sync::atomic::Ordering::Relaxed;
        self.chains.fetch_add(1, Relaxed);
        if self.run_steps == 0 {
            return Ok(None);
        }
        let ids = self
            .vk
            .execute_chain(plan, bindings, n.min(self.run_steps))?;
        if ids.as_ref().is_some_and(|ids| ids.len() < n) {
            self.cut.fetch_add(1, Relaxed);
        }
        Ok(ids)
    }
    fn max_decode_chain(&self) -> usize {
        self.max_chain
    }
}

/// How many tokens each run of the chain-draw tests decodes.
#[cfg(not(target_os = "macos"))]
const CHAIN_DRAW_TOKENS: usize = 32;

/// The seed those runs sample with.
#[cfg(not(target_os = "macos"))]
const CHAIN_DRAW_SEED: u64 = 123_456_789;

/// The slot those runs open, with room for [`Q35_FIRST`] and every decoded token.
#[cfg(not(target_os = "macos"))]
const CHAIN_DRAW_CTX: usize = 64;

/// [`with_vulkan_run`] on the synthetic llama, sampled on the device: temperature with a
/// `top_k` inside the vocabulary (`gpu_sample`), seeded with `seed`, EOS ignored so each run
/// decodes [`CHAIN_DRAW_TOKENS`]. The embedding table is f16, a dtype the device-side gather
/// reads, which a decode chain needs. A dense model takes no prefill-boundary snapshot, so a
/// run that chains and one that does not do the same work outside the chain. `body` gets the
/// device and a decode of [`Q35_FIRST`] on a fresh slot through the backend it is handed.
#[cfg(not(target_os = "macos"))]
fn with_sampled_llama_vulkan(
    vk: &infr_vulkan::VulkanBackend,
    seed: u64,
    body: impl FnOnce(
        &infr_vulkan::VulkanBackend,
        &dyn Fn(&dyn infr_core::backend::Backend) -> (Vec<u32>, crate::GenStats),
    ),
) {
    let mut ec = EngineConfig::default();
    ec.sampling.temp = 0.8;
    ec.sampling.top_k = 8;
    ec.sampling.seed = Some(seed);
    ec.sampling.ignore_eos = true;
    let mut model = llama_gguf("llama", None);
    let embd = model
        .tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .expect("the embedding table");
    embd.fill = Fill::ExactF16(embd.values());
    with_vulkan_run(
        vk,
        "llama-chain-draws",
        &model,
        ec,
        CHAIN_DRAW_CTX,
        |_| {},
        |vk, run| {
            body(vk, &|be| {
                run(be, &Q35_FIRST, CHAIN_DRAW_TOKENS, &mut None, None, None)
            })
        },
    );
}

/// A decode chain the backend declines runs no step, so it spends no sampling draw: with a
/// fixed seed, a run whose every chain is declined samples the same tokens as one that never
/// chains. The wrapper declines without touching the device, so any Vulkan device runs it.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_declined_chain_spends_no_draws() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let mut reference = Vec::new();
    with_sampled_llama_vulkan(&vk, CHAIN_DRAW_SEED, |vk, decode| {
        let per_token = ChainProbe::new(vk, 1, 0);
        let (want, _) = decode(&per_token);
        assert_eq!(per_token.chains.load(Relaxed), 0, "the reference chained");
        assert_eq!(want.len(), CHAIN_DRAW_TOKENS);

        let declining = ChainProbe::new(vk, 8, 0);
        let (got, stats) = decode(&declining);
        assert!(declining.chains.load(Relaxed) > 0, "no chain was attempted");
        assert_eq!(stats.n_chained, 0);
        assert_eq!(got, want, "a declined chain moved the sampling stream");
        reference = want;
    });
    // The tokens depend on the draws at all, so the comparison above can fail.
    with_sampled_llama_vulkan(&vk, CHAIN_DRAW_SEED + 1, |vk, decode| {
        let per_token = ChainProbe::new(vk, 1, 0);
        let (other, _) = decode(&per_token);
        assert_ne!(other, reference, "another seed sampled the same tokens");
    });
}

/// A decode chain that returns fewer ids than asked spends the draws of the steps it ran and
/// no more: with a fixed seed, a run whose chains each stop after a few steps samples the same
/// tokens as one that never chains. The chain runs on the device, so this needs one whose own
/// decode chain is at least 2 (a discrete GPU); it skips elsewhere.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_chain_cut_short_spends_only_the_draws_it_ran() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let chain = infr_core::backend::Backend::max_decode_chain(&vk);
    if chain < 2 {
        let name = infr_core::backend::Backend::capabilities(&vk).name;
        infr_testkit::note_skip(&format_args!(
            "{name} runs a decode chain of {chain}, so no chain runs on the device"
        ));
        return;
    }
    with_sampled_llama_vulkan(&vk, CHAIN_DRAW_SEED, |vk, decode| {
        let per_token = ChainProbe::new(vk, 1, 0);
        let (want, _) = decode(&per_token);
        assert_eq!(want.len(), CHAIN_DRAW_TOKENS);

        let short = ChainProbe::new(vk, 8, 3);
        let (got, stats) = decode(&short);
        assert!(stats.n_chained > 0, "no chain ran on the device");
        assert!(short.cut.load(Relaxed) > 0, "no chain returned early");
        assert_eq!(got, want, "a chain cut short moved the sampling stream");
    });
}

/// The tokens a CPU generation of the one-layer synthetic llama emits for `prompt` under
/// `sampling` — the serve path's request scope, through the real decode loop and its
/// device-sampling gates (the CPU backend runs `Op::Argmax` and `Op::Sample` as a GPU does).
fn llama_tokens(
    g: &Gguf,
    cfg: &Config,
    prompt: &[u32],
    sampling: crate::sampling::RequestSampling,
) -> Vec<u32> {
    let req = crate::sampling::RequestCtx::new(sampling);
    llama_run(g, cfg, prompt, &req, &mut None, true).expect("synthetic generation")
}

/// [`llama_tokens`] under a whole request, on a caller-held slot, stopping at EOS unless
/// `ignore_eos`.
fn llama_run(
    g: &Gguf,
    cfg: &Config,
    prompt: &[u32],
    req: &crate::sampling::RequestCtx,
    state: &mut Option<SeamKv>,
    ignore_eos: bool,
) -> anyhow::Result<Vec<u32>> {
    let cpu = infr_cpu::CpuBackend::new();
    let embd = std::sync::OnceLock::new();
    let mut ec = EngineConfig::default();
    ec.sampling.ignore_eos = ignore_eos;
    let (out, _) = super::generate_dense_backend(
        &cpu,
        &crate::seam::cpu_upload_bind(&cpu),
        g,
        cfg,
        &ec,
        TokenEmbd::new(&embd, g, cfg),
        None,
        prompt,
        LLAMA_GEN,
        |_| {},
        state,
        64,
        super::ForwardJob {
            req: Some(req),
            ..Default::default()
        },
    )?;
    Ok(out)
}

/// Tokens [`llama_tokens`] generates.
const LLAMA_GEN: usize = 8;

/// **A decode feed is what the decode feeds, whatever the model samples** (`infr bench`'s
/// llama-bench workload). The slot records what was fed: the prompt, then the feed, and not
/// one sampled token. Each sampled token is the model's greedy answer to the fed sequence
/// before it, so the feed reached the forward and did not only overwrite a record. A feed
/// shorter than the decode is refused.
#[test]
fn a_decode_feed_replaces_the_sampled_tokens() {
    let (g, cfg) = open_synthetic("decode-feed", &llama_gguf("llama", None));
    let prompt = [3u32, 1, 4, 1, 5];
    let greedy = || crate::sampling::RequestSampling {
        temp: Some(0.0),
        ..Default::default()
    };
    let plain = llama_tokens(&g, &cfg, &prompt, greedy());
    // Differs from what the model samples at every step.
    let feed: Vec<u32> = plain.iter().map(|&t| (t + 7) % Q35_VOCAB as u32).collect();
    let req = crate::sampling::RequestCtx::new(greedy()).with_decode_feed(feed.clone());
    let mut slot = None;
    let out = llama_run(&g, &cfg, &prompt, &req, &mut slot, true).expect("fed generation");
    assert_eq!(out.len(), LLAMA_GEN);
    let kv = slot.as_ref().expect("slot initialized");
    assert_eq!(
        kv.cached,
        [&prompt[..], &feed[..LLAMA_GEN - 1]].concat(),
        "the decode fed something other than its feed"
    );
    for i in 0..LLAMA_GEN {
        let seen = [&prompt[..], &feed[..i]].concat();
        assert_eq!(
            out[i],
            llama_tokens(&g, &cfg, &seen, greedy())[0],
            "step {i} did not answer the fed sequence"
        );
    }
    // A decode of LLAMA_GEN tokens feeds LLAMA_GEN - 1 ids: that many run, one fewer is
    // refused.
    let exact =
        crate::sampling::RequestCtx::new(greedy()).with_decode_feed(feed[..LLAMA_GEN - 1].to_vec());
    let again = llama_run(&g, &cfg, &prompt, &exact, &mut None, true).expect("exact feed");
    assert_eq!(again, out);
    let short =
        crate::sampling::RequestCtx::new(greedy()).with_decode_feed(feed[..LLAMA_GEN - 2].to_vec());
    let err = llama_run(&g, &cfg, &prompt, &short, &mut None, true).unwrap_err();
    assert!(err.to_string().contains("decode feed holds 6 ids"), "{err}");
}

/// **A fed decode runs its whole length when the model samples EOS**: its sampled tokens are
/// never fed, so an EOS among them ends nothing, even with `ignore_eos` off. `logit_bias`
/// makes EOS the greedy token at every step; the same request without a feed stops at once.
#[test]
fn a_fed_decode_does_not_stop_at_eos() {
    let (g, cfg) = open_synthetic("decode-feed-eos", &llama_gguf("llama", None));
    let prompt = [3u32, 1, 4, 1, 5];
    let eos = cfg.eos.expect("llama_gguf declares eos_token_id");
    let eos_always = || crate::sampling::RequestSampling {
        temp: Some(0.0),
        logit_bias: vec![(eos, 100.0)],
        ..Default::default()
    };
    let plain = crate::sampling::RequestCtx::new(eos_always());
    let stopped = llama_run(&g, &cfg, &prompt, &plain, &mut None, false).expect("plain");
    assert_eq!(stopped, [eos], "the unfed decode did not stop at EOS");
    let feed: Vec<u32> = (0..LLAMA_GEN as u32).collect();
    let fed = crate::sampling::RequestCtx::new(eos_always()).with_decode_feed(feed);
    let out = llama_run(&g, &cfg, &prompt, &fed, &mut None, false).expect("fed");
    assert_eq!(
        out, [eos; LLAMA_GEN],
        "the fed decode stopped at a sampled EOS"
    );
}

/// A feed the decode loop cannot honour is refused up front: under a grammar, short of the
/// `max_new - 1` ids it feeds, or out of the vocabulary.
#[test]
fn a_decode_feed_it_cannot_honour_is_refused() {
    let feed = [1u32, 2, 3];
    assert!(super::check_decode_feed(&feed, false, 4, 16).is_ok());
    assert!(super::check_decode_feed(&feed, false, 0, 16).is_ok());
    let err = super::check_decode_feed(&feed, true, 4, 16).unwrap_err();
    assert!(err.to_string().contains("grammar"), "{err}");
    let err = super::check_decode_feed(&feed, false, 5, 16).unwrap_err();
    assert!(err.to_string().contains("fewer than the 4"), "{err}");
    assert!(super::check_decode_feed(&feed, false, 4, 3).is_err());
}

/// **`logit_bias` takes the sequence off device sampling.** Greedy decode would otherwise run
/// `Op::Argmax` and never download the row the bias patches, so the bias would be silently
/// ignored: the banned greedy token would still come out, and a forced token would not. The
/// observable is the token stream itself.
#[test]
fn logit_bias_reaches_a_device_sampled_decode() {
    let (g, cfg) = open_synthetic("logit-bias", &llama_gguf("llama", None));
    let prompt = [3u32, 1, 4, 1, 5];
    let greedy = || crate::sampling::RequestSampling {
        temp: Some(0.0),
        ..Default::default()
    };
    let plain = llama_tokens(&g, &cfg, &prompt, greedy());
    assert_eq!(plain.len(), LLAMA_GEN);
    let first = plain[0];
    let banned = llama_tokens(
        &g,
        &cfg,
        &prompt,
        crate::sampling::RequestSampling {
            logit_bias: vec![(first, -100.0)],
            ..greedy()
        },
    );
    assert!(
        !banned.contains(&first),
        "token {first} was banned and still generated: {banned:?}"
    );
    let target = (first + 1) % Q35_VOCAB as u32;
    let forced = llama_tokens(
        &g,
        &cfg,
        &prompt,
        crate::sampling::RequestSampling {
            logit_bias: vec![(target, 100.0)],
            ..greedy()
        },
    );
    assert_eq!(
        forced, [target; LLAMA_GEN],
        "+100 did not force token {target}"
    );
}

/// `min_p` reaches device sampling (`Op::Sample`). At temperature 1.5 with top-k 8 (inside
/// `Op::Sample`'s bound) the seeded run draws something other than greedy; `min_p` 1 leaves only
/// the top token, so the same request with it must reproduce greedy exactly.
#[test]
fn min_p_reaches_a_device_sampled_decode() {
    let (g, cfg) = open_synthetic("min-p", &llama_gguf("llama", None));
    let prompt = [3u32, 1, 4, 1, 5];
    let greedy = llama_tokens(
        &g,
        &cfg,
        &prompt,
        crate::sampling::RequestSampling {
            temp: Some(0.0),
            ..Default::default()
        },
    );
    let sampled = |min_p| {
        llama_tokens(
            &g,
            &cfg,
            &prompt,
            crate::sampling::RequestSampling {
                temp: Some(1.5),
                top_k: Some(8),
                top_p: Some(1.0),
                seed: Some(11),
                min_p,
                ..Default::default()
            },
        )
    };
    assert_ne!(
        sampled(None),
        greedy,
        "this seed samples greedy anyway, so the test checks nothing"
    );
    assert_eq!(
        sampled(Some(1.0)),
        greedy,
        "min_p 1 did not reach the sampler"
    );
}

/// How far the Vulkan logits may sit from the CPU's, as a fraction of the CPU logits' largest
/// magnitude, for the synthetic llama below.
const REPLAY_PARITY_TOL: f32 = 1e-2;

/// Tokens the synthetic Vulkan run decodes: several, so one recording for the whole decode
/// (replay) and one per decoded token (a plan compiled per token) cannot coincide.
#[cfg(not(target_os = "macos"))]
const MIRROR_TEST_DECODE: usize = 6;

/// A Vulkan generation of [`MIRROR_TEST_DECODE`] tokens for `prompt` (EOS ignored), through a
/// fresh backend opened on the environment's device with record-once replay allowed and the
/// runner's replay mirror bypassed (`REPLAY_MIRROR_BYPASS`). Returns the last prompt token's
/// logits, how many record-once recordings the backend made, and how many tokens it decoded.
#[cfg(not(target_os = "macos"))]
fn vulkan_logits_past_the_mirror(
    g: &Gguf,
    cfg: &Config,
    prompt: &[u32],
) -> Option<(Vec<f32>, u64, usize)> {
    let mut ec = infr_testkit::env_config();
    ec.kernels.vulkan.replay = true;
    ec.sampling.ignore_eos = true;
    let vk = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(
        std::sync::Arc::new(ec.clone()),
    ))?;
    eprintln!(
        "vulkan device: {}",
        infr_core::backend::Backend::capabilities(&vk).name
    );
    let _scope = crate::seam::enter_backend_scope(&vk);
    let bind =
        crate::seam::vulkan_moe_binder(&vk, g, cfg, &ec, true, 64).expect("vulkan weight binder");
    // Cleared on the way out, panic included, so no later test on this thread inherits it.
    struct Bypass;
    impl Drop for Bypass {
        fn drop(&mut self) {
            REPLAY_MIRROR_BYPASS.with(|b| b.set(false));
        }
    }
    REPLAY_MIRROR_BYPASS.with(|b| b.set(true));
    let bypass = Bypass;
    let embd = std::sync::OnceLock::new();
    let mut logits = Vec::new();
    let (_, stats) = super::generate_dense_backend(
        &vk,
        &*bind,
        g,
        cfg,
        &ec,
        TokenEmbd::new(&embd, g, cfg),
        None,
        prompt,
        MIRROR_TEST_DECODE,
        |_| {},
        &mut None,
        64,
        super::ForwardJob {
            logits_out: Some(&mut logits),
            ..Default::default()
        },
    )
    .expect("synthetic generation on Vulkan");
    drop(bypass);
    Some((logits, vk.decode_recordings(), stats.n_gen))
}

/// The runner builds its decode plan once, at position 0, only for a backend that will replay it —
/// and it is the BACKEND that says so, after compiling the plan, not the runner's mirror of the
/// backend's rules. A NoPE layer writes its K through a cast the Vulkan replay has no kernel for,
/// and a position-0 plan walked statically writes every token's KV to row 0 and attends one row.
/// Here the mirror is bypassed outright, so only the backend's answer stands between the decode
/// loop and that plan: the NoPE model must record no replay and still match the CPU. The same
/// fixture with rope on its layer is the control: its whole decode must run from ONE recording (a
/// per-token plan would record once per token), and match the CPU too.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_plan_the_backend_will_not_replay_takes_the_per_token_path_vulkan() {
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    let cpu = infr_cpu::CpuBackend::new();
    for nope in [false, true] {
        let (g, mut cfg) = open_synthetic(
            &format!("smollm3-nope-{nope}"),
            &llama_gguf("smollm3", None),
        );
        if nope {
            // Every layer NoPE, so the one-layer fixture makes the K write SmolLM3's every
            // fourth layer makes.
            cfg.no_rope_step = 1;
        }
        assert_eq!(cfg.is_nope_layer(0), nope);
        let want = fresh_logits(
            &cpu,
            &crate::seam::cpu_upload_bind(&cpu),
            &g,
            &cfg,
            &EngineConfig::default(),
            &prompt,
        );
        let Some((got, recordings, n_gen)) = vulkan_logits_past_the_mirror(&g, &cfg, &prompt)
        else {
            return;
        };
        assert_eq!(
            n_gen, MIRROR_TEST_DECODE,
            "nope={nope}: decoded {n_gen} tokens"
        );
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        eprintln!("nope={nope}: recordings={recordings} max|vk-cpu|={diff} scale={scale}");
        // One recording serves the whole decode when it is replayed; a plan compiled per
        // token would record once per token, and the NoPE graph cannot be recorded at all.
        assert_eq!(
            recordings,
            u64::from(!nope),
            "nope={nope}: {recordings} record-once recording(s) for {n_gen} decoded tokens"
        );
        assert_eq!(got.len(), want.len());
        assert!(
            diff <= REPLAY_PARITY_TOL * scale,
            "nope={nope}: Vulkan logits differ from the CPU's by {diff} (scale {scale})"
        );
    }
}

/// The CPU backend, noting the usage each buffer it hands out was allocated with and whether
/// the host has written it, and every download.
struct HostReadAudit {
    cpu: infr_cpu::CpuBackend,
    /// By buffer address: (usage, written by the host).
    bufs:
        std::sync::Mutex<std::collections::HashMap<usize, (infr_core::backend::BufferUsage, bool)>>,
    /// The usage of every downloaded buffer, and whether the host had written it.
    reads: std::sync::Mutex<Vec<(infr_core::backend::BufferUsage, bool)>>,
}

fn buf_key(b: &dyn infr_core::backend::Buffer) -> usize {
    b as *const dyn infr_core::backend::Buffer as *const () as usize
}

impl HostReadAudit {
    fn new() -> Self {
        Self {
            cpu: infr_cpu::CpuBackend::new(),
            bufs: Default::default(),
            reads: Default::default(),
        }
    }

    fn note(
        &self,
        usage: infr_core::backend::BufferUsage,
        b: infr_core::error::Result<Box<dyn infr_core::backend::Buffer>>,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        let b = b?;
        self.bufs
            .lock()
            .unwrap()
            .insert(buf_key(b.as_ref()), (usage, false));
        Ok(b)
    }
}

impl infr_core::backend::Backend for HostReadAudit {
    fn name(&self) -> &str {
        self.cpu.name()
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
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.note(usage, self.cpu.alloc(bytes, usage))
    }
    fn alloc_uninit(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        self.note(usage, self.cpu.alloc_uninit(bytes, usage))
    }
    fn upload(
        &self,
        dst: &dyn infr_core::backend::Buffer,
        src: &[u8],
    ) -> infr_core::error::Result<()> {
        if let Some(e) = self.bufs.lock().unwrap().get_mut(&buf_key(dst)) {
            e.1 = true;
        }
        self.cpu.upload(dst, src)
    }
    fn download(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &mut [u8],
    ) -> infr_core::error::Result<()> {
        if let Some(&e) = self.bufs.lock().unwrap().get(&buf_key(src)) {
            self.reads.lock().unwrap().push(e);
        }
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
        self.cpu.execute(plan, bindings)
    }
    fn sync(&self) -> infr_core::error::Result<()> {
        self.cpu.sync()
    }
}

/// A buffer the GPU writes and only the host reads is allocated `Readback`, not `Staging`:
/// on a discrete card `Staging` is device-local host-visible memory the host reads uncached
/// across PCIe, and on an integrated GPU it takes the small device-local host-visible heap.
/// A `Staging` buffer the host reads is one it also writes (a decode feed). Covers the
/// verify forward's logits and hidden state, the decode's hidden-state tap and the batched
/// prefill's logits.
#[test]
fn buffers_only_the_host_reads_are_readback() {
    use infr_core::backend::BufferUsage;
    let (g, cfg) = open_synthetic("llama-host-read", &llama_gguf("llama", None));
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
    let ec = EngineConfig::default();
    let check = |what: &str, be: HostReadAudit| {
        let reads = be.reads.into_inner().unwrap();
        assert!(
            reads.iter().any(|&(u, _)| u == BufferUsage::Readback),
            "{what}: read nothing back"
        );
        let staged: Vec<_> = reads
            .iter()
            .filter(|&&(u, written)| u == BufferUsage::Staging && !written)
            .collect();
        assert!(
            staged.is_empty(),
            "{what}: {} host read(s) of a Staging buffer the host never wrote",
            staged.len()
        );
    };

    // The verify forward, with its hidden-state output.
    let be = HostReadAudit::new();
    let embd = std::sync::OnceLock::new();
    let (mut logits, mut h) = (Vec::new(), Vec::new());
    super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &prompt,
        0,
        |_| {},
        &mut None,
        prompt.len() + 2,
        super::ForwardJob {
            verify: Some(&mut logits),
            h_out: Some(&mut h),
            ..Default::default()
        },
    )
    .expect("verify forward");
    assert!(!logits.is_empty() && !h.is_empty());
    check("verify", be);

    // A decode step with the hidden-state tap.
    let be = HostReadAudit::new();
    let embd = std::sync::OnceLock::new();
    let (mut logits, mut h) = (Vec::new(), Vec::new());
    super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be.cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &prompt,
        1,
        |_| {},
        &mut None,
        prompt.len() + 2,
        super::ForwardJob {
            logits_out: Some(&mut logits),
            h_out: Some(&mut h),
            ..Default::default()
        },
    )
    .expect("decode with the h tap");
    assert!(!h.is_empty());
    check("decode h tap", be);

    // The batched prefill's logits.
    let be = HostReadAudit::new();
    let embd = std::sync::OnceLock::new();
    let mut tap = super::PrefillTap::default();
    super::generate_dense_backend_bound(
        &be,
        &crate::seam::cpu_upload_bind(&be.cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &prompt,
        0,
        |_| {},
        &mut None,
        prompt.len() + 2,
        super::ForwardJob {
            prefill_logits: Some(&mut tap),
            ..Default::default()
        },
    )
    .expect("prefill with logits");
    assert!(!tap.positions.is_empty());
    assert_eq!(tap.logits.len(), tap.positions.len() * cfg.vocab);
    check("prefill logits", be);
}

/// End-to-end CPU seam test for prompt-seeded `repeat_penalty` vs generated-only OpenAI
/// `presence_penalty` / `frequency_penalty`, including when prefix cache hits reuse the
/// earlier part of the prompt.
#[test]
fn runner_seeds_repeat_penalty_from_full_prompt_including_cached_prefix() {
    let (g, cfg) = open_synthetic("repeat-penalty-prompt", &llama_gguf("llama", None));
    let ec = EngineConfig::default();
    let cpu = infr_cpu::CpuBackend::new();
    let bind = crate::seam::cpu_upload_bind(&cpu);
    let embd = std::sync::OnceLock::new();
    let prompt = [1u32, 3, 3, 3];
    // Biases place token 1 (~50) clearly above token 2 (~35) and every other token (~0).
    // With `repeat_penalty = 2.0`: token 1 drops to ~25 < ~35, so greedy flips from 1 to 2.
    let bias = vec![(1, 50.0), (2, 35.0)];
    let run =
        |slot: &mut Option<SeamKv>, sampling: crate::sampling::RequestSampling, max_new: usize| {
            let ctx = crate::sampling::RequestCtx::new(sampling);
            let mut out = Vec::new();
            super::generate_dense_backend(
                &cpu,
                &bind,
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                &prompt,
                max_new,
                |t| out.push(t),
                slot,
                64,
                super::ForwardJob {
                    req: Some(&ctx),
                    ..Default::default()
                },
            )
            .expect("synthetic generation");
            out
        };

    // 1. Cold prefill with `repeat_penalty = 2.0, repeat_last_n = 4`: token 1 is in the
    //    prompt window, so step 0 penalizes it (~25 < ~35) and emits token 2.
    let mut slot = None;
    let repeat_4 = crate::sampling::RequestSampling {
        repeat_penalty: Some(2.0),
        repeat_last_n: Some(4),
        logit_bias: bias.clone(),
        ..Default::default()
    };
    assert_eq!(
        run(&mut slot, repeat_4.clone(), 1),
        vec![2],
        "cold prefill must seed repeat_penalty from the prompt"
    );
    // Confirm the slot now holds the prompt in its prefix cache (so the next run reuses
    // `prompt[..3]` and only prefills the trailing token `3`, NOT token `1`).
    assert!(
        slot.as_ref()
            .is_some_and(|kv| kv.cached.starts_with(&prompt)),
        "slot should cache the prompt for the prefix-reuse check"
    );

    // 2. Prefix-cache hit on the same slot: token 1 sits strictly inside the cached prefix
    //    (`0 < start = 3`), yet `repeat_penalty` must still see the full prompt and emit 2.
    assert_eq!(
        run(&mut slot, repeat_4, 1),
        vec![2],
        "prefix-cache hit must still seed repeat_penalty from the full prompt"
    );

    // 3. Window shorter than the distance back to token 1 (`repeat_last_n = 2` covers only
    //    trailing `[3, 3]`): token 1 is outside the window -> emits 1.
    assert_eq!(
        run(
            &mut slot,
            crate::sampling::RequestSampling {
                repeat_penalty: Some(2.0),
                repeat_last_n: Some(2),
                logit_bias: bias.clone(),
                ..Default::default()
            },
            1,
        ),
        vec![1],
        "prompt token outside repeat_last_n must not be penalized"
    );

    // 4. `repeat_last_n = 0` disables `repeat_penalty` -> emits 1.
    assert_eq!(
        run(
            &mut slot,
            crate::sampling::RequestSampling {
                repeat_penalty: Some(2.0),
                repeat_last_n: Some(0),
                logit_bias: bias.clone(),
                ..Default::default()
            },
            1,
        ),
        vec![1],
        "repeat_last_n = 0 must disable repeat_penalty"
    );

    // 5. OpenAI `presence_penalty` + `frequency_penalty` (with `repeat_penalty = 1.0`):
    //    token 1 in the prompt is NOT penalized on step 0 (~50 > ~35 -> emits 1), then IS
    //    penalized on step 1 (~50 - (12 + 12) = ~26 < ~35 -> emits 2).
    assert_eq!(
        run(
            &mut slot,
            crate::sampling::RequestSampling {
                presence_penalty: Some(12.0),
                frequency_penalty: Some(12.0),
                logit_bias: bias,
                ..Default::default()
            },
            2,
        ),
        vec![1, 2],
        "presence/frequency penalties must ignore prompt tokens and penalize generated ones"
    );
}

/// Grammar-constrained decode must push logprobs for every emitted token when the request asks
/// for them — both freely sampled constrained tokens (matching log-softmax over the masked
/// distribution) and deterministically forced fast-forward tokens (logprob 0.0).
#[test]
fn grammar_constrained_decode_emits_logprobs() {
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};
    use llguidance::api::TopLevelGrammar;

    let tok = crate::grammar::tests_support::byte_tokenizer();
    let vocab = tok.vocab_size();
    let id = |s: &str| tok.token_to_id(s).expect("single-byte token").as_u32();
    let (a, b, eos) = (id("a"), id("b"), id("z"));

    const NE: usize = 32;
    const NFF: usize = 64;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let model = SyntheticModel {
        meta: vec![
            ("general.architecture".into(), Meta::Str("llama".into())),
            u("block_count", 1),
            u("context_length", 64),
            u("embedding_length", NE),
            u("feed_forward_length", NFF),
            u("attention.head_count", N_HEAD),
            u("attention.head_count_kv", N_KV),
            u("rope.dimension_count", HD),
            (k("rope.freq_base"), Meta::F32(1.0e4)),
            (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
            ("tokenizer.ggml.eos_token_id".into(), Meta::U32(eos)),
        ],
        tensors: vec![
            TensorSpec::new("token_embd.weight", vec![NE, vocab], Fill::Rand(1.0)),
            TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("output.weight", vec![NE, vocab], Fill::Rand(0.5)),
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
    let (g, cfg) = open_synthetic("grammar-logprobs", &model);
    let ec = EngineConfig::default();
    let cpu = infr_cpu::CpuBackend::new();
    let embd = std::sync::OnceLock::new();

    // 1. Sampled constrained decode (non-canonical env, choice between "a" and "b").
    let env = crate::grammar::build_tok_env(&tok, vocab, &[eos]).expect("tok env");
    let grammar = TopLevelGrammar::from_lark(
        "start: (\"a\" | \"b\") (\"a\" | \"b\") (\"a\" | \"b\")".to_string(),
    );
    let mut constraint = crate::grammar::Constraint::new(env, grammar).expect("constraint");
    let req = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
        temp: Some(0.0),
        logprobs: Some(2),
        ..Default::default()
    });
    let mut state = None;
    let mut streamed_lps = Vec::new();
    let (ids, _stats) = super::generate_dense_backend(
        &cpu,
        &crate::seam::cpu_upload_bind(&cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[a],
        8,
        |_| {
            streamed_lps.extend(req.take_logprobs());
        },
        &mut state,
        64,
        super::ForwardJob {
            constraint: Some(&mut constraint),
            req: Some(&req),
            ..Default::default()
        },
    )
    .expect("constrained decode with logprobs");
    assert_eq!(ids.len(), 3, "grammar emits exactly 3 tokens: {ids:?}");
    assert_eq!(
        streamed_lps.len(),
        ids.len(),
        "every emitted constrained token must queue a logprob before on_token"
    );
    for (&tok_id, lp) in ids.iter().zip(&streamed_lps) {
        assert!(tok_id == a || tok_id == b, "unexpected token {tok_id}");
        assert_eq!(lp.token, tok_id);
        assert!(
            lp.logprob.is_finite() && lp.logprob <= 0.0,
            "invalid logprob {} for token {tok_id}",
            lp.logprob
        );
        assert_eq!(lp.top.len(), 2);
        assert_eq!(
            lp.top[0].token, tok_id,
            "greedy choice must be top-1 in constrained logprobs"
        );
        assert!(
            (lp.top[0].logprob - lp.logprob).abs() < 1e-6,
            "top-1 logprob {} != chosen {}",
            lp.top[0].logprob,
            lp.logprob
        );
        // Only `a` and `b` are allowed, so the two top probabilities must sum to ~1.
        let prob_sum = lp.top[0].logprob.exp() + lp.top[1].logprob.exp();
        assert!(
            (prob_sum - 1.0).abs() < 1e-4,
            "constrained probabilities should normalize over {{a, b}}, got sum {prob_sum}"
        );
    }

    // 2. Forced fast-forward constrained decode (canonical env + fixed literal): each forced
    //    token receives certainty (logprob 0.0) before on_token runs.
    struct CanonicalEnv(llguidance::toktrie::TokEnv);
    impl llguidance::toktrie::TokenizerEnv for CanonicalEnv {
        fn tok_trie(&self) -> &llguidance::toktrie::TokTrie {
            self.0.tok_trie()
        }
        fn tokenize_bytes(&self, s: &[u8]) -> Vec<llguidance::toktrie::TokenId> {
            self.0.tokenize_bytes(s)
        }
        fn tokenize_is_canonical(&self) -> bool {
            true
        }
    }
    let base_env = crate::grammar::build_tok_env(&tok, vocab, &[eos]).expect("base env");
    let canon_env: llguidance::toktrie::TokEnv = std::sync::Arc::new(CanonicalEnv(base_env));
    let mut forced_cst = crate::grammar::Constraint::new(
        canon_env,
        TopLevelGrammar::from_lark("start: \"ab\"".to_string()),
    )
    .expect("forced constraint");
    let req2 = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
        temp: Some(0.0),
        logprobs: Some(2),
        ..Default::default()
    });
    let mut state2 = None;
    let mut forced_lps = Vec::new();
    let (forced_ids, _stats) = super::generate_dense_backend(
        &cpu,
        &crate::seam::cpu_upload_bind(&cpu),
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[a],
        8,
        |_| {
            forced_lps.extend(req2.take_logprobs());
        },
        &mut state2,
        64,
        super::ForwardJob {
            constraint: Some(&mut forced_cst),
            req: Some(&req2),
            ..Default::default()
        },
    )
    .expect("forced constrained decode with logprobs");
    assert_eq!(forced_ids, [a, b]);
    assert_eq!(forced_lps.len(), 2);
    for (&tok_id, lp) in forced_ids.iter().zip(&forced_lps) {
        assert_eq!(lp.token, tok_id);
        assert_eq!(lp.logprob, 0.0);
        assert_eq!(lp.top.len(), 1);
        assert_eq!(lp.top[0].token, tok_id);
        assert_eq!(lp.top[0].logprob, 0.0);
    }
}

/// `settle_sampling` enables `gpu_sample` for full-vocabulary `top_k == 0` with `top_p < 1.0`
/// or `min_p > 0.0` when `caps.gpu_sample_full_vocab` is set, enables `gpu_sample` for bounded
/// `top_k` with `min_p > 0.0`, and keeps `top_k == 0` with `top_p == 1.0` and `min_p == 0.0` (or
/// backends without `gpu_sample_full_vocab`) on the host path.
#[test]
fn settle_sampling_gates_full_vocab_gpu_sample() {
    let (_g, cfg) = open_synthetic("settle-full-vocab", &llama_gguf("llama", None));
    let ec = EngineConfig::default();
    let caps_full = infr_core::backend::Capabilities {
        gpu_sample: true,
        gpu_sample_full_vocab: true,
        ..Default::default()
    };
    let caps_bounded_only = infr_core::backend::Capabilities {
        gpu_sample: true,
        gpu_sample_full_vocab: false,
        ..Default::default()
    };
    let req_sampling = |top_k, top_p, min_p| {
        crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
            temp: Some(0.6),
            top_k: Some(top_k),
            top_p: Some(top_p),
            min_p,
            ..Default::default()
        })
    };

    let req_09 = req_sampling(0, 0.9, None);
    let full_09 =
        super::super::setup::settle_sampling(&cfg, &ec, &caps_full, Some(&req_09), &[1], 8, false)
            .expect("settle");
    assert!(
        full_09.gpu_sample,
        "top_k=0 top_p=0.9 with gpu_sample_full_vocab must enable gpu_sample"
    );

    let req_10 = req_sampling(0, 1.0, None);
    let full_10 =
        super::super::setup::settle_sampling(&cfg, &ec, &caps_full, Some(&req_10), &[1], 8, false)
            .expect("settle");
    assert!(
        !full_10.gpu_sample,
        "top_k=0 top_p=1.0 min_p=0 must stay on the host path"
    );

    let req_min_p_full = req_sampling(0, 1.0, Some(0.1));
    let full_min_p = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_full,
        Some(&req_min_p_full),
        &[1],
        8,
        false,
    )
    .expect("settle");
    assert!(
        full_min_p.gpu_sample,
        "top_k=0 top_p=1.0 min_p=0.1 with gpu_sample_full_vocab must enable gpu_sample"
    );

    let req_min_p_and_top_p = req_sampling(0, 0.9, Some(0.1));
    let full_both = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_full,
        Some(&req_min_p_and_top_p),
        &[1],
        8,
        false,
    )
    .expect("settle");
    assert!(
        full_both.gpu_sample,
        "top_k=0 top_p=0.9 min_p=0.1 with gpu_sample_full_vocab must enable gpu_sample"
    );

    let no_cap_min_p = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_bounded_only,
        Some(&req_min_p_full),
        &[1],
        8,
        false,
    )
    .expect("settle");
    assert!(
        !no_cap_min_p.gpu_sample,
        "top_k=0 min_p=0.1 without gpu_sample_full_vocab must stay on the host path"
    );

    let no_cap = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_bounded_only,
        Some(&req_09),
        &[1],
        8,
        false,
    )
    .expect("settle");
    assert!(
        !no_cap.gpu_sample,
        "top_k=0 without gpu_sample_full_vocab must stay on the host path"
    );

    let req_20 = req_sampling(20, 0.9, None);
    let bounded = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_bounded_only,
        Some(&req_20),
        &[1],
        8,
        false,
    )
    .expect("settle");
    assert!(
        bounded.gpu_sample,
        "bounded top_k=20 needs only caps.gpu_sample"
    );

    let req_20_min_p = req_sampling(20, 1.0, Some(0.1));
    let bounded_min_p = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_bounded_only,
        Some(&req_20_min_p),
        &[1],
        8,
        false,
    )
    .expect("settle");
    assert!(
        bounded_min_p.gpu_sample,
        "bounded top_k=20 with min_p=0.1 needs only caps.gpu_sample"
    );
}

/// `can_chain_gate` allows chaining for stateless KV models with `top_k == 0`, blocks chaining
/// for recurrent-state models (`DeltaNet` / `ShortConv`) when `gpu_sample && top_k == 0`, and
/// still allows recurrent-state models to chain under bounded `top_k` or greedy `gpu_argmax`.
#[test]
fn can_chain_blocks_recurrent_models_under_full_vocab_gpu_sample() {
    let gate = super::super::decode::can_chain_gate;
    // Stateless KV model + full-vocab GPU sample: allowed.
    assert!(gate(
        false, true, false, true, 0, true, true, 8, true, true, true
    ));
    // Recurrent-state model + full-vocab GPU sample: blocked.
    assert!(!gate(
        true, true, false, true, 0, true, true, 8, true, true, true
    ));
    // Recurrent-state model + bounded top_k GPU sample: allowed.
    assert!(gate(
        true, true, false, true, 20, true, true, 8, true, true, true
    ));
    // Recurrent-state model + greedy GPU argmax (even if sampler.top_k == 0): allowed.
    assert!(gate(
        true, true, true, false, 0, true, true, 8, true, true, true
    ));
}

/// Chained Vulkan decode with `top_k = 0, top_p = 0.9` chains on the device and matches
/// single-step decode token-for-token under the same seed.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn chained_full_vocab_top_p_matches_single_step_vulkan() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let make_ec = |decode_chain: usize| {
        let mut ec = EngineConfig::default();
        ec.sampling.temp = 0.8;
        ec.sampling.top_k = 0;
        ec.sampling.top_p = 0.9;
        ec.sampling.seed = Some(CHAIN_DRAW_SEED);
        ec.sampling.ignore_eos = true;
        ec.spec.decode_chain = decode_chain;
        ec
    };
    let mut model = llama_gguf("llama", None);
    let embd = model
        .tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .expect("the embedding table");
    embd.fill = Fill::ExactF16(embd.values());

    let mut want = Vec::new();
    with_vulkan_run(
        &vk,
        "llama-full-vocab-single",
        &model,
        make_ec(1),
        CHAIN_DRAW_CTX,
        |_| {},
        |vk, run| {
            let (out, stats) = run(vk, &Q35_FIRST, CHAIN_DRAW_TOKENS, &mut None, None, None);
            assert_eq!(stats.n_chained, 0);
            assert_eq!(out.len(), CHAIN_DRAW_TOKENS);
            want = out;
        },
    );

    with_vulkan_run(
        &vk,
        "llama-full-vocab-chain",
        &model,
        make_ec(8),
        CHAIN_DRAW_CTX,
        |_| {},
        |vk, run| {
            let (got, stats) = run(vk, &Q35_FIRST, CHAIN_DRAW_TOKENS, &mut None, None, None);
            if infr_core::backend::Backend::max_decode_chain(vk) >= 2 {
                assert!(
                    stats.n_chained > 0,
                    "top_k=0 top_p=0.9 decode did not chain"
                );
            }
            assert_eq!(
                got, want,
                "chained top_k=0 top_p=0.9 diverged from single-step"
            );
        },
    );
}

/// Chained Vulkan decode with `top_k = 0, top_p = 1.0, min_p = 0.1` chains on the device and
/// matches single-step decode token-for-token under the same seed.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn chained_min_p_matches_single_step_vulkan() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let make_ec = |decode_chain: usize| {
        let mut ec = EngineConfig::default();
        ec.sampling.ignore_eos = true;
        ec.spec.decode_chain = decode_chain;
        ec
    };
    let make_req = || {
        crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
            temp: Some(0.8),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.1),
            seed: Some(CHAIN_DRAW_SEED),
            ..Default::default()
        })
    };
    let mut model = llama_gguf("llama", None);
    let embd = model
        .tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .expect("the embedding table");
    embd.fill = Fill::ExactF16(embd.values());

    let run_min_p = |tag: &str, decode_chain: usize| {
        let ec = make_ec(decode_chain);
        let (g, cfg) = open_synthetic(tag, &model);
        let embd = std::sync::OnceLock::new();
        let _scope = crate::seam::enter_backend_scope(&vk);
        let bind = crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, CHAIN_DRAW_CTX)
            .expect("vulkan weight binder");
        let req = make_req();
        super::generate_dense_backend(
            &vk,
            &*bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &Q35_FIRST,
            CHAIN_DRAW_TOKENS,
            |_| {},
            &mut None,
            CHAIN_DRAW_CTX,
            super::ForwardJob {
                req: Some(&req),
                ..Default::default()
            },
        )
        .expect("synthetic generation on Vulkan")
    };

    let (want, single_stats) = run_min_p("llama-min-p-single", 1);
    assert_eq!(single_stats.n_chained, 0);
    assert_eq!(want.len(), CHAIN_DRAW_TOKENS);

    let (got, chain_stats) = run_min_p("llama-min-p-chain", 8);
    if infr_core::backend::Backend::max_decode_chain(&vk) >= 2 {
        assert!(
            chain_stats.n_chained > 0,
            "top_k=0 top_p=1.0 min_p=0.1 decode did not chain"
        );
    }
    assert_eq!(
        got, want,
        "chained top_k=0 top_p=1.0 min_p=0.1 diverged from single-step"
    );
}

/// Forced GPU `Op::Sample` overflow parity (single-step and chained): a synthetic llama with
/// `vocab = 128 > SAMPLE_KMAX` and all-zero `output.weight` produces a flat logits row at every
/// step, so `top_k = 0, top_p = 0.9` overflows `SAMPLE_KMAX` on the GPU and falls back to host
/// sampling. Both single-step (`decode_chain = 1`) and chained (`decode_chain = 8`) must match
/// the pure host path (`gpu_sample = false`) token-for-token under the same seed.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn forced_full_vocab_overflow_matches_host_single_step_and_chained_vulkan() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let vocab = 128usize;
    let mut model = llama_gguf("llama", None);
    for t in &mut model.tensors {
        if t.name == "token_embd.weight" {
            t.shape = vec![super::harness::Q35_NE, vocab];
            let vals: Vec<f32> = (0..super::harness::Q35_NE * vocab)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.02)
                .collect();
            t.fill = Fill::ExactF16(vals);
        } else if t.name == "output.weight" {
            t.shape = vec![super::harness::Q35_NE, vocab];
            t.fill = Fill::Exact(vec![0.0f32; super::harness::Q35_NE * vocab]);
        }
    }

    let make_ec = |gpu_sample: bool, decode_chain: usize| {
        let mut ec = EngineConfig::default();
        ec.sampling.temp = 0.8;
        ec.sampling.top_k = 0;
        ec.sampling.top_p = 0.9;
        ec.sampling.seed = Some(CHAIN_DRAW_SEED);
        ec.sampling.ignore_eos = true;
        ec.spec.gpu_sample = gpu_sample;
        ec.spec.decode_chain = decode_chain;
        ec
    };

    let n_tokens = 12usize;
    let mut host_out = Vec::new();
    with_vulkan_run(
        &vk,
        "llama-overflow-host",
        &model,
        make_ec(false, 1),
        CHAIN_DRAW_CTX,
        |cfg| assert_eq!(cfg.vocab, vocab),
        |vk, run| {
            let (out, stats) = run(vk, &Q35_FIRST, n_tokens, &mut None, None, None);
            assert_eq!(stats.n_chained, 0);
            host_out = out;
        },
    );
    assert_eq!(host_out.len(), n_tokens);

    with_vulkan_run(
        &vk,
        "llama-overflow-single",
        &model,
        make_ec(true, 1),
        CHAIN_DRAW_CTX,
        |_| {},
        |vk, run| {
            let (out, stats) = run(vk, &Q35_FIRST, n_tokens, &mut None, None, None);
            assert_eq!(stats.n_chained, 0);
            assert_eq!(
                out, host_out,
                "single-step GPU overflow fallback diverged from host"
            );
        },
    );

    with_vulkan_run(
        &vk,
        "llama-overflow-chained",
        &model,
        make_ec(true, 8),
        CHAIN_DRAW_CTX,
        |_| {},
        |vk, run| {
            let (out, _stats) = run(vk, &Q35_FIRST, n_tokens, &mut None, None, None);
            assert_eq!(
                out, host_out,
                "chained GPU overflow fallback diverged from host"
            );
        },
    );
}

/// `settle_sampling` enables `gpu_penalties` when repetition/presence/frequency penalties are
/// active without `logit_bias`, grammar constraints, or `logprobs` on a backend with
/// `caps.gpu_penalties`, leaving host `penalties` `None`; and falls back to host `penalties`
/// whenever `logit_bias`, `constrained`, `logprobs`, missing capability, or host-only sampling
/// applies.
#[test]
fn settle_sampling_gates_gpu_penalties() {
    let (_g, cfg) = open_synthetic("settle-gpu-penalties", &llama_gguf("llama", None));
    let ec = EngineConfig::default();
    let caps_on = infr_core::backend::Capabilities {
        gpu_sample: true,
        gpu_sample_full_vocab: true,
        gpu_penalties: true,
        ..Default::default()
    };
    let caps_off = infr_core::backend::Capabilities {
        gpu_sample: true,
        gpu_sample_full_vocab: true,
        gpu_penalties: false,
        ..Default::default()
    };
    let prompt = [1u32, 2, 3, 4, 5];

    // Greedy + repeat_penalty on capable backend -> gpu_argmax + gpu_penalties, host None.
    let req_greedy = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
        temp: Some(0.0),
        repeat_penalty: Some(1.2),
        repeat_last_n: Some(3),
        ..Default::default()
    });
    let s = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_on,
        Some(&req_greedy),
        &prompt,
        16,
        false,
    )
    .expect("settle");
    assert!(s.gpu_argmax);
    assert!(!s.gpu_sample);
    let dp = s.gpu_penalties.expect("gpu_penalties enabled for greedy");
    assert_eq!(dp.prompt_len, 5);
    assert_eq!(dp.seed_len, 3);
    assert_eq!(dp.last_n, 3);
    assert_eq!(dp.hist_cap, 19);
    assert!(s.penalties.is_none());

    // Stochastic full-vocab top_p + min_p + all 3 penalties -> gpu_sample + gpu_penalties.
    let req_stoch = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
        temp: Some(0.8),
        top_k: Some(0),
        top_p: Some(0.9),
        min_p: Some(0.05),
        repeat_penalty: Some(1.15),
        repeat_last_n: Some(64),
        presence_penalty: Some(0.4),
        frequency_penalty: Some(0.2),
        ..Default::default()
    });
    let s = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_on,
        Some(&req_stoch),
        &prompt,
        16,
        false,
    )
    .expect("settle");
    assert!(!s.gpu_argmax);
    assert!(s.gpu_sample);
    let dp = s.gpu_penalties.expect("gpu_penalties enabled for sample");
    assert_eq!(dp.seed_len, 5);
    assert!(s.penalties.is_none());

    // Presence/frequency only (repeat_penalty == 1.0): seed_len == 0.
    let req_pf = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
        temp: Some(0.0),
        presence_penalty: Some(0.5),
        ..Default::default()
    });
    let s =
        super::super::setup::settle_sampling(&cfg, &ec, &caps_on, Some(&req_pf), &prompt, 8, false)
            .expect("settle");
    let dp = s.gpu_penalties.expect("gpu_penalties for presence");
    assert_eq!(dp.seed_len, 0);
    assert_eq!(dp.hist_cap, 8);

    // logit_bias forces host penalties and disables GPU sampling/argmax.
    let req_bias = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
        temp: Some(0.0),
        repeat_penalty: Some(1.2),
        logit_bias: vec![(1, -2.0)],
        ..Default::default()
    });
    let s = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_on,
        Some(&req_bias),
        &prompt,
        8,
        false,
    )
    .expect("settle");
    assert!(!s.gpu_argmax);
    assert!(!s.gpu_sample);
    assert!(s.gpu_penalties.is_none());
    assert!(s.penalties.is_some());

    // Missing capability (`caps.gpu_penalties == false`) forces host path.
    let s = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_off,
        Some(&req_stoch),
        &prompt,
        8,
        false,
    )
    .expect("settle");
    assert!(!s.gpu_argmax);
    assert!(!s.gpu_sample);
    assert!(s.gpu_penalties.is_none());
    assert!(s.penalties.is_some());

    // Grammar-constrained or logprobs stays on host.
    let s = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_on,
        Some(&req_greedy),
        &prompt,
        8,
        true,
    )
    .expect("settle");
    assert!(s.gpu_penalties.is_none());
    assert!(s.penalties.is_some());

    let req_lp = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
        temp: Some(0.0),
        repeat_penalty: Some(1.2),
        logprobs: Some(5),
        ..Default::default()
    });
    let s =
        super::super::setup::settle_sampling(&cfg, &ec, &caps_on, Some(&req_lp), &prompt, 8, false)
            .expect("settle");
    assert!(s.gpu_penalties.is_none());
    assert!(s.penalties.is_some());

    // Host-only sampling (`top_k = 0, top_p = 1.0, min_p = 0`) keeps penalties on host.
    let req_host_sample = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
        temp: Some(0.8),
        top_k: Some(0),
        top_p: Some(1.0),
        repeat_penalty: Some(1.2),
        ..Default::default()
    });
    let s = super::super::setup::settle_sampling(
        &cfg,
        &ec,
        &caps_on,
        Some(&req_host_sample),
        &prompt,
        8,
        false,
    )
    .expect("settle");
    assert!(!s.gpu_sample);
    assert!(s.gpu_penalties.is_none());
    assert!(s.penalties.is_some());

    // Disabling `ec.spec.gpu_argmax` keeps greedy penalties on host.
    let mut ec_no_argmax = EngineConfig::default();
    ec_no_argmax.spec.gpu_argmax = false;
    let s = super::super::setup::settle_sampling(
        &cfg,
        &ec_no_argmax,
        &caps_on,
        Some(&req_greedy),
        &prompt,
        8,
        false,
    )
    .expect("settle");
    assert!(!s.gpu_argmax);
    assert!(s.gpu_penalties.is_none());
    assert!(s.penalties.is_some());
}

/// Chained Vulkan decode with on-device penalties (`Op::Penalties` + `hist_log`) chains on the
/// device and matches host penalties token-for-token across:
/// - greedy (`temp = 0`) + `repeat_penalty`,
/// - stochastic (`temp > 0, top_k = 0, top_p = 0.9, min_p = 0.05`) + all 3 penalties,
/// - a second turn reusing the KV prefix cache (confirming prompt-tail seeding past `start`).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn chained_penalties_match_host_vulkan() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let mut model = llama_gguf("llama", None);
    let embd = model
        .tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .expect("the embedding table");
    embd.fill = Fill::ExactF16(embd.values());

    let run_case = |tag: &str,
                    gpu_argmax: bool,
                    gpu_sample: bool,
                    decode_chain: usize,
                    prompt: &[u32],
                    rs: crate::sampling::RequestSampling,
                    kv: &mut Option<crate::seam::SeamKv>| {
        let mut ec = EngineConfig::default();
        ec.sampling.ignore_eos = true;
        ec.spec.gpu_argmax = gpu_argmax;
        ec.spec.gpu_sample = gpu_sample;
        ec.spec.decode_chain = decode_chain;
        let (g, cfg) = open_synthetic(tag, &model);
        let embd = std::sync::OnceLock::new();
        let _scope = crate::seam::enter_backend_scope(&vk);
        let bind = crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, CHAIN_DRAW_CTX)
            .expect("vulkan weight binder");
        let req = crate::sampling::RequestCtx::new(rs);
        super::generate_dense_backend(
            &vk,
            &*bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            prompt,
            CHAIN_DRAW_TOKENS,
            |_| {},
            kv,
            CHAIN_DRAW_CTX,
            super::ForwardJob {
                req: Some(&req),
                ..Default::default()
            },
        )
        .expect("synthetic generation on Vulkan")
    };

    // 1. Greedy (`temp = 0`) + `repeat_penalty`: chained vs host.
    let greedy_rs = crate::sampling::RequestSampling {
        temp: Some(0.0),
        repeat_penalty: Some(1.35),
        repeat_last_n: Some(8),
        ..Default::default()
    };
    let (want_greedy, _) = run_case(
        "pen-greedy-host",
        false,
        false,
        1,
        &Q35_FIRST,
        greedy_rs.clone(),
        &mut None,
    );
    let mut chain_kv = None;
    let (got_greedy, chain_stats) = run_case(
        "pen-greedy-chain",
        true,
        true,
        8,
        &Q35_FIRST,
        greedy_rs.clone(),
        &mut chain_kv,
    );
    if infr_core::backend::Backend::max_decode_chain(&vk) >= 2 {
        assert!(
            chain_stats.n_chained > 0,
            "greedy penalized decode did not chain"
        );
    }
    assert_eq!(
        got_greedy, want_greedy,
        "chained greedy repeat_penalty diverged from host"
    );

    // 2. Prefix-cache reuse turn on `chain_kv` with extended prompt: `start > 0` skips the cached
    // prefix, so `hist_host` must still seed from the full prompt tail.
    let mut extended = Q35_FIRST.to_vec();
    extended.extend_from_slice(&got_greedy[..4]);
    extended.push(7);
    let (want_reuse, _) = run_case(
        "pen-reuse-host",
        false,
        false,
        1,
        &extended,
        greedy_rs.clone(),
        &mut None,
    );
    let (got_reuse, reuse_stats) = run_case(
        "pen-reuse-chain",
        true,
        true,
        8,
        &extended,
        greedy_rs,
        &mut chain_kv,
    );
    assert!(reuse_stats.n_cached > 0, "expected KV prefix cache reuse");
    if infr_core::backend::Backend::max_decode_chain(&vk) >= 2 {
        assert!(
            reuse_stats.n_chained > 0,
            "prefix-reused penalized decode did not chain"
        );
    }
    assert_eq!(
        got_reuse, want_reuse,
        "chained prefix-reused repeat_penalty diverged from host"
    );

    // 3. Stochastic (`temp > 0, top_k = 0, top_p = 0.9, min_p = 0.05`) + all 3 penalties: chained
    // vs single-step GPU and host.
    let stoch_rs = crate::sampling::RequestSampling {
        temp: Some(0.8),
        top_k: Some(0),
        top_p: Some(0.9),
        min_p: Some(0.05),
        seed: Some(CHAIN_DRAW_SEED),
        repeat_penalty: Some(1.25),
        repeat_last_n: Some(6),
        presence_penalty: Some(0.6),
        frequency_penalty: Some(0.3),
        ..Default::default()
    };
    let (want_stoch_single, _) = run_case(
        "pen-stoch-single",
        true,
        true,
        1,
        &Q35_FIRST,
        stoch_rs.clone(),
        &mut None,
    );
    let (got_stoch_chain, stoch_stats) = run_case(
        "pen-stoch-chain",
        true,
        true,
        8,
        &Q35_FIRST,
        stoch_rs,
        &mut None,
    );
    if infr_core::backend::Backend::max_decode_chain(&vk) >= 2 {
        assert!(
            stoch_stats.n_chained > 0,
            "stochastic penalized decode did not chain"
        );
    }
    assert_eq!(
        got_stoch_chain, want_stoch_single,
        "chained stochastic penalties diverged from single-step"
    );
}

/// Forced GPU `Op::Sample` overflow with active penalties (single-step and chained): a synthetic
/// llama with `vocab = 128 > SAMPLE_KMAX` and all-zero `output.weight` produces a flat logits row
/// at every step, so `top_k = 0, top_p = 0.9` overflows `SAMPLE_KMAX` after `Op::Penalties` has
/// already patched the logits on the device. Both single-step (`decode_chain = 1`) and chained
/// (`decode_chain = 8`) must re-upload the host-sampled token into `hist_buf` (overwriting
/// `u32::MAX`) and match the pure host path token-for-token under the same seed.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn chained_penalties_overflow_matches_host_vulkan() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let vocab = 128usize;
    let mut model = llama_gguf("llama", None);
    for t in &mut model.tensors {
        if t.name == "token_embd.weight" {
            t.shape = vec![super::harness::Q35_NE, vocab];
            let vals: Vec<f32> = (0..super::harness::Q35_NE * vocab)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.02)
                .collect();
            t.fill = Fill::ExactF16(vals);
        } else if t.name == "output.weight" {
            t.shape = vec![super::harness::Q35_NE, vocab];
            t.fill = Fill::Exact(vec![0.0f32; super::harness::Q35_NE * vocab]);
        }
    }

    let n_tokens = 12usize;
    let rs = crate::sampling::RequestSampling {
        temp: Some(0.8),
        top_k: Some(0),
        top_p: Some(0.9),
        seed: Some(CHAIN_DRAW_SEED),
        repeat_penalty: Some(1.25),
        repeat_last_n: Some(6),
        presence_penalty: Some(0.5),
        frequency_penalty: Some(0.25),
        ..Default::default()
    };

    let run_mode = |tag: &str, gpu_sample: bool, decode_chain: usize| {
        let mut ec = EngineConfig::default();
        ec.sampling.ignore_eos = true;
        ec.spec.gpu_sample = gpu_sample;
        ec.spec.decode_chain = decode_chain;
        let (g, cfg) = open_synthetic(tag, &model);
        assert_eq!(cfg.vocab, vocab);
        let embd = std::sync::OnceLock::new();
        let _scope = crate::seam::enter_backend_scope(&vk);
        let bind = crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, CHAIN_DRAW_CTX)
            .expect("vulkan weight binder");
        let req = crate::sampling::RequestCtx::new(rs.clone());
        super::generate_dense_backend(
            &vk,
            &*bind,
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &Q35_FIRST,
            n_tokens,
            |_| {},
            &mut None,
            CHAIN_DRAW_CTX,
            super::ForwardJob {
                req: Some(&req),
                ..Default::default()
            },
        )
        .expect("synthetic generation on Vulkan")
        .0
    };

    let host_out = run_mode("pen-overflow-host", false, 1);
    assert_eq!(host_out.len(), n_tokens);
    let single_out = run_mode("pen-overflow-single", true, 1);
    assert_eq!(
        single_out, host_out,
        "single-step penalized overflow diverged from host"
    );
    let chained_out = run_mode("pen-overflow-chained", true, 8);
    assert_eq!(
        chained_out, host_out,
        "chained penalized overflow diverged from host"
    );
}

/// CPU-backed spy that verifies GPU execution (`execute` and `execute_chain`) holds `StepGate`,
/// and optionally simulates record-once chained execution (plus `u32::MAX` sample overflow)
/// without needing a Vulkan GPU.
struct DecodeGateSpy {
    cpu: infr_cpu::CpuBackend,
    gate: std::sync::Arc<crate::sampling::StepGate>,
    replay: bool,
    overflow_at: Option<usize>,
    execs: std::sync::atomic::AtomicUsize,
    chains: std::sync::atomic::AtomicUsize,
}

impl DecodeGateSpy {
    fn new(
        gate: std::sync::Arc<crate::sampling::StepGate>,
        replay: bool,
        overflow_at: Option<usize>,
    ) -> Self {
        Self {
            cpu: infr_cpu::CpuBackend::new(),
            gate,
            replay,
            overflow_at,
            execs: std::sync::atomic::AtomicUsize::new(0),
            chains: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl infr_core::backend::Backend for DecodeGateSpy {
    fn name(&self) -> &str {
        self.cpu.name()
    }

    fn capabilities(&self) -> infr_core::backend::Capabilities {
        let mut caps = self.cpu.capabilities();
        caps.decode_replay = self.replay;
        caps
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
        if self.replay && graph.replay_only {
            let mut g = graph.clone();
            g.replay_only = false;
            return self.cpu.compile(&g);
        }
        self.cpu.compile(graph)
    }

    fn execute(
        &self,
        plan: &dyn infr_core::backend::Plan,
        bindings: &infr_core::backend::Bindings,
    ) -> infr_core::error::Result<()> {
        assert!(
            self.gate.is_held(),
            "Backend::execute must run while StepGate is held"
        );
        self.execs
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.cpu.execute(plan, bindings)
    }

    fn sync(&self) -> infr_core::error::Result<()> {
        self.cpu.sync()
    }

    fn decode_replay_ready(
        &self,
        _plan: &dyn infr_core::backend::Plan,
        _bindings: &infr_core::backend::Bindings,
    ) -> bool {
        self.replay
    }

    fn max_decode_chain(&self) -> usize {
        if self.replay { 8 } else { 1 }
    }

    fn execute_chain(
        &self,
        _plan: &dyn infr_core::backend::Plan,
        _bindings: &infr_core::backend::Bindings,
        n: usize,
    ) -> infr_core::error::Result<Option<Vec<u32>>> {
        assert!(
            self.gate.is_held(),
            "Backend::execute_chain must run while StepGate is held"
        );
        self.chains
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut ids = vec![1u32; n];
        if let Some(idx) = self.overflow_at
            && idx < ids.len()
        {
            ids[idx] = u32::MAX;
        }
        Ok(Some(ids))
    }
}

/// Every `on_token` invocation in single-step decode, constrained decode, chained decode, and
/// chained-decode overflow must run AFTER `gate_pass` is released so a concurrent slot can acquire
/// the `StepGate` baton while host callbacks execute without deadlocking.
#[test]
fn on_token_runs_after_gate_pass_is_released() {
    use llguidance::api::TopLevelGrammar;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, mpsc};

    let run_checked = |be: &DecodeGateSpy,
                       g: &Gguf,
                       cfg: &Config,
                       ec: &EngineConfig,
                       prompt: &[u32],
                       max_new: usize,
                       sampling: crate::sampling::RequestSampling,
                       constraint: Option<&mut crate::grammar::Constraint>| {
        let req = crate::sampling::RequestCtx::with_gate(sampling, Arc::clone(&be.gate));
        let peer_req = crate::sampling::RequestCtx::with_gate(
            crate::sampling::RequestSampling::default(),
            Arc::clone(&be.gate),
        );
        let bind = crate::seam::cpu_upload_bind(&be.cpu);
        let embd = std::sync::OnceLock::new();
        let (ask_tx, ask_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let mut emitted = Vec::new();
        let stats = std::thread::scope(|s| {
            let gate = Arc::clone(&be.gate);
            s.spawn(move || {
                while ask_rx.recv().is_ok() {
                    let gp = peer_req.gate_pass();
                    assert!(
                        gate.is_held(),
                        "peer gate_pass acquisition must hold StepGate"
                    );
                    drop(gp);
                    done_tx.send(()).expect("decode thread waiting on peer");
                }
            });
            let mut state = None;
            let (_ids, stats) = super::generate_dense_backend(
                be,
                &bind,
                g,
                cfg,
                ec,
                TokenEmbd::new(&embd, g, cfg),
                None,
                prompt,
                max_new,
                |tok| {
                    assert!(
                        !be.gate.is_held(),
                        "gate_pass must be released before on_token runs (token {tok})"
                    );
                    ask_tx.send(()).expect("peer thread alive");
                    done_rx
                        .recv()
                        .expect("peer thread acquired gate_pass without deadlock");
                    emitted.push(tok);
                },
                &mut state,
                32,
                super::ForwardJob {
                    constraint,
                    req: Some(&req),
                    ..Default::default()
                },
            )
            .expect("decode succeeds");
            drop(ask_tx);
            stats
        });
        assert!(
            !be.gate.is_held(),
            "StepGate must be released after decode finishes"
        );
        (emitted, stats)
    };

    // 1. Single-step unconstrained decode.
    let (g, cfg) = open_synthetic("gate-release-single", &llama_gguf("llama", None));
    let mut ec = EngineConfig::default();
    ec.sampling.ignore_eos = true;
    let gate = Arc::new(crate::sampling::StepGate::new());
    let spy = DecodeGateSpy::new(Arc::clone(&gate), false, None);
    let (emitted, _) = run_checked(
        &spy,
        &g,
        &cfg,
        &ec,
        &[1, 2],
        3,
        crate::sampling::RequestSampling::default(),
        None,
    );
    assert_eq!(emitted.len(), 3);
    assert!(spy.execs.load(Relaxed) >= 3);
    assert_eq!(spy.chains.load(Relaxed), 0);

    // 2. Grammar-constrained decode.
    let tok = crate::grammar::tests_support::byte_tokenizer();
    let vocab = tok.vocab_size();
    let id = |s: &str| tok.token_to_id(s).expect("single-byte token").as_u32();
    let (a, eos) = (id("a"), id("z"));
    let mut cst_model = llama_gguf("llama", None);
    cst_model.meta.iter_mut().for_each(|(k, v)| {
        if k == "tokenizer.ggml.eos_token_id" {
            *v = infr_testkit::gguf::Meta::U32(eos);
        }
    });
    for t in &mut cst_model.tensors {
        if t.name == "token_embd.weight" {
            t.shape = vec![super::harness::Q35_NE, vocab];
            t.fill = Fill::Rand(1.0);
        } else if t.name == "output.weight" {
            t.shape = vec![super::harness::Q35_NE, vocab];
            t.fill = Fill::Rand(0.5);
        }
    }
    let (g_cst, cfg_cst) = open_synthetic("gate-release-constrained", &cst_model);
    let env = crate::grammar::build_tok_env(&tok, vocab, &[eos]).expect("tok env");
    let grammar = TopLevelGrammar::from_lark("start: (\"a\" | \"b\") (\"a\" | \"b\")".to_string());
    let mut constraint = crate::grammar::Constraint::new(env, grammar).expect("constraint");
    let gate_cst = Arc::new(crate::sampling::StepGate::new());
    let spy_cst = DecodeGateSpy::new(Arc::clone(&gate_cst), false, None);
    let (emitted_cst, _) = run_checked(
        &spy_cst,
        &g_cst,
        &cfg_cst,
        &EngineConfig::default(),
        &[a],
        4,
        crate::sampling::RequestSampling {
            temp: Some(0.0),
            ..Default::default()
        },
        Some(&mut constraint),
    );
    assert_eq!(emitted_cst.len(), 2);
    assert!(spy_cst.execs.load(Relaxed) >= 2);

    // 3. Chained decode (requires F16 token_embd so gpu_embed is active and can_chain is true).
    let mut chain_model = llama_gguf("llama", None);
    for t in &mut chain_model.tensors {
        if t.name == "token_embd.weight" {
            t.fill = Fill::ExactF16(vec![0.1; super::harness::Q35_NE * Q35_VOCAB]);
        }
    }
    let (g_chain, cfg_chain) = open_synthetic("gate-release-chain", &chain_model);
    let gate_chain = Arc::new(crate::sampling::StepGate::new());
    let spy_chain = DecodeGateSpy::new(Arc::clone(&gate_chain), true, None);
    let (emitted_chain, stats_chain) = run_checked(
        &spy_chain,
        &g_chain,
        &cfg_chain,
        &ec,
        &[1],
        3,
        crate::sampling::RequestSampling::default(),
        None,
    );
    assert_eq!(emitted_chain, [1, 1, 1]);
    assert_eq!(stats_chain.n_chained, 3);
    assert_eq!(spy_chain.chains.load(Relaxed), 1);

    // 4. Chained decode overflow (`Chain::Overflow`): pre-overflow chained tokens and the
    //    host-sampled fallback step both invoke `on_token` after releasing `gate_pass`.
    let mut ec_sample = ec;
    ec_sample.spec.gpu_sample = true;
    let gate_ovf = Arc::new(crate::sampling::StepGate::new());
    let spy_ovf = DecodeGateSpy::new(Arc::clone(&gate_ovf), true, Some(1));
    let (emitted_ovf, _) = run_checked(
        &spy_ovf,
        &g_chain,
        &cfg_chain,
        &ec_sample,
        &[1],
        3,
        crate::sampling::RequestSampling {
            temp: Some(0.8),
            top_k: Some(0),
            top_p: Some(0.9),
            seed: Some(42),
            ..Default::default()
        },
        None,
    );
    assert_eq!(emitted_ovf.len(), 3);
    assert_eq!(spy_ovf.chains.load(Relaxed), 1);
    assert!(
        spy_ovf.execs.load(Relaxed) >= 2,
        "overflow fallback step and trailing step must execute under StepGate"
    );
}
