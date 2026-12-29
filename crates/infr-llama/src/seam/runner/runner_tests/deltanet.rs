//! The gated-DeltaNet mixer.
use super::harness::{Q35_VOCAB, fresh_logits, open_synthetic, qwen35_gguf};
use super::{Config, EngineConfig, Gguf};
use crate::seam::TokenEmbd;

/// `INFR_DELTA_STRIDED` makes the decode read DeltaNet's q/k/v as slices of the conv output.
/// On a backend that honours `Op::DeltaNet::src_stride` (the CPU reference does) the logits
/// must not move; a stride left at 0 makes a non-Vulkan backend read k and v from q's prefix.
#[test]
fn qwen35_strided_deltanet_matches_packed_on_cpu() {
    let (g, cfg) = open_synthetic("qwen35-strided", &qwen35_gguf(false));
    let be = infr_cpu::CpuBackend::new();
    assert!(infr_core::backend::Backend::deltanet_strided(&be));
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let packed = fresh_logits(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &EngineConfig::default(),
        &prompt,
    );
    let mut ec = EngineConfig::default();
    ec.kernels.vulkan.delta_strided = true;
    let strided = fresh_logits(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &ec,
        &prompt,
    );
    assert_eq!(packed.len(), Q35_VOCAB);
    assert_eq!(strided, packed);
}

/// A forced run of the synthetic qwen35 model on `prompt` on the CPU reference, emulated at
/// `shape` when given, with the per-op hash tap on: the run, and how many ops of each of
/// `labels` wrote a tensor.
fn qwen35_forced_tapped(
    g: &Gguf,
    cfg: &Config,
    shape: Option<crate::seam::GraphShape>,
    prompt: &[u32],
    labels: &[&str],
    delta_strided: bool,
) -> (crate::seam::ForcedLogits, Vec<usize>) {
    use infr_cpu::emulation::{AttnEmu, Emulation, LinearEmu};
    // Tests share a process and pass the same arguments: each call needs its own file.
    let tap = infr_testkit::unique_path(&std::env::temp_dir(), "infr-q35-gated-rmsnorm", ".txt");
    let _ = std::fs::remove_file(&tap);
    let mut ec = EngineConfig::default();
    ec.debug.cpu_op_hash = Some(tap.clone());
    ec.kernels.vulkan.delta_strided = delta_strided;
    let embd = std::sync::OnceLock::new();
    let emulated = shape.map(|s| {
        let table = Emulation::uniform(LinearEmu::F32, infr_core::precision::Round::None)
            .with_attention(AttnEmu::F32);
        (std::sync::Arc::new(table), s)
    });
    let out = crate::seam::forced_run_cpu(
        true,
        emulated,
        g,
        cfg,
        &std::sync::Arc::new(ec),
        TokenEmbd::new(&embd, g, cfg),
        None,
        prompt,
        2,
        crate::seam::PrefillHead::All,
        None,
        &[],
        None,
        |_, row| {
            (0..row.len())
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .expect("a logit row") as u32
        },
    )
    .expect("qwen35 synthetic forced run");
    let text = std::fs::read_to_string(&tap).expect("op-hash tap file");
    std::fs::remove_file(&tap).expect("remove the tap file");
    // `b<backend> g<graph> op<op> W t<tensor> n=<elements> <hash> <label>`: each of these
    // ops writes one tensor.
    let counts = labels
        .iter()
        .map(|want| {
            text.lines()
                .filter(|l| l.split(' ').nth(3) == Some("W"))
                .filter(|l| l.split(' ').nth(7) == Some(*want))
                .count()
        })
        .collect();
    (out, counts)
}

/// Calls with identical arguments running at once each count only their own ops.
#[test]
fn concurrent_tapped_runs_each_count_only_their_own_ops() {
    const THREADS: usize = 4;
    const ROUNDS: usize = 8;
    let (g, cfg) = open_synthetic("qwen35-tap-concurrent", &qwen35_gguf(false));
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let labels = ["CopyStrided", "DeltaNet"];
    let run = || qwen35_forced_tapped(&g, &cfg, None, &prompt, &labels, false).1;
    let alone = run();
    assert!(
        alone.iter().all(|&n| n > 0),
        "a lone run ran {alone:?} of {labels:?}"
    );
    for round in 0..ROUNDS {
        // One barrier a round: a thread that panics leaves no later wait to hang on.
        let start = std::sync::Barrier::new(THREADS);
        std::thread::scope(|s| {
            let threads: Vec<_> = (0..THREADS)
                .map(|_| {
                    s.spawn(|| {
                        start.wait();
                        run()
                    })
                })
                .collect();
            for t in threads {
                let counts = t.join().expect("a tapped run");
                assert_eq!(counts, alone, "round {round}: {labels:?}");
            }
        });
    }
}

/// A qwen35 GPU run fuses the DeltaNet silu-gated RMSNorm into one `Op::GatedRmsNorm`
/// (`Capabilities::gated_rmsnorm`), and its emulated CPU reference must build that graph: the
/// report files its ops under the graph's id, which hashes each op's kind, so a reference that
/// emits the split `QkNorm` + `GatedAct` is refused. The CPU's own reference splits, the
/// GPU's shape fuses, and the two compute the same bits.
#[test]
fn an_emulated_qwen35_run_fuses_the_gated_rmsnorm_where_the_gpu_did() {
    let (g, cfg) = open_synthetic("qwen35-emu-gated-rmsnorm", &qwen35_gguf(false));
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let labels = ["GatedRmsNorm", "QkNorm", "GatedAct"];
    let (r, plain) = qwen35_forced_tapped(&g, &cfg, None, &prompt, &labels, false);
    assert!(!r.shape.gated_rmsnorm, "the CPU reference fuses nothing");
    assert!(
        plain[0] == 0 && plain[1] > 0 && plain[2] > 0,
        "the CPU reference ran {plain:?} of {labels:?}"
    );
    let bits = |f: &crate::seam::ForcedLogits| -> Vec<u32> {
        f.logits.iter().map(|x| x.to_bits()).collect()
    };
    let (split, split_ops) = qwen35_forced_tapped(&g, &cfg, Some(r.shape), &prompt, &labels, false);
    assert_eq!(split_ops, plain, "the split shape ran other ops");
    assert_eq!(bits(&split), bits(&r), "the split shape moved the output");
    let fused_shape = crate::seam::GraphShape {
        gated_rmsnorm: true,
        ..r.shape
    };
    let (fused, ops) = qwen35_forced_tapped(&g, &cfg, Some(fused_shape), &prompt, &labels, false);
    assert!(
        ops[0] > 0 && ops[0] + ops[1] == plain[1] && ops[0] + ops[2] == plain[2],
        "the fused shape ran {ops:?} of {labels:?}, the split one {plain:?}"
    );
    assert_eq!(fused.shape, fused_shape);
    assert_eq!(fused.positions, r.positions);
    assert_eq!(bits(&fused), bits(&r), "fusing moved the output");
}

/// Strided prefill (`batch > 1`) emits no `CopyStrided` for DeltaNet's q/k/v and produces the
/// same logits as the packed graph on a backend that reads the stride.
#[test]
fn qwen35_strided_prefill_emits_no_copy_strided() {
    let (g, cfg) = open_synthetic("qwen35-strided-prefill", &qwen35_gguf(false));
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let labels = ["CopyStrided", "DeltaNet"];
    let (packed, packed_ops) = qwen35_forced_tapped(&g, &cfg, None, &prompt, &labels, false);
    let (strided, strided_ops) = qwen35_forced_tapped(&g, &cfg, None, &prompt, &labels, true);
    assert!(packed_ops[1] > 0, "the DeltaNet layer ran");
    assert!(
        packed_ops[0] >= 3,
        "packed prefill must emit the three CopyStrided ops: {packed_ops:?}"
    );
    assert_eq!(
        strided_ops[0], 0,
        "strided prefill emitted CopyStrided: {strided_ops:?}"
    );
    assert_eq!(strided_ops[1], packed_ops[1], "the same DeltaNet ops ran");
    let bits = |f: &crate::seam::ForcedLogits| -> Vec<u32> {
        f.logits.iter().map(|x| x.to_bits()).collect()
    };
    assert_eq!(
        bits(&strided),
        bits(&packed),
        "strided prefill moved the logits"
    );
}

/// The Vulkan half of `qwen35_strided_deltanet_matches_packed_on_cpu`: the strided decode
/// kernel, keyed on the op's own `src_stride`, scores like the CPU reference.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn qwen35_strided_deltanet_vulkan_matches_cpu() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let (g, cfg) = open_synthetic("qwen35-strided-vk", &qwen35_gguf(true));
    let cpu = infr_cpu::CpuBackend::new();
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let want = fresh_logits(
        &cpu,
        &crate::seam::cpu_upload_bind(&cpu),
        &g,
        &cfg,
        &EngineConfig::default(),
        &prompt,
    );
    let mut ec = EngineConfig::default();
    ec.kernels.vulkan.delta_strided = true;
    let _scope = crate::seam::enter_backend_scope(&vk);
    let bind =
        crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, 64).expect("vulkan weight binder");
    let got = fresh_logits(&vk, &*bind, &g, &cfg, &ec, &prompt);
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("strided DeltaNet vulkan-vs-cpu max err {err:e}");
    assert!(
        err < 2e-2,
        "strided DeltaNet on Vulkan misses the CPU by {err}"
    );
}
