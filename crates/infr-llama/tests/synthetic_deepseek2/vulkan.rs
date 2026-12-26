//! The `deepseek2` and `deepseek32` cases on Vulkan.

use super::*;

// ─── Vulkan ──────────────────────────────────────────────────────────────────────

/// CPU vs Vulkan on the same synthetic file — the differential oracle. [`FORCE_BIAS`] pins the
/// routed set identically on both backends, so any divergence here is arithmetic (f16 KV, f16
/// weights, a different reduction order), not a routing near-tie.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek2_matches_cpu() {
    let _lk = gpu_serial_lock();
    let model = grouped_model();
    let cpu = cpu_logits("gpu-parity-cpu", &model);
    let gpu = vulkan_logits("gpu-parity-vk", &model);
    assert!(
        gpu.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan prefill: {gpu:?}"
    );
    let cos = cosine(&cpu, &gpu);
    println!("synthetic deepseek2 cpu-vs-vulkan cosine = {cos}");
    let (cpu_top, gpu_top) = (argmax(&cpu), argmax(&gpu));
    println!("cpu argmax = {cpu_top}, vulkan argmax = {gpu_top}");
    assert_eq!(cpu_top, gpu_top, "CPU and Vulkan disagree on the top token");
    // Tighter than the real-model seam tests' `> 0.5` on purpose: those run 27 layers of Q4_K
    // weights and tolerate routing near-ties flipping, while here the routed set is pinned and the
    // whole model is three f32 layers, so the two backends agree to ~1e-13. A threshold anywhere
    // near the observed value would be a driver-noise tripwire; this one still fails on any real
    // kernel divergence.
    assert!(
        cos > 0.9999,
        "CPU/Vulkan logits diverged on the synthetic deepseek2 model: cosine = {cos}"
    );
}

/// The CPU routing cases, repeated on Vulkan: `moe_topk.comp`'s group-mask and bias branches have
/// their own implementation of every rule the CPU arm implements, so proving them on one backend
/// proves nothing about the other.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek2_routing_paths_execute() {
    let _lk = gpu_serial_lock();
    let grouped = vulkan_logits("vk-grouped", &grouped_model());
    let flat = vulkan_logits("vk-flat", &flat_model());
    assert_routing_differs("vulkan grouped vs flat", &grouped, &flat);

    let unbiased = vulkan_logits("vk-unbiased", &no_bias_model());
    assert_routing_differs("vulkan forcing-bias vs no-bias", &grouped, &unbiased);

    let uniform = vulkan_logits("vk-uniform-bias", &uniform_bias_model());
    let d = max_abs_diff(&uniform, &unbiased);
    println!("vulkan uniform-bias vs no-bias: max|Δ| = {d:e}");
    assert_eq!(
        d, 0.0,
        "a uniform router bias changed the Vulkan output — moe_topk.comp is weighting from the \
         BIASED probs instead of the unbiased ones"
    );
}

/// [`grouped_model`] at expert width `n_ff_exp`, its expert banks in Q8_0 — a format of
/// `infr_core::tensor::MOE_MMQ_DTYPES`, so a prefill chunk past the small-m threshold may take
/// Vulkan's batched expert GEMMs.
fn grouped_q8_experts_model(n_ff_exp: usize) -> SyntheticModel {
    let mut d = ds2_dims(N_GROUPS, N_GROUPS_USED, Some(force_bias()));
    d.n_ff_exp = n_ff_exp;
    let mut m = deepseek2_model(&d);
    for bank in [
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
    ] {
        m = with_fill(m, bank, Fill::Quant(infr_core::tensor::DType::Q8_0));
    }
    m
}

/// The longest prompt [`gpu_synthetic_deepseek2_q8_experts_prefill_matches_cpu`] sweeps to.
/// Prefill batches all but the last token, so its largest chunk is one row past the expert GEMMs'
/// BM=64 row tile, and at `n_ff_exp` 32 one row past the small-m chunk cap
/// (`infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS`): a second chunk.
pub const Q8_EXPERTS_MAX_PROMPT: usize = infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS + 2;

/// The bound on Vulkan's logits against the CPU's on models with `Q8_0` expert banks
/// ([`grouped_q8_experts_model`], `mistral4`'s fused bank), as a fraction of the CPU logits' RMS:
/// the two round the quantized experts' activations differently, a few percent apart (measured);
/// NaN, or a column of the expert FFN left unwritten, is not.
pub const Q8_EXPERTS_MAX_REL: f32 = 0.15;

/// Tighter bound against CPU `reference()` mode (`kernels.cpu.reference = true`, f32 dequant
/// without int8 activation rounding) at `n_ff_exp = 32`, where Vulkan stays on the small-m
/// id-GEMV arm (`linear_native_id_multi`) with f32 activations.
const Q8_EXPERTS_REF_MAX_REL: f32 = 1e-2;

/// **Every prefill length on Vulkan is finite and near the CPU on the Q8_0-banked file**, at
/// `n_ff_exp` 32 (half the batched expert GEMMs' column tile) and 64 (one tile). The first width
/// once gave NaN logits from 10 tokens on, the first prompt whose chunk passed the small-m
/// threshold: the batched gate/up GEMM covered its width in whole 64-column tiles, so at 32 it got
/// no workgroups and its output was uninitialised scratch. [`FORCE_BIAS`] pins the routing, so the
/// gap is arithmetic.
///
/// At `n_ff_exp = 32`, also verifies Vulkan against CPU `reference()` mode so the ~1e-2..1e-1 gap
/// against the production CPU path is confirmed to come from CPU int8 activation rounding rather
/// than from the small-m shader.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek2_q8_experts_prefill_matches_cpu() {
    let _lk = gpu_serial_lock();
    for n_ff_exp in [32, 64] {
        let tmp = TempGguf::write("ds2-q8-experts", &grouped_q8_experts_model(n_ff_exp));
        let model = load(&tmp);
        let ref_model = (n_ff_exp == 32).then(|| {
            let mut cfg = env_cfg();
            cfg.kernels.cpu.reference = true;
            load_with(&tmp, cfg)
        });
        let mut worst = 0f32;
        let mut worst_ref = 0f32;
        for len in 1..=Q8_EXPERTS_MAX_PROMPT {
            let prompt = oracle_prompt(len);
            let gpu = model
                .prefill_logits_vulkan(&prompt)
                .expect("vulkan prefill");
            let cpu = model.prefill_logits_cpu(&prompt).expect("cpu prefill");
            let rel = max_abs_diff(&gpu, &cpu) / rms(&cpu);
            assert!(
                rel <= Q8_EXPERTS_MAX_REL,
                "n_ff_exp {n_ff_exp}, {len} tokens: Vulkan misses the CPU by {rel:e} of the logit \
                 RMS (NaN: a non-finite logit)"
            );
            worst = worst.max(rel);
            if let Some(ref_model) = &ref_model {
                let cpu_ref = ref_model
                    .prefill_logits_cpu(&prompt)
                    .expect("cpu reference prefill");
                let rel_ref = max_abs_diff(&gpu, &cpu_ref) / rms(&cpu_ref);
                assert!(
                    rel_ref <= Q8_EXPERTS_REF_MAX_REL,
                    "n_ff_exp {n_ff_exp}, {len} tokens: Vulkan misses CPU reference() by \
                     {rel_ref:e} of the logit RMS (limit {Q8_EXPERTS_REF_MAX_REL:e})"
                );
                worst_ref = worst_ref.max(rel_ref);
            }
        }
        println!(
            "synthetic deepseek2 q8 experts, n_ff_exp {n_ff_exp}: worst max|Δ| over 1..={} \
             tokens = {worst:e} of the logit RMS",
            Q8_EXPERTS_MAX_PROMPT
        );
        if ref_model.is_some() {
            println!(
                "synthetic deepseek2 q8 experts, n_ff_exp {n_ff_exp} vs CPU reference(): worst \
                 max|Δ| over 1..={} tokens = {worst_ref:e} of the logit RMS",
                Q8_EXPERTS_MAX_PROMPT
            );
        }
    }
}

/// [`grouped_q8_experts_model`]'s narrow width, whose expert FFN takes the small-m path at every
/// chunk height, so the seam caps its Vulkan prefill chunk at
/// `infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS` rows.
const Q8_EXPERTS_NARROW_FF: usize = 32;

/// A prompt of several capped prefill chunks and a partial one: it fits the synthetic file's
/// context, and the chunks it splits into are each the cap's height but the last.
const Q8_EXPERTS_LONG_PROMPT: usize = 3 * infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS + 6;

/// **A long prompt on the narrow Q8_0-banked file matches the CPU on Vulkan**, through several
/// prefill chunks of the small-m cap (the cap itself is checked by the seam's
/// `a_width_failing_moe_model_gets_the_capped_chunk`). Held to [`Q8_EXPERTS_MAX_REL`].
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek2_q8_experts_long_prompt_matches_cpu() {
    let _lk = gpu_serial_lock();
    let tmp = TempGguf::write(
        "ds2-q8-experts-long",
        &grouped_q8_experts_model(Q8_EXPERTS_NARROW_FF),
    );
    let model = load(&tmp);
    let prompt = oracle_prompt(Q8_EXPERTS_LONG_PROMPT);
    let gpu = model
        .prefill_logits_vulkan(&prompt)
        .expect("vulkan prefill");
    let cpu = model.prefill_logits_cpu(&prompt).expect("cpu prefill");
    let rel = max_abs_diff(&gpu, &cpu) / rms(&cpu);
    println!(
        "synthetic deepseek2 q8 experts, {} tokens: max|Δ| = {rel:e} of the logit RMS",
        prompt.len()
    );
    assert!(
        rel <= Q8_EXPERTS_MAX_REL,
        "{} tokens: Vulkan misses the CPU by {rel:e} of the logit RMS",
        prompt.len()
    );
}

/// The pager budget [`gpu_synthetic_deepseek2_q8_experts_paged_matches_cpu`] runs at: a few
/// expert layers' banks, so the synthetic file's experts page through the cache.
const Q8_EXPERTS_PAGER_BYTES: u64 = 4 * 1024 * 1024;

/// **The paged expert path on the narrow Q8_0-banked file matches the CPU.** `paging.cache` sends
/// every MoE layer through `execute_paged_moe`, whose batched arm has its own width gate; the
/// prompt's chunks pass the small-m threshold, so without that gate the paged expert GEMM would be
/// recorded at a partial column tile (and refused by the recorder by name). The run is a
/// production greedy generation ([`infr_llama::SeamModel::greedy_tail_vulkan`], the path that
/// places and pages the experts) and its last step's logits, held to the CPU's over the same
/// tokens at [`Q8_EXPERTS_MAX_REL`].
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek2_q8_experts_paged_matches_cpu() {
    let _lk = gpu_serial_lock();
    let tmp = TempGguf::write(
        "ds2-q8-experts-paged",
        &grouped_q8_experts_model(Q8_EXPERTS_NARROW_FF),
    );
    let model = load(&tmp);
    let prompt = oracle_prompt(Q8_EXPERTS_MAX_PROMPT);
    let tail = model
        .greedy_tail_vulkan(
            |c| c.paging.cache = Some(infr_core::SizeSpec::Bytes(Q8_EXPERTS_PAGER_BYTES)),
            &prompt,
            1,
        )
        .expect("paged vulkan generation");
    let seq: Vec<u32> = prompt.iter().chain(&tail.ids).copied().collect();
    let cpu = model.prefill_logits_cpu(&seq).expect("cpu prefill");
    let rel = max_abs_diff(&tail.row, &cpu) / rms(&cpu);
    println!(
        "synthetic deepseek2 q8 experts, paged, {} tokens: max|Δ| = {rel:e} of the logit RMS",
        seq.len()
    );
    assert!(
        rel <= Q8_EXPERTS_MAX_REL,
        "paged: Vulkan misses the CPU by {rel:e} of the logit RMS"
    );
}

/// [`gpu_synthetic_deepseek2_matches_cpu`]'s V3.2 twin — the only cross-backend check the lightning
/// indexer will ever get, since no real `deepseek32` file exists. Everything the indexer adds runs
/// on the GPU here: `layernorm.comp`, `rope.comp`'s `-DNEOX` build, the second `WriteKv` into the
/// indexer's own cache, `lightning_indexer.comp`, `topk_mask.comp`, and `mla.comp`'s `-DKEY_BIAS`
/// build. `RESTRICT_TOP_K` is in force, so the two backends must also agree on WHICH keys the
/// indexer picked — an integer decision, where a divergence is a whole key swapping in or out
/// rather than a rounding difference.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek32_matches_cpu() {
    let _lk = gpu_serial_lock();
    let model = deepseek32_model();
    let cpu = cpu_logits("ds32-gpu-parity-cpu", &model);
    let gpu = vulkan_logits("ds32-gpu-parity-vk", &model);
    assert!(
        gpu.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan deepseek32 prefill: {gpu:?}"
    );
    let cos = cosine(&cpu, &gpu);
    println!("synthetic deepseek32 cpu-vs-vulkan cosine = {cos}");
    let (cpu_top, gpu_top) = (argmax(&cpu), argmax(&gpu));
    println!("cpu argmax = {cpu_top}, vulkan argmax = {gpu_top}");
    assert_eq!(cpu_top, gpu_top, "CPU and Vulkan disagree on the top token");
    // Same threshold and same reasoning as the deepseek2 twin: three f32 layers with a pinned
    // routed set, so the two backends agree far tighter than this.
    assert!(
        cos > 0.9999,
        "CPU/Vulkan logits diverged on the synthetic deepseek32 model: cosine = {cos}"
    );
}

/// The two top-k properties, repeated on Vulkan: `topk_mask.comp` and `mla.comp`'s `-DKEY_BIAS`
/// build are their own implementations of the rule the CPU arm implements, so proving it on one
/// backend proves nothing about the other.
///
/// The all-selected case is NOT bit-exact here, unlike on the CPU, and the reason is worth stating
/// because it looks like a leak: the two runs take DIFFERENT pipelines (`mla_ff_bias` vs `mla_ff`),
/// and the masked build's score is `red[0] * scale + kbias[j]` — a fused-multiply-add candidate the
/// compiler takes, so the product is rounded ONCE where the unmasked build rounds it twice. With
/// `kbias[j] == 0.0` that is still a ≤1-ULP difference in the score, which the softmax and three
/// layers carry out to ~1e-6 on the logits. The mask really is all-zero: the CPU pair of the same
/// two files agrees to 0.0 exactly, and `topk_mask_parity` pins the Vulkan mask equal to the CPU's.
///
/// So the bound is relative and ~10× above what is observed, which is still four orders below the
/// difference a mask that actually removed keys makes (the case below).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_synthetic_deepseek32_top_k_paths_execute() {
    let _lk = gpu_serial_lock();
    let full = vulkan_logits(
        "vk-ds32-topk-full",
        &at_v32_multiplier(
            deepseek32_model_top_k(UNRESTRICTED_TOP_K),
            infr_llama::arch::DEEPSEEK32,
        ),
    );
    let none = vulkan_logits(
        "vk-ds32-no-indexer",
        &at_v32_multiplier(
            deepseek32_without_indexer_model(),
            infr_llama::arch::DEEPSEEK2,
        ),
    );
    let d = max_abs_diff(&full, &none);
    let scale = rms(&none);
    println!("vulkan deepseek32 top_k>=kv_len vs no indexer: max|Δ| = {d:e} (logit rms {scale:e})");
    assert!(
        d < 1e-5 * scale,
        "an all-selected top-k must add an all-zero mask and leave mla.comp's attention untouched \
         (max|Δ| = {d:e}, logit rms {scale:e})"
    );
    assert_eq!(
        argmax(&full),
        argmax(&none),
        "an all-zero mask changed the top token"
    );

    let restricted = vulkan_logits(
        "vk-ds32-topk-5",
        &at_v32_multiplier(deepseek32_model(), infr_llama::arch::DEEPSEEK32),
    );
    assert_routing_differs(
        "vulkan deepseek32 top_k=5 vs top_k>=kv_len",
        &restricted,
        &full,
    );
}
