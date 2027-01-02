//! What the Metal device under test allows, printed as `device_fact:` and `kernel_cap:` lines.
//!
//! The macOS runner is the only Metal device every push meets, and it is a paravirtual one. Every
//! kernel test that follows from here asks "can CI check this kernel?", and the answer is the
//! per-pipeline thread cap: the executor compares each wide-threadgroup pipeline's
//! `maxTotalThreadsPerThreadgroup` with what the kernel needs and falls back below it, so a green
//! test may have run the fallback. The device test records the caps (`.github/workflows/metal.yml`
//! lists the lines in the step summary) so a change can say which kernels the runner takes.
//!
//! The device test asserts what can go wrong on a device that answered: an empty name, a zero
//! working set, zero threadgroup memory, a zero cap, a pipeline that would not build. The values
//! themselves are the device's, not ours. Run it alone on a Mac with
//! `cargo test -p infr-metal --test device_facts -- --include-ignored --nocapture`.
//!
//! The kernel list and its drift check are plain code and run on every platform.

mod exec_source;
use exec_source::{exec_files, exec_src};

/// How many times the executor (`exec.rs` and `exec/`) reads a pipeline's
/// `max_total_threads_per_threadgroup()`. A new read
/// site is a new cap check, which [`cap_checked_kernels`] must list: the count moving fails the
/// test, so the list cannot silently fall behind the executor.
const CAP_READ_SITES: usize = 41;

/// The kernels whose pipeline cap the executor reads, each with the threads it needs. The need is
/// what the executor compares against, so a `SHORT` kernel is one the executor refuses to launch,
/// and its tests run the fallback.
///
/// The `min(256, cap)` kernels (`lightning_indexer*`, `index_pool_select*`, `msa_indexer*`,
/// `attn_res_f32`, and `penalties_f32*`) clamp their threadgroup width to the pipeline cap
/// instead of falling back, so their caps are recorded here for CI visibility.
fn cap_checked_kernels() -> Vec<(String, u64)> {
    let exec = exec_src();
    let mut kernels: Vec<(String, u64)> = Vec::new();
    let mut add = |name: String, need: u64| kernels.push((name, need));

    for name in [
        "act_quant_wide_f32",
        "rmsnorm_vec4_f32",
        "rmsnorm_wide_f32",
        "gatedactfused_srow_f32",
        "qknormrope_wide_f32",
        "softmax_wide_f32",
        "dg_eb_sample",
        "hadamard_f32",
        "attn_res_f32",
        "penalties_f32",
        "penalties_f32_dyn",
        "lightning_indexer_f16kv",
        "lightning_indexer_f16kv_dyn",
        "lightning_indexer_cand_dst_f16kv",
        "lightning_indexer_cand_dst_f16kv_dyn",
        "lightning_indexer_cand_src_f16kv",
        "lightning_indexer_cand_src_f16kv_dyn",
        "index_pool_select_f32",
        "index_pool_select_f32_dyn",
        "msa_indexer_f16kv",
        "msa_indexer_f32",
        "msa_indexer_f16kv_dyn",
        "msa_indexer_f32_dyn",
    ] {
        add(name.into(), 256);
    }
    for name in ["mamba2_f32", "kda_f32"] {
        add(name.into(), 32);
    }

    // Attention: the head width 256 instantiations run 16 simdgroups, the narrower ones 32.
    let attn_threads = |hd: u32| if hd == 256 { 512 } else { 1024 };
    for hd in [64u32, 128, 256] {
        for kv in ["f16kv", "q8kv", "q4_0kv", "iq4nlkv"] {
            // The static vector kernels (`vec_kern`, `vq8_kern`, `nat4_kern`).
            add(format!("attnvec_{kv}_hd{hd}"), attn_threads(hd));
            // The replay tape's dynamic-position twin (`dyn_attnvec_kern`).
            add(format!("attnvec_dyn_{kv}_hd{hd}"), attn_threads(hd));
        }
    }
    add("attnvec_split_f16kv_hd256".into(), 256);
    add("attnvec_dyn_split_f16kv_hd256".into(), 256);
    add("attnvec_split_reduce_f32".into(), 32);
    for hd in [64u32, 128, 256] {
        add(format!("attnflash2_f16kv_hd{hd}"), 128);
        add(format!("attnflash2_gqa_f16kv_hd{hd}"), 128);
    }
    add("attnflash2_gqa_reduce_f32".into(), 32);
    for hd in [64u32, 128] {
        add(format!("attnflash2_q8kv_hd{hd}"), 128);
    }
    add("attnflash2_c128_f16kv_hd128".into(), 128);
    add("attnflash2_c256_f16kv_hd64".into(), 128);
    add("attnflash2_c256_f16kv_hd128".into(), 128);
    add("attnflash2_canvas_f16kv_hd256".into(), 128);
    for name in [
        "attnsplit32_f16kv",
        "attnsplit32_f32",
        "attention_canvas32_f16kv",
        "attention_canvas32_f32",
    ] {
        add(name.into(), 1024);
    }
    for name in [
        "attnsplit_f16kv",
        "attnsplit_f32",
        "attnsplit_hd512_f16kv",
        "attnsplit_hd512_f32",
        "attention_canvas_f16kv",
        "attention_canvas_f32",
        "attention_canvas_hd512_f16kv",
        "attention_canvas_hd512_q4_f16kv",
        "attention_canvas_hd512_f32",
    ] {
        add(name.into(), 256);
    }

    // DeltaNet: the scan and its norm prep kernels, one per KPL instantiation.
    for kpl in [1, 2, 4, 8] {
        for family in ["f32", "gates", "prepared", "norm"] {
            add(format!("deltanet_{family}_k{kpl}"), 128);
        }
    }

    // Linear: the cooperative and per-simdgroup tiles need the full 128-thread group. The
    // quantized bases are read off `qui_linear_kerns`, so a new base is covered with no list here.
    for name in [
        "linear_f16_cmm",
        "linear_f16_cmm_ks",
        "linear_bf16_cmm",
        "linear_f32_cmm",
    ] {
        add(name.into(), 128);
    }
    for name in [
        "linear_q4k_cmm_id",
        "linear_q4k_cmm_id_w",
        "linear_q6k_cmm_id",
        "linear_q6k_cmm_id_w",
        "linear_q8_0_cmm_id",
        "linear_q8_0_cmm_id_w",
        "linear_q5_0_cmm_id",
        "linear_q5_0_cmm_id_w",
        "linear_q5k_cmm_id",
        "linear_q5k_cmm_id_w",
        "linear_q4_0_cmm_id",
        "linear_q4_0_cmm_id_w",
    ] {
        add(name.into(), 128);
    }
    let mut bases = 0;
    for line in exec.lines() {
        let Some((_, rest)) = line.split_once("=> kset!(\"") else {
            continue;
        };
        let base = rest.split('"').next().unwrap();
        add(format!("{base}_cmm"), 128);
        add(format!("{base}_cmm_ks"), 128);
        add(format!("{base}_hmm"), 128);
        add(format!("{base}_smm_rt1"), 128);
        add(format!("{base}_smm_rt2"), 128);
        bases += 1;
    }
    assert!(
        bases > 20,
        "the `kset!` scrape of the executor looks broken: only {bases} bases found"
    );
    // The split-k GEMV variants: every `linear_*_ks` literal in the executor.
    let mut ks = 0;
    for lit in exec.split('"').skip(1).step_by(2) {
        if lit.starts_with("linear_")
            && lit.ends_with("_ks")
            && lit
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        {
            add(lit.into(), 128);
            ks += 1;
        }
    }
    assert!(
        ks > 3,
        "the `_ks` scrape of the executor looks broken: only {ks} found"
    );

    kernels.sort();
    kernels.dedup();
    kernels
}

#[test]
fn the_kernel_list_covers_every_cap_read_site() {
    let cap_sites = exec_src()
        .matches("max_total_threads_per_threadgroup()")
        .count();
    assert_eq!(
        cap_sites, CAP_READ_SITES,
        "the executor reads a pipeline's thread cap {cap_sites} times, this test expects \
         {CAP_READ_SITES}: list the kernel behind any new read in `cap_checked_kernels`, then \
         update `CAP_READ_SITES`"
    );
    // The scrapes assert their own yield; building the list runs them.
    assert!(!cap_checked_kernels().is_empty());
}

/// Every place the executor binds a pipeline to an encoder. Each must record the kernel's name
/// (`note_dispatch`) just before, or `dispatched_kernel_names` misses it and a route assertion
/// passes or fails for the wrong reason. A new site fails this count: record it, then raise it.
const DISPATCH_SITES: usize = 5;

#[test]
fn every_pipeline_binding_site_records_its_kernel_name() {
    let mut sites = 0;
    for (file, text) in exec_files() {
        let lines: Vec<&str> = text.lines().collect();
        for i in 0..lines.len() {
            if !lines[i].contains(".setComputePipelineState(") {
                continue;
            }
            sites += 1;
            let recorded = lines[i.saturating_sub(2)..i]
                .iter()
                .any(|l| l.contains("self.note_dispatch("));
            assert!(
                recorded,
                "{file} line {}: `{}` is not preceded by `self.note_dispatch(`",
                i + 1,
                lines[i].trim()
            );
        }
    }
    assert_eq!(
        sites, DISPATCH_SITES,
        "the executor binds a pipeline {sites} times, this test expects {DISPATCH_SITES}"
    );
}

#[cfg(target_os = "macos")]
mod device {
    use super::cap_checked_kernels;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLComputePipelineState, MTLCounterSamplingPoint, MTLCreateSystemDefaultDevice, MTLDevice,
        MTLGPUFamily, MTLLibrary,
    };

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn the_device_facts_and_every_pipeline_cap_are_read() {
        let dev = MTLCreateSystemDefaultDevice().expect("no Metal device");

        let mut facts: Vec<(&str, String)> = vec![("device", dev.name().to_string())];
        for (name, family) in [
            ("supports_family.Apple7", MTLGPUFamily::Apple7),
            ("supports_family.Apple8", MTLGPUFamily::Apple8),
            ("supports_family.Apple9", MTLGPUFamily::Apple9),
            ("supports_family.Mac2", MTLGPUFamily::Mac2),
            ("supports_family.Metal3", MTLGPUFamily::Metal3),
        ] {
            facts.push((name, dev.supportsFamily(family).to_string()));
        }
        facts.push((
            "recommended_max_working_set_size_bytes",
            dev.recommendedMaxWorkingSetSize().to_string(),
        ));
        facts.push((
            "current_allocated_size_bytes",
            dev.currentAllocatedSize().to_string(),
        ));
        facts.push((
            "max_threadgroup_memory_length_bytes",
            dev.maxThreadgroupMemoryLength().to_string(),
        ));
        facts.push((
            "supports_counter_sampling.AtStageBoundary",
            dev.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary)
                .to_string(),
        ));
        for (name, value) in &facts {
            println!("device_fact: {name} = {value}");
        }

        // The backend's own compile options (`Pipelines::build`): fast math off and MSL 3.1. The
        // cap is a property of the compiled pipeline, so the same source and options give the
        // same cap.
        let opts = infr_metal::compile_options();
        let src = NSString::from_str(&infr_metal::msl_source());
        let lib = dev
            .newLibraryWithSource_options_error(&src, Some(&opts))
            .expect("MSL library compile");

        let kernels = cap_checked_kernels();
        let mut read = 0usize;
        let mut short = 0usize;
        let mut unread: Vec<String> = Vec::new();
        let mut zero_cap: Vec<String> = Vec::new();
        for (name, need) in &kernels {
            let pso = lib
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| "function not found".to_string())
                .and_then(|func| {
                    dev.newComputePipelineStateWithFunction_error(&func)
                        .map_err(|e| e.localizedDescription().to_string())
                });
            match pso {
                Ok(pso) => {
                    let cap = pso.maxTotalThreadsPerThreadgroup() as u64;
                    if cap == 0 {
                        zero_cap.push(name.clone());
                    }
                    let verdict = if cap >= *need { "ok" } else { "SHORT" };
                    short += usize::from(cap < *need);
                    println!("kernel_cap: {name} cap={cap} need={need} {verdict}");
                    read += 1;
                }
                Err(e) => {
                    println!("kernel_cap: {name} UNREAD {e}");
                    unread.push(name.clone());
                }
            }
        }
        println!("device_fact: cap_checked_kernels = {read}, short of their need = {short}");

        assert!(
            unread.is_empty(),
            "no pipeline could be built for: {unread:?}"
        );
        assert!(
            zero_cap.is_empty(),
            "a pipeline reported a zero thread cap: {zero_cap:?}"
        );
        assert!(!dev.name().to_string().is_empty(), "the device has no name");
        assert!(
            dev.recommendedMaxWorkingSetSize() > 0,
            "recommendedMaxWorkingSetSize is zero"
        );
        assert!(
            dev.maxThreadgroupMemoryLength() > 0,
            "maxThreadgroupMemoryLength is zero"
        );
    }
}
