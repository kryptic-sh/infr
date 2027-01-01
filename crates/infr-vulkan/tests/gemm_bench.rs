#![cfg(not(target_os = "macos"))]
//! Perf micro-benchmarks with zero-filled weights and activations; no parity claim, but for the
//! comparison `decode_attn_variants_bench` opens with.
//! Integrated devices use reduced shapes before recording any work. Unsupported direct coopmat
//! variants are reported, never replaced by a fallback under the same label. Timings include bounded
//! record/submit/wait batches, and stopped samples do not produce throughput statistics.
//! The timings need `INFR_MEASURE=1`. Without it each bench prints `not measured`, and only the
//! host tests, `gemm_builds_of_the_benches_write_zeros_from_zero_inputs` and the checks of
//! `decode_attn_variants_bench` run.
//! Run: INFR_MEASURE=1 cargo test -p infr-vulkan --test gemm_bench --release -- --include-ignored
//! --nocapture --test-threads=1

mod bench_support;

use bench_support::backend_with as be_with;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_vulkan::{DELTANET_CHUNKED_SHARED_BYTES, DELTANET_SPLIT_SHARED_BYTES, VulkanBackend};
use std::time::Duration;

fn profile<T>(be: &VulkanBackend, small: T, discrete: T) -> T {
    if be.capabilities().integrated {
        small
    } else {
        discrete
    }
}

fn supported(available: bool, variant: &str) -> bool {
    if !available {
        println!("{variant}: unsupported");
    }
    available
}

// Static arrays in the DeltaNet shaders; runtime kd/vd do not shrink these.
// deltanet_scan.comp uses (128*8 + 32*32 + 32*8 + 3*32) f32s; gates has no shared arrays.

fn shared_capacity(available: u32, required: u32, variant: &str) -> bool {
    supported(
        available >= required,
        &format!("{variant} (shared memory: required={required} available={available} bytes)"),
    )
}

#[test]
fn deltanet_shared_capacity_boundaries() {
    assert_eq!(DELTANET_CHUNKED_SHARED_BYTES, 42_624);
    assert_eq!(DELTANET_SPLIT_SHARED_BYTES, 50_304);
    for required in [DELTANET_CHUNKED_SHARED_BYTES, DELTANET_SPLIT_SHARED_BYTES] {
        assert!(!shared_capacity(32_768, required, "DeltaNet"));
        assert!(!shared_capacity(required - 1, required, "DeltaNet"));
        assert!(shared_capacity(required, required, "DeltaNet"));
        assert!(shared_capacity(required + 1, required, "DeltaNet"));
    }
    assert!(!shared_capacity(
        DELTANET_CHUNKED_SHARED_BYTES,
        DELTANET_SPLIT_SHARED_BYTES,
        "deltanet_split",
    ));
}

fn routing_offsets(counts: &[u32], tokens: usize, pairs: usize) -> Vec<u32> {
    let mut total = 0u32;
    let offsets = counts
        .iter()
        .map(|&count| {
            assert!(count as usize <= tokens, "expert count exceeds token bound");
            let offset = total;
            total += count;
            assert!(
                total as usize <= pairs,
                "expert segment exceeds packed buffer"
            );
            offset
        })
        .collect();
    assert_eq!(total as usize, pairs);
    offsets
}

fn bank_bytes(dtype: infr_core::DType, experts: usize, k: usize, n: usize) -> usize {
    let (elements, bytes) = infr_gguf::block_layout(dtype);
    assert!(k.is_multiple_of(elements));
    experts * n * (k / elements) * bytes
}

const SMALL_SKEW: [u32; 8] = [32, 0, 17, 7, 3, 2, 2, 1];
const SMALL_BALANCED: &[(&str, usize, usize, usize, usize, usize)] = &[
    ("integrated balanced low", 512, 256, 8, 2, 32),
    ("integrated balanced high", 512, 256, 8, 2, 132),
];

#[test]
fn integrated_routing_and_bank_layout() {
    assert!(!supported(false, "unsupported capability regression"));
    assert!(supported(true, "supported capability regression"));
    assert_eq!(
        routing_offsets(&SMALL_SKEW, 32, 64),
        [0, 32, 32, 49, 56, 59, 61, 63]
    );
    assert!(SMALL_SKEW.contains(&0));
    assert!(SMALL_SKEW.iter().any(|c| !c.is_multiple_of(32)));
    let mut averages = Vec::new();
    for &(_, ne, nff, experts, used, tokens) in SMALL_BALANCED {
        assert_eq!((ne, nff, experts), (512, 256, 8));
        let pairs = tokens * used;
        let counts = vec![(pairs / experts) as u32; experts];
        let offsets = routing_offsets(&counts, tokens, pairs);
        assert_eq!(
            offsets.last().unwrap() + counts.last().unwrap(),
            pairs as u32
        );
        averages.push(pairs / experts);
    }
    assert_eq!(averages, [8, 33]);
    assert_eq!(
        bank_bytes(infr_core::DType::Q6K, 8, 256, 512),
        8 * 512 * 210
    );
    assert_eq!(
        bank_bytes(infr_core::DType::Q5K, 8, 256, 512),
        8 * 512 * 176
    );
}

#[test]
#[should_panic(expected = "expert count exceeds token bound")]
fn routing_rejects_over_bound() {
    routing_offsets(&[33], 32, 33);
}

#[test]
#[should_panic(expected = "expert segment exceeds packed buffer")]
fn routing_rejects_overflowing_segment() {
    routing_offsets(&[32, 1], 32, 32);
}

#[test]
#[should_panic(expected = "assertion `left == right` failed")]
fn routing_rejects_missing_pairs() {
    routing_offsets(&[31], 32, 32);
}

/// Records `op` over an output filled with NaN, then checks that it built `kernel` and wrote zero
/// to each of the first `written` outputs, which is what zeroed weights and activations give.
fn assert_dispatches(
    be: &VulkanBackend,
    kernel: &str,
    outputs: usize,
    written: usize,
    op: impl Fn(&infr_vulkan::Recorder<'_>, &dyn Buffer),
) {
    let out = be.alloc(outputs * 4, BufferUsage::Activations).unwrap();
    be.upload(out.as_ref(), bytemuck::cast_slice(&vec![f32::NAN; outputs]))
        .unwrap();
    let rec = be.recorder().unwrap();
    op(&rec, out.as_ref());
    rec.finish().unwrap();
    let built = be.built_kernel_names();
    assert!(built.contains(&kernel), "`{kernel}` did not run: {built:?}");
    let mut got = vec![0f32; outputs];
    be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    assert!(
        got[..written].iter().all(|&v| v == 0.0),
        "`{kernel}` left an output unwritten or not zero"
    );
}

fn zeroed(be: &VulkanBackend, bytes: usize, usage: BufferUsage) -> Box<dyn Buffer> {
    let buf = be.alloc(bytes, usage).unwrap();
    be.upload(buf.as_ref(), &vec![0u8; bytes]).unwrap();
    buf
}

/// The GEMM tile builds the benches of this file can dispatch for their formats and shapes, and
/// the one expert build of theirs that nothing else is known to run, one small dispatch each, so
/// that each still runs when nothing is measured. The tiles run with `gemm.coopmat_fresh_acc` off
/// and on. The benches' other expert builds are run by `expert_gemm_hi_matches_its_decomposition`,
/// the Q5_0 grid check of `kq_gemm_tests.rs` and
/// `moe_ffn_batched_split_q5k_down_matches_host`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gemm_builds_of_the_benches_write_zeros_from_zero_inputs() {
    use infr_core::DType;
    const K: usize = 512;
    const N: usize = 128;
    const SPLITS: usize = 2;
    let pinned = |fresh: bool, wide: bool, warp: bool| {
        be_with(move |v| {
            v.tune.pin("gemm_warp.enabled", &warp.to_string());
            v.tune.pin("gemm.coopmat_fresh_acc", &fresh.to_string());
            v.tune.pin("gemm_warp.bm32_max_m", "24");
            v.tune.pin("gemm_warp.bm16_max_m", "16");
            v.tune.pin("gemm_warp.wide_tile", &wide.to_string());
            v.tune.pin("gemm_warp.wide_min_grid", "1");
            v.tune.pin("moe_mmq.bm32_max_avg_rows", "24");
        })
    };
    let be = pinned(false, false, true);

    if be.capabilities().f16_coopmat() {
        for fresh in [false, true] {
            // The default tile config, the wide tile and no warp tiles.
            let narrow = pinned(fresh, false, true);
            let wide = pinned(fresh, true, true);
            let plain = pinned(fresh, false, false);
            // The warp tiles of the K-quants have a fresh-accumulator twin, which is what the
            // switch dispatches.
            let routed = |kernel: &str, dtype: DType| {
                if fresh && kernel.contains("_warp_") && dtype != DType::Q8_0 {
                    format!("{kernel}_fa")
                } else {
                    kernel.to_owned()
                }
            };

            // f32 activations: (backend, kernel, weight dtype, output width)
            for (be, kernel, dtype, n) in [
                (&narrow, "native_gemm_warp_q4k_n128", DType::Q4K, N),
                (&narrow, "native_gemm_warp_q8_0_n128", DType::Q8_0, N),
                (&narrow, "native_gemm_warp_q4k", DType::Q4K, 256),
                (&narrow, "native_gemm_warp_q8_0", DType::Q8_0, 256),
                (&plain, "native_gemm_q4k", DType::Q4K, N),
                (&plain, "native_gemm_q8_0", DType::Q8_0, N),
            ] {
                let (m, mpad) = (8, 64);
                let a = zeroed(be, mpad * K * 4, BufferUsage::Activations);
                let w = zeroed(be, bank_bytes(dtype, 1, K, n), BufferUsage::Weights);
                assert_dispatches(be, &routed(kernel, dtype), mpad * n, m * n, |rec, c| {
                    rec.matmul_native(dtype, a.as_ref(), w.as_ref(), c, m, K, n);
                });
            }

            // f16 activations: (backend, kernel, weight dtype, rows, output width)
            for (be, kernel, dtype, m, n) in [
                (
                    &narrow,
                    "native_gemm_warp_q4k_n128_ag_bm16",
                    DType::Q4K,
                    8usize,
                    N,
                ),
                (
                    &narrow,
                    "native_gemm_warp_q4k_n128_ag_bm32",
                    DType::Q4K,
                    20,
                    N,
                ),
                (&narrow, "native_gemm_warp_q4k_n128_ag", DType::Q4K, 64, N),
                (
                    &narrow,
                    "native_gemm_warp_q6k_n128_ag_bm16",
                    DType::Q6K,
                    8,
                    N,
                ),
                (
                    &narrow,
                    "native_gemm_warp_q6k_n128_ag_bm32",
                    DType::Q6K,
                    20,
                    N,
                ),
                (&narrow, "native_gemm_warp_q6k_n128_ag", DType::Q6K, 64, N),
                (&wide, "native_gemm_warp_q4k_ag", DType::Q4K, 64, 256),
            ] {
                let mpad = m.next_multiple_of(64);
                let a = zeroed(be, mpad * K * 2, BufferUsage::Activations);
                let w = zeroed(be, bank_bytes(dtype, 1, K, n), BufferUsage::Weights);
                let addr = w.device_addr().unwrap();
                assert_dispatches(be, &routed(kernel, dtype), mpad * n, m * n, |rec, c| {
                    rec.matmul_native_f16a(dtype, a.as_ref(), addr, 0, c, m, K, n);
                });
            }

            for (kernel, dtype) in [
                ("native_gemm_warp_q4k_sk_ag", DType::Q4K),
                ("native_gemm_warp_q5k_sk_ag", DType::Q5K),
                ("native_gemm_warp_q6k_sk_ag", DType::Q6K),
                ("native_gemm_warp_q8_0_sk_ag", DType::Q8_0),
            ] {
                let (m, mpad) = (8, 64);
                let a = zeroed(&narrow, mpad * K * 2, BufferUsage::Activations);
                let w = zeroed(&narrow, bank_bytes(dtype, 1, K, N), BufferUsage::Weights);
                let partials = zeroed(&narrow, SPLITS * mpad * N * 4, BufferUsage::Activations);
                let addr = w.device_addr().unwrap();
                assert_dispatches(
                    &narrow,
                    &routed(kernel, dtype),
                    mpad * N,
                    m * N,
                    |rec, c| {
                        rec.matmul_native_splitk(
                            dtype,
                            a.as_ref(),
                            addr,
                            0,
                            partials.as_ref(),
                            c,
                            m,
                            K,
                            N,
                            SPLITS,
                            true,
                        );
                    },
                );
            }
        }
    } else {
        infr_testkit::note_skip(&"the dense GEMM tiles need f16 cooperative matrix");
    }

    if be.capabilities().i8_dot {
        const EXPERTS: usize = 4;
        const PER_EXPERT: usize = 8;
        const PAIRS: usize = EXPERTS * PER_EXPERT;
        const NE: usize = 64;
        // Room past the pairs for the tile that reads past a segment's end.
        const PADDED: usize = 128;
        let counts_v = [PER_EXPERT as u32; EXPERTS];
        let offsets_v = routing_offsets(&counts_v, PAIRS, PAIRS);
        let input = |bytes: usize| zeroed(&be, bytes, BufferUsage::Activations);
        let qa = input(PADDED * K);
        let dact = input(PADDED * (K / 32) * 2);
        let sact = input(PADDED * (K / 32) * 2);
        let counts = input(EXPERTS * 4);
        be.upload(counts.as_ref(), bytemuck::cast_slice(&counts_v))
            .unwrap();
        let offsets = input(EXPERTS * 4);
        be.upload(offsets.as_ref(), bytemuck::cast_slice(&offsets_v))
            .unwrap();
        let dtype = DType::Q5K;
        let w = zeroed(&be, bank_bytes(dtype, EXPERTS, K, NE), BufferUsage::Weights);
        let kernel = "native_gemm_mmq_q5k_xp32";
        assert_dispatches(&be, kernel, PADDED * NE, PAIRS * NE, |rec, c| {
            // One active expert a token keeps the average under the small row tile's limit.
            rec.matmul_mmq_experts(
                dtype,
                "only_dispatch",
                qa.as_ref(),
                dact.as_ref(),
                Some(sact.as_ref()),
                w.as_ref(),
                0,
                NE * K,
                counts.as_ref(),
                offsets.as_ref(),
                c,
                PAIRS,
                K,
                NE,
                EXPERTS,
                1,
            );
        });
    } else {
        infr_testkit::note_skip(&"the expert GEMMs need an int8 dot product");
    }
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn q4k_gemm_variants_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let reps = 20usize;
    // `mmq` = the dp4a int8 arm; `native` = `matmul_native`, whose tile pick reads
    // `gemm_warp.enabled` off the backend it is recorded on.
    let run = |be: &VulkanBackend, name: &str, mmq: bool| {
        if !supported(
            if mmq {
                be.capabilities().i8_dot
            } else {
                be.capabilities().f16_coopmat()
            },
            name,
        ) {
            return;
        }
        let (m, k, n) = profile(be, (8usize, 512usize, 256usize), (512, 1024, 6144));
        // Q4_K: 144 bytes / 256 elems
        let wbytes = n * k / 256 * 144;
        let w = be.alloc(wbytes, BufferUsage::Weights).unwrap();
        let mpad = m.div_ceil(64) * 64;
        let a = be.alloc(mpad * k * 4, BufferUsage::Activations).unwrap();
        let c = be
            .alloc(m.div_ceil(64) * 64 * n * 4, BufferUsage::Activations)
            .unwrap();
        // mmq activation quant buffers
        let nblk = k / 32;
        let qa = be.alloc(mpad * k, BufferUsage::Activations).unwrap();
        let dact = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();
        let f = |rec: &infr_vulkan::Recorder| {
            if mmq {
                rec.quant_q8(a.as_ref(), qa.as_ref(), dact.as_ref(), sact.as_ref(), m, k);
                rec.matmul_mmq_q4k(
                    qa.as_ref(),
                    dact.as_ref(),
                    sact.as_ref(),
                    w.as_ref(),
                    0,
                    c.as_ref(),
                    m,
                    k,
                    n,
                );
            } else {
                rec.matmul_native(
                    infr_core::DType::Q4K,
                    a.as_ref(),
                    w.as_ref(),
                    c.as_ref(),
                    m,
                    k,
                    n,
                );
            }
        };
        // warmup (pipeline compile)
        let Some(us) = bench_support::time(be, name, reps, f).unwrap().mean_us() else {
            return;
        };
        let gflops = (2.0 * m as f64 * n as f64 * k as f64) / (us * 1e3);
        println!("{name:>10}: {us:8.1} us/GEMM  ({gflops:.0} GFLOP/s)");
    };

    let be = be_with(|_| {});
    run(&be, "mmq", true);
    let be64 = be_with(|v| v.tune.pin("gemm_warp.enabled", "false"));
    run(&be64, "no-warp-config", false);
    run(&be, "default-config", false);
}

/// Sum the real qwen35 prefill GEMM inventory (one 512-row chunk) on the warp kernel — ground
/// truth for how much of the chunk's execute time is genuinely GEMM.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn qwen35_gemm_inventory_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let Some(be) = bench_support::optional_backend() else {
        return;
    };
    if !supported(be.capabilities().f16_coopmat(), "direct coopmat variants") {
        return;
    }
    let m = profile(&be, 64usize, 512);
    // (k, n, count): DeltaNet-layer in-proj/out/FFN ×18, attention-layer qkv/out/FFN ×6
    let shapes = [
        (1024usize, 6144usize, 18usize), // qkvz in-proj
        (2048, 1024, 18),                // deltanet out-proj
        (1024, 4096, 24),                // FFN gate+up (both layer kinds)
        (2048, 1024, 24),                // FFN down
        (1024, 3072, 6),                 // attn qkv(+gate)
        (2048, 1024, 6),                 // attn out
    ];
    let a = be.alloc(m * 2048 * 4, BufferUsage::Activations).unwrap();
    let c = be.alloc(m * 6144 * 4, BufferUsage::Activations).unwrap();
    let mut total = 0f64;
    for (k, n, cnt) in shapes {
        let (k, n) = profile(&be, (512, 256), (k, n));
        let w = be.alloc(n * k / 256 * 144, BufferUsage::Weights).unwrap();
        // warmup
        let Some(us) = bench_support::time(&be, &format!("qwen35 m={m} k={k} n={n}"), 10, |rec| {
            rec.matmul_native(
                infr_core::DType::Q4K,
                a.as_ref(),
                w.as_ref(),
                c.as_ref(),
                m,
                k,
                n,
            );
        })
        .unwrap()
        .mean_us() else {
            return;
        };
        println!(
            "[{k}x{n}] {us:8.1} us  ×{cnt} = {:.1} ms",
            us * cnt as f64 / 1e3
        );
        total += us * cnt as f64 / 1e3;
    }
    println!("qwen35 profile-scaled m={m} GEMM total: {total:.1} ms");
}

/// Sum the real qwen3-0.6B Q8_0 prefill GEMM inventory (m=512) per kernel variant — the pp512
/// sweep gap is 84% GEMM time, and the suspect is narrow-n occupancy on the warp tile (n=1024 →
/// 32 workgroups on a 96-CU part). Prints per-shape µs + effective TFLOPS for warp vs native64.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn qwen3_gemm_inventory_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    // (k, n, count/layer-set): q, k+v, o, gate+up (fused), down — 28 layers.
    let shapes = [
        (1024usize, 2048usize, 28usize), // q
        (1024, 1024, 56),                // k, v
        (2048, 1024, 28),                // o
        (1024, 6144, 28),                // gate+up (combined)
        (3072, 1024, 28),                // down
    ];
    // One backend per tile tier (`gemm_warp.enabled`), each with its own buffers.
    for (variant, be) in [
        ("default-config", be_with(|_| {})),
        (
            "no-warp-config",
            be_with(|v| v.tune.pin("gemm_warp.enabled", "false")),
        ),
    ] {
        if !supported(be.capabilities().f16_coopmat(), variant) {
            continue;
        }
        let m = profile(&be, 64usize, 512);
        let a = be.alloc(m * 3072 * 4, BufferUsage::Activations).unwrap();
        let c = be.alloc(m * 6144 * 4, BufferUsage::Activations).unwrap();
        let mut total = 0f64;
        for (k, n, cnt) in shapes {
            let (k, n) = profile(&be, (512, 256), (k, n));
            let w = be.alloc(n * k / 32 * 34, BufferUsage::Weights).unwrap();
            let Some(us) =
                bench_support::time(&be, &format!("{variant} m={m} k={k} n={n}"), 20, |rec| {
                    rec.matmul_native(
                        infr_core::DType::Q8_0,
                        a.as_ref(),
                        w.as_ref(),
                        c.as_ref(),
                        m,
                        k,
                        n,
                    );
                })
                .unwrap()
                .mean_us()
            else {
                return;
            };
            let tflops = (2.0 * m as f64 * k as f64 * n as f64) / us / 1e6;
            println!(
                "[{variant:>8}] [{k}x{n}] {us:8.1} us  {tflops:5.1} TF  ×{cnt} = {:.2} ms",
                us * cnt as f64 / 1e3
            );
            total += us * cnt as f64 / 1e3;
        }
        println!("[{variant:>8}] qwen3 profile-scaled m={m} GEMM total: {total:.1} ms\n");
    }
}

/// The kernel-tuning harness: the real 8B Q4_K prefill shapes (m=512) on the warp kernel —
/// these run at the kernel's ceiling (~33-36 TF vs llama.cpp's ~45-50 on the same shapes), so
/// any micro-arch change shows here directly. Serialized reps = per-dispatch latency.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn qwen3_8b_gemm_shapes_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = bench_support::backend();
    if !supported(be.capabilities().f16_coopmat(), "direct coopmat variants") {
        return;
    }
    let m = profile(&be, 64usize, 512);
    let shapes = [
        (4096usize, 6144usize, "qkv"),
        (4096, 4096, "o"),
        (4096, 24576, "gate+up"),
        (12288, 4096, "down"),
    ];
    let a = be.alloc(m * 12288 * 4, BufferUsage::Activations).unwrap();
    let a16 = be.alloc(m * 12288 * 2, BufferUsage::Activations).unwrap();
    let c = be.alloc(m * 24576 * 4, BufferUsage::Activations).unwrap();
    for (k, n, label) in shapes {
        let (k, n) = profile(&be, (512, 256), (k, n));
        let w = be.alloc(n * k / 256 * 144, BufferUsage::Weights).unwrap();
        for f16a in [false, true] {
            let run = |rec: &infr_vulkan::Recorder| {
                if f16a {
                    rec.store_f16(a.as_ref(), a16.as_ref(), m * k, 0);
                    rec.matmul_native_f16a(
                        infr_core::DType::Q4K,
                        a16.as_ref(),
                        w.device_addr().unwrap(),
                        0,
                        c.as_ref(),
                        m,
                        k,
                        n,
                    );
                } else {
                    rec.matmul_native(
                        infr_core::DType::Q4K,
                        a.as_ref(),
                        w.as_ref(),
                        c.as_ref(),
                        m,
                        k,
                        n,
                    );
                }
            };
            let Some(us) = bench_support::time(
                &be,
                &format!("{label} m={m} k={k} n={n} f16a={f16a}"),
                10,
                run,
            )
            .unwrap()
            .mean_us() else {
                continue;
            };
            let tflops = (2.0 * m as f64 * k as f64 * n as f64) / us / 1e6;
            let tag = if f16a { "f16a" } else { "f32 " };
            println!("[{label:>8}] [{k}x{n}] {tag} {us:8.1} us  {tflops:5.1} TF");
        }
    }
}

/// Wide-square occupancy sweep: the n=4096 Q4_K prefill shapes (o-proj 4096x4096, down
/// 12288x4096) land on the WIDE ag tile at exactly ceil(m/64)·(n/256) = 8·16 = 128 workgroups —
/// underfilling a 48-WGP part (144 slots at occ 3) → ~36 TF vs ~48-50 for the well-filled shapes.
/// Sweeps: wide ag (old default, via `gemm_warp.wide_tile`), n128 ag (new default), and split-K
/// at splits 2/3/4 (2×/3×/4× workgroups + a reduce). Run:
/// INFR_MEASURE=1 cargo test -p infr-vulkan --test gemm_bench wide_square -- --ignored --nocapture
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn wide_square_occupancy_sweep() {
    if infr_testkit::measurement_only() {
        return;
    }
    let dt = infr_core::DType::Q4K;
    let shapes = [
        (4096usize, 4096usize, "o"),
        (12288, 4096, "down"),
        (4096, 6144, "qkv"),
        (4096, 24576, "gate+up"),
    ];
    // Two backends: the default (n128) tile and the restored BN=256 wide tile
    // (`gemm_warp.wide_tile`). Buffers belong to their backend.
    let be = be_with(|_| {});
    if !supported(be.capabilities().f16_coopmat(), "direct coopmat variants") {
        return;
    }
    let bew = be_with(|v| v.tune.pin("gemm_warp.wide_tile", "true"));
    let m = profile(&be, 64usize, 512);
    let scratch = |b: &VulkanBackend| {
        (
            b.alloc(m * 12288 * 4, BufferUsage::Activations).unwrap(),
            b.alloc(m * 12288 * 2, BufferUsage::Activations).unwrap(),
            b.alloc(m * 24576 * 4, BufferUsage::Activations).unwrap(),
        )
    };
    let (a, a16, c) = scratch(&be);
    let (aw, a16w, cw) = scratch(&bew);
    let reps = 30usize;
    let tf = |us: f64, k: usize, n: usize| (2.0 * m as f64 * k as f64 * n as f64) / us / 1e6;

    for (k, n, label) in shapes {
        let (k, n) = profile(&be, (512, 256), (k, n));
        let w = be.alloc(n * k / 256 * 144, BufferUsage::Weights).unwrap();
        let ww = bew.alloc(n * k / 256 * 144, BufferUsage::Weights).unwrap();
        let mpad = m.div_ceil(64) * 64;
        let time = |b: &VulkanBackend, f: &dyn Fn(&infr_vulkan::Recorder)| {
            bench_support::time(b, &format!("{label} m={m} k={k} n={n}"), reps, f)
                .unwrap()
                .mean_us()
        };

        // wide ag (old BN=256 tile, restored via `gemm_warp.wide_tile`)
        let Some(us) = time(&bew, &|rec| {
            rec.store_f16(aw.as_ref(), a16w.as_ref(), m * k, 0);
            rec.matmul_native_f16a(
                dt,
                a16w.as_ref(),
                ww.device_addr().unwrap(),
                0,
                cw.as_ref(),
                m,
                k,
                n,
            );
        }) else {
            continue;
        };
        println!(
            "[{label:>5}] [{k}x{n}] wide-config  {us:7.1} us  {:5.1} TF",
            tf(us, k, n)
        );

        // n128 ag (BN=128 → 2× workgroups) — the new default
        let Some(us) = time(&be, &|rec| {
            rec.store_f16(a.as_ref(), a16.as_ref(), m * k, 0);
            rec.matmul_native_f16a(
                dt,
                a16.as_ref(),
                w.device_addr().unwrap(),
                0,
                c.as_ref(),
                m,
                k,
                n,
            );
        }) else {
            continue;
        };
        println!(
            "[{label:>5}] [{k}x{n}] default-config {us:7.1} us  {:5.1} TF",
            tf(us, k, n)
        );

        // narrow split-K, splits 2/3/4
        for splits in [2usize, 3, 4] {
            let pk = be
                .alloc(splits * mpad * n * 4, BufferUsage::Activations)
                .unwrap();
            let Some(us) = time(&be, &|rec| {
                rec.store_f16(a.as_ref(), a16.as_ref(), m * k, 0);
                rec.matmul_native_splitk(
                    dt,
                    a16.as_ref(),
                    w.device_addr().unwrap(),
                    0,
                    pk.as_ref(),
                    c.as_ref(),
                    m,
                    k,
                    n,
                    splits,
                    true,
                );
            }) else {
                continue;
            };
            println!(
                "[{label:>5}] [{k}x{n}] split-k x{splits}     {us:7.1} us  {:5.1} TF",
                tf(us, k, n)
            );
        }
    }
}

/// Crossover characterization: wide (BN=256) vs n128 (BN=128) ag tile across a grid of (m, k, n)
/// that spans the small-model regime (shallow k 1024-1152, small n) and the 8B regime (deep k,
/// large n). Finds whether the wide tile EVER beats n128 (→ a shape-gated selection), or n128 wins
/// throughout (→ the flat flip is safe). Run:
/// INFR_MEASURE=1 cargo test -p infr-vulkan --test gemm_bench crossover -- --ignored --nocapture
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn wide_n128_crossover_sweep() {
    if infr_testkit::measurement_only() {
        return;
    }
    // One backend per tile (`gemm_warp.wide_tile`) — the arms interleave, so they must be
    // two live devices rather than one device and an env flip between runs.
    let be = be_with(|_| {});
    if !supported(be.capabilities().f16_coopmat(), "direct coopmat variants") {
        return;
    }
    let bew = be_with(|v| v.tune.pin("gemm_warp.wide_tile", "true"));
    let dt = infr_core::DType::Q4K;
    // (m, k, n): only n%256==0 (wide-eligible). Covers qwen3-0.6b (k=1024, n up to 6144),
    // gemma-3-1b-shaped (k=1152), and the 8B shapes; plus small-m (last prefill chunk) rows.
    let grid = [
        (512usize, 1024usize, 2048usize),
        (512, 1024, 6144),
        (512, 1152, 6912),
        (512, 1152, 13824),
        (512, 2048, 1024),
        (512, 3072, 1024),
        (512, 4096, 4096),
        (512, 4096, 6144),
        (512, 4096, 24576),
        (512, 12288, 4096),
        (256, 1024, 6144),
        (128, 1024, 6144),
        (64, 4096, 4096),
        (256, 4096, 4096),
    ];
    let amax = profile(&be, 512usize, 12288);
    let nmax = profile(&be, 256usize, 24576);
    let a16 = be.alloc(512 * amax * 2, BufferUsage::Activations).unwrap();
    let c = be.alloc(512 * nmax * 4, BufferUsage::Activations).unwrap();
    let a16w = bew.alloc(512 * amax * 2, BufferUsage::Activations).unwrap();
    let cw = bew.alloc(512 * nmax * 4, BufferUsage::Activations).unwrap();
    let reps = 40usize;
    println!(
        "{:>4} {:>6} {:>6} | {:>8} {:>8} | {:>8} {:>8} | winner",
        "m", "k", "n", "wide us", "wideTF", "n128 us", "n128TF"
    );
    'shape: for (m, k, n) in grid {
        let (m, k, n) = profile(&be, (64usize, 512, 256), (m, k, n));
        let w = be.alloc(n * k / 256 * 144, BufferUsage::Weights).unwrap();
        let ww = bew.alloc(n * k / 256 * 144, BufferUsage::Weights).unwrap();
        let tf = |us: f64| (2.0 * m as f64 * k as f64 * n as f64) / us / 1e6;
        let time = |wide: bool| {
            let (b, aa, cc, wt) = if wide {
                (&bew, &a16w, &cw, &ww)
            } else {
                (&be, &a16, &c, &w)
            };
            let f = |rec: &infr_vulkan::Recorder| {
                rec.matmul_native_f16a(
                    dt,
                    aa.as_ref(),
                    wt.device_addr().unwrap(),
                    0,
                    cc.as_ref(),
                    m,
                    k,
                    n,
                );
            };
            bench_support::time(b, &format!("wide-config={wide} m={m} k={k} n={n}"), reps, f)
                .unwrap()
                .mean_us()
        };
        // interleave wide/n128 twice, take the min of each (thermal-robust)
        let (mut uw, mut un) = (f64::MAX, f64::MAX);
        for _ in 0..2 {
            let Some(wide) = time(true) else {
                continue 'shape;
            };
            let Some(narrow) = time(false) else {
                continue 'shape;
            };
            uw = uw.min(wide);
            un = un.min(narrow);
        }
        let win = if un < uw {
            "default-config"
        } else {
            "wide-config"
        };
        let wide_grid = m.div_ceil(64) * (n / 256).max(1);
        println!(
            "{m:>4} {k:>6} {n:>6} | {uw:8.1} {:8.1} | {un:8.1} {:8.1} | {win}  (wg={wide_grid})",
            tf(uw),
            tf(un)
        );
    }
}

/// Per-op serialization floor: a chain of small hazard-dependent dispatches (each reads the
/// previous one's output → global barrier each). wall/ops ≈ the fixed bubble every seam op pays
/// on top of its kernel time — the number that says how much op-count reduction / overlap is worth.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn chained_op_bubble_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = bench_support::backend();
    let (rows, cols) = profile(&be, (8usize, 256usize), (512, 1024));
    let n = rows * cols;
    let a = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let b = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let w = be.alloc(cols * 4, BufferUsage::Activations).unwrap();
    for ops in [50usize, 400] {
        let next = std::cell::Cell::new(false);
        // One ping-pong dispatch is a logical operation; helper batches stay below the cap.
        let timing = bench_support::time(
            &be,
            &format!("chained rmsnorm rows={rows} cols={cols} requested={ops}"),
            ops,
            |rec| {
                let (x, y) = if next.get() { (&b, &a) } else { (&a, &b) };
                next.set(!next.get());
                rec.rmsnorm(x.as_ref(), w.as_ref(), y.as_ref(), rows, cols, 1e-6);
            },
        )
        .unwrap();
        if let Some(us) = timing.mean_us() {
            println!("{ops} bounded chained rmsnorm: {us:.1} us/op (includes submission seams)");
        }
    }
}

/// Real isolated cost of the two remaining big prefill ops at qwen35 shapes.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn qwen35_dn_attn_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = bench_support::backend();
    let rows = profile(&be, 8usize, 512);
    let (nv, nk, kd, vd) = profile(&be, (2usize, 2usize, 32usize, 32usize), (16, 16, 128, 128));
    let reps = 10usize;
    for (split_variant, required, variant) in [
        (false, DELTANET_CHUNKED_SHARED_BYTES, "deltanet_chunked"),
        (true, DELTANET_SPLIT_SHARED_BYTES, "deltanet_split"),
    ] {
        if !shared_capacity(be.max_shared_memory_bytes(), required, variant) {
            continue;
        }
        if split_variant
            && !supported(
                be.capabilities().f16_coopmat(),
                "deltanet_split (f16_coopmat)",
            )
        {
            continue;
        }
        let q = be
            .alloc(rows * nk * kd * 4, BufferUsage::Activations)
            .unwrap();
        let k = be
            .alloc(rows * nk * kd * 4, BufferUsage::Activations)
            .unwrap();
        let v = be
            .alloc(rows * nv * vd * 4, BufferUsage::Activations)
            .unwrap();
        let b = be.alloc(rows * nv * 4, BufferUsage::Activations).unwrap();
        let al = be.alloc(rows * nv * 4, BufferUsage::Activations).unwrap();
        let ac = be.alloc(nv * 4, BufferUsage::Weights).unwrap();
        let dt = be.alloc(nv * 4, BufferUsage::Weights).unwrap();
        let st = be
            .alloc(nv * kd * vd * 4, BufferUsage::Activations)
            .unwrap();
        let o = be
            .alloc(rows * nv * vd * 4, BufferUsage::Activations)
            .unwrap();
        if !split_variant {
            let timing =
                bench_support::time(&be, &format!("deltanet_chunked rows={rows}"), reps, |rec| {
                    rec.deltanet_chunked(
                        q.as_ref(),
                        k.as_ref(),
                        v.as_ref(),
                        b.as_ref(),
                        al.as_ref(),
                        ac.as_ref(),
                        dt.as_ref(),
                        st.as_ref(),
                        o.as_ref(),
                        rows,
                        nv,
                        nk,
                        kd,
                        vd,
                        1e-6,
                        0,
                        false,
                    );
                })
                .unwrap();
            if let Some(us) = timing.mean_us() {
                println!(
                    "deltanet_chunked rows={rows}: {us:.1} us/op  ×18 = {:.1} ms/chunk",
                    us * 18.0 / 1e3
                );
            }
            continue;
        }
        // split variant (prep + gates + scan)
        let nchunk = rows.div_ceil(32);
        let kn = be
            .alloc(rows * nk * kd * 4, BufferUsage::Activations)
            .unwrap();
        let qn = be
            .alloc(rows * nk * kd * 4, BufferUsage::Activations)
            .unwrap();
        let dkb = be
            .alloc(nchunk * nk * 1024 * 4, BufferUsage::Activations)
            .unwrap();
        let dqb = be
            .alloc(nchunk * nk * 1024 * 4, BufferUsage::Activations)
            .unwrap();
        let bg = be
            .alloc(nchunk * nv * 32 * 4, BufferUsage::Activations)
            .unwrap();
        let gg = be
            .alloc(nchunk * nv * 32 * 4, BufferUsage::Activations)
            .unwrap();
        let split = |rec: &infr_vulkan::Recorder| {
            rec.deltanet_chunked_split(
                q.as_ref(),
                k.as_ref(),
                v.as_ref(),
                b.as_ref(),
                al.as_ref(),
                ac.as_ref(),
                dt.as_ref(),
                st.as_ref(),
                o.as_ref(),
                kn.as_ref(),
                qn.as_ref(),
                dkb.as_ref(),
                dqb.as_ref(),
                bg.as_ref(),
                gg.as_ref(),
                rows,
                nv,
                nk,
                kd,
                vd,
                1e-6,
                0,
                false,
            );
        };
        let Some(us) =
            bench_support::time(&be, &format!("deltanet_split rows={rows}"), reps, split)
                .unwrap()
                .mean_us()
        else {
            continue;
        };
        println!(
            "deltanet_split   rows={rows}: {us:.1} us/op  ×18 = {:.1} ms/chunk",
            us * 18.0 / 1e3
        );
    }

    if !supported(
        be.capabilities().f16_coopmat(),
        "nonfa attention (f16_coopmat)",
    ) {
        return;
    }
    // nonfa attention at qwen35 attn shape: rows=512, kv=822, nh=16, nkv=2, hd=256
    let (nh, nkv, hd, kv_len) =
        profile(&be, (2usize, 1usize, 64usize, 128usize), (16, 2, 256, 822));
    let mpad = rows.div_ceil(64) * 64;
    let kv_pad = kv_len.div_ceil(256) * 256;
    let qb = be
        .alloc(mpad * nh * hd * 2, BufferUsage::Activations)
        .unwrap();
    let kc = be
        .alloc(kv_pad * nkv * hd * 2, BufferUsage::Activations)
        .unwrap();
    let vc = be
        .alloc(kv_pad * nkv * hd * 2, BufferUsage::Activations)
        .unwrap();
    let at = be
        .alloc(mpad * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let s = be
        .alloc(nh * mpad * kv_pad * 4, BufferUsage::Activations)
        .unwrap();
    let pv = be
        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let Some(us) = bench_support::time(
        &be,
        &format!("nonfa rows={rows} kv={kv_len} hd={hd}"),
        reps,
        |rec| {
            rec.attention_prefill_nonfa(
                qb.as_ref(),
                kc.as_ref(),
                vc.as_ref(),
                at.as_ref(),
                s.as_ref(),
                pv.as_ref(),
                mpad,
                kv_len,
                nh,
                nkv,
                hd,
                kv_len - rows,
                0,
                0.0,
                false,
            );
        },
    )
    .unwrap()
    .mean_us() else {
        return;
    };
    println!(
        "nonfa attn rows={rows} kv={kv_len} hd={hd}: {us:.1} us/op  ×6 = {:.1} ms/chunk",
        us * 6.0 / 1e3
    );
}

/// The params-driven `attn_kv_split_dyn` gives the output of the push-constant `attn_kv_split` on
/// the same chunks, at the smallest shape of the bench below.
fn assert_dyn_split_matches_static(be: &VulkanBackend) {
    const NH: usize = 2;
    const NKV: usize = 1;
    const HD: usize = 64;
    const KV_LEN: usize = 257;
    const CHUNK: usize = 64;
    const SCALE: f32 = 0.125;
    let n_chunks = KV_LEN.div_ceil(CHUNK);
    let input = |n: usize, salt: usize| {
        let buf = be.alloc(n * 2, BufferUsage::Activations).unwrap();
        let data = infr_testkit::f16_bytes(&infr_testkit::gen_f32(n, salt));
        be.upload(buf.as_ref(), &data).unwrap();
        buf
    };
    let q = input(NH * HD, 1);
    let kc = input(KV_LEN * NKV * HD, 2);
    let vc = input(KV_LEN * NKV * HD, 3);
    let params = be.alloc(8, BufferUsage::Activations).unwrap();
    be.upload(
        params.as_ref(),
        bytemuck::cast_slice(&[KV_LEN as u32 - 1, KV_LEN as u32]),
    )
    .unwrap();
    let scratch = |n: usize| be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let run = |dynamic: bool| {
        let o = scratch(NH * HD);
        be.upload(o.as_ref(), bytemuck::cast_slice(&[f32::NAN; NH * HD]))
            .unwrap();
        let pm = scratch(NH * n_chunks);
        let pl = scratch(NH * n_chunks);
        let pacc = scratch(NH * n_chunks * HD);
        let rec = be.recorder().unwrap();
        if dynamic {
            rec.attn_kv_split_dyn(
                q.as_ref(),
                kc.as_ref(),
                vc.as_ref(),
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                params.as_ref(),
                NH,
                NKV,
                HD,
                CHUNK,
                n_chunks,
                SCALE,
                0,
            );
        } else {
            rec.attn_kv_split(
                q.as_ref(),
                kc.as_ref(),
                vc.as_ref(),
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                1,
                KV_LEN - 1,
                KV_LEN,
                NH,
                NKV,
                HD,
                CHUNK,
                n_chunks,
                SCALE,
                0,
                None,
                false,
                false,
                0,
                false,
            );
        }
        rec.finish().unwrap();
        let mut out = vec![0f32; NH * HD];
        be.download(o.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        out
    };
    let want = run(false);
    let got = run(true);
    assert!(want.iter().all(|v| v.is_finite()) && want.iter().any(|&v| v != 0.0));
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-5 * scale,
            "attn_kv_split_dyn: out {i} got {g}, attn_kv_split {w}"
        );
    }
}

/// Isolated decode-attention kernel A/B at deep context (qwen3-0.6b dims, kv=8000): the push-const
/// split, the params-driven dyn split, and the self-chunking dynac variant. The timings follow
/// `assert_dyn_split_matches_static`, the only check of `attn_kv_split_dyn`'s output here.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn decode_attn_variants_bench() {
    // The benchmark compares kernel variants, not the depth ladder: pin one head a workgroup, so
    // every variant runs the same heads a group.
    let be = bench_support::backend_with(|v| v.tune.pin("attn_split.decode_gqa_heads", "1"));
    assert_dyn_split_matches_static(&be);
    if !infr_testkit::measure_requested() {
        return;
    }
    let (nh, nkv, hd) = profile(&be, (2usize, 1usize, 64usize), (16, 8, 128));
    let kv_len = profile(&be, 257usize, 8000);
    let cap = kv_len + 65;
    let q = be.alloc(nh * hd * 2, BufferUsage::Activations).unwrap();
    let kc = be
        .alloc(cap * nkv * hd * 2, BufferUsage::Activations)
        .unwrap();
    let vc = be
        .alloc(cap * nkv * hd * 2, BufferUsage::Activations)
        .unwrap();
    let o = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    let params = be.alloc(8, BufferUsage::Activations).unwrap();
    be.upload(
        params.as_ref(),
        bytemuck::cast_slice(&[kv_len as u32 - 1, kv_len as u32]),
    )
    .unwrap();
    let reps = 200usize;

    let run = |name: &str, f: &dyn Fn(&infr_vulkan::Recorder)| {
        let timing = bench_support::time(
            &be,
            &format!("{name} kv={kv_len} cap={cap} nh={nh} hd={hd}"),
            reps,
            f,
        )
        .unwrap();
        if let Some(us) = timing.mean_us() {
            println!("{name}: {us:.1} us/op");
        }
    };

    // static split: adaptive chunk for kv=8000
    let chunk = (kv_len / 32).clamp(64, 512);
    let n_chunks = kv_len.div_ceil(chunk);
    let pm = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pl = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pacc = be
        .alloc(nh * n_chunks * hd * 4, BufferUsage::Activations)
        .unwrap();
    run("static split adaptive", &|rec| {
        rec.attn_kv_split(
            q.as_ref(),
            kc.as_ref(),
            vc.as_ref(),
            o.as_ref(),
            pm.as_ref(),
            pl.as_ref(),
            pacc.as_ref(),
            1,          // rows (decode shape)
            kv_len - 1, // pos of the single query row
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            0.0,
            0,
            None,  // canvas_lo
            false, // k f16
            false, // v f16
            0,     // cap (unused for f16)
            false, // batched: decode shape stays on the per-row grid
        );
    });
    // dyn split, same chunks
    run("dyn split adaptive", &|rec| {
        rec.attn_kv_split_dyn(
            q.as_ref(),
            kc.as_ref(),
            vc.as_ref(),
            o.as_ref(),
            pm.as_ref(),
            pl.as_ref(),
            pacc.as_ref(),
            params.as_ref(),
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            0.0,
            0,
        );
    });
    // dynac: baked min chunk 64, capacity-sized scratch (the seam's config)
    let cap_chunks = cap.div_ceil(64);
    let pm2 = be
        .alloc(nh * cap_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pl2 = be
        .alloc(nh * cap_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pacc2 = be
        .alloc(nh * cap_chunks * hd * 4, BufferUsage::Activations)
        .unwrap();
    let args = be.alloc(16, BufferUsage::Activations).unwrap();
    run("dynac capacity", &|rec| {
        let gqa = rec.attn_split_replay_gqa_heads(kv_len, nh, nkv, hd, 64, 0, false, false);
        rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh / gqa, 64, 0);
        // SAFETY: the prologue above wrote `args` for this call, `kv_len` is within the chunks
        // named, and `run` waits while the buffers are held.
        unsafe {
            rec.attn_kv_split_dynac(
                q.as_ref(),
                kc.as_ref(),
                vc.as_ref(),
                o.as_ref(),
                pm2.as_ref(),
                pl2.as_ref(),
                pacc2.as_ref(),
                params.as_ref(),
                args.as_ref(),
                kv_len,
                nh,
                nkv,
                hd,
                64,
                cap_chunks,
                0.0,
                0,
                false, // f16 KV cache
                0,     // cap (unused for f16)
            )
        };
    });
    // dynac with a TIGHT bake (capacity == live): isolates the dead-workgroup/scan cost from the
    // SELF_CHUNK in-kernel logic cost.
    run("dynac tight adaptive", &|rec| {
        let gqa = rec.attn_split_replay_gqa_heads(kv_len, nh, nkv, hd, chunk, 0, false, false);
        rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh / gqa, chunk, 0);
        // SAFETY: the prologue above wrote `args` for this call, `kv_len` is within the chunks
        // named, and `run` waits while the buffers are held.
        unsafe {
            rec.attn_kv_split_dynac(
                q.as_ref(),
                kc.as_ref(),
                vc.as_ref(),
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                params.as_ref(),
                args.as_ref(),
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0.0,
                0,
                false, // f16 KV cache
                0,     // cap (unused for f16)
            )
        };
    });
    // dyn split with chunk=64 all live (the earlier env-sweep shape)
    let n64 = kv_len.div_ceil(64);
    run("dyn split c64", &|rec| {
        rec.attn_kv_split_dyn(
            q.as_ref(),
            kc.as_ref(),
            vc.as_ref(),
            o.as_ref(),
            pm2.as_ref(),
            pl2.as_ref(),
            pacc2.as_ref(),
            params.as_ref(),
            nh,
            nkv,
            hd,
            64,
            n64,
            0.0,
            0,
        );
    });
}

/// DiffusionGemma: probe how much of `matmul_mmq_experts`'s cost at DG's shapes is
/// GENUINE compute vs the fixed worst-case grid (`rows` bound = canvas tokens = 256, so
/// `gx = ceil(rows/64)*(n/64)` is the SAME regardless of the real per-expert counts — early-exit
/// workgroups are supposed to be nearly free per docs/perf/playbook.md's class-4 precedent). Varies ONLY
/// the `rows` bound argument (grid-sizing only, never read by the shader for real row ranges)
/// against a FIXED, realistic packed layout (128 experts, 2048 pairs, ~16 rows/expert average —
/// the canvas-256/n_used-8 arithmetic) to isolate "cost of the bound" from "cost of the real
/// work". If shrinking the bound doesn't shrink wall time, early-exit workgroups really are free
/// and an adaptive (indirect-dispatch) bound isn't worth building. If it does, the delta between
/// `bound=256` (today's production grid) and `bound=<realistic max>` is the ceiling an adaptive
/// bound could recover.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn moe_expert_grid_bound_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = bench_support::backend();
    if !supported(be.capabilities().i8_dot, "expert MMQ (i8_dot)") {
        return;
    }
    let (ne, nff, n_expert, n_used, tokens) = profile(
        &be,
        (512usize, 256usize, 8usize, 2usize, 32usize),
        (2816, 704, 128, 8, 256),
    );
    let n_pairs = tokens * n_used; // 2048
    let npad = n_pairs.div_ceil(64) * 64 + 64;
    let reps = 30usize;

    // Packed activation buffers: gate_up reads k=ne=2816 (qa/dact/sact), down reads its OWN
    // k=nff=704 packed activations (dqa/dda) — separate buffers, correctly strided, matching the
    // real two-quantization-layer pipeline (`quant_q8_gather` then `quant_q8` on the FFN act).
    let qa = be.alloc(npad * ne, BufferUsage::Activations).unwrap();
    let dact = be
        .alloc(npad * (ne / 32) * 2, BufferUsage::Activations)
        .unwrap();
    let sact = be
        .alloc(npad * (ne / 32) * 2, BufferUsage::Activations)
        .unwrap();
    let dqa = be.alloc(npad * nff, BufferUsage::Activations).unwrap();
    let dda = be
        .alloc(npad * (nff / 32) * 2, BufferUsage::Activations)
        .unwrap();
    let gu_c = be
        .alloc(npad * (2 * nff) * 4, BufferUsage::Activations)
        .unwrap();
    let down_c = be.alloc(npad * ne * 4, BufferUsage::Activations).unwrap();

    // Weight banks: Q4_K gate_up [n_expert, 2*nff, ne] (144B/256-elem block), Q5_0 down
    // [n_expert, ne, nff] (22B/32-elem block). Contents are zeros — perf only, no golden check.
    let gu_w = be
        .alloc(
            n_expert * (2 * nff) * (ne / 256) * 144,
            BufferUsage::Weights,
        )
        .unwrap();
    let down_w = be
        .alloc(n_expert * ne * (nff / 32) * 22, BufferUsage::Weights)
        .unwrap();

    // counts/offsets uploader for a given per-expert distribution (must sum to n_pairs and every
    // entry must be <= every `bound` this distribution is tested against, or the run under-covers
    // its own segment — fine for a perf-only probe, but keep the invariant so timings stay honest).
    let upload_dist = |counts_v: &[u32]| -> (
        Box<dyn infr_core::backend::Buffer>,
        Box<dyn infr_core::backend::Buffer>,
    ) {
        assert_eq!(counts_v.len(), n_expert);
        assert_eq!(counts_v.iter().sum::<u32>() as usize, n_pairs);
        let offsets_v = routing_offsets(counts_v, tokens, n_pairs);
        let counts = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
        let offsets = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
        be.upload(counts.as_ref(), bytemuck::cast_slice(counts_v))
            .unwrap();
        be.upload(offsets.as_ref(), bytemuck::cast_slice(&offsets_v))
            .unwrap();
        (counts, offsets)
    };

    // Balanced counts and a hot expert probe the grid bound independently of the real work.
    let balanced: Vec<u32> = vec![(n_pairs / n_expert) as u32; n_expert];
    let hot = profile(&be, 29u32, 150);
    let others = n_expert - profile(&be, 2, 1);
    let mut skewed = vec![(n_pairs as u32 - hot) / others as u32; n_expert];
    if be.capabilities().integrated {
        skewed[1] = 0;
    }
    skewed[0] = hot;
    {
        let sum: u32 = skewed.iter().sum();
        skewed[n_expert - 1] += n_pairs as u32 - sum; // fix up rounding remainder
    }

    // `gemm` takes (rec, bound, counts, offsets) — the caller supplies the distribution buffers
    // so this closure only knows the GEMM shape (gate_up vs down), not any specific distribution.
    #[expect(clippy::type_complexity, reason = "a closure type local to this bench")]
    let run =
        |label: &str, gemm: &dyn Fn(&infr_vulkan::Recorder, usize, &dyn Buffer, &dyn Buffer)| {
            for (dist_name, counts_v) in [("balanced", &balanced), ("skewed", &skewed)] {
                let (counts, offsets) = upload_dist(counts_v);
                let max_real = *counts_v.iter().max().unwrap();
                for bound in profile(&be, [32usize, 48, 64, 96], [64, 128, 192, 256]) {
                    if (bound as u32) < max_real {
                        continue; // would silently truncate this distribution's hottest expert
                    }
                    let Some(us) = bench_support::time(
                        &be,
                        &format!(
                            "{label} {dist_name} bound={bound} ne={ne} nff={nff} experts={n_expert}"
                        ),
                        reps,
                        |rec| {
                            gemm(rec, bound, counts.as_ref(), offsets.as_ref());
                        },
                    )
                    .unwrap()
                    .mean_us() else {
                        continue;
                    };
                    println!(
                        "[{label:>11}] dist={dist_name:>11} (max={max_real:3}) bound={bound:3}: {us:7.1} us"
                    );
                }
            }
        };

    run("gate_up", &|rec, bound, counts, offsets| {
        rec.matmul_mmq_experts(
            infr_core::DType::Q4K,
            "expert_gateup",
            qa.as_ref(),
            dact.as_ref(),
            Some(sact.as_ref()),
            gu_w.as_ref(),
            0,
            2 * nff * ne, // stride = k·n (per-expert weight stride, elements)
            counts,
            offsets,
            gu_c.as_ref(),
            bound,
            ne,
            2 * nff,
            n_expert,
            n_used,
        );
    });
    run("down", &|rec, bound, counts, offsets| {
        rec.matmul_mmq_experts(
            infr_core::DType::Q5_0,
            "expert_down",
            dqa.as_ref(),
            dda.as_ref(),
            None, // Q5_0 is symmetric — no min term
            down_w.as_ref(),
            0,
            ne * nff, // stride = k·n
            counts,
            offsets,
            down_c.as_ref(),
            bound,
            nff,
            ne,
            n_expert,
            n_used,
        );
    });
}

/// BM=64 vs BM=32 ROW tile at REAL small-rows-per-expert shapes (post routing-fix `be47c91`):
/// qwen3.6-MoE's 256-expert pool averages ~16 rows/expert at pp512 (`rows·n_used/n_expert`),
/// qwen3-30B-A3B's 128-expert pool averages ~32. `matmul_mmq_experts` picks BM=32
/// (`native_gemm_mmq_*_xp32`) at or below `moe_mmq.bm32_max_avg_rows` and BM=64 (unchanged,
/// default) above it — this bench drives BOTH tiles against the SAME balanced counts
/// distribution per shape (the `n_used` argument only steers the Rust-side tile pick, never read
/// by the shader, so overriding it to force the "other" tile for comparison doesn't change
/// correctness, only which kernel variant is dispatched) to find the crossover.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn moe_expert_row_tile_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = bench_support::backend();
    if !supported(be.capabilities().i8_dot, "expert MMQ (i8_dot)") {
        return;
    }
    let reps = 30usize;

    // (label, ne, nff, n_expert, real n_used, tokens)
    let shapes: &[(&str, usize, usize, usize, usize, usize)] = &[
        ("qwen3.6-moe avg~16", 2048, 512, 256, 8, 512),
        ("qwen3-30B-a3b avg~32", 2048, 768, 128, 8, 512),
        ("avg~48", 2048, 512, 256, 8, 1536),
        ("deep-ctx avg~64", 2048, 512, 256, 8, 2048),
        ("avg~96", 2048, 512, 256, 8, 3072),
        ("avg~128", 2048, 512, 256, 8, 4096),
        ("avg~256(pp8000)", 2048, 512, 256, 8, 8192),
    ];

    let shapes = profile(&be, SMALL_BALANCED, shapes);
    for &(label, ne, nff, n_expert, n_used, tokens) in shapes {
        let n_pairs = tokens * n_used;
        let npad = n_pairs.div_ceil(64) * 64 + 64;

        let qa = be.alloc(npad * ne, BufferUsage::Activations).unwrap();
        let dact = be
            .alloc(npad * (ne / 32) * 2, BufferUsage::Activations)
            .unwrap();
        let sact = be
            .alloc(npad * (ne / 32) * 2, BufferUsage::Activations)
            .unwrap();
        let gu_c = be
            .alloc(npad * (2 * nff) * 4, BufferUsage::Activations)
            .unwrap();
        let gu_w = be
            .alloc(
                n_expert * (2 * nff) * (ne / 256) * 144,
                BufferUsage::Weights,
            )
            .unwrap();

        // Balanced: n_pairs spread as evenly as possible (a trained router with a load-balance
        // aux loss keeps aggregate assignment close to uniform over a few hundred tokens).
        let base = (n_pairs / n_expert) as u32;
        let rem = n_pairs - base as usize * n_expert;
        let mut counts_v = vec![base; n_expert];
        for c in counts_v.iter_mut().take(rem) {
            *c += 1;
        }
        let offsets_v = routing_offsets(&counts_v, tokens, n_pairs);
        let counts = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
        let offsets = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
        be.upload(counts.as_ref(), bytemuck::cast_slice(&counts_v))
            .unwrap();
        be.upload(offsets.as_ref(), bytemuck::cast_slice(&offsets_v))
            .unwrap();

        // n_used_probe = n_expert*100 forces avg_rows far past the threshold → BM=64, regardless
        // of the shape's real n_used — the counts/offsets/rows stay the SAME real distribution.
        for (tile_label, n_used_probe) in [
            ("routing-default", n_used),
            ("high-average-probe", n_expert * 100),
        ] {
            let Some(us) = bench_support::time(
                &be,
                &format!("gate_up {label} probe={n_used_probe}"),
                reps,
                |rec| {
                    rec.matmul_mmq_experts(
                        infr_core::DType::Q4K,
                        "bench_gateup",
                        qa.as_ref(),
                        dact.as_ref(),
                        Some(sact.as_ref()),
                        gu_w.as_ref(),
                        0,
                        2 * nff * ne,
                        counts.as_ref(),
                        offsets.as_ref(),
                        gu_c.as_ref(),
                        tokens,
                        ne,
                        2 * nff,
                        n_expert,
                        n_used_probe,
                    );
                },
            )
            .unwrap()
            .mean_us() else {
                continue;
            };
            let flops = 2.0 * (n_pairs as f64) * (ne as f64) * (2.0 * nff as f64);
            let tflops = flops / (us * 1e-6) / 1e12;
            println!(
                "[{label:>20}] config={tile_label}: {us:8.1} us  ({tflops:5.2} TFLOP/s useful)"
            );
        }
    }
}

/// Same crossover question as `moe_expert_row_tile_bench`, but for the DOWN projection (Q5_K,
/// qwen3.6-MoE's down bank format): k=nff=512 (16 BLK=32 iterations vs gate_up's 64) — fewer K
/// iterations means the per-workgroup fixed cost (barrier/staging) amortizes over LESS loop depth,
/// which a smaller BM tile could plausibly make worse instead of better, so down needs its own
/// check rather than assuming gate_up's verdict transfers.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn moe_expert_row_tile_bench_down() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = bench_support::backend();
    if !supported(be.capabilities().i8_dot, "expert MMQ (i8_dot)") {
        return;
    }
    let reps = 30usize;
    let (ne, nff, n_expert, n_used) = profile(
        &be,
        (512usize, 256usize, 8usize, 2usize),
        (2048, 512, 256, 8),
    );

    let shapes: &[(&str, usize)] = &[
        ("avg~16", 512),
        ("avg~32", 1024),
        ("avg~64", 2048),
        ("avg~128", 4096),
    ];

    let shapes = profile(
        &be,
        &[
            ("integrated balanced low", 32usize),
            ("integrated balanced high", 132),
        ][..],
        shapes,
    );
    for &(label, tokens) in shapes {
        let n_pairs = tokens * n_used;
        let npad = n_pairs.div_ceil(64) * 64 + 64;

        let dqa = be.alloc(npad * nff, BufferUsage::Activations).unwrap();
        let dda = be
            .alloc(npad * (nff / 32) * 2, BufferUsage::Activations)
            .unwrap();
        let dsa = be
            .alloc(npad * (nff / 32) * 2, BufferUsage::Activations)
            .unwrap();
        let down_c = be.alloc(npad * ne * 4, BufferUsage::Activations).unwrap();
        let down_w = be
            .alloc(
                bank_bytes(infr_core::DType::Q5K, n_expert, nff, ne),
                BufferUsage::Weights,
            )
            .unwrap();

        let base = (n_pairs / n_expert) as u32;
        let rem = n_pairs - base as usize * n_expert;
        let mut counts_v = vec![base; n_expert];
        for c in counts_v.iter_mut().take(rem) {
            *c += 1;
        }
        let offsets_v = routing_offsets(&counts_v, tokens, n_pairs);
        let counts = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
        let offsets = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
        be.upload(counts.as_ref(), bytemuck::cast_slice(&counts_v))
            .unwrap();
        be.upload(offsets.as_ref(), bytemuck::cast_slice(&offsets_v))
            .unwrap();

        for (tile_label, n_used_probe) in [
            ("routing-default", n_used),
            ("high-average-probe", n_expert * 100),
        ] {
            let Some(us) = bench_support::time(
                &be,
                &format!("down {label} probe={n_used_probe}"),
                reps,
                |rec| {
                    rec.matmul_mmq_experts(
                        infr_core::DType::Q5K,
                        "bench_down",
                        dqa.as_ref(),
                        dda.as_ref(),
                        Some(dsa.as_ref()),
                        down_w.as_ref(),
                        0,
                        ne * nff,
                        counts.as_ref(),
                        offsets.as_ref(),
                        down_c.as_ref(),
                        tokens,
                        nff,
                        ne,
                        n_expert,
                        n_used_probe,
                    );
                },
            )
            .unwrap()
            .mean_us() else {
                continue;
            };
            let flops = 2.0 * (n_pairs as f64) * (nff as f64) * (ne as f64);
            let tflops = flops / (us * 1e-6) / 1e12;
            println!(
                "[down {label:>10}] config={tile_label}: {us:8.1} us  ({tflops:5.2} TFLOP/s useful)"
            );
        }
    }
}

/// The down-projection expert GEMM at DiffusionGemma's geometry: `k = 704` (the FFN width) to
/// `n = 2816` (the model width) over 128 experts at 256 tokens × top-8 (2048 pairs, ~16 rows an
/// expert), for the `Q5_0` and `Q8_0` down banks. Compares the dp4a MMQ tile the down stage
/// runs today (`matmul_mmq_experts`) against the int8 cooperative-matrix `EXPERT_GRID` build
/// (`matmul_i8cm_kq_experts`, `moe.coopmat_q5_0_q8_0`). At `k = 704` the GEMM has only 11
/// `BKS=2` iterations, so the coopmat path's fixed `prefetch`/`store_to_shared` cost is a larger
/// share of each workgroup than in gate_up — this cell is where that shows.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn moe_expert_down_i8cm_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be_mmq = bench_support::backend_with(|v| v.tune.pin("moe.coopmat_q5_0_q8_0", "false"));
    if !supported(be_mmq.capabilities().i8_dot, "expert MMQ (i8_dot)") {
        return;
    }
    let be_i8cm = bench_support::backend_with(|v| v.tune.pin("moe.coopmat_q5_0_q8_0", "true"));
    if !supported(
        be_i8cm.capabilities().i8_coopmat(),
        "expert down int8 coopmat",
    ) {
        return;
    }
    let reps = 30usize;
    let (n, k, n_expert, n_used, tokens) = profile(
        &be_mmq,
        (512usize, 256usize, 8usize, 2usize, 32usize),
        (2816, 704, 128, 8, 256),
    );
    let n_pairs = tokens * n_used;
    let npad = n_pairs.div_ceil(64) * 64 + 64;

    // Balanced counts: every expert holds the same number of rows (the DG canvas average).
    let base = (n_pairs / n_expert) as u32;
    let rem = n_pairs - base as usize * n_expert;
    let mut counts_v = vec![base; n_expert];
    for c in counts_v.iter_mut().take(rem) {
        *c += 1;
    }
    let offsets_v = routing_offsets(&counts_v, tokens, n_pairs);
    // Each backend owns its own device allocations, so the routing tables are uploaded once per
    // backend.
    let upload = |be: &infr_vulkan::VulkanBackend| {
        let counts = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
        let offsets = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
        be.upload(counts.as_ref(), bytemuck::cast_slice(&counts_v))
            .unwrap();
        be.upload(offsets.as_ref(), bytemuck::cast_slice(&offsets_v))
            .unwrap();
        (counts, offsets)
    };

    for (tag, dtype) in [
        ("q5_0", infr_core::DType::Q5_0),
        ("q8_0", infr_core::DType::Q8_0),
    ] {
        let flops = 2.0 * (n_pairs as f64) * (k as f64) * (n as f64);
        // The dp4a MMQ tile the down stage runs today.
        let be = &be_mmq;
        let (counts, offsets) = upload(be);
        let dqa = be.alloc(npad * k, BufferUsage::Activations).unwrap();
        let dda = be
            .alloc(npad * (k / 32) * 2, BufferUsage::Activations)
            .unwrap();
        let c = be.alloc(npad * n * 4, BufferUsage::Activations).unwrap();
        let w = be
            .alloc(bank_bytes(dtype, n_expert, k, n), BufferUsage::Weights)
            .unwrap();
        let Some(us) = bench_support::time(
            be,
            &format!("down {tag} mmq k={k} n={n} experts={n_expert}"),
            reps,
            |rec| {
                rec.matmul_mmq_experts(
                    dtype,
                    "bench_down",
                    dqa.as_ref(),
                    dda.as_ref(),
                    None,
                    w.as_ref(),
                    0,
                    k * n,
                    counts.as_ref(),
                    offsets.as_ref(),
                    c.as_ref(),
                    tokens,
                    k,
                    n,
                    n_expert,
                    n_used,
                );
            },
        )
        .unwrap()
        .mean_us() else {
            continue;
        };
        println!(
            "[down {tag}] mmq  k={k} n={n}: {us:8.1} us  ({:5.2} TFLOP/s useful)",
            flops / (us * 1e-6) / 1e12
        );

        // The int8 cooperative-matrix EXPERT_GRID build (`moe.coopmat_q5_0_q8_0`).
        let be = &be_i8cm;
        let (counts, offsets) = upload(be);
        let dqa = be.alloc(npad * k, BufferUsage::Activations).unwrap();
        let dda = be
            .alloc(npad * (k / 32) * 2, BufferUsage::Activations)
            .unwrap();
        let dsa = be
            .alloc(npad * (k / 32) * 2, BufferUsage::Activations)
            .unwrap();
        let c = be.alloc(npad * n * 4, BufferUsage::Activations).unwrap();
        let w = be
            .alloc(bank_bytes(dtype, n_expert, k, n), BufferUsage::Weights)
            .unwrap();
        let Some(us) = bench_support::time(
            be,
            &format!("down {tag} i8cm k={k} n={n} experts={n_expert}"),
            reps,
            |rec| {
                rec.matmul_i8cm_kq_experts(
                    dtype,
                    "bench_down",
                    dqa.as_ref(),
                    dda.as_ref(),
                    dsa.as_ref(),
                    w.as_ref(),
                    0,
                    k * n,
                    counts.as_ref(),
                    offsets.as_ref(),
                    c.as_ref(),
                    tokens,
                    k,
                    n,
                    n_expert,
                    n_used,
                );
            },
        )
        .unwrap()
        .mean_us() else {
            continue;
        };
        println!(
            "[down {tag}] i8cm k={k} n={n}: {us:8.1} us  ({:5.2} TFLOP/s useful)",
            flops / (us * 1e-6) / 1e12
        );
    }
}

/// BM=64 vs BM=32 dense A_GLOBAL warp-GEMM row tile at REAL small-m batched-prefill shapes: MTP
/// verify's draft window (m≈6-8 steady state, growing to ~m30-50 under the no-rewind fallback)
/// runs every dense projection GEMM through `matmul_native_f16a` (n128_ag family: wide-N shapes
/// like gate_up/vocab-head) or `matmul_native_splitk` (sk_ag family: narrow-N deep-k shapes like
/// down/o/kv-proj) on the qwen35-4B-UD-Q4_K_XL shapes seen under `INFR_MTP=1 INFR_PROF_OP_SHAPES=1`.
/// Sweeps m to find the BM=32/BM=64 crossover and confirm `DENSE_SMALL_TILE_MAX_M` (recorder.rs)
/// sits on the right side of both the steady-state (m≈7) and no-rewind-tail (m≈30-50) regimes.
/// `bm(dtype)`: probes the recorder's real gate through `gemm_warp.bm32_max_m = 0` (which forces
/// BM=64), so this exercises the SAME code path production uses,
/// not a hand-rolled kernel pick — one backend per tier.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn dense_small_m_row_tile_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be32 = be_with(|_| {}); // small-tile default: BM=32 within the band
    if !supported(
        be32.capabilities().f16_coopmat(),
        "dense direct coopmat variants",
    ) {
        return;
    }
    let be64 = be_with(|v| v.tune.pin("gemm_warp.bm32_max_m", "0")); // BM=64
    let reps = 30usize;
    let ms: &[usize] = &[4, 6, 8, 12, 16, 20, 24, 32, 48, 64];

    // n128_ag family (matmul_native_f16a): wide-N shapes — gate_up fused proj, vocab head.
    let n128_shapes: &[(&str, infr_core::DType, usize, usize)] = &[
        ("gate_up", infr_core::DType::Q4K, 2560, 18432),
        ("vocab_head", infr_core::DType::Q6K, 2560, 248320),
    ];
    for &(label, dtype, k, n) in n128_shapes {
        let (k_, n_) = profile(&be32, (512usize, 256usize), (k, n));
        let mpad_max = 64usize;
        let (belem, bbytes) = infr_gguf::block_layout(dtype);
        let scratch = |b: &VulkanBackend| {
            (
                b.alloc(mpad_max * k_ * 2, BufferUsage::Activations)
                    .unwrap(),
                b.alloc(n_ * (k_ / belem) * bbytes, BufferUsage::Weights)
                    .unwrap(),
                b.alloc(mpad_max * n_ * 4, BufferUsage::Activations)
                    .unwrap(),
            )
        };
        let s32 = scratch(&be32);
        let s64 = scratch(&be64);
        for &m in ms {
            for (tile_label, be_, (a16, w, c)) in
                [("small-config", &be32, &s32), ("large-config", &be64, &s64)]
            {
                let Some(us) = bench_support::time(
                    be_,
                    &format!("{label} config={tile_label} m={m} k={k_} n={n_}"),
                    reps,
                    |rec| {
                        rec.matmul_native_f16a(
                            dtype,
                            a16.as_ref(),
                            w.device_addr().unwrap(),
                            0,
                            c.as_ref(),
                            m,
                            k_,
                            n_,
                        );
                    },
                )
                .unwrap()
                .mean_us() else {
                    continue;
                };
                let flops = 2.0 * m as f64 * k_ as f64 * n_ as f64;
                let tflops = flops / (us * 1e-6) / 1e12;
                println!(
                    "[n128_ag {label:>10} k={k_} n={n_:>6}] m={m:3} config={tile_label}: {us:7.1} us  ({tflops:5.2} TFLOP/s)",
                );
            }
        }
    }

    // sk_ag family (matmul_native_splitk, a_is_f16=true): narrow-N deep-k shapes — down/o/kv-proj.
    let sk_shapes: &[(&str, infr_core::DType, usize, usize)] = &[
        ("down", infr_core::DType::Q4K, 9216, 2560),
        ("attn_out", infr_core::DType::Q8_0, 4096, 2560),
        ("kv", infr_core::DType::Q5K, 2560, 4096),
        ("q_proj", infr_core::DType::Q4K, 2560, 8192),
        ("o_small", infr_core::DType::Q6K, 2560, 1024),
    ];
    let splits = 8usize;
    for &(label, dtype, k, n) in sk_shapes {
        let (k_, n_) = profile(&be32, (512usize, 256usize), (k, n));
        let mpad_max = 64usize;
        let (belem, bbytes) = infr_gguf::block_layout(dtype);
        let scratch = |b: &VulkanBackend| {
            (
                b.alloc(mpad_max * k_ * 2, BufferUsage::Activations)
                    .unwrap(),
                b.alloc(n_ * (k_ / belem) * bbytes, BufferUsage::Weights)
                    .unwrap(),
                b.alloc(mpad_max * n_ * 4, BufferUsage::Activations)
                    .unwrap(),
                b.alloc(splits * mpad_max * n_ * 4, BufferUsage::Activations)
                    .unwrap(),
            )
        };
        let s32 = scratch(&be32);
        let s64 = scratch(&be64);
        for &m in ms {
            for (tile_label, be_, (a16, w, c, partials)) in
                [("small-config", &be32, &s32), ("large-config", &be64, &s64)]
            {
                let Some(us) = bench_support::time(
                    be_,
                    &format!("{label} config={tile_label} m={m} k={k_} n={n_}"),
                    reps,
                    |rec| {
                        rec.matmul_native_splitk(
                            dtype,
                            a16.as_ref(),
                            w.device_addr().unwrap(),
                            0,
                            partials.as_ref(),
                            c.as_ref(),
                            m,
                            k_,
                            n_,
                            splits,
                            true,
                        );
                    },
                )
                .unwrap()
                .mean_us() else {
                    continue;
                };
                let flops = 2.0 * m as f64 * k_ as f64 * n_ as f64;
                let tflops = flops / (us * 1e-6) / 1e12;
                println!(
                    "[sk_ag {label:>10} k={k_:>5} n={n_:>5}] m={m:3} config={tile_label}: {us:7.1} us  ({tflops:5.2} TFLOP/s)",
                );
            }
        }
    }
}

/// BM=16 vs BM=32 vs BM=64 dense A_GLOBAL warp-GEMM row tile at the SAME real qwen35-4B verify
/// shapes as `dense_small_m_row_tile_bench` (n128_ag family only — BM16 has no sk_ag variant, see
/// that bench's doc). BM=16 is one coopmat M-frag (the tiling floor): at m<=16 it halves BM=32's
/// remaining masked waste again, but it also doubles WARPS_N (halves WN) to keep all 8 launched
/// warps mapped to a valid tile — fewer, thinner accumulator frags per warp. Sweeps the recorder's
/// REAL gate (`DENSE_SMALL_TILE_MAX_M16` in recorder.rs) via `gemm_warp.bm16_max_m = 0` (forces
/// BM=32 within the small-tile band) / `gemm_warp.bm32_max_m = 0` (forces BM=64), so — like
/// `dense_small_m_row_tile_bench` — this exercises the same code path production uses. Finds the m
/// where BM16 stops beating BM32 so `DENSE_SMALL_TILE_MAX_M16` can be set to the measured
/// crossover.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn bm16_crossover_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    // One backend per tile tier: BM16 = the defaults, BM32 = `gemm_warp.bm16_max_m = 0`, BM64 =
    // `gemm_warp.bm32_max_m = 0`.
    let be16 = be_with(|_| {});
    if !supported(
        be16.capabilities().f16_coopmat(),
        "dense direct coopmat variants",
    ) {
        return;
    }
    let be32 = be_with(|v| v.tune.pin("gemm_warp.bm16_max_m", "0"));
    let be64 = be_with(|v| v.tune.pin("gemm_warp.bm32_max_m", "0"));
    let reps = 30usize;
    let ms: &[usize] = &[4, 6, 8, 12, 16, 24, 32];

    // n128_ag family (matmul_native_f16a) at the qwen35-4B-UD-Q4_K_XL verify's dominant projection
    // shapes captured via INFR_MTP=1 INFR_PROF_OP_SHAPES=1 — attn qkv/o (deep-k narrow-n, routed
    // through sk_ag / matmul_native_splitk in production so NOT reachable by BM16, listed here only
    // via the wide gate_up/vocab_head n128_ag shapes that ARE reachable).
    let n128_shapes: &[(&str, infr_core::DType, usize, usize)] = &[
        ("gate_up", infr_core::DType::Q4K, 2560, 18432),
        ("vocab_head", infr_core::DType::Q6K, 2560, 248320),
    ];
    for &(label, dtype, k, n) in n128_shapes {
        let (k_, n_) = profile(&be16, (512usize, 256usize), (k, n));
        let mpad_max = 64usize;
        let (belem, bbytes) = infr_gguf::block_layout(dtype);
        let scratch = |b: &VulkanBackend| {
            (
                b.alloc(mpad_max * k_ * 2, BufferUsage::Activations)
                    .unwrap(),
                b.alloc(n_ * (k_ / belem) * bbytes, BufferUsage::Weights)
                    .unwrap(),
                b.alloc(mpad_max * n_ * 4, BufferUsage::Activations)
                    .unwrap(),
            )
        };
        let s16 = scratch(&be16);
        let s32 = scratch(&be32);
        let s64 = scratch(&be64);
        for &m in ms {
            for (tile_label, be_, (a16, w, c)) in [
                ("default-config", &be16, &s16),
                ("small-config", &be32, &s32),
                ("large-config", &be64, &s64),
            ] {
                let Some(us) = bench_support::time(
                    be_,
                    &format!("{label} config={tile_label} m={m} k={k_} n={n_}"),
                    reps,
                    |rec| {
                        rec.matmul_native_f16a(
                            dtype,
                            a16.as_ref(),
                            w.device_addr().unwrap(),
                            0,
                            c.as_ref(),
                            m,
                            k_,
                            n_,
                        );
                    },
                )
                .unwrap()
                .mean_us() else {
                    continue;
                };
                let flops = 2.0 * m as f64 * k_ as f64 * n_ as f64;
                let tflops = flops / (us * 1e-6) / 1e12;
                println!(
                    "[n128_ag {label:>10} k={k_} n={n_:>6}] m={m:3} config={tile_label}: {us:7.1} us  ({tflops:5.2} TFLOP/s)",
                );
            }
        }
    }
}

/// Dense q/k/v/o and FFN warp GEMMs at DiffusionGemma's 256-row canvas (`m = 256`): one row per
/// profiled dense shape across the five output widths `N = 2048, 2816, 4096, 4224, 8192`, with the
/// format and `k` each carries in the 26B Q4_K_M model (Q4_K/Q6_K k/v, Q4_K q and FFN gate/up,
/// Q4_K o, Q5_0/Q8_0 dense FFN down), plus the LM head (Q6_K `k = 2816`, `N = 262144`). Two arms,
/// through the recorder's tile pick:
/// - `direct`: the `matmul_native_f16a` A_GLOBAL narrow tile (BM=64, BN=128), Q5_0 included;
/// - `splitk`: the production split-K plan (`VulkanBackend::split_k_splits`) where it splits
///   (`splits > 1`), `matmul_native_splitk` over the same A_GLOBAL format.
///
/// The arms call the recorder directly, which pins the kernel each arm measures, not the
/// adapter's tuning gate: on a device whose row does not enable `gemm_warp.q5_0_ag`,
/// `q5_0_ffn_down`'s `direct` arm still measures the A_GLOBAL build while production takes the
/// staged tile.
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn dense_m256_projection_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = be_with(|_| {});
    if !supported(be.capabilities().f16_coopmat(), "dense warp GEMM tiles") {
        return;
    }
    let m = 256usize;
    let reps = 30usize;
    // (label, dtype, k, n)
    let shapes: &[(&str, infr_core::DType, usize, usize)] = &[
        ("q4k_kv", infr_core::DType::Q4K, 2816, 2048),
        ("q6k_kv", infr_core::DType::Q6K, 2816, 2048),
        ("q4k_q_swa", infr_core::DType::Q4K, 2816, 4096),
        ("q4k_ffn_gate_up", infr_core::DType::Q4K, 2816, 4224),
        ("q4k_q_full", infr_core::DType::Q4K, 2816, 8192),
        ("q4k_o_swa", infr_core::DType::Q4K, 4096, 2816),
        ("q4k_o_full", infr_core::DType::Q4K, 8192, 2816),
        ("q5_0_ffn_down", infr_core::DType::Q5_0, 2112, 2816),
        ("q8_0_ffn_down", infr_core::DType::Q8_0, 2112, 2816),
        ("q6k_lm_head", infr_core::DType::Q6K, 2816, 262144),
        ("q6k_lm_head_n24576", infr_core::DType::Q6K, 2816, 24576),
        ("q6k_lm_head_k4096", infr_core::DType::Q6K, 4096, 262144),
        ("q4k_lm_head", infr_core::DType::Q4K, 2816, 262144),
    ];
    for &(label, dtype, k, n) in shapes {
        let (belem, bbytes) = infr_gguf::block_layout(dtype);
        let wbytes = n * (k / belem) * bbytes;
        let (w, addr) = be.alloc_arena_bda(wbytes).unwrap();
        let a = be.alloc(m * k * 2, BufferUsage::Activations).unwrap();
        let c = be.alloc(m * n * 4, BufferUsage::Activations).unwrap();
        let splits = be.split_k_splits(m, k, n);
        let mpad = m.div_ceil(64) * 64;
        let partials = be
            .alloc(splits.max(1) * mpad * n * 4, BufferUsage::Activations)
            .unwrap();
        let mut arms: Vec<(&str, Option<usize>)> = vec![("direct", None)];
        if splits > 1 {
            arms.push(("splitk", Some(splits)));
        }
        for (arm, splits) in arms {
            let before: Vec<&'static str> = be.built_kernel_names();
            // The helper fills each timed batch to its budget (`reps_for` caps the operations
            // to `budget / elapsed`) and stops when a batch overshoots it; the 50 ms default
            // leaves an LM-head row (7–10 ms) sitting on that boundary, so record/submit
            // overhead or variance ends the run before a mean. 500 ms puts `MAX_OPERATIONS`
            // (16 × ~10 ms ≈ 160 ms) well inside the budget.
            const BUDGET: Duration = Duration::from_millis(500);
            // Prime pipeline compilation on its own submission: a first-use compile can push the
            // cold batch past the helper's budget and stop the timed run.
            bench_support::time_within(
                &be,
                &format!("[m256 N={n} {label}] arm={arm} prime"),
                0,
                BUDGET,
                |rec| match splits {
                    Some(splits) => rec.matmul_native_splitk(
                        dtype,
                        a.as_ref(),
                        addr,
                        0,
                        partials.as_ref(),
                        c.as_ref(),
                        m,
                        k,
                        n,
                        splits,
                        true,
                    ),
                    None => rec.matmul_native_f16a(dtype, a.as_ref(), addr, 0, c.as_ref(), m, k, n),
                },
            )
            .unwrap();
            let Some(us) = bench_support::time_within(
                &be,
                &format!("[m256 N={n} {label}] arm={arm} k={k} n={n}"),
                reps,
                BUDGET,
                |rec| match splits {
                    Some(splits) => rec.matmul_native_splitk(
                        dtype,
                        a.as_ref(),
                        addr,
                        0,
                        partials.as_ref(),
                        c.as_ref(),
                        m,
                        k,
                        n,
                        splits,
                        true,
                    ),
                    None => rec.matmul_native_f16a(dtype, a.as_ref(), addr, 0, c.as_ref(), m, k, n),
                },
            )
            .unwrap()
            .mean_us() else {
                continue;
            };
            let new: Vec<&str> = be
                .built_kernel_names()
                .into_iter()
                .filter(|name| !before.contains(name))
                .collect();
            let flops = 2.0 * m as f64 * k as f64 * n as f64;
            let tflops = flops / (us * 1e-6) / 1e12;
            println!(
                "[m256 {label:>15} k={k:>4} n={n:>4}] arm={arm:>6}: {us:7.1} us  ({tflops:5.2} TFLOP/s)  new={new:?}",
            );
        }
        drop((w, a, c, partials));
    }
}

// REAL production routing distributions captured via `INFR_MOE_COUNTS_DEBUG=1
// INFR_MOE_COUNTS_DUMP=1 infr bench <model> -p 512 -n 0 -r 1 --ngl 0` (CPU reference path, whose
// top-k routing is bit-identical to the GPU's) at pp512 on the bench's synthetic `i%100` prompt.
// qwen3-30B-A3B: 128 experts, avg=32/expert. qwen3.6-MoE: 256 experts, avg=16/expert. Both are
// HEAVILY skewed (a couple of hot experts near the `rows`=511 ceiling, a long tail of near-empty
// ones) — nothing like the mean-balanced counts `moe_expert_row_tile_bench` sweeps.
#[rustfmt::skip]
const COUNTS_30B: [u32; 128] = [510, 0, 367, 0, 10, 0, 65, 12, 10, 0, 0, 290, 1, 413, 24, 0, 0, 16, 0, 3, 0, 1, 0, 1, 0, 0, 13, 1, 0, 0, 0, 167, 0, 0, 27, 0, 0, 0, 0, 42, 0, 0, 1, 0, 21, 0, 1, 0, 0, 23, 261, 1, 0, 2, 0, 100, 13, 1, 0, 0, 0, 1, 0, 0, 11, 0, 0, 0, 0, 21, 1, 0, 0, 0, 0, 0, 0, 0, 10, 85, 0, 4, 111, 0, 3, 472, 0, 0, 0, 0, 344, 3, 10, 0, 0, 28, 0, 0, 0, 1, 10, 0, 0, 0, 0, 0, 0, 61, 423, 0, 0, 0, 0, 0, 0, 90, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0];
#[rustfmt::skip]
const COUNTS_36MOE: [u32; 256] = [0, 11, 0, 0, 0, 0, 46, 5, 2, 25, 0, 2, 6, 0, 0, 20, 0, 2, 8, 0, 0, 0, 0, 0, 1, 0, 68, 0, 0, 0, 0, 2, 0, 32, 0, 0, 32, 14, 1, 0, 39, 138, 0, 66, 42, 3, 16, 0, 26, 0, 0, 0, 1, 1, 0, 6, 17, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 21, 0, 26, 191, 0, 2, 0, 2, 0, 0, 15, 3, 0, 0, 13, 21, 0, 3, 1, 0, 0, 0, 28, 0, 0, 0, 173, 0, 0, 0, 11, 413, 44, 1, 5, 0, 0, 0, 139, 0, 0, 0, 0, 81, 1, 0, 0, 0, 13, 0, 4, 0, 249, 9, 0, 4, 3, 0, 0, 0, 0, 0, 0, 0, 7, 0, 18, 7, 31, 0, 0, 0, 22, 258, 79, 0, 1, 28, 7, 0, 0, 0, 0, 0, 0, 27, 0, 0, 0, 0, 17, 28, 0, 2, 4, 0, 0, 0, 44, 0, 347, 0, 15, 0, 6, 6, 0, 0, 16, 0, 3, 37, 0, 9, 0, 10, 22, 0, 0, 0, 0, 0, 0, 0, 0, 4, 34, 0, 0, 0, 0, 10, 34, 0, 0, 0, 0, 0, 0, 1, 28, 5, 1, 0, 22, 1, 0, 33, 0, 204, 53, 33, 137, 0, 0, 4, 131, 8, 0, 2, 0, 0, 0, 0, 0, 3, 33, 0, 0, 52, 0, 0, 9, 6, 0, 5, 0, 43, 28, 3, 0, 0, 0, 0, 0, 0, 0];

/// BM=32 vs BM=64 (gate_up AND down) against REAL (heavily skewed) pp512 routing distributions
/// captured from `infr bench <model> -p 512 -n 0 --ngl 0` with `INFR_MOE_COUNTS_DEBUG=1
/// INFR_MOE_COUNTS_DUMP=1` (CPU reference, bit-identical top-k to the GPU router) — see
/// `COUNTS_30B`/`COUNTS_36MOE` above. `moe_expert_row_tile_bench` sweeps a MEAN-BALANCED synthetic
/// distribution; production routing is nowhere near balanced (a couple of hot experts absorb most
/// of a chunk's rows, most experts get single-digit or zero rows), so this bench re-runs the same
/// tile question against the REAL shape instead.
///
/// `n_used_probe` forces a specific tile (`matmul_mmq_experts`' avg-rows heuristic only steers
/// kernel selection, never touches counts/offsets/data) into the BM=32 vs BM=64 buckets set by
/// `moe_mmq.bm32_max_avg_rows`.
#[expect(clippy::type_complexity, reason = "a closure type local to this bench")]
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn moe_expert_row_tile_bench_real_skew() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = bench_support::backend();
    if !supported(be.capabilities().i8_dot, "expert MMQ (i8_dot)") {
        return;
    }
    let reps = 30usize;

    // (label, ne, gate/up nff, gate/up dtype, down dtype, n_expert, tokens, counts,
    //  probe32 = an n_used value that lands avg_rows comfortably inside BOTH thresholds' BM=32
    //  bucket for THIS n_expert/tokens combo, so the SAME probe exercises BM=32 for both stages)
    let cases: &[(
        &str,
        usize,
        usize,
        infr_core::DType,
        infr_core::DType,
        usize,
        usize,
        &[u32],
        usize,
    )] = &[
        (
            "qwen3-30B-A3B avg~32",
            2048,
            768,
            infr_core::DType::Q4K,
            infr_core::DType::Q6K,
            128,
            511,
            &COUNTS_30B,
            5,
        ),
        (
            "qwen3.6-moe avg~16",
            2048,
            512,
            infr_core::DType::Q4K,
            infr_core::DType::Q5K,
            256,
            511,
            &COUNTS_36MOE,
            8,
        ),
    ];

    let small_cases = [
        (
            "integrated synthetic skew Q6K",
            512,
            256,
            infr_core::DType::Q4K,
            infr_core::DType::Q6K,
            8,
            32,
            &SMALL_SKEW[..],
            1,
        ),
        (
            "integrated synthetic skew Q5K",
            512,
            256,
            infr_core::DType::Q4K,
            infr_core::DType::Q5K,
            8,
            32,
            &SMALL_SKEW[..],
            1,
        ),
    ];
    let cases = profile(&be, &small_cases[..], cases);
    for &(label, ne, nff, gdt, ddt, n_expert, tokens, counts_v, probe32) in cases {
        let n_pairs: usize = counts_v.iter().map(|&c| c as usize).sum();
        let npad = n_pairs.div_ceil(64) * 64 + 64;

        let qa = be.alloc(npad * ne, BufferUsage::Activations).unwrap();
        let dact = be
            .alloc(npad * (ne / 32) * 2, BufferUsage::Activations)
            .unwrap();
        let sact = be
            .alloc(npad * (ne / 32) * 2, BufferUsage::Activations)
            .unwrap();
        let gu_c = be
            .alloc(npad * (2 * nff) * 4, BufferUsage::Activations)
            .unwrap();
        let gu_w = be
            .alloc(
                n_expert * (2 * nff) * (ne / 256) * 144,
                BufferUsage::Weights,
            )
            .unwrap();

        let dqa = be.alloc(npad * nff, BufferUsage::Activations).unwrap();
        let dda = be
            .alloc(npad * (nff / 32) * 2, BufferUsage::Activations)
            .unwrap();
        let dsa = be
            .alloc(npad * (nff / 32) * 2, BufferUsage::Activations)
            .unwrap();
        let down_c = be.alloc(npad * ne * 4, BufferUsage::Activations).unwrap();
        let down_w = be
            .alloc(bank_bytes(ddt, n_expert, nff, ne), BufferUsage::Weights)
            .unwrap();

        let offsets_v = routing_offsets(counts_v, tokens, n_pairs);
        let counts = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
        let offsets = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
        be.upload(counts.as_ref(), bytemuck::cast_slice(counts_v))
            .unwrap();
        be.upload(offsets.as_ref(), bytemuck::cast_slice(&offsets_v))
            .unwrap();

        // n_used_probe values chosen so avg_rows=tokens*probe/n_expert lands comfortably under
        // moe_mmq.bm32_max_avg_rows (BM32 bucket) regardless of the real n_used (probe32 is
        // NOT the model's real n_used=8 for the 30B case — it's an artificial probe forcing BM32
        // on that distribution for comparison, since its real avg~32 already selects BM64).
        for (tile_label, n_used_probe) in [
            ("low-average-probe", probe32),
            ("high-average-probe", n_expert * 100),
        ] {
            let Some(us) =
                bench_support::time(&be, &format!("{label} probe={n_used_probe}"), reps, |rec| {
                    rec.matmul_mmq_experts(
                        gdt,
                        "bench_gateup",
                        qa.as_ref(),
                        dact.as_ref(),
                        Some(sact.as_ref()),
                        gu_w.as_ref(),
                        0,
                        2 * nff * ne,
                        counts.as_ref(),
                        offsets.as_ref(),
                        gu_c.as_ref(),
                        tokens,
                        ne,
                        2 * nff,
                        n_expert,
                        n_used_probe,
                    );
                })
                .unwrap()
                .mean_us()
            else {
                continue;
            };
            let flops = 2.0 * (n_pairs as f64) * (ne as f64) * (2.0 * nff as f64);
            let tflops = flops / (us * 1e-6) / 1e12;
            println!(
                "[gate_up {label:>20}] config={tile_label}: {us:8.1} us  ({tflops:5.2} TFLOP/s useful)"
            );
        }

        for (tile_label, n_used_probe) in [
            ("low-average-probe", probe32),
            ("high-average-probe", n_expert * 100),
        ] {
            let sact_d: Option<&dyn Buffer> = if matches!(ddt, infr_core::DType::Q5K) {
                Some(dsa.as_ref())
            } else {
                None
            };
            let Some(us) =
                bench_support::time(&be, &format!("{label} probe={n_used_probe}"), reps, |rec| {
                    rec.matmul_mmq_experts(
                        ddt,
                        "bench_down",
                        dqa.as_ref(),
                        dda.as_ref(),
                        sact_d,
                        down_w.as_ref(),
                        0,
                        ne * nff,
                        counts.as_ref(),
                        offsets.as_ref(),
                        down_c.as_ref(),
                        tokens,
                        nff,
                        ne,
                        n_expert,
                        n_used_probe,
                    );
                })
                .unwrap()
                .mean_us()
            else {
                continue;
            };
            let flops = 2.0 * (n_pairs as f64) * (nff as f64) * (ne as f64);
            let tflops = flops / (us * 1e-6) / 1e12;
            println!(
                "[down    {label:>20}] config={tile_label}: {us:8.1} us  ({tflops:5.2} TFLOP/s useful)"
            );
        }
    }
}
