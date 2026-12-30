//! Probe: per-kernel overhead inside one command buffer, serialized (hazard-tracked chain on one
//! buffer) vs independent (round-robin over many buffers). Temporary evidence for the op-fusion
//! work — run with `cargo test -p infr-metal --test dispatch_overhead -- --ignored --nocapture`.
#![cfg(target_os = "macos")]

use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLibrary,
    MTLResource, MTLResourceOptions, MTLSize,
};
use std::ptr::NonNull;

const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void tick(device float* buf [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0) buf[0] += 1.0f;
}
"#;

#[test]
#[ignore = "requires a Metal GPU; evidence probe, not a correctness test"]
fn dispatch_overhead() {
    let dev = MTLCreateSystemDefaultDevice().unwrap();
    let queue = dev.newCommandQueue().unwrap();
    let lib = dev
        .newLibraryWithSource_options_error(
            &NSString::from_str(MSL),
            Some(&MTLCompileOptions::new()),
        )
        .unwrap();
    let f = lib
        .newFunctionWithName(&NSString::from_str("tick"))
        .unwrap();
    let pso = dev.newComputePipelineStateWithFunction_error(&f).unwrap();

    let n = 10_000usize;
    let bufs: Vec<_> = (0..64)
        .map(|_| {
            dev.newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
                .unwrap()
        })
        .collect();

    for (label, nbuf) in [
        ("serialized (1 buf)", 1usize),
        ("independent (64 bufs)", 64),
    ] {
        // warmup + 3 reps
        for rep in 0..4 {
            let cb = queue.commandBuffer().unwrap();
            let enc = cb.computeCommandEncoder().unwrap();
            enc.setComputePipelineState(&pso);
            for i in 0..n {
                // SAFETY: `bufs` stays alive for the command buffer's lifetime at offset 0.
                unsafe { enc.setBuffer_offset_atIndex(Some(&*bufs[i % nbuf]), 0, 0) };
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
            }
            enc.endEncoding();
            let t0 = std::time::Instant::now();
            cb.commit();
            cb.waitUntilCompleted();
            let dt = t0.elapsed();
            if rep > 0 {
                println!(
                    "{label}: {n} kernels in {:.2} ms -> {:.2} us/kernel",
                    dt.as_secs_f64() * 1e3,
                    dt.as_secs_f64() * 1e6 / n as f64
                );
            }
        }
    }
}

// Serial vs concurrent dispatch types on a DEPENDENT chain: with MTLDispatchTypeSerial every
// dispatch implicitly orders after the previous one; with Concurrent, ordering exists only at
// explicit memory barriers, so runs of independent dispatches (decode's q/k/v GEMVs, the two
// KV writes) can overlap. This measures what barrier GRANULARITY is worth on a decode-shaped
// dispatch count.
#[test]
#[ignore = "requires a Metal GPU; evidence probe, not a correctness test"]
fn dispatch_concurrency() {
    let dev = MTLCreateSystemDefaultDevice().unwrap();
    let queue = dev.newCommandQueue().unwrap();
    let lib = dev
        .newLibraryWithSource_options_error(
            &NSString::from_str(MSL),
            Some(&MTLCompileOptions::new()),
        )
        .unwrap();
    let f = lib
        .newFunctionWithName(&NSString::from_str("tick"))
        .unwrap();
    let pso = dev.newComputePipelineStateWithFunction_error(&f).unwrap();

    let n = 4096usize; // ~decode-token dispatch count x 10 for signal
    let bufs: Vec<_> = (0..8)
        .map(|_| {
            dev.newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
                .unwrap()
        })
        .collect();

    // group = how many round-robin dispatches run between barriers (1 = fully serialized).
    for (label, group) in [
        ("serial encoder", 0usize),
        ("concurrent, barrier each", 1),
        ("concurrent, barrier per 4", 4),
        ("concurrent, no barriers", n),
    ] {
        for rep in 0..4 {
            let cb = queue.commandBuffer().unwrap();
            let enc = if group == 0 {
                cb.computeCommandEncoder().unwrap()
            } else {
                cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                    .unwrap()
            };
            enc.setComputePipelineState(&pso);
            for i in 0..n {
                // SAFETY: `bufs` stays alive for the command buffer's lifetime at offset 0.
                unsafe { enc.setBuffer_offset_atIndex(Some(&*bufs[i % 8]), 0, 0) };
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
                if group > 0 && group < n && (i + 1) % group == 0 {
                    let refs: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = bufs
                        .iter()
                        .map(|b| NonNull::from(ProtocolObject::from_ref(&**b)))
                        .collect();
                    if !refs.is_empty() {
                        let ptr = NonNull::new(refs.as_ptr().cast_mut())
                            .expect("non-empty Vec pointer is non-null");
                        // SAFETY: `refs` holds `refs.len()` valid `MTLResource` pointers.
                        unsafe { enc.memoryBarrierWithResources_count(ptr, refs.len()) };
                    }
                }
            }
            enc.endEncoding();
            let t0 = std::time::Instant::now();
            cb.commit();
            cb.waitUntilCompleted();
            let dt = t0.elapsed();
            if rep > 0 {
                println!(
                    "{label}: {n} kernels in {:.2} ms -> {:.2} us/kernel",
                    dt.as_secs_f64() * 1e3,
                    dt.as_secs_f64() * 1e6 / n as f64
                );
            }
        }
    }
}

const MSL_BW: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void sumr(device const uint4* src [[buffer(0)]],
                 device float*       out [[buffer(1)]],
                 constant uint&      n4  [[buffer(2)]],
                 uint gid  [[thread_position_in_grid]],
                 uint gsz  [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (uint i = gid; i < n4; i += gsz) acc += src[i];
    uint s = acc.x + acc.y + acc.z + acc.w;
    if (s == 0xFFFFFFFFu) out[gid & 1023u] = 1.0f;   // keep the loads alive
}
"#;

#[test]
#[ignore = "requires a Metal GPU; evidence probe, not a correctness test"]
fn read_bandwidth_ceiling() {
    let dev = MTLCreateSystemDefaultDevice().unwrap();
    let queue = dev.newCommandQueue().unwrap();
    let lib = dev
        .newLibraryWithSource_options_error(
            &NSString::from_str(MSL_BW),
            Some(&MTLCompileOptions::new()),
        )
        .unwrap();
    let f = lib
        .newFunctionWithName(&NSString::from_str("sumr"))
        .unwrap();
    let pso = dev.newComputePipelineStateWithFunction_error(&f).unwrap();

    let mb = 512usize;
    let bytes = mb * 1024 * 1024;
    let src = dev
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let out = dev
        .newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let n4 = (bytes / 16) as u32;

    for threads in [32768usize, 131072, 524288] {
        for rep in 0..3 {
            let cb = queue.commandBuffer().unwrap();
            let enc = cb.computeCommandEncoder().unwrap();
            enc.setComputePipelineState(&pso);
            // SAFETY: buffers stay alive for the command buffer's lifetime and `n4` is valid for
            // 4 bytes.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&*src), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&*out), 0, 1);
                enc.setBytes_length_atIndex(
                    NonNull::from(&n4).cast(),
                    std::mem::size_of::<u32>(),
                    2,
                );
            }
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: threads,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
            let t0 = std::time::Instant::now();
            cb.commit();
            cb.waitUntilCompleted();
            let dt = t0.elapsed().as_secs_f64();
            if rep > 0 {
                println!(
                    "read ceiling ({threads} threads): {mb} MB in {:.2} ms -> {:.1} GB/s",
                    dt * 1e3,
                    bytes as f64 / dt / 1e9
                );
            }
        }
    }
}
