//! What the multi-device wrappers ([`crate::tp`], [`crate::ep`], [`crate::PipelineBackend`]) share:
//! each presents several [`VulkanBackend`]s as one [`Backend`] and runs one graph as a sequence of
//! segments, each compiled and executed as its own plan.

use std::collections::HashMap;

use infr_core::backend::{Backend, Capabilities};
use infr_core::error::Result;
use infr_core::graph::{Graph, Op, TensorKind};
use infr_core::tensor::TensorId;

use crate::{VulkanBackend, be};

/// Refuse a segmentation of `graph` in which an `Internal` tensor is written in one segment and read
/// in a later one before that segment writes it again.
///
/// Each segment runs as its own plan, and a plan's `Internal` tensors are scratch the backend
/// allocates zero-filled per execute, so such a read sees zeros where the graph meant the earlier
/// value — a wrong answer with no error. A wrapper that does carry a tensor across a cut binds it or
/// promotes it out of `Internal` before calling this, so what is refused is exactly what nothing
/// carries.
///
/// `ends` are the segments' exclusive end op indices in ascending order (the last one is
/// `graph.ops.len()`); `who` names the wrapper and the knob that selected it, for the message.
pub fn refuse_scratch_across_cuts(graph: &Graph, ends: &[usize], who: &str) -> Result<()> {
    // Last writing op of each tensor written in an EARLIER segment than the current one.
    let mut earlier: HashMap<TensorId, usize> = HashMap::new();
    let mut lo = 0usize;
    for &hi in ends {
        let mut here: HashMap<TensorId, usize> = HashMap::new();
        for (i, op) in graph.ops.iter().enumerate().take(hi).skip(lo) {
            let (reads, writes) = op.io();
            for t in reads {
                let decl = &graph.tensors[t.0 as usize];
                if decl.kind != TensorKind::Internal || here.contains_key(&t) {
                    continue;
                }
                if let Some(&w) = earlier.get(&t) {
                    let label = decl.label.as_deref().map_or_default(|l| format!(" ({l})"));
                    return Err(be(format!(
                        "{who}: op {i} ({}) reads scratch tensor {}{label}, which op {w} wrote \
                         before a cut that does not carry it — each side of the cut runs as its \
                         own plan with fresh zero-filled scratch, so the read would see zeros. \
                         This graph is not supported by {who}",
                        op.kind(),
                        t.0,
                    )));
                }
            }
            for t in writes {
                here.insert(t, i);
            }
        }
        earlier.extend(here);
        lo = hi;
    }
    Ok(())
}

/// Whether `op` depends on the step's sequence position or KV length (so it cannot execute on a
/// `replay_only` graph's static path without reading baked `pos = 0` / `kv_len = 1`).
pub fn op_is_position_dependent(op: &Op) -> bool {
    matches!(
        op,
        Op::Rope { .. }
            | Op::QkNormRope { .. }
            | Op::WriteKv { .. }
            | Op::Attention { .. }
            | Op::MsaIndexer { .. }
            | Op::MsaAttention { .. }
            | Op::Mla { .. }
            | Op::TopkMask { .. }
            | Op::IndexPoolSelect { .. }
            | Op::LightningIndexer { .. }
            | Op::LightningIndexerCand { .. }
            | Op::AttnTemp { .. }
            | Op::Ssmax { .. }
            | Op::Penalties { .. }
    )
}

/// The plan of one segment, `ops` of `graph`: the same tensor declarations (so handles match the
/// bindings), those ops, only the outputs they write, and marked a part of a routed forward when
/// `graph` runs routed experts (`Graph::part_of_routed`), so a segment without an expert layer
/// makes the model's per-model choices as the others do.
///
/// For a non-replay graph (`!graph.replay_only`) the segment stays on the static per-execute path.
/// For a `replay_only` decode graph, segments with position-dependent ops keep `graph`'s replay
/// flags so each rank/stage compiles and replays a persistent `DecodeReplay` tape, while purely
/// position-independent segments (e.g. a TP FFN segment or a TP/EP LM-head tail without
/// `Op::Penalties`) run statically with `replay_only = false`.
pub fn segment(graph: &Graph, ops: std::ops::Range<usize>) -> Graph {
    let mut sub = graph.clone();
    sub.ops = graph.ops[ops].to_vec();
    let written: std::collections::HashSet<TensorId> =
        sub.ops.iter().flat_map(|op| op.io().1).collect();
    sub.outputs = graph
        .outputs
        .iter()
        .copied()
        .filter(|t| written.contains(t))
        .collect();
    if !graph.replay_only {
        sub.no_decode_replay = true;
    } else if !sub.ops.iter().any(op_is_position_dependent) {
        sub.no_decode_replay = true;
        sub.replay_only = false;
    } else {
        sub.no_decode_replay = graph.no_decode_replay;
    }
    sub.part_of_routed = graph.has_routed_experts();
    sub
}

/// Run `f(r)` for every rank `r` in `0..world`, concurrently when `world > 1`.
///
/// - `world == 0`: no-op (`Ok(())`).
/// - `world == 1`: runs `f(0)` inline on the calling thread with no thread-spawn overhead.
/// - `world > 1`: spawns `world - 1` scoped worker threads for ranks `1..world` and runs rank 0
///   on the calling thread, then joins every worker before returning.
///
/// Every rank finishes before this function returns. If one or more ranks return `Err`, the error
/// from the lowest-numbered failing rank is returned.
pub fn run_ranks_parallel<E: Send>(
    world: usize,
    f: impl Fn(usize) -> std::result::Result<(), E> + Sync,
) -> std::result::Result<(), E> {
    if world == 0 {
        return Ok(());
    }
    if world == 1 {
        return f(0);
    }
    let f = &f;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(world - 1);
        for r in 1..world {
            handles.push(s.spawn(move || f(r)));
        }
        let rank0 = f(0);
        // Join every worker even if rank 0 or an earlier worker failed, so all ranks finish
        // cleanly and we return the earliest error in rank order.
        let mut first_err = rank0.err();
        for h in handles {
            match h.join() {
                Ok(res) => {
                    if let Err(e) = res {
                        first_err.get_or_insert(e);
                    }
                }
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

/// The capabilities a multi-device wrapper reports for the work the runner sizes from them: the
/// MOST conservative value over every rank. A world mixing a discrete card with an integrated GPU
/// must size its prefill chunk for the integrated one (whose hang watchdog the smaller chunk
/// exists for), whichever of them is rank 0. Everything else is rank 0's, the per-device kernel
/// choices being each rank's own at compile.
pub fn conservative_capabilities(ranks: &[VulkanBackend]) -> Capabilities {
    merge_conservative(ranks.iter().map(|b| b.capabilities()))
}

/// Capabilities for an [`ExpertParallelBackend`](crate::ExpertParallelBackend) in primary-offload
/// mode: rank 0 owns all attention, KV cache, norms, dense layers, embeddings, and the LM head, so
/// rank 0's capabilities (including its discrete `default_ubatch` and `integrated` class) are
/// preserved without clamping to offload ranks. `i8_dot` is intersected across all ranks because
/// offload ranks still execute `Op::MoeFfn`, and EXL3 remains refused across ranks.
pub fn primary_offload_capabilities(ranks: &[VulkanBackend]) -> Capabilities {
    sanitize_primary_offload_capabilities(ranks.iter().map(|b| b.capabilities()))
}

/// Pure helper for [`primary_offload_capabilities`], testable without opening Vulkan devices.
pub fn sanitize_primary_offload_capabilities(
    mut caps: impl Iterator<Item = Capabilities>,
) -> Capabilities {
    let mut c = caps
        .next()
        .expect("a multi-device backend has at least one rank");
    for o in caps {
        // Offload ranks still execute `Op::MoeFfn`: if any rank lacks `i8_dot`, its MoE prefill
        // takes the small-batch expert path and bounds the world's chunk.
        c.i8_dot &= o.i8_dot;
    }
    c.exl3 = infr_core::Exl3Weights::Refused;
    c
}

/// [`conservative_capabilities`] over plain values, so the merge is testable without opening
/// several devices. Panics on an empty iterator (every wrapper refuses an empty world at `new`).
fn merge_conservative(mut caps: impl Iterator<Item = Capabilities>) -> Capabilities {
    let mut c = caps
        .next()
        .expect("a multi-device backend has at least one rank");
    let effective_ubatch = |x: &Capabilities| {
        x.default_ubatch.filter(|&r| r > 0).unwrap_or_else(|| {
            if x.integrated {
                infr_core::integrated_ubatch_rows(x.compute_units)
            } else {
                1024
            }
        })
    };
    // Track the minimum effective default chunk and whether any rank set an explicit positive
    // `default_ubatch` across each rank's unmutated capabilities so multi-rank merges are strictly
    // order-independent even when 3+ ranks mix `None` and `Some(...)`.
    let mut min_ubatch = effective_ubatch(&c);
    let mut any_explicit = c.default_ubatch.filter(|&r| r > 0).is_some();
    for o in caps {
        min_ubatch = min_ubatch.min(effective_ubatch(&o));
        any_explicit |= o.default_ubatch.filter(|&r| r > 0).is_some();
        c.integrated |= o.integrated;
        // 0 = unknown, which `infr_core::integrated_ubatch_rows` treats as the smallest part, so
        // the plain minimum is also the conservative choice.
        c.compute_units = c.compute_units.min(o.compute_units);
        c.max_shared_memory_bytes = c.max_shared_memory_bytes.min(o.max_shared_memory_bytes);
        c.unified_memory &= o.unified_memory;
        c.kv_swa_ring &= o.kv_swa_ring;
        // Without the dot, MoE prefill takes the small-batch expert path, whose chunk the runner
        // caps; one rank without it must cap the world's chunk.
        c.i8_dot &= o.i8_dot;
        // GPU-resident fast paths require every rank to support them.
        c.decode_replay &= o.decode_replay;
        c.embed_gather &= o.embed_gather;
        c.gpu_sample &= o.gpu_sample;
        c.gpu_sample_full_vocab &= o.gpu_sample_full_vocab;
        c.gpu_penalties &= o.gpu_penalties;
        c.argmax_rows &= o.argmax_rows;
        c.argmax_prob &= o.argmax_prob;
        c.combined_gu &= o.combined_gu;
    }
    c.default_ubatch = any_explicit.then_some(min_ubatch);
    // Rank 0's dense EXL3 mode is for one device: sharding a dense EXL3 weight across ranks is
    // untested, so these wrappers refuse it (the refusal
    // names the wrapper's backend, `seam::exl3::weight_mode`).
    c.exl3 = infr_core::Exl3Weights::Refused;
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::graph::Op;
    use infr_core::tensor::{DType, TensorDesc};

    fn caps(integrated: bool, cu: u32, shared: u32) -> Capabilities {
        Capabilities {
            integrated,
            compute_units: cu,
            max_shared_memory_bytes: shared,
            unified_memory: integrated,
            kv_swa_ring: true,
            ..Default::default()
        }
    }

    /// The tensor-, expert- and pipeline-parallel wrappers all report this merge, and refuse an
    /// EXL3 model even when every rank alone runs one on the dense weights.
    #[test]
    fn a_multi_device_world_refuses_exl3_whatever_its_ranks_do() {
        let rank = Capabilities {
            exl3: infr_core::Exl3Weights::DenseF16Unpadded,
            ..caps(false, 96, 65536)
        };
        assert_eq!(
            merge_conservative(std::iter::once(rank.clone())).exl3,
            infr_core::Exl3Weights::Refused
        );
        assert_eq!(
            merge_conservative([rank.clone(), rank].into_iter()).exl3,
            infr_core::Exl3Weights::Refused
        );
    }

    /// A discrete rank 0 must not hide an integrated rank 1: the chunk the runner derives from the
    /// merged class is the one that keeps the integrated device inside its watchdog.
    #[test]
    fn merged_capabilities_take_the_weakest_rank() {
        let discrete = Capabilities {
            i8_dot: true,
            combined_gu: true,
            ..caps(false, 96, 65536)
        };
        let igpu = caps(true, 2, 32768);
        for order in [[discrete.clone(), igpu.clone()], [igpu, discrete.clone()]] {
            let m = merge_conservative(order.into_iter());
            assert!(
                m.integrated,
                "an integrated rank makes the world integrated"
            );
            assert_eq!(m.compute_units, 2);
            assert_eq!(m.max_shared_memory_bytes, 32768);
            assert!(!m.unified_memory, "budget as the discrete rank does");
            assert!(!m.i8_dot, "a rank without the int8 dot caps the MoE chunk");
            assert!(
                !m.combined_gu,
                "a rank without combined_gu disables fused QKV/gate+up"
            );
        }
        let one = merge_conservative(std::iter::once(discrete.clone()));
        assert!(!one.integrated);
        assert_eq!(one.compute_units, 96);
        assert!(one.i8_dot);
        assert!(one.combined_gu);
        assert_eq!(one.default_ubatch, None);

        // `default_ubatch` merges conservatively in both rank orders:
        // - discrete Some(1024) + integrated Some(256) -> Some(256)
        let d_1024 = Capabilities {
            default_ubatch: Some(1024),
            ..discrete.clone()
        };
        let i_256 = Capabilities {
            default_ubatch: Some(256),
            ..caps(true, 0, 49152)
        };
        for order in [
            [d_1024.clone(), i_256.clone()],
            [i_256.clone(), d_1024.clone()],
        ] {
            let m = merge_conservative(order.into_iter());
            assert_eq!(m.default_ubatch, Some(256));
        }
        // - discrete None (effective 1024) + integrated Some(256) -> Some(256)
        for order in [[discrete.clone(), i_256.clone()], [i_256, discrete]] {
            let m = merge_conservative(order.into_iter());
            assert_eq!(m.default_ubatch, Some(256));
        }
        // - discrete Some(1024) + integrated None (cu=2, effective 128) -> Some(128)
        let i_none = caps(true, 2, 32768);
        for order in [[d_1024.clone(), i_none.clone()], [i_none, d_1024]] {
            let m = merge_conservative(order.into_iter());
            assert_eq!(m.default_ubatch, Some(128));
        }

        // - 3-rank mix of `None` and `Some`: all 6 permutations agree on `Some(512)`
        //   (A: discrete cu=0 None -> 1024, B: integrated cu=8 None -> 512,
        //    C: discrete cu=32 Some(1024) -> 1024).
        let a = caps(false, 0, 65536);
        let b = caps(true, 8, 32768);
        let c = Capabilities {
            default_ubatch: Some(1024),
            ..caps(false, 32, 65536)
        };
        let ranks = [a, b, c];
        for perm in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let m = merge_conservative(perm.into_iter().map(|i| ranks[i].clone()));
            assert_eq!(m.default_ubatch, Some(512), "perm {perm:?}");
        }

        // - `Some(0)` is treated like `None` (both alone and mixed with `None` or `Some`).
        let zero_discrete = Capabilities {
            default_ubatch: Some(0),
            ..caps(false, 96, 65536)
        };
        let zero_igpu = Capabilities {
            default_ubatch: Some(0),
            ..caps(true, 2, 32768)
        };
        assert_eq!(
            merge_conservative(std::iter::once(zero_discrete.clone())).default_ubatch,
            None
        );
        assert_eq!(
            merge_conservative([zero_discrete.clone(), zero_igpu.clone()].into_iter())
                .default_ubatch,
            None
        );
        let explicit_512 = Capabilities {
            default_ubatch: Some(512),
            ..caps(false, 96, 65536)
        };
        for order in [
            [zero_igpu.clone(), explicit_512.clone()],
            [explicit_512, zero_igpu],
        ] {
            let m = merge_conservative(order.into_iter());
            assert_eq!(m.default_ubatch, Some(128));
        }
    }

    /// A segment answers for the forward it was cut from: one without an expert layer still says
    /// the model runs routed experts, and one cut from a dense graph says it does not. The source
    /// is marked by hand here; that the mark follows an `Op::MoeFfn` is `infr-core`'s
    /// `has_routed_experts_follows_the_ops`.
    #[test]
    fn a_segment_keeps_the_forwards_routed_mark() {
        let mut g = Graph::new();
        let d = || TensorDesc::new(vec![4], DType::F32);
        let x = g.input(d());
        let y = g.output(d());
        g.push(Op::Scale {
            x,
            dst: y,
            s: 2.0,
            n: 4,
        });
        let dense = segment(&g, 0..1);
        assert!(!dense.has_routed_experts());
        assert!(dense.no_decode_replay);
        assert_eq!(dense.outputs, vec![y]);

        let mut routed = g.clone();
        routed.part_of_routed = true;
        assert!(segment(&routed, 0..1).has_routed_experts());
    }

    #[test]
    fn segment_preserves_replay_only_on_pos_dependent_segments_and_clears_it_on_pos_independent() {
        let mut g = Graph::new();
        g.replay_only = true;
        let x = g.input(TensorDesc::new(vec![1, 8], DType::F32));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let y = g.output(TensorDesc::new(vec![1, 8], DType::F32));
        g.push(Op::Rope {
            x,
            positions: pos,
            freq_factors: None,
            dst: y,
            rows: 1,
            n_head: 1,
            head_dim: 8,
            rope_dim: 8,
            theta: 10000.0,
            neox: false,
            backward: false,
            x_off: 0,
            x_stride: 0,
            bias: None,
        });
        g.push(Op::Scale {
            x: y,
            dst: y,
            s: 2.0,
            n: 8,
        });

        let pos_seg = segment(&g, 0..1);
        assert!(pos_seg.replay_only);
        assert!(!pos_seg.no_decode_replay);

        let indep_seg = segment(&g, 1..2);
        assert!(!indep_seg.replay_only);
        assert!(indep_seg.no_decode_replay);
    }

    /// `x → [a = scale(x)] | cut | y = a + x`: `a` is scratch written before the cut and read after
    /// it. Promoted out of `Internal` (what a carrying wrapper does) it is accepted; a cut that
    /// falls elsewhere, or a later segment that rewrites `a` before reading it, is fine too.
    #[test]
    fn scratch_read_across_a_cut_is_refused() {
        let mut g = Graph::new();
        let d = || TensorDesc::new(vec![4], DType::F32);
        let x = g.input(d());
        let a = g.internal(d());
        let y = g.output(d());
        g.push(Op::Scale {
            x,
            dst: a,
            s: 2.0,
            n: 4,
        });
        g.push(Op::Add {
            a,
            b: x,
            dst: y,
            n: 4,
        });
        let err = refuse_scratch_across_cuts(&g, &[1, 2], "TEST_KNOB").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("TEST_KNOB"), "{msg}");
        assert!(msg.contains(&format!("tensor {}", a.0)), "{msg}");
        assert!(msg.contains("op 1 (Add)"), "{msg}");

        refuse_scratch_across_cuts(&g, &[2], "TEST_KNOB").expect("no cut, nothing crosses");

        let mut carried = g.clone();
        carried.tensors[a.0 as usize].kind = TensorKind::Input;
        refuse_scratch_across_cuts(&carried, &[1, 2], "TEST_KNOB").expect("a carried tensor");

        // The later segment recomputes `a` before reading it: nothing crosses.
        let mut rewritten = g.clone();
        rewritten.ops.insert(
            1,
            Op::Scale {
                x,
                dst: a,
                s: 3.0,
                n: 4,
            },
        );
        refuse_scratch_across_cuts(&rewritten, &[1, 3], "TEST_KNOB").expect("rewritten first");
    }

    /// Every wrapper reports an integrated world when any rank is integrated, with the discrete
    /// card as rank 0 — the order in which rank 0's own class would hide the integrated one. Opens
    /// the devices only; nothing runs on them.
    #[test]
    #[ignore = "requires a discrete and an integrated Vulkan GPU"]
    fn wrappers_report_an_integrated_rank_behind_a_discrete_rank_0() {
        let Some(devs) = crate::test_gpus() else {
            return; // no Vulkan — self-skip
        };
        let open = |i: usize| VulkanBackend::new_on(i).expect("open device");
        let class = |i: usize| open(i).capabilities().integrated;
        let discrete = devs.iter().map(|d| d.index).find(|&i| !class(i));
        let integrated = devs.iter().map(|d| d.index).find(|&i| class(i));
        let (Some(d), Some(ig)) = (discrete, integrated) else {
            infr_testkit::note_skip(&"needs one discrete and one integrated Vulkan device");
            return;
        };
        let world = || vec![open(d), open(ig)];
        let want_cu = world().iter().map(|b| b.capabilities().compute_units).min();
        let tp = crate::TensorParallelBackend::new(world(), 2, 2, 2, false).expect("tp");
        let ep = crate::ExpertParallelBackend::new(world(), 2, false).expect("ep");
        let pipe = crate::PipelineBackend::new(world(), vec![0, 1], false).expect("pipeline");
        for (name, caps) in [
            ("tensor-parallel", tp.capabilities()),
            ("expert-parallel", ep.capabilities()),
            ("pipeline", pipe.capabilities()),
        ] {
            assert!(
                caps.integrated,
                "{name} hid its integrated rank behind rank 0"
            );
            assert_eq!(Some(caps.compute_units), want_cu, "{name}");
        }
    }

    /// A wrapper has no device memory of its own to report, whatever its ranks have. One device per
    /// world; nothing runs on it.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn wrappers_report_no_device_memory_of_their_ranks() {
        let Some(devs) = crate::test_gpus() else {
            return; // no Vulkan — self-skip
        };
        let world = || vec![VulkanBackend::new_on(devs[0].index).expect("open device")];
        let tp = crate::TensorParallelBackend::new(world(), 1, 1, 1, false).expect("tp");
        let ep = crate::ExpertParallelBackend::new(world(), 4, false).expect("ep");
        let pipe = crate::PipelineBackend::new(world(), vec![0], false).expect("pipeline");
        let wrappers: [(&str, &dyn Backend); 3] = [
            ("tensor-parallel", &tp),
            ("expert-parallel", &ep),
            ("pipeline", &pipe),
        ];
        for (name, be) in wrappers {
            assert!(be.memory().is_none(), "{name}");
        }
    }

    /// `world == 0` is a no-op and `world == 1` executes rank 0 inline on the calling thread.
    #[test]
    fn run_ranks_parallel_handles_empty_and_single_rank_inline() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let calls = AtomicUsize::new(0);
        run_ranks_parallel::<&str>(0, |_| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .expect("empty world succeeds");
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        let caller = std::thread::current().id();
        run_ranks_parallel::<&str>(1, |r| {
            assert_eq!(r, 0);
            assert_eq!(std::thread::current().id(), caller);
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .expect("single rank succeeds");
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        let err = run_ranks_parallel(1, |r| Err(format!("rank {r} failed"))).unwrap_err();
        assert_eq!(err, "rank 0 failed");
    }

    /// `world > 1` runs all ranks concurrently: a `Barrier::new(w)` inside the closure would
    /// deadlock under serial execution.
    #[test]
    fn run_ranks_parallel_executes_multiple_ranks_concurrently() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicBool, Ordering};

        let caller = std::thread::current().id();
        for w in [2usize, 4] {
            let barrier = Barrier::new(w);
            let seen: Vec<AtomicBool> = (0..w).map(|_| AtomicBool::new(false)).collect();
            run_ranks_parallel::<()>(w, |r| {
                if r == 0 {
                    assert_eq!(std::thread::current().id(), caller);
                } else {
                    assert_ne!(std::thread::current().id(), caller);
                }
                barrier.wait();
                seen[r].store(true, Ordering::Release);
                Ok(())
            })
            .expect("all ranks succeed concurrently");
            assert!(
                seen.iter().all(|s| s.load(Ordering::Acquire)),
                "every rank in 0..{w} must run"
            );
        }
    }

    /// When one or more ranks fail, every rank still finishes cleanly and the lowest-numbered
    /// failing rank's error is returned.
    #[test]
    fn run_ranks_parallel_returns_earliest_error_after_all_ranks_finish() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Single non-zero rank failure: all ranks pass the barrier and finish cleanly.
        let w = 4usize;
        let barrier = Barrier::new(w);
        let finished = AtomicUsize::new(0);
        let err = run_ranks_parallel(w, |r| {
            barrier.wait();
            finished.fetch_add(1, Ordering::AcqRel);
            if r == 1 {
                Err(be("rank 1 failed"))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!(finished.load(Ordering::Acquire), w);
        assert!(err.to_string().contains("rank 1 failed"), "{err}");

        // Multiple failing ranks (1 and 3): rank 1's error wins in rank order.
        let barrier = Barrier::new(w);
        let finished = AtomicUsize::new(0);
        let err = run_ranks_parallel(w, |r| {
            barrier.wait();
            finished.fetch_add(1, Ordering::AcqRel);
            if r == 1 || r == 3 { Err(r) } else { Ok(()) }
        })
        .unwrap_err();
        assert_eq!(finished.load(Ordering::Acquire), w);
        assert_eq!(err, 1);

        // Rank 0 and rank 2 both fail: rank 0's error wins and all ranks still finish.
        let barrier = Barrier::new(w);
        let finished = AtomicUsize::new(0);
        let err = run_ranks_parallel(w, |r| {
            barrier.wait();
            finished.fetch_add(1, Ordering::AcqRel);
            if r == 0 || r == 2 { Err(r) } else { Ok(()) }
        })
        .unwrap_err();
        assert_eq!(finished.load(Ordering::Acquire), w);
        assert_eq!(err, 0);
    }
}
