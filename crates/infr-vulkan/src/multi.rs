//! What the multi-device wrappers ([`crate::tp`], [`crate::ep`], [`crate::PipelineBackend`]) share:
//! each presents several [`VulkanBackend`]s as one [`Backend`] and runs one graph as a sequence of
//! segments, each compiled and executed as its own plan.

use std::collections::HashMap;

use infr_core::backend::{Backend, Capabilities};
use infr_core::error::Result;
use infr_core::graph::{Graph, TensorKind};
use infr_core::tensor::TensorId;

use crate::{be, VulkanBackend};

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
pub(crate) fn refuse_scratch_across_cuts(graph: &Graph, ends: &[usize], who: &str) -> Result<()> {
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
                    let label = decl
                        .label
                        .as_deref()
                        .map(|l| format!(" ({l})"))
                        .unwrap_or_default();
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

/// The plan of one segment, `ops` of `graph`: the same tensor declarations (so handles match the
/// bindings), those ops, only the outputs they write, on the static per-execute path, and marked
/// a part of a routed forward when `graph` runs routed experts (`Graph::part_of_routed`), so a
/// segment without an expert layer makes the model's per-model choices as the others do.
pub(crate) fn segment(graph: &Graph, ops: std::ops::Range<usize>) -> Graph {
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
    sub.no_decode_replay = true;
    sub.part_of_routed = graph.has_routed_experts();
    sub
}

/// The capabilities a multi-device wrapper reports for the work the runner sizes from them: the
/// MOST conservative value over every rank. A world mixing a discrete card with an integrated GPU
/// must size its prefill chunk for the integrated one (whose hang watchdog the smaller chunk
/// exists for), whichever of them is rank 0. Everything else is rank 0's, the per-device kernel
/// choices being each rank's own at compile.
pub(crate) fn conservative_capabilities(ranks: &[VulkanBackend]) -> Capabilities {
    merge_conservative(ranks.iter().map(|b| b.capabilities()))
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
    }
    c.default_ubatch = any_explicit.then_some(min_ubatch);
    // Rank 0's dense EXL3 mode is for one device: sharding a dense EXL3 weight across ranks is
    // untested, and these wrappers refused EXL3 before S7d-1, so they still do (the refusal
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
        }
        let one = merge_conservative(std::iter::once(discrete.clone()));
        assert!(!one.integrated);
        assert_eq!(one.compute_units, 96);
        assert!(one.i8_dot);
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
            eprintln!("skip: needs one discrete and one integrated Vulkan device");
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

    /// A wrapper has no device memory of its own to report: each hook answers as a backend without
    /// a room does, whatever its ranks answer. One device per world; nothing runs on it.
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
            assert_eq!(be.device_alloc_room(), None, "{name}");
            assert_eq!(be.device_reclaimable(), None, "{name}");
            assert_eq!(be.post_kv_reserve(), None, "{name}");
            assert_eq!(be.activation_peak(), None, "{name}");
            assert!(!be.kv_spill_armed(), "{name}");
            assert!(!be.live_budget(), "{name}");
            assert!(be.moe_paged_layers().is_empty(), "{name}");
        }
    }
}
