//! The pool against gpu-allocator 0.28, on a device: the same seeded script of allocations and
//! frees goes through [`Pool`] (heapr over `heapr_vulkan`, as `VulkanShared` configures it) and
//! through a gpu-allocator `Allocator` built as the backend built one before the swap, and each
//! request must come out alike.
//!
//! What is compared, per request: whether both succeed, the memory type it was placed in, and how
//! it was placed (a block of its own for a dedicated request; a new block, of which size, which a
//! personal block is too; or a range of a block already open). After every step, the number of
//! blocks and their bytes. Placement inside a block is not compared: TLSF and gpu-allocator's
//! best-fit over a free list differ there, and which block a request lands in follows from it.
//! A script therefore leaves no choice of placement to differ in, which makes outcomes and open
//! block counts the same by construction on two sound allocators:
//!
//! - [`Discipline::Lifo`] frees only the newest live allocation, so no block has a hole, and every
//!   size is a multiple of the one alignment, so no allocation pads;
//! - [`Discipline::Uniform`] frees at random, but every shared request has the same size, so a
//!   hole fits one request whichever allocator made it, and the other requests are dedicated or
//!   larger than any block.
//!
//! gpu-allocator's `is_dedicated` is `false` for a block it makes for a request larger than its
//! type's next block (a personal block), which this port calls personal; the report spells both
//! as one more block holding one allocation, so a request that opened a block of exactly its own
//! size is compared as one, whichever it is.
//!
//! The two departures from gpu-allocator are asserted where the device can reach them (a heap
//! smaller than a block, a fallback smaller than the request); a device that cannot says so, and
//! the stub-device tests of `pool` pin them without a device.

use ash::vk;
use gpu_allocator::vulkan::{
    Allocation as GaAllocation, AllocationCreateDesc, AllocationScheme, Allocator,
    AllocatorCreateDesc,
};
use gpu_allocator::AllocationSizes as GaSizes;
use heapr::Allocation;
use heapr_vulkan::Location;
use rngr::SplitMix64;
use std::collections::BTreeSet;
use std::sync::Arc;

use super::*;
use crate::{test_config, VulkanBackend, BUFFER_USAGE};

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;
/// Every size and alignment is a multiple of this, so nothing pads.
const ALIGN: u64 = 256;
/// Live request bytes a script may hold at once (each allocator holds blocks beyond that).
const LIVE_CAP: u64 = 640 * MIB;
/// Operations per script.
const OPS: usize = 260;

/// The scripts: one seed each, tried in turn. A failure prints its seed and discipline.
const SEEDS: [u64; 12] = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Discipline {
    Lifo,
    Uniform,
}

/// How a request was placed, as both allocators can tell it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Placed {
    /// A block for the buffer the caller asked one for.
    Dedicated,
    /// A new block of this many bytes (a personal block's size is its request's).
    NewBlock(u64),
    /// A range of a block already open.
    InOpenBlock,
}

#[derive(Clone, Copy, Debug)]
struct Req {
    location: Location,
    size: u64,
    type_bits: u32,
    /// The buffer the block is dedicated to, for a dedicated request.
    dedicated: Option<vk::Buffer>,
}

/// Where a request went on one side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Outcome {
    memory_type: usize,
    placed: Placed,
}

/// The two sides, over one device.
struct Sides<'a> {
    be: &'a VulkanBackend,
    props: vk::PhysicalDeviceMemoryProperties,
    /// The block tunables the pool was built with.
    sizing: BlockSizing,
    ga: Allocator,
    pool: Pool,
    buffers: Vec<vk::Buffer>,
}

struct Live {
    req: Req,
    ga: GaAllocation,
    hp: Allocation,
}

impl<'a> Sides<'a> {
    fn new(be: &'a VulkanBackend) -> Self {
        let s = &be.shared;
        let props = unsafe {
            s.instance
                .get_physical_device_memory_properties(s.physical_device)
        };
        let ga = Allocator::new(&AllocatorCreateDesc {
            instance: s.instance.clone(),
            device: s.device.clone(),
            physical_device: s.physical_device,
            debug_settings: Default::default(),
            buffer_device_address: true,
            // What the backend built it with before the swap.
            allocation_sizes: GaSizes::new(MIN_DEVICE_BLOCK, MIN_HOST_BLOCK)
                .with_max_device_memblock_size(MAX_DEVICE_BLOCK)
                .with_max_host_memblock_size(MAX_HOST_BLOCK),
        })
        .expect("gpu-allocator");
        // SAFETY: `be`, which owns the device, outlives `Sides` and so the pool, which `Sides`
        // drops (a field of it) before `be`; the device is the one `props` describe, Vulkan 1.1
        // with `bufferDeviceAddress` enabled (`VulkanShared` requires both); nothing is submitted
        // on it by this test, so the GPU is done with every block; the blocks are this pool's.
        let sizing = be.block_sizing();
        let pool =
            unsafe { Pool::new(s.device.clone(), props, s.max_mem_alloc_size, sizing, false) };
        Sides {
            be,
            props,
            sizing,
            ga,
            pool,
            buffers: Vec::new(),
        }
    }

    /// The memory type gpu-allocator placed an allocation of `bits` in: it takes the first type
    /// `bits` allows whose flags contain the ones it looks for, so none before it has exactly the
    /// flags of the type it took.
    fn ga_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> usize {
        let n = self.props.memory_type_count as usize;
        (0..n)
            .find(|&t| bits & (1 << t) != 0 && self.props.memory_types[t].property_flags == flags)
            .expect("a type with the flags of the allocation")
    }

    fn ga_allocate(&mut self, req: &Req) -> std::result::Result<(GaAllocation, Outcome), String> {
        let before = self.ga.generate_report();
        let desc = AllocationCreateDesc {
            name: "differential",
            requirements: vk::MemoryRequirements {
                size: req.size,
                alignment: ALIGN,
                memory_type_bits: req.type_bits,
            },
            location: match req.location {
                Location::GpuOnly => gpu_allocator::MemoryLocation::GpuOnly,
                Location::CpuToGpu => gpu_allocator::MemoryLocation::CpuToGpu,
                Location::GpuToCpu => gpu_allocator::MemoryLocation::GpuToCpu,
            },
            linear: true,
            allocation_scheme: match req.dedicated {
                Some(buffer) => AllocationScheme::DedicatedBuffer(buffer),
                None => AllocationScheme::GpuAllocatorManaged,
            },
        };
        let alloc = self.ga.allocate(&desc).map_err(|e| e.to_string())?;
        let after = self.ga.generate_report();
        let placed = if alloc.is_dedicated() {
            Placed::Dedicated
        } else if after.blocks.len() > before.blocks.len() {
            Placed::NewBlock(after.total_capacity_bytes - before.total_capacity_bytes)
        } else {
            Placed::InOpenBlock
        };
        let memory_type = self.ga_type(req.type_bits, alloc.memory_properties());
        Ok((
            alloc,
            Outcome {
                memory_type,
                placed,
            },
        ))
    }

    fn hp_allocate(&mut self, req: &Req) -> std::result::Result<(Allocation, Outcome), String> {
        let before = self.pool.blocks();
        let dedicated = req.dedicated.map(|buffer| {
            // SAFETY: `buffer` was made for this request on the pool's device, is not bound, and
            // outlives every block made with it (`Sides` destroys it after the frees); `size` is
            // what the device reported as its requirement.
            unsafe { DedicatedBuffer::new(buffer, req.size) }
        });
        let alloc = self
            .pool
            .allocate(
                vk::MemoryRequirements {
                    size: req.size,
                    alignment: ALIGN,
                    memory_type_bits: req.type_bits,
                },
                req.location,
                dedicated,
                true,
                |_| Ok(()),
            )
            .map_err(|f| f.error.to_string())?;
        let placed = match alloc.kind() {
            AllocationKind::Dedicated => Placed::Dedicated,
            AllocationKind::Personal => Placed::NewBlock(req.size),
            AllocationKind::Shared if self.pool.blocks() > before => {
                Placed::NewBlock(self.pool.inspect(|heap| heap.block(&alloc).size()))
            }
            AllocationKind::Shared => Placed::InOpenBlock,
        };
        let memory_type = alloc.memory_type() as usize;
        Ok((
            alloc,
            Outcome {
                memory_type,
                placed,
            },
        ))
    }

    /// The blocks and bytes each side holds: gpu-allocator's report, the pool's heap.
    fn totals(&self) -> ((usize, u64), (usize, u64)) {
        let report = self.ga.generate_report();
        let heap = self
            .pool
            .inspect(|heap| (heap.stats().blocks, heap.stats().block_bytes));
        ((report.blocks.len(), report.total_capacity_bytes), heap)
    }

    /// A buffer of `size` bytes, for a dedicated request, and its requirements.
    fn buffer(&mut self, size: u64) -> (vk::Buffer, vk::MemoryRequirements) {
        let device = &self.be.shared.device;
        let ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(BUFFER_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&ci, None) }.expect("create_buffer");
        self.buffers.push(buffer);
        (buffer, unsafe {
            device.get_buffer_memory_requirements(buffer)
        })
    }
}

impl Drop for Sides<'_> {
    fn drop(&mut self) {
        for buffer in self.buffers.drain(..) {
            unsafe { self.be.shared.device.destroy_buffer(buffer, None) };
        }
    }
}

/// Sizes around the block schedule's edges (4 MiB doubling to 256 MiB for device memory, 64 MiB
/// for host), `DEDICATED_MIN`, and a few that are small, all multiples of [`ALIGN`].
fn edge_sizes() -> Vec<u64> {
    let mut sizes = vec![ALIGN, 4 * KIB, 64 * KIB, MIB, 2 * MIB, 3 * MIB];
    for edge in [4, 8, 16, 32, 64, 128, 256] {
        let edge = edge * MIB;
        sizes.extend([edge - ALIGN, edge, edge + ALIGN]);
    }
    sizes.push(5 * MIB);
    sizes.push(40 * MIB);
    assert_eq!(DEDICATED_MIN, 32 * MIB, "the edges are DEDICATED_MIN's too");
    sizes
}

/// The size of the heap memory type `ty` is in.
fn heap_of(props: &vk::PhysicalDeviceMemoryProperties, ty: usize) -> u64 {
    props.memory_heaps[props.memory_types[ty].heap_index as usize].size
}

/// The first departure: a `CpuToGpu` request bigger than the heap of the type it is first placed
/// in, and bigger than the heap of the host-visible coherent type it falls back to. gpu-allocator
/// asks the driver for that fallback; the pool refuses it as too small without a call.
fn is_an_oversized_fallback(props: &vk::PhysicalDeviceMemoryProperties, req: &Req) -> bool {
    if req.location != Location::CpuToGpu {
        return false;
    }
    let first = heapr_vulkan::memory_type_for(props, req.location, req.type_bits);
    let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let fallback = (0..props.memory_type_count as usize).find(|&t| {
        req.type_bits & (1 << t) != 0 && props.memory_types[t].property_flags.contains(flags)
    });
    match (first, fallback) {
        (Some(first), Some(fallback)) => {
            req.size > heap_of(props, first as usize) && req.size > heap_of(props, fallback)
        }
        _ => false,
    }
}

/// The second departure: the pool placed a request in a new block capped at its type's heap,
/// where the block gpu-allocator's schedule gives is bigger than the heap, which the driver
/// refuses, so gpu-allocator did not place it (a `CpuToGpu` request went to its fallback, another
/// type, instead). `true` when the pool's `outcome` is that block, `sizing` being the pool's block
/// tunables.
fn is_a_block_capped_at_its_heap(
    props: &vk::PhysicalDeviceMemoryProperties,
    sizing: BlockSizing,
    req: &Req,
    outcome: &Outcome,
) -> bool {
    let schedule = sizing.sizes();
    let host = props.memory_types[outcome.memory_type]
        .property_flags
        .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
    let largest = if host {
        schedule.host_max
    } else {
        schedule.device_max
    };
    let heap = heap_of(props, outcome.memory_type);
    matches!(outcome.placed, Placed::NewBlock(block) if block == heap && block < largest)
        && req.size <= heap
}

/// What two sides' answers to one request amount to.
#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    /// Both refused it, or both placed it alike.
    Alike,
    /// The pool opened a block capped at its heap where gpu-allocator's block, bigger than the
    /// heap, was refused by the driver, so gpu-allocator refused the request (a `GpuOnly` one) or
    /// retried it in the first host-visible coherent type (a `CpuToGpu` one).
    CappedBlock,
    /// Anything else: a difference no departure explains.
    Differs,
}

/// Judge `ga`'s and `hp`'s answers to `req`, each `None` for a refusal, on a pool built with
/// `sizing`.
fn judge(
    props: &vk::PhysicalDeviceMemoryProperties,
    sizing: BlockSizing,
    req: &Req,
    ga: Option<Outcome>,
    hp: Option<Outcome>,
) -> Verdict {
    match (ga, hp) {
        (None, None) => Verdict::Alike,
        (Some(ga), Some(hp)) if ga == hp => Verdict::Alike,
        (None, Some(hp)) if is_a_block_capped_at_its_heap(props, sizing, req, &hp) => {
            Verdict::CappedBlock
        }
        (Some(ga), Some(hp))
            if req.location == Location::CpuToGpu
                && ga.memory_type != hp.memory_type
                && is_a_block_capped_at_its_heap(props, sizing, req, &hp) =>
        {
            Verdict::CappedBlock
        }
        _ => Verdict::Differs,
    }
}

/// Which request shapes a run exercised, so a script that never reached one fails the test
/// instead of passing it.
#[derive(Default)]
struct Seen {
    /// (location, how it was placed, as a class) pairs.
    classes: BTreeSet<(&'static str, &'static str)>,
    /// Sizes of the new shared blocks, in MiB.
    block_mib: BTreeSet<u64>,
    /// Requests no memory type took, which both refused.
    refused: usize,
    /// Frees that left a block fewer.
    blocks_destroyed: usize,
    /// `CpuToGpu` requests too big for both heaps they could take, refused by the pool alone.
    oversized_fallbacks: usize,
    /// Requests only the pool placed, in a block capped at its heap.
    capped_blocks: usize,
    /// Requests compared.
    compared: usize,
}

impl Seen {
    /// Fold in one script's observations. The counters count every script; the coverage (shapes,
    /// block sizes, destroyed blocks, refusals) counts only a script that ran to its end, so a
    /// script that stopped at a departure leaves no hole in it that a full one did not fill.
    fn absorb(&mut self, script: Seen, reached_the_end: bool) {
        self.oversized_fallbacks += script.oversized_fallbacks;
        self.capped_blocks += script.capped_blocks;
        self.compared += script.compared;
        if reached_the_end {
            self.refused += script.refused;
            self.blocks_destroyed += script.blocks_destroyed;
            self.classes.extend(script.classes);
            self.block_mib.extend(script.block_mib);
        }
    }
}

fn location_name(l: Location) -> &'static str {
    match l {
        Location::GpuOnly => "GpuOnly",
        Location::CpuToGpu => "CpuToGpu",
        Location::GpuToCpu => "GpuToCpu",
    }
}

/// Whether the device can reach either departure from gpu-allocator: some memory type's heap is
/// smaller than the largest block its schedule opens (the block is capped there), and, for
/// `CpuToGpu`, some host-visible coherent type's heap is smaller than a request.
fn heap_sizes_reach_a_departure(props: &vk::PhysicalDeviceMemoryProperties) -> bool {
    (0..props.memory_type_count as usize).any(|t| {
        let ty = props.memory_types[t];
        let heap = props.memory_heaps[ty.heap_index as usize].size;
        let host = ty
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        heap < if host {
            MAX_HOST_BLOCK
        } else {
            MAX_DEVICE_BLOCK
        }
    })
}

/// One script on a fresh pair of allocators: `OPS` operations, each applied to both sides and
/// compared. Panics naming the seed and discipline on the first difference. Returns whether the
/// script ran to its end, `false` when it stopped at a departure.
fn run_script(be: &VulkanBackend, seed: u64, discipline: Discipline, seen: &mut Seen) -> bool {
    let mut sides = Sides::new(be);
    let mut rng = SplitMix64::new(seed);
    let types = sides.props.memory_type_count;
    let all = (1u32 << types) - 1;
    let sizes = edge_sizes();
    // The one shared size of a uniform script: small enough to sub-allocate from the first block.
    let slot = [
        64 * KIB,
        MIB,
        3 * MIB / 2,
        2 * MIB,
        3 * MIB,
        4 * MIB,
        512 * KIB,
    ][rng.below(7) as usize];
    let slot = slot.next_multiple_of(ALIGN);
    let mut live: Vec<Live> = Vec::new();
    let mut live_bytes = 0u64;
    // Set when the two sides hold different blocks for a reason a departure explains.
    let mut diverged = false;
    let who = |op: usize| format!("seed {seed}, {discipline:?}, op {op}");

    for op in 0..OPS {
        // Mostly allocate while the set is small, so the schedule has blocks to grow through.
        let free_odds = if live.len() < 12 { 10 } else { 40 };
        let free = !live.is_empty() && (rng.below(100) < free_odds || live_bytes > LIVE_CAP);
        if free {
            let at = match discipline {
                Discipline::Lifo => live.len() - 1,
                Discipline::Uniform => rng.below(live.len() as u64) as usize,
            };
            let gone = live.swap_remove(at);
            live_bytes -= gone.req.size;
            let (blocks_before, _) = sides.totals();
            sides.ga.free(gone.ga).expect("gpu-allocator free");
            sides.pool.free(gone.hp);
            let (ga, hp) = sides.totals();
            assert_eq!(ga, hp, "{}: blocks and bytes after a free", who(op));
            if ga.0 < blocks_before.0 {
                seen.blocks_destroyed += 1;
            }
            continue;
        }

        let location = match rng.below(4) {
            0 | 1 => Location::GpuOnly,
            2 => Location::CpuToGpu,
            _ => Location::GpuToCpu,
        };
        let type_bits = if rng.below(2) == 0 {
            all
        } else {
            rng.below(u64::from(all) + 1) as u32
        };
        let mut req = Req {
            location,
            size: slot,
            type_bits,
            dedicated: None,
        };
        let dedicated_roll = rng.below(100);
        match discipline {
            Discipline::Lifo => {
                req.size = sizes[rng.below(sizes.len() as u64) as usize];
                if dedicated_roll < 10 {
                    let (buffer, reqs) = sides.buffer(req.size);
                    req = Req {
                        size: reqs.size,
                        type_bits: reqs.memory_type_bits & type_bits,
                        dedicated: Some(buffer),
                        ..req
                    };
                }
            }
            Discipline::Uniform => {
                // Everything but the one shared size is dedicated or past every block.
                if dedicated_roll < 8 {
                    let (buffer, reqs) = sides.buffer((5 + rng.below(30)) * MIB);
                    req = Req {
                        size: reqs.size,
                        type_bits: reqs.memory_type_bits & type_bits,
                        dedicated: Some(buffer),
                        ..req
                    };
                } else if dedicated_roll < 14 {
                    req.size = 256 * MIB + ALIGN;
                }
            }
        }
        if live_bytes + req.size > LIVE_CAP && !live.is_empty() {
            // Over the cap: free instead, and let the request go (a dedicated request's buffer
            // stays until the script ends).
            continue;
        }

        // The first departure: a fallback no heap holds is refused by the pool without a driver
        // call, where gpu-allocator would ask the driver, so it is not asked.
        if is_an_oversized_fallback(&sides.props, &req) {
            let refused = sides
                .hp_allocate(&req)
                .expect_err("an oversized fallback is refused");
            assert!(
                refused.contains("bigger than the memory heap"),
                "{}: {req:?}: refused as {refused}",
                who(op)
            );
            seen.oversized_fallbacks += 1;
            continue;
        }
        let hp = sides.hp_allocate(&req);
        let ga = sides.ga_allocate(&req);
        seen.compared += 1;
        let verdict = judge(
            &sides.props,
            sides.sizing,
            &req,
            ga.as_ref().ok().map(|(_, out)| *out),
            hp.as_ref().ok().map(|(_, out)| *out),
        );
        match (verdict, ga, hp) {
            (Verdict::Alike, Ok((ga_alloc, ga_out)), Ok((hp_alloc, hp_out))) => {
                debug_assert_eq!(ga_out, hp_out);
                let class = match hp_out.placed {
                    Placed::Dedicated => "dedicated",
                    Placed::NewBlock(size) if size == req.size => "own-size block",
                    Placed::NewBlock(size) => {
                        seen.block_mib.insert(size / MIB);
                        "new shared block"
                    }
                    Placed::InOpenBlock => "in an open block",
                };
                // A personal block is the one kind of its own-size block that is not dedicated.
                if hp_alloc.kind() == AllocationKind::Personal {
                    assert!(
                        !ga_alloc.is_dedicated(),
                        "{}: {req:?}: personal for the pool, dedicated for gpu-allocator",
                        who(op)
                    );
                }
                seen.classes.insert((location_name(location), class));
                live_bytes += req.size;
                live.push(Live {
                    req,
                    ga: ga_alloc,
                    hp: hp_alloc,
                });
            }
            (Verdict::Alike, ..) => seen.refused += 1,
            // The second departure. The two sides now hold different blocks (the pool's capped
            // one, and whatever gpu-allocator's retry opened, which a free may keep open in one
            // and not the other), so what was placed is given back and the script ends here,
            // with no further comparison of what each holds.
            (Verdict::CappedBlock, ga, hp) => {
                if let Ok((alloc, _)) = ga {
                    sides.ga.free(alloc).expect("gpu-allocator free");
                }
                if let Ok((alloc, _)) = hp {
                    sides.pool.free(alloc);
                }
                seen.capped_blocks += 1;
                diverged = true;
                break;
            }
            (Verdict::Differs, ga, hp) => panic!(
                "{}: {req:?}: gpu-allocator {:?}, the pool {:?}",
                who(op),
                ga.map(|(_, o)| o),
                hp.map(|(_, o)| o),
            ),
        }
        let (ga, hp) = sides.totals();
        assert_eq!(ga, hp, "{}: {req:?}: blocks and bytes after it", who(op));
    }
    for gone in live.drain(..) {
        sides.ga.free(gone.ga).expect("gpu-allocator free");
        sides.pool.free(gone.hp);
        if !diverged {
            let (ga, hp) = sides.totals();
            assert_eq!(
                ga, hp,
                "seed {seed}, {discipline:?}: blocks and bytes at the end"
            );
        }
    }
    !diverged
}

/// The same scripts through the pool and gpu-allocator: each request is placed alike, by memory
/// type and by how it is placed, and the two hold the same blocks throughout.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn the_pool_places_what_gpu_allocator_places() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let mut seen = Seen::default();
    let (mut scripts, mut finished) = (0usize, 0usize);
    for seed in SEEDS {
        for discipline in [Discipline::Lifo, Discipline::Uniform] {
            let mut script = Seen::default();
            let reached_the_end = run_script(&be, seed, discipline, &mut script);
            seen.absorb(script, reached_the_end);
            scripts += 1;
            finished += usize::from(reached_the_end);
        }
    }
    let props = unsafe {
        be.shared
            .instance
            .get_physical_device_memory_properties(be.shared.physical_device)
    };
    eprintln!(
        "{} of {} scripts ran to their end; compared {} requests ({} refused by both, \
         {} oversized fallbacks refused by the pool alone, \
         {} blocks capped at their heap) on {}; blocks opened of {:?} MiB; {} blocks \
         destroyed by a free; shapes {:?}; a heap smaller than a block: {}",
        finished,
        scripts,
        seen.compared,
        seen.refused,
        seen.oversized_fallbacks,
        seen.capped_blocks,
        be.shared.caps.name,
        seen.block_mib,
        seen.blocks_destroyed,
        seen.classes,
        heap_sizes_reach_a_departure(&props),
    );
    // A device that departs from gpu-allocator stops those scripts early, and what they saw is not
    // coverage; the rest must have run to their end and covered everything, so a device where
    // every script departs fails here, saying so, instead of on a missing shape.
    assert!(
        finished > 0,
        "no script ran to its end: all {scripts} stopped at a departure ({} capped blocks)",
        seen.capped_blocks
    );
    // The scripts that ran to their end reached every way a request can be placed, in the
    // locations that matter.
    for class in [
        "dedicated",
        "own-size block",
        "new shared block",
        "in an open block",
    ] {
        for location in ["GpuOnly", "CpuToGpu"] {
            assert!(
                seen.classes.contains(&(location, class)),
                "no {location} request was placed as {class}: {:?}",
                seen.classes
            );
        }
    }
    for mib in [4, 8, 16, 32, 64] {
        assert!(
            seen.block_mib.contains(&mib),
            "no shared block of {mib} MiB was opened: {:?}",
            seen.block_mib
        );
    }
    assert!(seen.blocks_destroyed > 0, "no free destroyed a block");
    assert!(seen.refused > 0, "no request found no memory type");
}

/// The two departures are recognised by what they are and by nothing wider: only a request bigger
/// than both heaps it could take is an oversized fallback, and only a block exactly its heap's
/// size, under the schedule's, is one capped there.
#[test]
fn only_the_two_departures_are_explained_away() {
    use vk::MemoryPropertyFlags as F;
    let host = F::HOST_VISIBLE | F::HOST_COHERENT;
    // A 256 MiB window (type 1, heap 1) and 128 MiB of host memory (type 2, heap 2), then a 3 MiB
    // heap of plain VRAM (type 0, heap 0).
    let mut props = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 3,
        memory_heap_count: 3,
        ..Default::default()
    };
    for (t, (flags, heap_mib)) in [
        (F::DEVICE_LOCAL, 3),
        (F::DEVICE_LOCAL | host, 256),
        (host, 128),
    ]
    .into_iter()
    .enumerate()
    {
        props.memory_types[t].property_flags = flags;
        props.memory_types[t].heap_index = t as u32;
        props.memory_heaps[t].size = heap_mib * MIB;
    }
    let req = |location, size_mib: u64| Req {
        location,
        size: size_mib * MIB,
        type_bits: 0b111,
        dedicated: None,
    };
    // Bigger than the window and the host heap: the first departure. Bigger than the window alone
    // falls back and fits, which both allocators do; other locations are not retried.
    assert!(is_an_oversized_fallback(
        &props,
        &req(Location::CpuToGpu, 300)
    ));
    assert!(!is_an_oversized_fallback(
        &props,
        &req(Location::CpuToGpu, 200)
    ));
    assert!(!is_an_oversized_fallback(
        &props,
        &req(Location::GpuOnly, 300)
    ));
    // The 3 MiB heap's first block is capped to it; the 256 MiB window's blocks are not capped
    // (a host-visible type tops out at 64 MiB), nor is a block under its heap.
    let placed = |memory_type, block| Outcome {
        memory_type,
        placed: Placed::NewBlock(block * MIB),
    };
    let small = req(Location::GpuOnly, 2);
    assert!(is_a_block_capped_at_its_heap(
        &props,
        BlockSizing::default(),
        &small,
        &placed(0, 3)
    ));
    assert!(!is_a_block_capped_at_its_heap(
        &props,
        BlockSizing::default(),
        &small,
        &placed(0, 4)
    ));
    assert!(!is_a_block_capped_at_its_heap(
        &props,
        BlockSizing::default(),
        &small,
        &placed(1, 64)
    ));
    assert!(!is_a_block_capped_at_its_heap(
        &props,
        BlockSizing::default(),
        &req(Location::GpuOnly, 4),
        &placed(0, 3)
    ));
    let in_open = Outcome {
        memory_type: 0,
        placed: Placed::InOpenBlock,
    };
    assert!(!is_a_block_capped_at_its_heap(
        &props,
        BlockSizing::default(),
        &small,
        &in_open
    ));
}

/// A `CpuToGpu` request the pool places in a BAR heap smaller than the schedule's first block, and
/// gpu-allocator, whose block there the driver refuses, retries in the first host-visible coherent
/// type, is the capped-block departure: a different memory type for the same request. The same
/// pair of answers for anything wider (another location, a block that is not the heap's whole, a
/// request the pool placed in an open block) is a real difference.
#[test]
fn a_cpu_to_gpu_request_gpu_allocator_retried_elsewhere_is_a_capped_block() {
    use vk::MemoryPropertyFlags as F;
    let host = F::HOST_VISIBLE | F::HOST_COHERENT;
    let mut props = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 3,
        memory_heap_count: 3,
        ..Default::default()
    };
    // Plain VRAM, system memory, and a 3 MiB BAR: `CpuToGpu` goes to type 2 first, then falls
    // back to type 1.
    for (t, (flags, heap_mib)) in [
        (F::DEVICE_LOCAL, 1024),
        (host, 128),
        (F::DEVICE_LOCAL | host, 3),
    ]
    .into_iter()
    .enumerate()
    {
        props.memory_types[t].property_flags = flags;
        props.memory_types[t].heap_index = t as u32;
        props.memory_heaps[t].size = heap_mib * MIB;
    }
    let req = |location| Req {
        location,
        size: 2 * MIB,
        type_bits: 0b111,
        dedicated: None,
    };
    let block = |memory_type, mib| Outcome {
        memory_type,
        placed: Placed::NewBlock(mib * MIB),
    };
    let cpu = req(Location::CpuToGpu);
    // The pool: the BAR, capped at its 3 MiB heap. gpu-allocator: system memory, a 4 MiB block.
    assert_eq!(
        judge(
            &props,
            BlockSizing::default(),
            &cpu,
            Some(block(1, 4)),
            Some(block(2, 3))
        ),
        Verdict::CappedBlock
    );
    // The same request on a device where the BAR is not too small for the first block is not.
    props.memory_heaps[2].size = 256 * MIB;
    assert_eq!(
        judge(
            &props,
            BlockSizing::default(),
            &cpu,
            Some(block(1, 4)),
            Some(block(2, 4))
        ),
        Verdict::Differs
    );
    props.memory_heaps[2].size = 3 * MIB;
    // Another location is not retried by gpu-allocator, so a different type there is a real one.
    let gpu_to_cpu = req(Location::GpuToCpu);
    assert_eq!(
        judge(
            &props,
            BlockSizing::default(),
            &gpu_to_cpu,
            Some(block(1, 4)),
            Some(block(2, 3))
        ),
        Verdict::Differs
    );
    // Placed in a block already open, the pool did not open a capped one.
    let in_open = Outcome {
        memory_type: 2,
        placed: Placed::InOpenBlock,
    };
    assert_eq!(
        judge(
            &props,
            BlockSizing::default(),
            &cpu,
            Some(block(1, 4)),
            Some(in_open)
        ),
        Verdict::Differs
    );
    // Both refused, or both placed alike, is not a departure either.
    assert_eq!(
        judge(&props, BlockSizing::default(), &cpu, None, None),
        Verdict::Alike
    );
    assert_eq!(
        judge(
            &props,
            BlockSizing::default(),
            &cpu,
            Some(block(2, 3)),
            Some(block(2, 3))
        ),
        Verdict::Alike
    );
    // A request only the pool placed, in a capped block, is the other shape of the departure.
    assert_eq!(
        judge(
            &props,
            BlockSizing::default(),
            &cpu,
            None,
            Some(block(2, 3))
        ),
        Verdict::CappedBlock
    );
    assert_eq!(
        judge(
            &props,
            BlockSizing::default(),
            &cpu,
            Some(block(1, 4)),
            None
        ),
        Verdict::Differs
    );
}
