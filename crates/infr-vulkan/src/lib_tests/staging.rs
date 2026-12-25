//! The staging ring and the command buffers the host reads from.

use super::*;

/// Every command buffer whose writes the host reads ends through `end_for_host`, so a host
/// read after its wait sees what the GPU wrote. No test can watch the missing dependency fail
/// on the AMD drivers here, so this holds the rule in the source: a raw `end_command_buffer`
/// call, in any spelling (`device.end_command_buffer(..)`,
/// `ash::Device::end_command_buffer(..)`, `(device.fp_v1_0().end_command_buffer)(..)`, a call
/// split after the method name), is allowed only in the functions listed, where the host reads
/// nothing back.
#[test]
fn submitted_command_buffers_end_with_the_host_read_dependency() {
    // Split so this file's own copy of it is not counted.
    const METHOD: &str = concat!("end_command", "_buffer");
    // Whether a source line calls the method: `.end_command_buffer(` or a path call
    // (`ash::Device::end_command_buffer(`) with any whitespace before the parenthesis, the raw
    // function pointer (`(device.fp_v1_0().end_command_buffer)(..)`), or the name ending a
    // line that continues with it.
    fn calls(line: &str) -> bool {
        let code = line.split("//").next().unwrap_or("");
        code.match_indices(METHOD).any(|(i, _)| {
            (code[..i].ends_with('.') || code[..i].ends_with("::"))
                && code[i + METHOD.len()..]
                    .trim_start()
                    .chars()
                    .next()
                    .is_none_or(|c| c == '(' || c == ')')
        })
    }
    let m = METHOD;
    assert!(calls(&format!(
        "        unsafe {{ ash::Device::{m}(device, cmd) }}"
    )));
    assert!(calls(&format!(
        "    unsafe {{ (device.fp_v1_0().{m})(cmd) }};"
    )));
    assert!(calls(&format!("            .{m} (cmd)")));
    assert!(calls(&format!("            .{m}")));
    assert!(!calls(&format!("        // device.{m}(cmd)")));
    assert!(!calls(&format!(
        "        be(format!(\"staging ring {m}: {{e}}\"))"
    )));
    // (file under `src/`, enclosing function, why a raw end is right there)
    let allowed: &[(&str, &str, &str)] = &[
        ("staging.rs", "end_for_host", "the helper itself"),
        (
            "staging.rs",
            "upload_staged_ring",
            "host-to-device weight copies; the host reads nothing back",
        ),
        (
            "tp_sem.rs",
            "tp_record_copies",
            "device-to-device copies between peers, never read by the host",
        ),
    ];
    fn sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).expect("read src") {
            let p = e.expect("dir entry").path();
            if p.is_dir() {
                sources(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    // The name of the nearest `fn` declared on or above `lines[at]`.
    fn enclosing_fn(lines: &[&str], at: usize) -> String {
        lines[..=at]
            .iter()
            .rev()
            .find_map(|l| {
                let rest = l.split("fn ").nth(1)?;
                let code = l.split("//").next().unwrap_or("");
                code.contains("fn ").then(|| {
                    rest.chars()
                        .take_while(|c| c.is_alphanumeric() || *c == '_')
                        .collect::<String>()
                })
            })
            .unwrap_or_default()
    }
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&src, &mut files);
    assert!(files.len() > 10, "found the crate's sources under {src:?}");
    let mut found = Vec::new();
    for f in &files {
        let text = std::fs::read_to_string(f).expect("read source");
        let lines: Vec<&str> = text.lines().collect();
        let rel = f
            .strip_prefix(&src)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        for (i, l) in lines.iter().enumerate() {
            if calls(l) {
                found.push((rel.clone(), enclosing_fn(&lines, i)));
            }
        }
    }
    for (file, func) in &found {
        assert!(
            allowed.iter().any(|(f, n, _)| f == file && n == func),
            "{file}: `{func}` ends a command buffer without end_for_host; end one whose \
             writes the host reads with end_for_host, or list the site here with its reason"
        );
    }
    for (file, func, _) in allowed {
        assert_eq!(
            found.iter().filter(|(f, n)| f == file && n == func).count(),
            1,
            "{file}: `{func}` should hold exactly one raw end"
        );
    }
}

/// A recorder opened inside a weight-load scope waits for the staging ring's copies still in
/// flight, so nothing it records can run before a weight it reads has landed.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_recorder_in_a_load_scope_waits_for_staged_uploads() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let bytes: Vec<u8> = (0..RING_SLOT_BYTES + 4096)
        .map(|i| (i % 251) as u8)
        .collect();
    let dst = be_.alloc(bytes.len(), BufferUsage::Activations).unwrap();
    assert!(
        as_vk_buf(dst.as_ref()).unwrap().mapped_ptr().is_none(),
        "an Activations buffer is filled by a copy, not through a mapping"
    );
    let scope = be_.weight_progress_scope(None);
    be_.upload(dst.as_ref(), &bytes).unwrap();
    assert!(
        be_.shared.staging_ring_busy(),
        "the upload went through the staging ring and was not waited for"
    );
    let rec = be_.recorder().unwrap();
    assert!(
        !be_.shared.staging_ring_busy(),
        "opening a recorder waits for the ring's copies"
    );
    rec.discard().unwrap();
    drop(scope);
    let mut back = vec![0u8; bytes.len()];
    be_.download(dst.as_ref(), &mut back).unwrap();
    assert!(back == bytes, "the staged upload landed");
}

/// `memory.staging_ring = auto` puts the weight-load ring in system memory only where the
/// driver lowers the small BAR heap's budget and the device has a type for it; `bar` and
/// `system` pin it whatever the device says.
#[test]
fn the_staging_ring_setting_resolves_to_a_placement() {
    use RingPlacement::{Bar as InBar, System as InSystem};
    use tuning::StagingRing::{Auto, Bar, System};
    // (setting, lowers_budget, has_system_type, placement)
    for (setting, doubled, has_type, want) in [
        (Auto, true, true, InSystem),
        (Auto, false, true, InBar),
        // No system type: auto keeps the ring that loads today.
        (Auto, true, false, InBar),
        (Auto, false, false, InBar),
        (Bar, true, true, InBar),
        (Bar, false, false, InBar),
        (System, false, true, InSystem),
        // Asked for: the load fails naming the setting, rather than a quiet BAR ring.
        (System, false, false, InSystem),
    ] {
        assert_eq!(
            resolve_ring_placement(setting, doubled, has_type),
            want,
            "{setting:?} doubled={doubled} has_type={has_type}"
        );
    }
}

/// The weight-load ring prices 0 in system memory, at either price, and what its geometry
/// takes of the BAR otherwise.
#[test]
fn a_system_ring_prices_nothing_and_a_bar_ring_its_geometry() {
    const MIB: u64 = 1 << 20;
    let cap = 246 * MIB;
    let bar = weight_ring_counted_bytes(RingPlacement::Bar, cap, false);
    assert_eq!(
        bar,
        staging_ring_vram_bytes_from(cap, RING_SLOTS as u64, RING_SLOT_BYTES as u64)
    );
    assert_eq!(bar, 4 * 32 * MIB);
    assert_eq!(
        weight_ring_counted_bytes(RingPlacement::System, cap, false),
        0
    );
    assert_eq!(
        weight_ring_counted_bytes(RingPlacement::System, u64::MAX, false),
        0
    );
    for doubled in [false, true] {
        assert_eq!(
            staging_ring_price_from(
                weight_ring_counted_bytes(RingPlacement::System, cap, false),
                doubled
            ),
            0
        );
    }
    // On unified memory the guard counts every heap, so a pinned system ring costs its whole
    // size there, as a BAR ring does.
    assert_eq!(
        weight_ring_counted_bytes(RingPlacement::System, u64::MAX, true),
        bar
    );
    assert_eq!(
        weight_ring_counted_bytes(RingPlacement::Bar, u64::MAX, true),
        bar
    );
    assert_eq!(staging_ring_price_from(bar, true), 2 * bar);
    assert_eq!(staging_ring_price_from(bar, false), bar);
}

/// The system ring type skips device-local types and heaps and prefers the uncached one.
#[test]
fn the_system_ring_type_is_host_memory_preferring_uncached() {
    use vk::MemoryPropertyFlags as F;
    let host = F::HOST_VISIBLE | F::HOST_COHERENT;
    let mut mp = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 2,
        ..Default::default()
    };
    mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    let types = [
        (F::DEVICE_LOCAL | host, 0),
        (host | F::HOST_CACHED, 1),
        (host, 1),
    ];
    mp.memory_type_count = types.len() as u32;
    for (i, (flags, heap)) in types.iter().enumerate() {
        mp.memory_types[i].property_flags = *flags;
        mp.memory_types[i].heap_index = *heap;
    }
    assert_eq!(system_ring_type(&mp, !0), Some(2));
    assert_eq!(system_ring_type(&mp, 0b011), Some(1));
    assert_eq!(system_ring_type(&mp, 0b001), None);

    // The AMD-only coherent and uncached types need `deviceCoherentMemory`, which the backend
    // does not enable, and a type that is not DEVICE_LOCAL but sits in a device-local heap is
    // not system memory: none of them is taken, in either preference pass.
    let mut mp = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 2,
        ..Default::default()
    };
    mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    let types = [
        (host, 0),
        (host | F::DEVICE_COHERENT_AMD, 1),
        (host | F::DEVICE_UNCACHED_AMD, 1),
        (host | F::HOST_CACHED | F::DEVICE_COHERENT_AMD, 1),
    ];
    mp.memory_type_count = types.len() as u32;
    for (i, (flags, heap)) in types.iter().enumerate() {
        mp.memory_types[i].property_flags = *flags;
        mp.memory_types[i].heap_index = *heap;
    }
    assert_eq!(system_ring_type(&mp, !0), None);
    mp.memory_types[3].property_flags = host | F::HOST_CACHED;
    assert_eq!(system_ring_type(&mp, !0), Some(3));
}

/// `memory.staging_ring = auto` keys on what the driver does to a small separate staging
/// heap's budget, read raw, and not on the ceilings the guard holds its readings at. The
/// MX550-like layout (a 246 MiB BAR heap beside the card's 2 GiB, its budget below its size)
/// resolves to system memory; the WDDM-ceiling-only case (a budget that is the heap's whole
/// size, which the 85% cap alone puts below it) and a ReBAR staging type in the card's own
/// heap resolve to the BAR.
#[test]
fn auto_moves_the_ring_only_where_the_driver_lowers_the_small_bar_budget() {
    use tuning::StagingRing::Auto;
    const MIB: u64 = 1 << 20;
    use vk::MemoryPropertyFlags as F;
    let bar = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
    let host = F::HOST_VISIBLE | F::HOST_COHERENT;
    // Heaps: 0 the card's, 1 system, 2 the BAR window; the staging type is in `staging_heap`.
    let layout = |staging_heap: u32| {
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 2,
            memory_heap_count: 3,
            ..Default::default()
        };
        mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        mp.memory_heaps[0].size = 2048 * MIB;
        mp.memory_heaps[1].size = 16 << 30;
        mp.memory_heaps[2].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        mp.memory_heaps[2].size = 246 * MIB;
        mp.memory_types[0] = vk::MemoryType {
            property_flags: bar,
            heap_index: staging_heap,
        };
        mp.memory_types[1] = vk::MemoryType {
            property_flags: host,
            heap_index: 1,
        };
        mp
    };
    let plan_of = |mp: &vk::PhysicalDeviceMemoryProperties| {
        MemoryPlan::resolve(
            mp,
            false,
            0b11,
            0b11,
            UploadSetting::Auto,
            PlacementSetting::Auto,
        )
    };
    let resolved = |plan: &MemoryPlan, reading: &[(u64, u64)], ceiling: Option<u64>| {
        let price_doubles = staging_heap_budget_below_size_from(plan, reading, |_| ceiling);
        resolve_ring_placement(
            Auto,
            price_doubles && staging_heap_lowers_budget_from(plan, reading),
            true,
        )
    };
    // Readings by heap: the card's, system, the BAR window's `(budget, usage)`.
    let idle = |bar_budget: u64| [(2000 * MIB, 0), (8 << 30, 0), (bar_budget, 0)];

    let mx550 = plan_of(&layout(2));
    assert_eq!(
        resolved(&mx550, &idle(246 * MIB - 12 * MIB), None),
        RingPlacement::System,
        "the MX550's driver lowers the BAR heap's budget"
    );
    // The WDDM cap binds every device-local heap below its size: the price doubles (the
    // existing rule), the driver's own budget is the whole heap, and the ring stays put.
    let wddm = 246 * MIB * 85 / 100;
    assert!(staging_heap_budget_below_size_from(
        &mx550,
        &idle(246 * MIB),
        |_| Some(wddm)
    ));
    assert_eq!(
        resolved(&mx550, &idle(246 * MIB), Some(wddm)),
        RingPlacement::Bar,
        "a ceiling alone does not move the ring"
    );
    // ReBAR: the staging type is in the card's own main VRAM heap, whose budget desktop usage
    // always puts below its size (under a ceiling or not): never a separate small BAR window,
    // so neither double-charged nor moved to system RAM.
    let rebar = plan_of(&layout(0));
    assert!(!staging_heap_budget_below_size_from(
        &rebar,
        &idle(246 * MIB),
        |_| Some(wddm)
    ));
    assert_eq!(
        resolved(&rebar, &idle(246 * MIB), Some(wddm)),
        RingPlacement::Bar
    );
    let mut low = idle(246 * MIB);
    low[0].0 = 1900 * MIB;
    assert!(!staging_heap_budget_below_size_from(&rebar, &low, |_| None));
    assert_eq!(resolved(&rebar, &low, None), RingPlacement::Bar);
    // No reading (no VK_EXT_memory_budget): nothing says the driver lowers it.
    assert_eq!(resolved(&mx550, &[], None), RingPlacement::Bar);
}

/// `staging_vram_cap_from` and `staging_vram_bytes_from` across UMA, ReBAR discrete,
/// non-ReBAR discrete (246 MiB BAR), and discrete devices without a host-visible device-local
/// memory type.
#[test]
fn staging_vram_cap_and_bytes_match_device_heaps() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let dev = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let bar = dev | host;

    // UMA counts every heap, so any staging allocation is charged against VRAM.
    let uma_cap = staging_vram_cap_from(true, &[(host, 16 * GIB)]);
    assert_eq!(uma_cap, u64::MAX);
    assert_eq!(staging_vram_bytes_from(uma_cap, 256 * MIB), 256 * MIB);
    assert_eq!(staging_vram_bytes_from(uma_cap, 2 * GIB), 2 * GIB);

    // ReBAR discrete card (e.g. 24 GiB BAR): large rings fit the BAR and count against VRAM.
    let rebar_types = [(dev, 24 * GIB), (host, 32 * GIB), (bar, 24 * GIB)];
    let rebar_cap = staging_vram_cap_from(false, &rebar_types);
    assert_eq!(rebar_cap, 24 * GIB);
    assert_eq!(staging_vram_bytes_from(rebar_cap, 256 * MIB), 256 * MIB);
    assert_eq!(staging_vram_bytes_from(rebar_cap, 2 * GIB), 2 * GIB);

    // Non-ReBAR discrete card (MX550: 246 MiB BAR): 128 MiB fits, 256 MiB spills to host RAM.
    let non_rebar_types = [
        (dev, 2 * GIB),
        (host, 16 * GIB),
        (bar, 246 * MIB),
        // A second BAR type later in the table must not override the first match.
        (bar | vk::MemoryPropertyFlags::HOST_CACHED, 16 * GIB),
    ];
    let bar_cap = staging_vram_cap_from(false, &non_rebar_types);
    assert_eq!(bar_cap, 246 * MIB);
    assert_eq!(staging_vram_bytes_from(bar_cap, 128 * MIB), 128 * MIB);
    assert_eq!(staging_vram_bytes_from(bar_cap, 246 * MIB), 246 * MIB);
    assert_eq!(staging_vram_bytes_from(bar_cap, 246 * MIB + 1), 0);
    assert_eq!(staging_vram_bytes_from(bar_cap, 256 * MIB), 0);

    // Discrete card with no DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT type: cap is 0.
    let no_bar_types = [
        (dev, 8 * GIB),
        (host, 32 * GIB),
        // DEVICE_LOCAL | HOST_VISIBLE without HOST_COHERENT does not match CpuToGpu.
        (dev | vk::MemoryPropertyFlags::HOST_VISIBLE, 256 * MIB),
    ];
    let no_bar_cap = staging_vram_cap_from(false, &no_bar_types);
    assert_eq!(no_bar_cap, 0);
    assert_eq!(staging_vram_bytes_from(no_bar_cap, 128 * MIB), 0);
    assert_eq!(staging_vram_bytes_from(no_bar_cap, 0), 0);

    // Per-slot weight-upload staging ring (`RING_SLOTS` × `RING_SLOT_BYTES` = 4 × 32 MiB):
    // sub-128 MiB BARs hold as many whole 32 MiB slots as fit.
    let (slots, slot) = (RING_SLOTS as u64, RING_SLOT_BYTES as u64);
    assert_eq!(
        staging_ring_vram_bytes_from(uma_cap, slots, slot),
        slots * slot
    );
    assert_eq!(
        staging_ring_vram_bytes_from(bar_cap, slots, slot),
        slots * slot
    );
    assert_eq!(
        staging_ring_vram_bytes_from(64 * MIB, slots, slot),
        64 * MIB
    );
    assert_eq!(
        staging_ring_vram_bytes_from(95 * MIB, slots, slot),
        64 * MIB
    );
    assert_eq!(staging_ring_vram_bytes_from(16 * MIB, slots, slot), 0);
    assert_eq!(staging_ring_vram_bytes_from(no_bar_cap, slots, slot), 0);

    // A BAR smaller than the ring's slot (the MX550's 246 MiB BAR against a 256 MiB pager
    // ring, here a 16 MiB heap against 32 MiB slots): the pool refuses the slot for the BAR
    // and places it in host RAM, so none of it is counted; a slot that fits is counted whole.
    assert_eq!(staging_vram_bytes_from(16 * MIB, 32 * MIB), 0);
    assert_eq!(staging_vram_bytes_from(48 * MIB, 32 * MIB), 32 * MIB);
    assert_eq!(staging_vram_bytes_from(32 * MIB, 32 * MIB), 32 * MIB);
}

/// The upload ring is priced at what the guard charges for it: its own bytes where the driver
/// reports the staging heap's budget as the whole heap, twice them where it reports the budget
/// below the heap's size and lowers it by what is allocated there (measured on the MX550,
/// driver 620.85.02).
#[test]
fn the_upload_ring_is_priced_at_what_the_guard_charges_for_it() {
    let counted =
        staging_ring_vram_bytes_from(256 << 20, RING_SLOTS as u64, RING_SLOT_BYTES as u64);
    assert_eq!(counted, 4 * 32 * (1 << 20));
    assert_eq!(
        staging_ring_price_from(counted, false),
        counted,
        "a budget at the heap's size charges the ring its bytes"
    );
    assert_eq!(
        staging_ring_price_from(counted, true),
        2 * counted,
        "a budget below the heap's size, lowered by what is allocated, charges twice"
    );
    assert_eq!(
        staging_ring_price_from(0, true),
        0,
        "no counted ring costs nothing"
    );
    assert_eq!(
        staging_ring_price_from(u64::MAX, true),
        u64::MAX,
        "saturates, never wraps"
    );
}

/// The price follows the budget the guard reads — `min(heapBudget, ceiling)` — and not the
/// driver's raw `heapBudget`: a heap whose reported budget is its whole size still prices a
/// ring at twice its bytes where the ceiling binds below the size (the Windows WDDM cap), and
/// at its bytes once where nothing is clamped. Each arm is a synthetic (memory properties,
/// reading) pair.
#[test]
fn the_staging_ring_price_follows_the_budget_the_guard_reads() {
    const MIB: u64 = 1 << 20;
    use vk::MemoryPropertyFlags as F;
    let bar = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
    let heap = 246 * MIB;
    let mut mp = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 2,
        memory_heap_count: 3,
        ..Default::default()
    };
    // Heap 0: separate small BAR window; heap 1: system RAM; heap 2: main device VRAM.
    mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    mp.memory_heaps[0].size = heap;
    mp.memory_heaps[1].size = 16 << 30;
    mp.memory_heaps[2].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    mp.memory_heaps[2].size = 2048 * MIB;
    mp.memory_types[0] = vk::MemoryType {
        property_flags: bar,
        heap_index: 0,
    };
    mp.memory_types[1] = vk::MemoryType {
        property_flags: F::HOST_VISIBLE | F::HOST_COHERENT,
        heap_index: 1,
    };
    let counted = 128 * MIB;
    let plan_of = |mp: &vk::PhysicalDeviceMemoryProperties| {
        MemoryPlan::resolve(
            mp,
            false,
            0b11,
            0b11,
            UploadSetting::Auto,
            PlacementSetting::Auto,
        )
    };
    let price =
        |mp: &vk::PhysicalDeviceMemoryProperties, reading: &[(u64, u64)], ceiling: Option<u64>| {
            staging_ring_price_from(
                counted,
                staging_heap_budget_below_size_from(&plan_of(mp), reading, |_| ceiling),
            )
        };
    // The budget is the whole heap and the guard holds no ceiling: the ring costs its bytes.
    assert_eq!(price(&mp, &[(heap, 0)], None), counted);
    // The budget is below the heap's size: the driver lowers it by what is allocated there.
    assert_eq!(price(&mp, &[(heap - 64 * MIB, 0)], None), 2 * counted);
    // The ceiling binds below the heap's size (the WDDM cap): the budget the guard reads is
    // the ceiling, so the ring is priced at twice its bytes — the conservative direction.
    let wddm = heap * 85 / 100;
    assert_eq!(heap_budget(heap, Some(wddm)), wddm);
    assert_eq!(
        heap_free(heap, 0, heap, Some(wddm)),
        wddm,
        "the ceiling, not the heap, is the guard's budget here"
    );
    assert_eq!(price(&mp, &[(heap, 0)], Some(wddm)), 2 * counted);
    // A reading with no figure for the heap (a device without VK_EXT_memory_budget) says
    // nothing about the budget, and a budget above the heap's size is not below it.
    assert_eq!(price(&mp, &[], None), counted);
    assert_eq!(price(&mp, &[(heap + MIB, 0)], None), counted);
    // ReBAR: when the staging type lives in the main VRAM heap (`size >= largest_local`),
    // desktop VRAM usage puts `heapBudget < heap.size` without double-charging the ring.
    mp.memory_types[0].heap_index = 2;
    assert!(
        !staging_heap_budget_below_size_from(
            &plan_of(&mp),
            &[(heap, 0), (16 << 30, 0), (1900 * MIB, 0)],
            |_| None
        ),
        "ReBAR main VRAM heap is not double-charged when heapBudget < heap.size"
    );
    // No DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT type: no counted staging heap at all.
    mp.memory_types[0].heap_index = 0;
    mp.memory_types[0].property_flags = F::DEVICE_LOCAL;
    assert!(
        !staging_heap_budget_below_size_from(&plan_of(&mp), &[(MIB, 0)], |_| None),
        "a device with no counted staging heap has no budget to read"
    );
}

/// The inline and the chunked copy into a mapping write every byte of the source, and no more.
#[test]
fn a_mapped_copy_writes_the_source_and_nothing_past_it() {
    let src: Vec<u8> = (0..=250).collect();
    for (par_min, chunk) in [(usize::MAX, 8), (0, 8), (0, 251), (0, 1000)] {
        let mut dst = vec![0xAA; src.len() + 4];
        // SAFETY: `dst` is longer than `src`, and this test holds it alone.
        unsafe { copy_to_mapped(&src, dst.as_mut_ptr(), par_min, chunk) };
        assert_eq!(dst[..src.len()], src[..], "{par_min}/{chunk}");
        assert_eq!(dst[src.len()..], [0xAA; 4], "{par_min}/{chunk}");
    }
}

/// 40 iterations of 40 MiB `Activations` staged upload + download with distinct payloads must
/// produce 0/40 corruptions, `Staging` must not sit in a small BAR window, and 40 MiB `Weights`
/// round-trips must be bit-identical under both `memory.upload = direct` and `staged`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn staged_40_mib_upload_round_trip_is_bit_identical() {
    const MIB: usize = 1 << 20;
    const SIZE: usize = 40 * MIB;
    const ITERS: usize = 40;

    let fill_payload = |buf: &mut [u8], iter: usize| {
        // 4-byte pattern combining iteration index and word offset so any shifted 64 KiB / 2 MiB
        // block is caught immediately.
        let base = (iter as u32).wrapping_mul(0x9E37_79B9);
        for (i, chunk) in buf.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = base ^ (i as u32).wrapping_mul(0x85EB_CA6B);
            *chunk = v.to_le_bytes();
        }
    };

    let Some(be) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(crate::test_config())))
    else {
        return;
    };

    // Verify Staging is never placed in a small BAR window when system RAM staging exists.
    let plan = &be.shared.memory_plan;
    if plan.system_staging_type().is_some() {
        let stg_heap = plan
            .placement(BufferClass::Staging)
            .heap_index
            .expect("staging heap") as usize;
        assert!(
            !plan.heaps()[stg_heap].is_small_bar_window,
            "Staging must not sit in a small BAR window (heap {stg_heap})"
        );
    }

    let mut src = vec![0u8; SIZE];
    let mut dst_host = vec![0u8; SIZE];
    let dev_buf = be.alloc_uninit(SIZE, BufferUsage::Activations).unwrap();

    for iter in 0..ITERS {
        fill_payload(&mut src, iter);
        be.upload(dev_buf.as_ref(), &src).unwrap();
        be.download(dev_buf.as_ref(), &mut dst_host).unwrap();
        assert_eq!(
            dst_host, src,
            "Activations 40 MiB staged round-trip mismatch at iteration {iter}/{ITERS}"
        );
    }
    drop(dev_buf);
    drop(be);

    // 40 MiB Weights round-trip under both `direct` and `staged`.
    for mode in ["direct", "staged"] {
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.tune.pin("memory.upload", mode);
        let be = VulkanBackend::new_with(Arc::new(cfg)).expect("backend");
        let w = be.alloc_uninit(SIZE, BufferUsage::Weights).unwrap();
        fill_payload(&mut src, if mode == "direct" { 100 } else { 200 });
        {
            let _scope = be.weight_progress(Some(SIZE as u64));
            be.upload(w.as_ref(), &src).unwrap();
        }
        be.download(w.as_ref(), &mut dst_host).unwrap();
        assert_eq!(
            dst_host, src,
            "Weights 40 MiB round-trip mismatch under memory.upload={mode}"
        );
    }

    // 40 MiB Weights and Activations round-trip under both `system` and `device_local` placement.
    for placement in ["system", "device_local"] {
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.tune.pin("memory.placement", placement);
        let be = VulkanBackend::new_with(Arc::new(cfg)).expect("backend");
        let plan = &be.shared.memory_plan;
        if placement == "system" && plan.unified_memory() && plan.system_staging_type().is_some() {
            assert_eq!(plan.placement_mode(), PlacementMode::System);
        } else {
            assert_eq!(plan.placement_mode(), PlacementMode::DeviceLocal);
        }

        let act = be.alloc_uninit(SIZE, BufferUsage::Activations).unwrap();
        fill_payload(&mut src, if placement == "system" { 300 } else { 400 });
        be.upload(act.as_ref(), &src).unwrap();
        be.download(act.as_ref(), &mut dst_host).unwrap();
        assert_eq!(
            dst_host, src,
            "Activations 40 MiB round-trip mismatch under memory.placement={placement}"
        );
        drop(act);

        let w = be.alloc_uninit(SIZE, BufferUsage::Weights).unwrap();
        fill_payload(&mut src, if placement == "system" { 500 } else { 600 });
        {
            let _scope = be.weight_progress(Some(SIZE as u64));
            be.upload(w.as_ref(), &src).unwrap();
        }
        be.download(w.as_ref(), &mut dst_host).unwrap();
        assert_eq!(
            dst_host, src,
            "Weights 40 MiB round-trip mismatch under memory.placement={placement}"
        );
    }
}
