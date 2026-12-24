//! Where can a GPU read its weights from, and what does each place cost to fill?
//!
//! One set of bytes is placed in every memory placement a weight could live in. Each arm is named
//! `placement/upload`, after the two choices it makes: the placement (`device_local`, or
//! `system` memory the kernels read in place) and, for a device-local placement, how the bytes
//! get there.
//!
//! - `device_local/staged_today`: a `BufferUsage::Weights` buffer filled the way a model load
//!   fills it today, block by block through the staging ring (`upload_staged_ring`), whose slots
//!   go where the pool places a `Location::CpuToGpu` request.
//! - `device_local/staged`: the same, with the ring's slots in host-visible system memory that is
//!   not device-local (write-combined where the device offers it).
//! - `device_local/direct`: a device-local, host-visible type the CPU writes straight into. With
//!   Resizable BAR this is the whole of VRAM; without it (and on an integrated GPU) it is a small
//!   window, so the arm is capped by its heap (and left out below [`MIN_ARM`]). Nothing here
//!   allocates past a heap's size, which Vulkan does not allow.
//! - `system/uncached`, `system/cached`: host-visible system memory, not device-local, without
//!   and with `HOST_CACHED`, written by the CPU and read by the GPU in place.
//! - `system/import_anon_t<type>`, `system/import_file`: host memory imported with
//!   `VK_EXT_external_memory_host`, an anonymous allocation (one arm per importable type) and a
//!   file mapping (the zero-copy path a GGUF mapping would take): read-only where the driver
//!   imports it and a trial read on a throwaway backend completes, since a driver can accept the
//!   import and lose the device at the next submit (ANV does), else copy-on-write.
//!
//! Each arm reports its memory type, flags and heap, the CPU's fill time, the GPU's read
//! bandwidth through a checksum kernel (`bw_check.comp`), and the decode GEMV's time on real
//! shapes, rotated through the whole buffer so the reads come from memory, not a cache. Every
//! read is checked: each checksum against the host's, and each arm's GEMV output against the
//! `device_local/staged_today` arm's on the same bytes, bit for bit. A last check repeats the
//! one-shot `Backend::upload` round trip of docs/backlog/igpu-staged-upload-corrupt.md.
//!
//! The rounds interleave the arms, so drift lands on all of them. An arm's fill figure is the
//! median of all its fills: its creation and each timed round's refill; an import arm is filled
//! once, at its creation. `INFR_UMA_PROBE_MIB` sets the size (512 MiB on an integrated GPU when
//! unset; on a discrete one 1024, or a quarter of the device-local memory free when that is less),
//! `INFR_UMA_PROBE_ROUNDS` the timed rounds (5), `INFR_UMA_PROBE_DIR` the directory the file arm's
//! file is written to (a new directory under `~/.cache` when unset). Run on the device `INFR_DEV`
//! names:
//!
//!   INFR_DEV=Vulkan1 cargo test -p infr-vulkan --release --lib uma_probe -- --ignored --nocapture

/// The AMD-only property bits: allocating such a type needs the `deviceCoherentMemory`
/// feature, which the backend does not enable, so neither memory probe may land on one.
pub const AMD_BITS: ash::vk::MemoryPropertyFlags = ash::vk::MemoryPropertyFlags::from_raw(
    ash::vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD.as_raw()
        | ash::vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD.as_raw(),
);

/// The largest buffer `sh`'s device creates (`maxBufferSize`), for the sizes the memory probes
/// take from the environment; `u64::MAX` where the device reports no such limit, being below
/// Vulkan 1.3 and without `VK_KHR_maintenance4`.
pub fn max_buffer_size(sh: &crate::VulkanShared) -> u64 {
    // SAFETY: the physical device was enumerated from this live instance.
    let api = unsafe {
        sh.instance
            .get_physical_device_properties(sh.physical_device)
    }
    .api_version;
    // SAFETY: as above.
    let exts = unsafe {
        sh.instance
            .enumerate_device_extension_properties(sh.physical_device)
    }
    .expect("enumerate device extensions");
    let has_ext = exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::maintenance4::NAME));
    if !crate::caps::feature_exposed(api, ash::vk::API_VERSION_1_3, has_ext) {
        return u64::MAX;
    }
    let mut limits = ash::vk::PhysicalDeviceMaintenance4Properties::default();
    let mut p2 = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut limits);
    // SAFETY: the physical device was enumerated from this live instance and exposes the
    // chained struct (checked above), and `p2` with it outlives the call.
    unsafe {
        sh.instance
            .get_physical_device_properties2(sh.physical_device, &mut p2)
    };
    limits.max_buffer_size
}

// `lib.rs` declares this file under `#[cfg(test)]`, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its output, and its submodules', as test output.
// The `tests` module gives the tests their `uma_probe::tests::…` paths.
#[cfg(test)]
mod tests {
    mod arms;
    mod import;

    use crate::recorder::Recorder;
    use crate::uma_probe::AMD_BITS;
    use crate::{
        be as err, VkBuffer, VulkanBackend, VulkanShared, BUFFER_USAGE, RING_SLOTS, RING_SLOT_BYTES,
    };
    use arms::{content, weights_flags, Arm, Store};
    use ash::vk;
    use heapr_vulkan::{memory_type_for, Location};
    use import::{import_alignment, read_only_import_reads, AlignedBytes, ImportHandle};
    use infr_core::backend::{Backend, Buffer, BufferUsage};
    use infr_core::error::Result;
    use infr_core::DType;
    use std::fmt::Write as _;
    use std::io::Write as _;
    use std::sync::Arc;
    use std::time::Instant;

    const MIB: usize = 1 << 20;
    /// The smallest arm: at least the largest GEMV slice of [`SHAPES`], so every arm has a slice
    /// to rotate through, and past the end of the last one-shot round trip's window
    /// ([`ROUND_TRIPS`] windows of [`ROUND_TRIP`] bytes, a MiB apart), so every window of the
    /// source exists. The test asserts both before any GPU work.
    const MIN_ARM: usize = 64 * MIB;
    /// The one-shot `Backend::upload` round trip's buffer size
    /// (docs/backlog/igpu-staged-upload-corrupt.md's reproduction).
    const ROUND_TRIP: usize = 40 * MIB;
    /// How many round trips run, each on a window of the source a MiB further in.
    const ROUND_TRIPS: usize = 20;
    /// The decode GEMV shapes: (label, in_f, out_f, dtype), Qwen3-8B's attention projection and
    /// its FFN up and down.
    const SHAPES: [(&str, usize, usize, DType); 3] = [
        ("4096x4096 q4k", 4096, 4096, DType::Q4K),
        ("up 4096->12288 q4k", 4096, 12288, DType::Q4K),
        ("down 12288->4096 q6k", 12288, 4096, DType::Q6K),
    ];
    /// Workgroup counts the checksum read tries on the first arm; the fastest is used for every
    /// arm.
    const SCAN_GROUPS: [usize; 4] = [64, 256, 1024, 4096];

    /// `value`, the variable `key` as read, as a number above 0; `None` when it is unset. The
    /// caller reads it with the name spelled out, so the config layer's env-read guard sees it.
    fn positive_count(
        key: &str,
        value: std::result::Result<String, std::env::VarError>,
    ) -> Option<usize> {
        value.ok().map(|s| {
            s.parse::<usize>()
                .ok()
                .filter(|&v| v > 0)
                .unwrap_or_else(|| panic!("{key}: expected a number above 0 (got {s:?})"))
        })
    }

    // ── memory types ──────────────────────────────────────────────────────────────────────────

    fn describe(mp: &vk::PhysicalDeviceMemoryProperties, ty: u32) -> String {
        let t = mp.memory_types[ty as usize];
        let h = mp.memory_heaps[t.heap_index as usize];
        format!(
            "type {ty} {:?} heap {} ({:.2} GiB {:?})",
            t.property_flags,
            t.heap_index,
            h.size as f64 / (1u64 << 30) as f64,
            h.flags
        )
    }

    /// The first type in `bits` holding every flag of `want`, none of `avoid` and no AMD-only bit,
    /// on a heap that is device-local exactly when `heap_dl` says so (either, when `None`).
    fn find_type(
        mp: &vk::PhysicalDeviceMemoryProperties,
        bits: u32,
        want: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
        heap_dl: Option<bool>,
    ) -> Option<u32> {
        (0..mp.memory_type_count).find(|&i| {
            let t = mp.memory_types[i as usize];
            let dl = mp.memory_heaps[t.heap_index as usize]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            bits & (1 << i) != 0
                && t.property_flags.contains(want)
                && !t.property_flags.intersects(avoid | AMD_BITS)
                && heap_dl.is_none_or(|want_dl| dl == want_dl)
        })
    }

    /// The first type in `types`, a mask of types a host pointer may be imported into, that is
    /// not AMD-only.
    fn first_importable_type(mp: &vk::PhysicalDeviceMemoryProperties, types: u32) -> Option<u32> {
        (0..mp.memory_type_count).find(|&t| {
            types & (1 << t) != 0
                && !mp.memory_types[t as usize]
                    .property_flags
                    .intersects(AMD_BITS)
        })
    }

    /// The memory-type bits a device-addressed storage buffer accepts on this device.
    fn buffer_type_bits(sh: &VulkanShared) -> u32 {
        let ci = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the device is live and `ci` outlives the call. The buffer is never bound or
        // used, and is destroyed once, here.
        unsafe {
            let b = sh.device.create_buffer(&ci, None).expect("probe buffer");
            let bits = sh.device.get_buffer_memory_requirements(b).memory_type_bits;
            sh.device.destroy_buffer(b, None);
            bits
        }
    }

    /// A dedicated, persistently mapped, device-addressed buffer in memory type `ty`, through the
    /// backend's own mapped path (`alloc_vram_mapped`, as the UMA spill uses it).
    fn mapped(be: &VulkanBackend, bytes: usize, ty: u32) -> Result<VkBuffer> {
        be.alloc_host_mapped(bytes, ty, false)
    }

    /// The median, and the spread (max - min) over the median.
    fn stats(v: &[f64]) -> (f64, f64) {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        let med = s[s.len() / 2];
        (med, (s[s.len() - 1] - s[0]) / med)
    }

    /// Removes the file arm's file and its directory, by name, when dropped.
    ///
    /// The file is named for the process and made with `create_new`, so no other run of the
    /// probe writes it while it is mapped, in a directory they share or not. UNENFORCED
    /// INVARIANT: the file is not modified while a mapping of it is live; nothing stops another
    /// program from writing to it.
    struct ScratchFile {
        dir: std::path::PathBuf,
        file: std::path::PathBuf,
        made_dir: bool,
    }

    impl Drop for ScratchFile {
        fn drop(&mut self) {
            if let Err(e) = std::fs::remove_file(&self.file) {
                eprintln!("note: could not remove {}: {e}", self.file.display());
            }
            if self.made_dir {
                if let Err(e) = std::fs::remove_dir(&self.dir) {
                    eprintln!("note: could not remove {}: {e}", self.dir.display());
                }
            }
        }
    }

    /// A host-pointer import is a live `VkDeviceMemory` that `device_memory_allocations` counts
    /// from the import to the drop of its buffer, though the pool never made it.
    #[test]
    #[ignore = "requires a Vulkan GPU with VK_EXT_external_memory_host"]
    fn a_host_import_is_counted_until_it_is_dropped() {
        let cfg = infr_testkit::env_device_config();
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
        else {
            return;
        };
        let host_alloc = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let handle = match ImportHandle::query(&be, host_alloc) {
            Ok(handle) => handle,
            Err(why) => {
                eprintln!("skip: host allocations: {why}");
                return;
            }
        };
        let align = handle.align();
        let probe = AlignedBytes::zeroed(align, align);
        let Ok(asked) = handle.ask(&probe) else {
            eprintln!("skip: no memory type takes a host allocation import");
            return;
        };
        let types = asked.types();
        // SAFETY: the backend's physical device was enumerated from its live instance.
        let mp = unsafe {
            be.shared
                .instance
                .get_physical_device_memory_properties(be.shared.physical_device)
        };
        let before = be.device_memory_allocations();
        let imported = (0..mp.memory_type_count)
            .filter(|t| types & (1 << t) != 0)
            .find_map(|ty| {
                let host = AlignedBytes::zeroed(align, align);
                handle.ask(host).ok()?.import(ty).ok()
            });
        let Some(imported) = imported else {
            eprintln!("skip: the driver refused every import");
            return;
        };
        assert_eq!(
            be.device_memory_allocations(),
            before + 1,
            "the import is one VkDeviceMemory"
        );
        drop(imported);
        assert_eq!(
            be.device_memory_allocations(),
            before,
            "dropping it gives the count back"
        );
    }

    // ── the device ────────────────────────────────────────────────────────────────────────────

    /// The device's memory, as the arms are placed by it: its properties, the type each placement
    /// found and the import's alignment.
    #[derive(Clone, Copy)]
    struct MemoryFacts<'b> {
        mp: vk::PhysicalDeviceMemoryProperties,
        dl_mapped: Option<u32>,
        host_uncached: Option<u32>,
        host_cached: Option<u32>,
        weights_ty: Option<u32>,
        ring_ty: Option<u32>,
        /// `minImportedHostPointerAlignment`, where the extension is enabled.
        align: Option<usize>,
        /// The host pointer handle types for the arms' buffers, each with the reason where the
        /// device does not import it.
        host_alloc: std::result::Result<ImportHandle<'b>, &'static str>,
        foreign: std::result::Result<ImportHandle<'b>, &'static str>,
    }

    /// Read the device's memory and print what it offers.
    fn survey_memory<'b>(
        be: &'b VulkanBackend,
        caps: &infr_core::backend::Capabilities,
    ) -> MemoryFacts<'b> {
        let sh = &be.shared;
        // SAFETY: the backend's physical device was enumerated from its live instance.
        let mp = unsafe {
            sh.instance
                .get_physical_device_memory_properties(sh.physical_device)
        };
        println!(
            "device: {} ({}), driver {:?}",
            caps.name,
            if caps.integrated {
                "integrated"
            } else {
                "discrete"
            },
            sh.driver_id
        );
        for (h, heap) in mp.memory_heaps[..mp.memory_heap_count as usize]
            .iter()
            .enumerate()
        {
            println!(
                "  heap {h}: {:.2} GiB {:?}",
                heap.size as f64 / (1u64 << 30) as f64,
                heap.flags
            );
        }
        for t in 0..mp.memory_type_count {
            println!("  {}", describe(&mp, t));
        }

        let bits = buffer_type_bits(sh);
        use vk::MemoryPropertyFlags as F;
        let dl_mapped = find_type(
            &mp,
            bits,
            F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
            F::empty(),
            Some(true),
        );
        let host_uncached = find_type(
            &mp,
            bits,
            F::HOST_VISIBLE | F::HOST_COHERENT,
            F::DEVICE_LOCAL | F::HOST_CACHED,
            Some(false),
        );
        let host_cached = find_type(
            &mp,
            bits,
            F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
            F::DEVICE_LOCAL,
            Some(false),
        );
        let weights_ty = memory_type_for(&mp, Location::GpuOnly, bits);
        let ring_ty = memory_type_for(&mp, Location::CpuToGpu, bits);
        // Resizable BAR: the device-local, host-visible type sits on a heap as large as the
        // largest device-local heap, so the CPU can write all of VRAM; without it that type's
        // heap is a window of about 256 MiB.
        let dl_heap_max = (0..mp.memory_heap_count as usize)
            .map(|h| mp.memory_heaps[h])
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        let window = dl_mapped
            .map(|t| mp.memory_heaps[mp.memory_types[t as usize].heap_index as usize].size);
        println!(
            "device-local host-visible: {} -> {}",
            dl_mapped.map_or_else(|| "none".into(), |t| describe(&mp, t)),
            match window {
                Some(w) if w >= dl_heap_max => "the whole device-local heap (Resizable BAR)",
                Some(_) => "a window smaller than the device-local heap (no Resizable BAR)",
                None => "no CPU-writable device memory",
            }
        );
        println!(
            "the pool picks: GpuOnly (weights) -> {}; CpuToGpu (staging ring) -> {}",
            weights_ty.map_or_else(|| "none".into(), |t| describe(&mp, t)),
            ring_ty.map_or_else(|| "none".into(), |t| describe(&mp, t)),
        );
        let align = import_alignment(sh);
        println!("VK_EXT_external_memory_host: {align:?} (minImportedHostPointerAlignment)");
        let host_alloc =
            ImportHandle::query(be, vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let foreign = ImportHandle::query(
            be,
            vk::ExternalMemoryHandleTypeFlags::HOST_MAPPED_FOREIGN_MEMORY_EXT,
        );
        MemoryFacts {
            mp,
            dl_mapped,
            host_uncached,
            host_cached,
            weights_ty,
            ring_ty,
            align,
            host_alloc,
            foreign,
        }
    }

    // ── settings ──────────────────────────────────────────────────────────────────────────────

    /// The size of an arm in bytes and the number of timed rounds.
    fn read_settings(be: &VulkanBackend, integrated: bool) -> (usize, usize) {
        // Two arms hold `bytes` of the device-local heap at once beside the staging ring, three
        // where Resizable BAR puts the direct arm there too, so a discrete card's default is
        // capped at a quarter of the free device-local memory; a small card would otherwise
        // refuse the second arm.
        let room_mib = (be.vram().available / 4) as usize / MIB;
        let bytes = positive_count("INFR_UMA_PROBE_MIB", std::env::var("INFR_UMA_PROBE_MIB"))
            .unwrap_or_else(|| if integrated { 512 } else { 1024.min(room_mib) })
            * MIB;
        assert!(
            bytes >= MIN_ARM,
            "an arm needs at least {} MiB (got {}: INFR_UMA_PROBE_MIB, or a quarter of the \
             free device-local memory when it is unset)",
            MIN_ARM / MIB,
            bytes / MIB
        );
        let rounds = positive_count(
            "INFR_UMA_PROBE_ROUNDS",
            std::env::var("INFR_UMA_PROBE_ROUNDS"),
        )
        .unwrap_or(5);
        (bytes, rounds)
    }

    // ── building the arms ─────────────────────────────────────────────────────────────────────

    /// The arms in the device's own memory and in host-visible system memory, each filled once
    /// with `src`: that fill is the arm's creation.
    fn add_device_arms<'b>(
        be: &'b VulkanBackend,
        facts: &MemoryFacts,
        src: &[u8],
        arms: &mut Vec<Arm<'b>>,
        skipped: &mut Vec<String>,
    ) {
        let MemoryFacts {
            mp,
            dl_mapped,
            host_uncached,
            host_cached,
            weights_ty,
            ring_ty,
            ..
        } = *facts;
        let bytes = src.len();
        // staged: today's load path.
        let w = be.alloc_uninit(bytes, BufferUsage::Weights).unwrap();
        let mem = format!(
            "weights {} (allocation {:?}); ring {}",
            weights_ty.map_or_else(|| "?".into(), |t| describe(&mp, t)),
            weights_flags(w.as_ref()),
            ring_ty.map_or_else(|| "?".into(), |t| describe(&mp, t)),
        );
        arms.push(Arm::new(
            "device_local/staged_today",
            mem,
            Store::Staged(w, None),
            bytes,
        ));
        // staged_sysram: the same, with the ring in system memory.
        match host_uncached.or(host_cached) {
            Some(ty) => {
                let w = be.alloc_uninit(bytes, BufferUsage::Weights).unwrap();
                let mem = format!("weights as staged; ring {}", describe(&mp, ty));
                arms.push(Arm::new(
                    "device_local/staged",
                    mem,
                    Store::Staged(w, Some(ty)),
                    bytes,
                ));
            }
            None => skipped.push("device_local/staged: no host-visible system-memory type".into()),
        }
        // mapped_dl: capped by its heap, leaving the driver a quarter of it, and room for the
        // staging ring the staged arm opens beside it when the ring lands on the same heap.
        match dl_mapped {
            Some(ty) => {
                let heap_ix = mp.memory_types[ty as usize].heap_index;
                let heap = mp.memory_heaps[heap_ix as usize].size as usize;
                let ring = ring_ty
                    .filter(|&r| mp.memory_types[r as usize].heap_index == heap_ix)
                    .map_or(0, |_| RING_SLOTS * RING_SLOT_BYTES);
                let n = bytes.min((heap / 4 * 3).saturating_sub(ring) / MIB * MIB);
                let made = if n < MIN_ARM {
                    Err(err(format!(
                        "{} MiB fit its heap beside the ring, under the {} MiB an arm needs",
                        n / MIB,
                        MIN_ARM / MIB
                    )))
                } else {
                    mapped(be, n, ty)
                };
                match made {
                    Ok(b) => {
                        let mut mem = describe(&mp, ty);
                        if n < bytes {
                            write!(mem, ", capped at {} MiB by its heap", n / MIB).unwrap();
                        }
                        arms.push(Arm::new("device_local/direct", mem, Store::Mapped(b), n));
                    }
                    Err(e) => skipped.push(format!("device_local/direct: {e}")),
                }
            }
            None => skipped.push("device_local/direct: no device-local host-visible type".into()),
        }
        for (name, ty) in [
            ("system/uncached", host_uncached),
            ("system/cached", host_cached),
        ] {
            match ty.map(|t| (t, mapped(be, bytes, t))) {
                Some((t, Ok(b))) => {
                    arms.push(Arm::new(name, describe(&mp, t), Store::Mapped(b), bytes))
                }
                Some((_, Err(e))) => skipped.push(format!("{name}: {e}")),
                None => skipped.push(format!("{name}: no such memory type")),
            }
        }
        // Fill every non-import arm once: its creation's fill.
        for arm in arms.iter_mut() {
            let t = arm.refill(be, &src[..arm.bytes]).unwrap();
            arm.fill.push(t);
        }
    }

    /// One arm per memory type an anonymous allocation holding `src` can be imported into.
    fn add_anon_import_arms<'b>(
        facts: &MemoryFacts<'b>,
        src: &[u8],
        arms: &mut Vec<Arm<'b>>,
        skipped: &mut Vec<String>,
    ) {
        let MemoryFacts {
            mp,
            align,
            host_alloc: handle,
            ..
        } = *facts;
        let bytes = src.len();
        // import_anon: one arm per memory type the host pointer may be imported into.
        let Some(align) = align else {
            skipped.push("import_*: VK_EXT_external_memory_host not offered".into());
            return;
        };
        let handle = match handle {
            Ok(handle) => handle,
            Err(why) => {
                skipped.push(format!("import_anon: {why}"));
                return;
            }
        };
        let probe = AlignedBytes::zeroed(align, align);
        let types = match handle.ask(&probe) {
            Ok(asked) => asked.types(),
            Err((_, e)) => {
                skipped.push(format!("import_anon: {e}"));
                return;
            }
        };
        println!("import_anon: importable types {types:#b}");
        for ty in (0..mp.memory_type_count).filter(|t| types & (1 << t) != 0) {
            // `Asked::import` refuses these too; here they are skipped before the fill.
            if mp.memory_types[ty as usize]
                .property_flags
                .intersects(AMD_BITS)
            {
                skipped.push(format!("import_anon type {ty}: AMD-only type"));
                continue;
            }
            let t = Instant::now();
            let mut host = AlignedBytes::zeroed(bytes, align);
            host.as_mut_slice().copy_from_slice(src);
            let fill = t.elapsed().as_secs_f64();
            // Asked of this pointer, between the two timed parts.
            let asked = match handle.ask(host) {
                Ok(asked) => asked,
                Err((_, e)) => {
                    skipped.push(format!("import_anon type {ty}: {e}"));
                    continue;
                }
            };
            let t = Instant::now();
            match asked.import(ty) {
                Ok(i) => {
                    let imp = t.elapsed().as_secs_f64();
                    let mut arm = Arm::new(
                        format!("system/import_anon_t{ty}"),
                        describe(&mp, i.ty),
                        Store::ImportAnon(i),
                        bytes,
                    );
                    arm.fill.push(fill + imp);
                    arm.fill_note = format!(
                        "alloc+memcpy {:.0} ms, import {:.1} ms",
                        fill * 1e3,
                        imp * 1e3
                    );
                    arms.push(arm);
                }
                Err((_, e)) => skipped.push(format!("import_anon type {ty}: {e}")),
            }
        }
    }

    /// The arm that imports a file mapping of `src`: read-only where a trial read passes, else
    /// copy-on-write. Returns the file's guard, which must outlive the arm; `None` when the
    /// device has no host import, and then no file is written.
    fn add_file_import_arm<'b>(
        facts: &MemoryFacts<'b>,
        src: &[u8],
        arms: &mut Vec<Arm<'b>>,
        skipped: &mut Vec<String>,
    ) -> Option<ScratchFile> {
        let MemoryFacts { align, .. } = *facts;
        let bytes = src.len();
        // import_file: the bytes in a file, mapped, imported without a copy.
        let align = align?;
        let (dir, made_dir) = match std::env::var_os("INFR_UMA_PROBE_DIR") {
            Some(d) => (std::path::PathBuf::from(d), false),
            None => {
                let home = std::env::var_os("USERPROFILE")
                    .or_else(|| std::env::var_os("HOME"))
                    .expect("a home directory");
                let d = std::path::Path::new(&home)
                    .join(".cache")
                    .join(format!("infr-uma-probe-{}", std::process::id()));
                std::fs::create_dir_all(&d).expect("scratch directory");
                (d, true)
            }
        };
        let file = dir.join(format!("weights-{}.bin", std::process::id()));
        let new = match std::fs::File::create_new(&file) {
            Ok(new) => new,
            Err(e) => {
                if made_dir {
                    if let Err(e) = std::fs::remove_dir(&dir) {
                        eprintln!("note: could not remove {}: {e}", dir.display());
                    }
                }
                panic!("create the file arm's file {}: {e}", file.display());
            }
        };
        let guard = ScratchFile {
            dir,
            file: file.clone(),
            made_dir,
        };
        // Moved into the block, so the handle is closed before `guard` deletes the file, on a
        // panic too.
        {
            let mut new = new;
            new.write_all(src).expect("write the file arm's bytes");
        }
        let len = bytes / align * align;
        let f = std::fs::File::open(&file).expect("open the file arm's bytes");
        // SAFETY: the file is the probe's own, written above and not again while mapped, within
        // the limit named on `ScratchFile`.
        let ro = unsafe { memmap2::MmapOptions::new().len(len).map(&f) }.expect("map");
        let mut why = Vec::new();
        let made = try_read_only_import(facts, &f, &ro, len, &mut why)
            .or_else(|| try_copy_on_write_import(facts, &f, len, &mut why));
        match made {
            Some(arm) => {
                arms.push(arm);
                if !why.is_empty() {
                    println!("import_file: earlier attempts failed: {}", why.join("; "));
                }
            }
            None => skipped.push(format!("import_file: {}", why.join("; "))),
        }
        Some(guard)
    }

    /// The file arm over a read-only mapping of `file`, with the first handle type whose trial
    /// read passes. `ro` is the mapping the driver is asked about; the arm maps `file` anew.
    /// `why` collects what each handle type failed on.
    fn try_read_only_import<'b>(
        facts: &MemoryFacts<'b>,
        file: &std::fs::File,
        ro: &memmap2::Mmap,
        len: usize,
        why: &mut Vec<String>,
    ) -> Option<Arm<'b>> {
        let mp = &facts.mp;
        for (hname, handle) in [
            ("host_allocation", facts.host_alloc),
            ("foreign", facts.foreign),
        ] {
            let handle = match handle {
                Ok(handle) => handle,
                Err(e) => {
                    why.push(format!("read-only map, {hname}: {e}"));
                    continue;
                }
            };
            let types = match handle.ask(ro) {
                Ok(asked) => asked.types(),
                Err((_, e)) => {
                    why.push(format!("read-only map, {hname}: {e}"));
                    continue;
                }
            };
            let Some(ty) = first_importable_type(mp, types) else {
                why.push(format!(
                    "read-only map, {hname}: no importable type in {types:#b}"
                ));
                continue;
            };
            if let Err(e) = read_only_import_reads(file, len, handle, ty) {
                why.push(format!("read-only map, {hname}: {e}"));
                continue;
            }
            let t = Instant::now();
            // SAFETY: as for the caller's mapping of the same file.
            let fresh = unsafe { memmap2::MmapOptions::new().len(len).map(file) }.expect("map");
            // Asked of this pointer inside the timer, as in the copy-on-write arm: both file
            // arms' figures include the one driver query.
            let asked = match handle.ask(fresh) {
                Ok(asked) => asked,
                Err((_, e)) => {
                    why.push(format!("read-only map, {hname}: {e}"));
                    continue;
                }
            };
            match asked.import(ty) {
                Ok(i) => {
                    let imp = t.elapsed().as_secs_f64();
                    let mut arm = Arm::new(
                        "system/import_file",
                        format!("{} (read-only map, {hname})", describe(mp, ty)),
                        Store::ImportFileRo(i),
                        len,
                    );
                    arm.fill.push(imp);
                    arm.fill_note = format!("map+import {:.1} ms, no copy", imp * 1e3);
                    return Some(arm);
                }
                Err((_, e)) => why.push(format!("read-only map, {hname}: {e}")),
            }
        }
        None
    }

    /// The file arm over a copy-on-write private mapping of `file`: writable pages the driver
    /// may pin, still backed by the file until written. `why` collects what failed.
    fn try_copy_on_write_import<'b>(
        facts: &MemoryFacts<'b>,
        file: &std::fs::File,
        len: usize,
        why: &mut Vec<String>,
    ) -> Option<Arm<'b>> {
        let mp = &facts.mp;
        let handle = match facts.host_alloc {
            Ok(handle) => handle,
            Err(e) => {
                why.push(format!("copy-on-write map: {e}"));
                return None;
            }
        };
        let t = Instant::now();
        // SAFETY: as for the caller's mapping of the same file; writes to this one stay private.
        let cow = unsafe { memmap2::MmapOptions::new().len(len).map_copy(file) }.expect("map_copy");
        let asked = match handle.ask(cow) {
            Ok(asked) => asked,
            Err((_, e)) => {
                why.push(format!("copy-on-write map: {e}"));
                return None;
            }
        };
        let types = asked.types();
        let Some(ty) = first_importable_type(mp, types) else {
            why.push(format!(
                "copy-on-write map: no importable type in {types:#b}"
            ));
            return None;
        };
        match asked.import(ty) {
            Ok(i) => {
                let imp = t.elapsed().as_secs_f64();
                let mut arm = Arm::new(
                    "system/import_file",
                    format!("{} (copy-on-write map)", describe(mp, ty)),
                    Store::ImportFileCow(i),
                    len,
                );
                arm.fill.push(imp);
                arm.fill_note = format!("map+import {:.1} ms, no copy", imp * 1e3);
                Some(arm)
            }
            Err((_, e)) => {
                why.push(format!("copy-on-write map: {e}"));
                None
            }
        }
    }

    fn print_arms(arms: &[Arm], skipped: &[String]) {
        for s in skipped {
            println!("skipped {s}");
        }
        for a in arms {
            println!("arm {:<16} {} MiB  {}", a.name, a.bytes / MIB, a.mem);
        }
    }

    // ── the checksum read ─────────────────────────────────────────────────────────────────────

    /// The checksum read of an arm, and the output buffer it writes.
    struct ChecksumRead<'b> {
        be: &'b VulkanBackend,
        out: Box<dyn Buffer>,
        /// An arm's full size: every submit reads at least this much.
        bytes: usize,
    }

    impl<'b> ChecksumRead<'b> {
        fn new(be: &'b VulkanBackend, bytes: usize) -> Self {
            let out = be
                .alloc(
                    SCAN_GROUPS[SCAN_GROUPS.len() - 1] * 256 * 16,
                    BufferUsage::Activations,
                )
                .unwrap();
            ChecksumRead { be, out, bytes }
        }

        /// One timed submit at `groups` workgroups: the GB/s and the checksums it read back.
        /// Every submit reads at least `bytes`: a smaller arm is read several times over, so the
        /// submit's fixed cost weighs the same on every arm.
        fn scan(&self, arm: &Arm, groups: usize) -> (f64, Vec<[u32; 4]>) {
            let n_vec4 = arm.bytes / 16;
            let passes = self.bytes.div_ceil(arm.bytes);
            let t = Instant::now();
            let rec = self.be.recorder().unwrap();
            for _ in 0..passes {
                rec.bw_check_at(arm.store.buf(), self.out.as_ref(), n_vec4, groups);
            }
            rec.finish().unwrap();
            let secs = t.elapsed().as_secs_f64();
            let mut got = vec![[0u32; 4]; groups * 256];
            self.be
                .download(self.out.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            ((passes * arm.bytes) as f64 / secs / 1e9, got)
        }
    }

    /// The checksum read's workgroup count: the fastest on the first arm.
    fn choose_scan_groups(reader: &ChecksumRead, arms: &[Arm]) -> usize {
        let ChecksumRead { be, ref out, bytes } = *reader;
        let mut best = (0.0, SCAN_GROUPS[0]);
        for g in SCAN_GROUPS {
            reader.scan(&arms[0], g);
            let (gbs, _) = reader.scan(&arms[0], g);
            println!("  first arm: checksum read at {g} workgroups: {gbs:.1} GB/s");
            if gbs > best.0 {
                best = (gbs, g);
            }
        }
        let groups = best.1;
        // The float read (`bw_scan.comp`) on the same arm, to show the checksum is not what
        // limits the read.
        {
            let rec = be.recorder().unwrap();
            rec.bw_scan_at(arms[0].store.buf(), out.as_ref(), bytes / 16, groups);
            rec.finish().unwrap();
            let t = Instant::now();
            let rec = be.recorder().unwrap();
            rec.bw_scan_at(arms[0].store.buf(), out.as_ref(), bytes / 16, groups);
            rec.finish().unwrap();
            println!(
                "  first arm: float read (bw_scan) at {groups} workgroups: {:.1} GB/s",
                bytes as f64 / t.elapsed().as_secs_f64() / 1e9
            );
        }
        groups
    }

    /// The host's checksum for every arm size, over the same words the arms hold.
    fn expected_checksums(
        words: &[u32],
        arms: &[Arm],
        groups: usize,
    ) -> std::collections::HashMap<usize, Vec<[u32; 4]>> {
        let mut expected: std::collections::HashMap<usize, Vec<[u32; 4]>> = Default::default();
        for a in arms {
            expected
                .entry(a.bytes)
                .or_insert_with(|| Recorder::bw_check_expected(words, a.bytes / 16, groups));
        }
        expected
    }

    // ── the GEMV ──────────────────────────────────────────────────────────────────────────────

    /// The decode GEMV's buffers and the kernels it is timed on.
    struct Gemv<'b> {
        be: &'b VulkanBackend,
        /// The int8 path's quantized activation and its per-32-block scales.
        q8: [Box<dyn Buffer>; 3],
        y: Box<dyn Buffer>,
        x: Box<dyn Buffer>,
        /// (index into [`SHAPES`], whether it takes the int8 path).
        kerns: Vec<(usize, bool)>,
        /// An arm's full size: every timed submit reads at least this much.
        bytes: usize,
    }

    impl<'b> Gemv<'b> {
        fn new(be: &'b VulkanBackend, i8_dot: bool, bytes: usize) -> Self {
            let xs: Vec<f32> = (0..12288)
                .map(|i| ((i % 61) as f32 - 30.0) * 0.01)
                .collect();
            let x = be.alloc(xs.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
            let y = be.alloc(12288 * 4, BufferUsage::Activations).unwrap();
            let q8 = [12288, 12288 / 32 * 2, 12288 / 32 * 2]
                .map(|n| be.alloc(n, BufferUsage::Activations).unwrap());
            // Every GEMV a decode takes on these shapes: the f32 dequant GEMV
            // (`linear_native_routed_at`, the routing a resident weight takes) and, on a device
            // with the int8 dot, `quant_q8` + `linear_mmv_mrow_at` at rows=1, which a model's
            // decode takes there.
            let kerns: Vec<(usize, bool)> = (0..SHAPES.len())
                .map(|s| (s, false))
                .chain((0..SHAPES.len()).filter(|_| i8_dot).map(|s| (s, true)))
                .collect();
            Gemv {
                be,
                q8,
                y,
                x,
                kerns,
                bytes,
            }
        }

        fn label(&self, k: usize) -> String {
            let (s, int8) = self.kerns[k];
            format!("{} {}", SHAPES[s].0, if int8 { "int8" } else { "f32" })
        }

        fn wbytes(&self, k: usize) -> usize {
            let (_, in_f, out_f, dt) = SHAPES[self.kerns[k].0];
            in_f * out_f / 256 * infr_gguf::block_layout(dt).1
        }

        /// The activation's quantization, once per submit on the int8 path.
        fn prologue(&self, rec: &crate::Recorder<'_>, k: usize) {
            let (s, int8) = self.kerns[k];
            if int8 {
                let [qa, dact, sact] = self.q8.each_ref().map(|q| q.as_ref());
                rec.quant_q8(self.x.as_ref(), qa, dact, sact, 1, SHAPES[s].1);
            }
        }

        fn record(&self, rec: &crate::Recorder<'_>, k: usize, addr: u64) {
            let (s, int8) = self.kerns[k];
            let (_, in_f, out_f, dt) = SHAPES[s];
            if int8 {
                let [qa, dact, sact] = self.q8.each_ref().map(|q| q.as_ref());
                rec.linear_mmv_mrow_at(
                    dt,
                    addr,
                    0,
                    qa,
                    dact,
                    sact,
                    None,
                    self.y.as_ref(),
                    1,
                    in_f,
                    out_f,
                );
            } else {
                rec.linear_native_routed_at(
                    dt,
                    addr,
                    0,
                    self.x.as_ref(),
                    self.y.as_ref(),
                    1,
                    in_f,
                    out_f,
                );
            }
        }

        /// The output of kernel `k` on one slice of the arm, `y` poisoned with NaN before.
        fn once(&self, arm: &Arm, k: usize, slice: usize) -> Vec<f32> {
            let out_f = SHAPES[self.kerns[k].0].2;
            let addr = arm.store.buf().device_addr().unwrap() + (slice * self.wbytes(k)) as u64;
            self.be
                .upload(
                    self.y.as_ref(),
                    bytemuck::cast_slice(&vec![f32::NAN; out_f]),
                )
                .unwrap();
            let rec = self.be.recorder().unwrap();
            self.prologue(&rec, k);
            self.record(&rec, k, addr);
            rec.finish().unwrap();
            let mut o = vec![0f32; out_f];
            self.be
                .download(self.y.as_ref(), bytemuck::cast_slice_mut(&mut o))
                .unwrap();
            o
        }

        /// Microseconds per GEMV of kernel `k` on the arm, in one timed submit.
        fn time(&self, arm: &Arm, k: usize) -> f64 {
            let base = arm.store.buf().device_addr().unwrap();
            let slices = arm.bytes / self.wbytes(k);
            // As many GEMVs per submit on every arm, cycling through a smaller arm's slices.
            let reps = (self.bytes / self.wbytes(k)).max(slices);
            let t = Instant::now();
            let rec = self.be.recorder().unwrap();
            self.prologue(&rec, k);
            for r in 0..reps {
                self.record(&rec, k, base + ((r % slices) * self.wbytes(k)) as u64);
            }
            rec.finish().unwrap();
            t.elapsed().as_secs_f64() * 1e6 / reps as f64
        }
    }

    // ── checks and rounds ─────────────────────────────────────────────────────────────────────

    /// GEMV integrity, once per arm: the first and last slice against the first arm's. Also
    /// prints which kernels each shape built, and gives every arm its GEMV slots.
    fn check_gemvs(gemv: &Gemv, arms: &mut [Arm]) {
        for k in 0..gemv.kerns.len() {
            let before = gemv.be.built_kernel_names();
            gemv.once(&arms[0], k, 0);
            let built: Vec<_> = gemv
                .be
                .built_kernel_names()
                .into_iter()
                .filter(|n| !before.contains(n))
                .collect();
            if built.is_empty() {
                println!("  {}: kernels an earlier shape built", gemv.label(k));
            } else {
                println!("  {}: kernels {built:?}", gemv.label(k));
            }
        }
        for ai in 0..arms.len() {
            arms[ai].gemv_us = vec![Vec::new(); gemv.kerns.len()];
            arms[ai].gemv_ok = vec![String::new(); gemv.kerns.len()];
            for k in 0..gemv.kerns.len() {
                let last = arms[ai].bytes / gemv.wbytes(k) - 1;
                let mut verdict = if ai == 0 {
                    "the reference (its reads are checked by the checksum)".to_string()
                } else {
                    "bit-identical".to_string()
                };
                for slice in [0, last] {
                    let want = gemv.once(&arms[0], k, slice);
                    let got = gemv.once(&arms[ai], k, slice);
                    let nonfinite = got.iter().filter(|v| !v.is_finite()).count();
                    let diff = want
                        .iter()
                        .zip(&got)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    if nonfinite > 0 || diff > 0 {
                        verdict = format!(
                            "MISMATCH slice {slice}: {diff} outputs differ, {nonfinite} not finite"
                        );
                        break;
                    }
                }
                arms[ai].gemv_ok[k] = verdict;
            }
        }
    }

    /// Interleaved rounds over the arms; round 0 warms up and is not recorded.
    fn run_rounds(
        arms: &mut [Arm],
        reader: &ChecksumRead,
        gemv: &Gemv,
        src: &[u8],
        rounds: usize,
        groups: usize,
        expected: &std::collections::HashMap<usize, Vec<[u32; 4]>>,
    ) {
        for round in 0..=rounds {
            let n = arms.len();
            for k in 0..n {
                let ai = (k + round) % n;
                if round > 0 {
                    if let Some(t) = arms[ai].refill(reader.be, &src[..arms[ai].bytes]) {
                        arms[ai].fill.push(t);
                    }
                }
                let (gbs, got) = reader.scan(&arms[ai], groups);
                let bad = got != expected[&arms[ai].bytes];
                if bad {
                    let first = got
                        .iter()
                        .zip(&expected[&arms[ai].bytes])
                        .position(|(a, b)| a != b);
                    println!(
                        "  round {round} {}: checksum MISMATCH (first differing thread {first:?})",
                        arms[ai].name
                    );
                }
                let us: Vec<f64> = (0..gemv.kerns.len())
                    .map(|k| gemv.time(&arms[ai], k))
                    .collect();
                if round > 0 {
                    let arm = &mut arms[ai];
                    arm.scan_gbs.push(gbs);
                    arm.scan_bad += usize::from(bad);
                    for (k, u) in us.into_iter().enumerate() {
                        arm.gemv_us[k].push(u);
                    }
                }
            }
        }
    }

    // ── the report ────────────────────────────────────────────────────────────────────────────

    /// docs/backlog/igpu-staged-upload-corrupt.md's reproduction: one buffer, uploaded through the
    /// one-shot `Backend::upload` path (its own dedicated `CpuToGpu` staging, outside a weight-load
    /// scope) and downloaded again, with different bytes each time. Reported, not asserted: it
    /// is a known defect of today's path, which none of the arms replaces yet. Returns the
    /// buffer, so it is freed after the arms, as the other probe buffers are.
    fn one_shot_round_trips(be: &VulkanBackend, src: &[u8]) -> Box<dyn Buffer> {
        let rt = be.alloc(ROUND_TRIP, BufferUsage::Activations).unwrap();
        let mut back = vec![0u8; ROUND_TRIP];
        let rt_bad = (0..ROUND_TRIPS)
            .filter(|&i| {
                let s = &src[i * MIB..i * MIB + ROUND_TRIP];
                be.upload(rt.as_ref(), s).unwrap();
                be.download(rt.as_ref(), &mut back).unwrap();
                back != s
            })
            .count();
        println!(
            "one-shot upload round trip ({} MiB): {rt_bad} of {ROUND_TRIPS} came back wrong",
            ROUND_TRIP / MIB
        );
        rt
    }

    fn print_results(arms: &[Arm], gemv: &Gemv, rounds: usize) {
        println!("\nresults (median over {rounds} rounds, spread = (max - min) / median):");
        for a in arms {
            let fills: Vec<f64> = a.fill.iter().map(|t| a.bytes as f64 / t / 1e9).collect();
            let (fill, fill_sp) = stats(&fills);
            let (scan_med, scan_sp) = stats(&a.scan_gbs);
            println!(
                "{:<16} fill {:6.2} GB/s ({} fills, spread {:.0}%){}  read {:6.1} GB/s (spread {:.0}%), checksum {}",
                a.name,
                fill,
                fills.len(),
                fill_sp * 100.0,
                if a.fill_note.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", a.fill_note)
                },
                scan_med,
                scan_sp * 100.0,
                if a.scan_bad == 0 {
                    format!("ok {}/{}", a.scan_gbs.len(), a.scan_gbs.len())
                } else {
                    format!("BAD {}/{}", a.scan_bad, a.scan_gbs.len())
                },
            );
            for k in 0..gemv.kerns.len() {
                let (us, sp) = stats(&a.gemv_us[k]);
                println!(
                    "    {:<27} {:8.1} us {:6.1} GB/s (spread {:.0}%, {} slices) {}",
                    gemv.label(k),
                    us,
                    gemv.wbytes(k) as f64 / us / 1e3,
                    sp * 100.0,
                    a.bytes / gemv.wbytes(k),
                    a.gemv_ok[k]
                );
            }
        }
    }

    // ── the probe ─────────────────────────────────────────────────────────────────────────────

    #[test]
    #[ignore = "requires a Vulkan GPU (memory placement probe)"]
    fn uma_placement_probe() {
        let largest_slice = SHAPES
            .iter()
            .map(|&(_, in_f, out_f, dt)| in_f * out_f / 256 * infr_gguf::block_layout(dt).1)
            .max()
            .unwrap();
        assert!(
            MIN_ARM >= largest_slice && MIN_ARM >= (ROUND_TRIPS - 1) * MIB + ROUND_TRIP,
            "MIN_ARM ({MIN_ARM}) must cover the largest GEMV slice ({largest_slice}) and the last \
             round trip's window"
        );
        let cfg = infr_testkit::env_device_config();
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
        else {
            return;
        };
        let caps = be.capabilities();
        let facts = survey_memory(&be, &caps);
        let (bytes, rounds) = read_settings(&be, caps.integrated);
        let words = content(bytes);
        let src: &[u8] = bytemuck::cast_slice(&words);
        println!(
            "{} MiB per arm, {rounds} timed rounds after one warm-up round",
            bytes / MIB
        );

        // Declared before the arms, so on a panic the file arm's mapping is released before its
        // file is removed.
        let scratch;
        let mut arms: Vec<Arm> = Vec::new();
        let mut skipped: Vec<String> = Vec::new();
        add_device_arms(&be, &facts, src, &mut arms, &mut skipped);
        add_anon_import_arms(&facts, src, &mut arms, &mut skipped);
        scratch = add_file_import_arm(&facts, src, &mut arms, &mut skipped);
        print_arms(&arms, &skipped);

        let reader = ChecksumRead::new(&be, bytes);
        let groups = choose_scan_groups(&reader, &arms);
        let expected = expected_checksums(&words, &arms, groups);

        // The decode GEMV, rotated through every slice of the arm.
        let gemv = Gemv::new(&be, caps.i8_dot, bytes);
        check_gemvs(&gemv, &mut arms);
        run_rounds(&mut arms, &reader, &gemv, src, rounds, groups, &expected);
        let _round_trip = one_shot_round_trips(&be, src);
        print_results(&arms, &gemv, rounds);

        let corrupt: Vec<String> = arms
            .iter()
            .filter(|a| a.scan_bad > 0 || a.gemv_ok.iter().any(|v| v.starts_with("MISMATCH")))
            .map(|a| a.name.clone())
            .collect();
        drop(arms);
        drop(scratch);
        assert!(
            corrupt.is_empty(),
            "the device read bytes other than those written in: {corrupt:?}"
        );
    }
}
