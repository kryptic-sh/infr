//! Device listing, selection and the shared instance.

use super::*;

/// One queue family with the given flags and 64 valid timestamp bits.
fn queue_family(flags: vk::QueueFlags) -> vk::QueueFamilyProperties {
    vk::QueueFamilyProperties {
        queue_flags: flags,
        timestamp_valid_bits: 64,
        ..Default::default()
    }
}

/// The device's families in the order amdgpu enumerates them: the universal family first, the
/// compute-only one second.
fn amd_families() -> [vk::QueueFamilyProperties; 2] {
    [
        queue_family(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE),
        queue_family(vk::QueueFlags::COMPUTE),
    ]
}

/// `auto` and `compute` take the compute-only family; `graphics` never does, wherever the
/// driver lists it.
#[test]
fn the_setting_chooses_between_the_two_families() {
    use tuning::QueueFamily::{Auto, Compute, Graphics};
    let amd = amd_families();
    let swapped = [amd[1], amd[0]];
    for setting in [Auto, Compute] {
        assert_eq!(
            VulkanBackend::pick_queue_family(&amd, setting),
            Some((1, QueueOutcome::ComputeOnly)),
            "{setting:?}"
        );
        assert_eq!(
            VulkanBackend::pick_queue_family(&swapped, setting),
            Some((0, QueueOutcome::ComputeOnly)),
            "{setting:?}"
        );
    }
    assert_eq!(
        VulkanBackend::pick_queue_family(&amd, Graphics),
        Some((0, QueueOutcome::GraphicsAsked))
    );
    assert_eq!(
        VulkanBackend::pick_queue_family(&swapped, Graphics),
        Some((1, QueueOutcome::GraphicsAsked))
    );
}

/// A device with only the universal family takes it under every setting; only `compute`,
/// which asked for the other by name, warns.
#[test]
fn a_device_without_a_compute_only_family_falls_back() {
    use tuning::QueueFamily::{Auto, Compute, Graphics};
    let families = [queue_family(
        vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
    )];
    for setting in [Auto, Compute] {
        assert_eq!(
            VulkanBackend::pick_queue_family(&families, setting),
            Some((0, QueueOutcome::NoComputeFamily)),
            "{setting:?}"
        );
    }
    assert!(!QueueOutcome::NoComputeFamily.warns(Auto));
    assert!(QueueOutcome::NoComputeFamily.warns(Compute));
    assert_eq!(
        VulkanBackend::pick_queue_family(&families, Graphics),
        Some((0, QueueOutcome::GraphicsAsked))
    );
}

/// The segment timing, the work bound, the dropped-work check and the per-op profile read
/// timestamps from the submit queue, so a COMPUTE-only family that writes none is passed over
/// while the device has a universal family, and the fallback warns under `auto` and `compute`
/// alike; a second one that does write them is taken. (With no universal family it is the
/// last resort: `an_untimed_compute_only_family_is_the_last_resort`.)
#[test]
fn a_compute_only_family_without_timestamps_is_refused() {
    use tuning::QueueFamily::{Auto, Compute, Graphics};
    let mut families = amd_families();
    families[1].timestamp_valid_bits = 0;
    let mut three = [families[0], families[1], amd_families()[1]];
    for setting in [Auto, Compute] {
        assert_eq!(
            VulkanBackend::pick_queue_family(&families, setting),
            Some((0, QueueOutcome::NoTimestamps)),
            "{setting:?}"
        );
        assert!(QueueOutcome::NoTimestamps.warns(setting), "{setting:?}");
        assert_eq!(
            VulkanBackend::pick_queue_family(&three, setting),
            Some((2, QueueOutcome::ComputeOnly)),
            "{setting:?}"
        );
    }
    // `graphics`, and only compute-only families can compute: the timed one.
    three[0].queue_flags = vk::QueueFlags::GRAPHICS;
    assert_eq!(
        VulkanBackend::pick_queue_family(&three, Graphics),
        Some((2, QueueOutcome::NoUniversalFamily))
    );
    for quiet in [
        QueueOutcome::ComputeOnly,
        QueueOutcome::GraphicsAsked,
        QueueOutcome::NoUniversalFamily,
    ] {
        for setting in [Auto, Compute, Graphics] {
            assert!(!quiet.warns(setting), "{quiet:?} under {setting:?}");
        }
    }
}

/// Every outcome, each reached from the one before it. The match has no wildcard, so a new
/// variant does not compile until it is given a place in the chain.
fn every_queue_outcome() -> Vec<QueueOutcome> {
    use QueueOutcome::*;
    let next = |o: &QueueOutcome| match o {
        ComputeOnly => Some(GraphicsAsked),
        GraphicsAsked => Some(NoUniversalFamily),
        NoUniversalFamily => Some(NoComputeFamily),
        NoComputeFamily => Some(NoTimestamps),
        NoTimestamps => Some(OnlyUntimed),
        OnlyUntimed => None,
    };
    std::iter::successors(Some(ComputeOnly), next).collect()
}

/// The reason printed beside the picked family describes that family and that device: over
/// every ordered choice of up to three families out of every kind, and every setting, the
/// outcome's family kind is the picked family's, its words start with that kind, and what
/// the outcome says about the device (which kinds of family it has, which write timestamps)
/// holds for the family list. Every outcome is reached.
#[test]
fn the_reason_describes_the_family_that_was_picked() {
    use tuning::QueueFamily::Graphics;
    let can_compute =
        |p: &vk::QueueFamilyProperties| p.queue_flags.contains(vk::QueueFlags::COMPUTE);
    let is_universal = |p: &vk::QueueFamilyProperties| {
        can_compute(p) && p.queue_flags.contains(vk::QueueFlags::GRAPHICS)
    };
    let is_compute_only = |p: &vk::QueueFamilyProperties| can_compute(p) && !is_universal(p);
    let is_timed = |p: &vk::QueueFamilyProperties| p.timestamp_valid_bits > 0;
    let kinds: Vec<vk::QueueFamilyProperties> = [
        vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
        vk::QueueFlags::COMPUTE,
        vk::QueueFlags::GRAPHICS,
        vk::QueueFlags::TRANSFER,
    ]
    .into_iter()
    .flat_map(|flags| {
        let timed = queue_family(flags);
        let untimed = vk::QueueFamilyProperties {
            timestamp_valid_bits: 0,
            ..timed
        };
        [timed, untimed]
    })
    .collect();
    let mut devices: Vec<Vec<vk::QueueFamilyProperties>> = Vec::new();
    for a in &kinds {
        devices.push(vec![*a]);
        for b in &kinds {
            devices.push(vec![*a, *b]);
            for c in &kinds {
                devices.push(vec![*a, *b, *c]);
            }
        }
    }
    let mut reached = Vec::new();
    for families in &devices {
        let has_universal = families.iter().any(is_universal);
        let has_compute_only = families.iter().any(is_compute_only);
        let has_timed_compute_only = families.iter().any(|p| is_compute_only(p) && is_timed(p));
        for (_, setting) in tuning::QueueFamily::ALL {
            let Some((i, outcome)) = VulkanBackend::pick_queue_family(families, setting) else {
                assert!(
                    !families.iter().any(can_compute),
                    "{setting:?} on {families:?}"
                );
                continue;
            };
            let picked = &families[i as usize];
            let what = format!("{setting:?} on {families:?}: family {i}, {outcome:?}");
            assert!(can_compute(picked), "{what}");
            assert_eq!(outcome.takes_universal(), is_universal(picked), "{what}");
            let reason = outcome.reason();
            let kind = if is_universal(picked) {
                "the universal family"
            } else {
                "a compute-only family"
            };
            assert!(reason.starts_with(kind), "{what}: {reason}");
            // What each outcome says about the setting and the device, held to both.
            let graphics = setting == Graphics;
            let holds = match outcome {
                QueueOutcome::ComputeOnly => !graphics && is_timed(picked),
                QueueOutcome::GraphicsAsked => graphics,
                QueueOutcome::NoUniversalFamily => graphics && !has_universal,
                QueueOutcome::NoComputeFamily => !graphics && !has_compute_only,
                QueueOutcome::NoTimestamps => {
                    !graphics && has_compute_only && !has_timed_compute_only
                }
                QueueOutcome::OnlyUntimed => {
                    !graphics
                        && !is_timed(picked)
                        && !families.iter().any(|p| can_compute(p) && is_timed(p))
                }
            };
            assert!(holds, "{what}: {reason}");
            if !reached.contains(&outcome) {
                reached.push(outcome);
            }
        }
    }
    for outcome in every_queue_outcome() {
        assert!(reached.contains(&outcome), "{outcome:?} was never reached");
    }
}

/// A device whose only families that can compute are COMPUTE-only without timestamps takes
/// one as the last resort: `auto` and `compute` warn, `graphics` does not.
#[test]
fn an_untimed_compute_only_family_is_the_last_resort() {
    use tuning::QueueFamily::{Auto, Compute, Graphics};
    let mut families = [
        queue_family(vk::QueueFlags::GRAPHICS),
        queue_family(vk::QueueFlags::COMPUTE),
    ];
    families[1].timestamp_valid_bits = 0;
    for setting in [Auto, Compute] {
        assert_eq!(
            VulkanBackend::pick_queue_family(&families, setting),
            Some((1, QueueOutcome::OnlyUntimed)),
            "{setting:?}"
        );
        assert!(QueueOutcome::OnlyUntimed.warns(setting), "{setting:?}");
    }
    assert_eq!(
        VulkanBackend::pick_queue_family(&families, Graphics),
        Some((1, QueueOutcome::NoUniversalFamily))
    );
    assert!(!QueueOutcome::NoUniversalFamily.warns(Graphics));
}

#[test]
fn a_family_that_cannot_compute_is_never_picked() {
    let families = [
        queue_family(vk::QueueFlags::GRAPHICS),
        queue_family(vk::QueueFlags::TRANSFER),
    ];
    for (_, setting) in tuning::QueueFamily::ALL {
        assert_eq!(VulkanBackend::pick_queue_family(&families, setting), None);
    }
}

/// One entry per physical GPU: a repeated UUID is the same card seen through a second ICD
/// (two AMD driver packages listed each GPU twice on the Windows dev box), so only its first
/// entry keeps an index. An entry with no UUID is never treated as a duplicate.
#[test]
fn distinct_devices_drops_repeated_uuids() {
    let (a, b) = (Some([1u8; vk::UUID_SIZE]), Some([2u8; vk::UUID_SIZE]));
    // The dev box: dGPU, dGPU, iGPU, iGPU.
    assert_eq!(distinct_devices(&[a, a, b, b]), vec![0, 2]);
    // Order is kept, and the first of each UUID wins wherever its twin sits.
    assert_eq!(distinct_devices(&[b, a, b]), vec![0, 1]);
    assert_eq!(distinct_devices(&[None, None, a]), vec![0, 1, 2]);
    assert_eq!(distinct_devices(&[]), Vec::<usize>::new());
}

/// `INFR_DEV` index resolution (no GPU needed). Now the SINGLE device-selection env, it can hold
/// `metal`/`cpu` — the Vulkan reader must TOLERATE those (fall back to the discrete default,
/// `None`) rather than hard-erroring — while still hard-erroring on an out-of-range/garbage
/// Vulkan index (typo protection preserved).
#[test]
fn infr_dev_index_tolerates_non_vulkan_specs() {
    // Unset / empty → discrete default.
    assert_eq!(resolve_infr_dev_index(None).unwrap(), None);
    assert_eq!(resolve_infr_dev_index(Some("")).unwrap(), None);
    assert_eq!(resolve_infr_dev_index(Some("  ")).unwrap(), None);
    // metal / cpu (case-insensitive) → tolerated, discrete default (NOT an error).
    assert_eq!(resolve_infr_dev_index(Some("metal")).unwrap(), None);
    assert_eq!(resolve_infr_dev_index(Some("cpu")).unwrap(), None);
    assert_eq!(resolve_infr_dev_index(Some("Metal")).unwrap(), None);
    assert_eq!(resolve_infr_dev_index(Some("CPU")).unwrap(), None);
    // Valid Vulkan indices (VulkanN / bare N), case-insensitive.
    assert_eq!(resolve_infr_dev_index(Some("Vulkan0")).unwrap(), Some(0));
    assert_eq!(resolve_infr_dev_index(Some("vulkan1")).unwrap(), Some(1));
    assert_eq!(resolve_infr_dev_index(Some("1")).unwrap(), Some(1));
    // Unparseable Vulkan spec → HARD ERROR.
    assert!(resolve_infr_dev_index(Some("VulkanX")).is_err());
    // Out-of-range → HARD ERROR (typo protection), against the listing it is matched with.
    let ids = [gpu(DISCRETE, 1, "A"), gpu(DISCRETE, 2, "B")];
    let err = resolve_device(Some(99), &ids, &ids, "INFR_DEV/--dev `Vulkan99`")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("no such Vulkan device") && err.contains("Vulkan1=B"),
        "{err}"
    );
}

/// A `Config` built as a VALUE reaches `pick_device`: `device.dev` is threaded in
/// as a parameter, so the two consumers of the one raw string (`infr-cli`'s `parse_dev_spec`
/// and this crate's index resolver) each keep their own parse and neither reads the
/// environment. No GPU needed — this pins the plumbing, `dev_from_config_selects_the_device`
/// below pins the effect.
#[test]
fn config_device_dev_feeds_the_index_resolver() {
    let spec = |v: Option<&str>| {
        let mut cfg = Config::default();
        cfg.device.dev = v.map(str::to_string);
        resolve_infr_dev_index(cfg.device.dev.as_deref())
    };
    assert_eq!(spec(None).unwrap(), None, "unset ⇒ the discrete default");
    assert_eq!(spec(Some("Vulkan1")).unwrap(), Some(1));
    assert_eq!(
        spec(Some("metal")).unwrap(),
        None,
        "tolerated, not an error"
    );
    assert!(spec(Some("VulkanX")).is_err(), "typo protection preserved");
}

/// Backends built one after another get the one value `init_once` created first: the shared
/// instance is created once per process, not once per backend.
#[test]
fn init_once_creates_once_for_sequential_callers() {
    let (cell, creating) = (OnceLock::new(), Mutex::new(()));
    let calls = AtomicUsize::new(0);
    let first: *const usize =
        init_once(
            &cell,
            &creating,
            || Ok(calls.fetch_add(1, Ordering::SeqCst)),
        )
        .unwrap();
    for _ in 0..30 {
        let again = init_once(
            &cell,
            &creating,
            || Ok(calls.fetch_add(1, Ordering::SeqCst)),
        );
        assert!(std::ptr::eq(again.unwrap(), first));
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

/// Backends built at once on several threads still create it once, and all get that one.
#[test]
fn init_once_creates_once_for_concurrent_callers() {
    const THREADS: usize = 8;
    let (cell, creating) = (OnceLock::new(), Mutex::new(()));
    let calls = AtomicUsize::new(0);
    let start = std::sync::Barrier::new(THREADS);
    let got: Vec<usize> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                s.spawn(|| {
                    start.wait();
                    let v = init_once(&cell, &creating, || {
                        // Long enough for every thread to reach the cell while it is empty.
                        std::thread::sleep(std::time::Duration::from_millis(50));
                        Ok(calls.fetch_add(1, Ordering::SeqCst))
                    })
                    .unwrap();
                    v as *const usize as usize
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(got.iter().all(|&p| p == got[0]), "{got:?}");
}

/// A failed creation (no loader, no driver) is not kept: the next caller creates again.
#[test]
fn init_once_does_not_keep_a_failure() {
    let (cell, creating) = (OnceLock::new(), Mutex::new(()));
    let failed: Result<&u32> = init_once(&cell, &creating, || Err(be("no driver")));
    assert!(failed.is_err());
    assert!(cell.get().is_none());
    assert_eq!(*init_once(&cell, &creating, || Ok(7)).unwrap(), 7);
    assert_eq!(*init_once(&cell, &creating, || Ok(8)).unwrap(), 7);
}

/// The crate creates one `VkInstance` and never destroys it or an instance-level child object
/// (see `SharedVk`): a second creation would bring back an instance per backend, and a
/// destruction would free the instance under every live backend, or need the lock it is
/// shared without. A text scan of the crate's `src/`: a destroy function's name anywhere (a
/// call, a path such as `Instance::name` passed as a value, or the raw function-table field)
/// fails it, and so does the creation function's name anywhere but the one call and the line
/// holding its error text. It cannot see a name built by a macro, nor anything outside
/// `src/`. The names are assembled at run time, so this test does not match itself.
///
/// GPU-free tests cover `init_once` and this scan, not that `shared_vk` reaches the instance
/// through `init_once`; only the ignored GPU test `many_backends_keep_their_device` covers that
/// wiring.
#[test]
fn the_shared_instance_is_never_destroyed() {
    fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read src dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                rust_files(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    assert!(
        files.iter().any(|f| f.ends_with("lib.rs")),
        "scanned no lib.rs under {}",
        src.display()
    );
    let lines_where = |is_hit: &dyn Fn(&str) -> bool| -> Vec<String> {
        let mut hits = Vec::new();
        for f in &files {
            let text = std::fs::read_to_string(f).expect("read source");
            for (n, line) in text.lines().enumerate() {
                if is_hit(line) {
                    hits.push(format!("{}:{}", f.display(), n + 1));
                }
            }
        }
        hits
    };
    let name = |verb: &str, what: &str| format!("{verb}_{what}");
    let create = name("create", "instance");
    let (call, error_text) = (format!("{create}("), format!("\"{create}: "));
    let created = lines_where(&|l| l.contains(&call));
    assert_eq!(
        created.len(),
        1,
        "one instance creation, in `create_shared_vk`: {created:?}"
    );
    // Any other mention: the function table's field (`fp_v1_0().name`), a path used as a value.
    let stray =
        lines_where(&|l| l.contains(&create) && !l.contains(&call) && !l.contains(&error_text));
    assert!(stray.is_empty(), "{create}: {stray:?}");
    for what in [
        "instance",
        "debug_utils_messenger",
        "debug_report_callback",
        "surface",
    ] {
        let destroy = name("destroy", what);
        let hits = lines_where(&|l| l.contains(&destroy));
        assert!(hits.is_empty(), "{destroy}: {hits:?}");
    }
}

const DISCRETE: vk::PhysicalDeviceType = vk::PhysicalDeviceType::DISCRETE_GPU;

const INTEGRATED: vk::PhysicalDeviceType = vk::PhysicalDeviceType::INTEGRATED_GPU;

const CPU: vk::PhysicalDeviceType = vk::PhysicalDeviceType::CPU;

/// A listed device of class `kind` whose UUID is `tag` repeated.
pub(super) fn gpu(kind: vk::PhysicalDeviceType, tag: u8, name: &str) -> DeviceId {
    DeviceId {
        kind,
        uuid: Some([tag; vk::UUID_SIZE]),
        name: name.into(),
    }
}

/// A CPU device (llvmpipe) takes no `VulkanN` index, wherever the loader puts it, and the
/// UUID dedupe still applies to what is left. The laptop this was found on enumerates
/// Intel iGPU, llvmpipe, MX550; llama.cpp lists only the two GPUs.
#[test]
fn listed_devices_leave_out_cpu_devices() {
    let (igpu, cpu, dgpu) = (
        gpu(INTEGRATED, 1, "Intel"),
        gpu(CPU, 2, "llvmpipe"),
        gpu(DISCRETE, 3, "MX550"),
    );
    let raw = [igpu.clone(), cpu.clone(), dgpu.clone()];
    assert_eq!(listed_devices(&raw), vec![0, 2]);
    assert_eq!(
        listed_devices(std::slice::from_ref(&cpu)),
        Vec::<usize>::new()
    );
    // The dedupe runs over the GPUs: a repeated GPU UUID is still dropped.
    assert_eq!(listed_devices(&[cpu, dgpu.clone(), igpu, dgpu]), vec![1, 2]);
}

/// A snapshot device that has since dropped out of the enumeration is an error naming it —
/// never the device that slid into its position (on the laptop, llvmpipe took `Vulkan1` when
/// the MX550 vanished). Covers an index request and the discrete default.
#[test]
fn a_snapshot_device_that_vanished_is_an_error() {
    let snap = [gpu(INTEGRATED, 1, "Intel"), gpu(DISCRETE, 3, "MX550")];
    let later = [gpu(INTEGRATED, 1, "Intel"), gpu(INTEGRATED, 4, "Other")];
    for req in [Some(1), None] {
        assert_eq!(resolve_device(req, &snap, &snap, "r").unwrap(), (1, 1));
        let err = resolve_device(req, &snap, &later, "r")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("MX550")
                && err.contains(&"03".repeat(vk::UUID_SIZE))
                && err.contains("no longer enumerated"),
            "{err}"
        );
    }
}

/// Two indices never alias one GPU. With `[A, B, C]` first seen, `B` bound as `Vulkan1`, and
/// then `A` dropping out, `Vulkan0` must fail rather than take position 0, which is `B` now:
/// the multi-device paths (`infr multi`, the pipeline and expert-parallel backends) would
/// otherwise put two "devices" on one GPU.
#[test]
fn an_index_never_aliases_another_snapshot_device() {
    let (a, b, c) = (
        gpu(DISCRETE, 1, "A"),
        gpu(DISCRETE, 2, "B"),
        gpu(DISCRETE, 3, "C"),
    );
    let snap = [a, b.clone(), c.clone()];
    let later = [b, c];
    assert_eq!(resolve_device(Some(1), &snap, &later, "r").unwrap(), (1, 0));
    let err = resolve_device(Some(0), &snap, &later, "r")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("no longer enumerated") && err.contains(" A "),
        "{err}"
    );
    assert_eq!(resolve_device(Some(2), &snap, &later, "r").unwrap(), (2, 1));
    // Past the snapshot is no such device, even where today's listing is longer.
    let err = resolve_device(Some(3), &snap, &snap, "r")
        .unwrap_err()
        .to_string();
    assert!(err.contains("no such Vulkan device"), "{err}");
}

/// The normal case: a snapshot device is found by UUID wherever it now sits.
#[test]
fn a_snapshot_device_is_found_after_a_reorder() {
    let (a, b) = (gpu(INTEGRATED, 1, "Intel"), gpu(DISCRETE, 3, "MX550"));
    let snap = [a.clone(), b.clone()];
    let reordered = [b, a];
    assert_eq!(
        resolve_device(Some(0), &snap, &reordered, "r").unwrap(),
        (0, 1)
    );
    assert_eq!(
        resolve_device(Some(1), &snap, &reordered, "r").unwrap(),
        (1, 0)
    );
    assert_eq!(
        resolve_device(None, &snap, &reordered, "r").unwrap(),
        (1, 0)
    );
}

/// A device without a UUID keeps its position only while the same kind of device (no UUID,
/// same class and name) is still there. Snapshot `[X, A]` with today's `[A]` must not make
/// `Vulkan0` a second name for `A`, and another UUID-less device in its place is not it either.
#[test]
fn a_device_without_a_uuid_never_aliases_another() {
    let anon = |name: &str| DeviceId {
        uuid: None,
        ..gpu(DISCRETE, 0, name)
    };
    let a = gpu(DISCRETE, 1, "A");
    let snap = [anon("X"), a.clone()];
    assert_eq!(resolve_device(Some(0), &snap, &snap, "r").unwrap(), (0, 0));
    let later = [a.clone()];
    let err = resolve_device(Some(0), &snap, &later, "r")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("X (no UUID, position 0) is no longer enumerated"),
        "{err}"
    );
    assert_eq!(resolve_device(Some(1), &snap, &later, "r").unwrap(), (1, 0));
    assert!(resolve_device(Some(0), &snap, &[anon("Y"), a], "r").is_err());
}

/// A process whose GPUs have all gone gets the error naming the device it had, not the
/// generic "no devices" one, which the bench harness turns into a skip; only a process that
/// never listed a GPU gets that.
#[test]
fn an_empty_listing_after_the_snapshot_names_the_gone_device() {
    let cell = OnceLock::new();
    let none: [DeviceId; 0] = [];
    let msg = |r: Result<(usize, usize)>| r.unwrap_err().to_string();
    let never = msg(VulkanBackend::pick_device(&cell, &none, None, None));
    assert!(never.ends_with("no Vulkan physical devices"), "{never}");
    let gpu0 = gpu(DISCRETE, 3, "MX550");
    VulkanBackend::pick_device(&cell, std::slice::from_ref(&gpu0), None, None).unwrap();
    for (explicit, spec) in [(None, None), (None, Some("Vulkan0")), (Some(0), None)] {
        let gone = msg(VulkanBackend::pick_device(&cell, &none, explicit, spec));
        assert!(
            gone.contains("the selected Vulkan device MX550")
                && gone.contains("no longer enumerated"),
            "{gone}"
        );
    }
}

/// What a listing reports once a snapshot exists: snapshot indices, stable after a dropout.
/// The gone device is left out and its index is not reused, so each index shown is one
/// `--dev` and `new_on` bind to the same device.
#[test]
fn listing_indices_stay_stable_after_a_dropout() {
    let (a, b, c) = (
        gpu(DISCRETE, 1, "A"),
        gpu(DISCRETE, 2, "B"),
        gpu(DISCRETE, 3, "C"),
    );
    let snap = [a.clone(), b.clone(), c.clone()];
    assert_eq!(
        snapshot_positions(&snap, &snap),
        vec![(0, 0), (1, 1), (2, 2)]
    );
    assert_eq!(
        snapshot_positions(&snap, &[b.clone(), c.clone()]),
        vec![(1, 0), (2, 1)]
    );
    // A device the snapshot never saw takes no index.
    let d = gpu(DISCRETE, 4, "D");
    assert_eq!(snapshot_positions(&snap, &[d, c, b]), vec![(1, 2), (2, 1)]);
}

/// The first non-empty listing is the snapshot, and a later listing does not replace it; an
/// empty one is not taken.
#[test]
fn the_first_non_empty_listing_is_the_snapshot() {
    let cell = OnceLock::new();
    let (a, b) = (gpu(DISCRETE, 1, "A"), gpu(DISCRETE, 2, "B"));
    assert!(device_snapshot(&cell, &[]).is_empty());
    assert!(cell.get().is_none(), "an empty listing must not be taken");
    assert_eq!(
        device_snapshot(&cell, &[a.clone(), b.clone()]),
        [a.clone(), b.clone()]
    );
    assert_eq!(device_snapshot(&cell, std::slice::from_ref(&b)), [a, b]);
}

/// `pick_device` maps each request onto the snapshot index it asks for, and names it in the
/// errors: `INFR_DEV=VulkanN` is `N`, `new_on(N)` is `N` whatever `INFR_DEV` says, anything
/// else (unset, `metal`, `cpu`) the discrete default.
#[test]
fn pick_device_maps_each_request_to_its_index() {
    let cell = OnceLock::new();
    let (a, b) = (gpu(INTEGRATED, 1, "A"), gpu(DISCRETE, 2, "B"));
    let ids = [a.clone(), b];
    let pick = |explicit, spec| VulkanBackend::pick_device(&cell, &ids, explicit, spec);
    assert_eq!(pick(None, Some("Vulkan0")).unwrap(), (0, 0));
    assert_eq!(pick(None, Some("vulkan1")).unwrap(), (1, 1));
    assert_eq!(
        pick(Some(0), Some("Vulkan1")).unwrap(),
        (0, 0),
        "new_on wins"
    );
    assert_eq!(pick(None, None).unwrap(), (1, 1), "the discrete default");
    assert_eq!(pick(None, Some("metal")).unwrap(), (1, 1));
    let err = |explicit, spec| pick(explicit, spec).unwrap_err().to_string();
    assert!(err(None, Some("Vulkan5")).contains("INFR_DEV/--dev `Vulkan5`: no such"));
    assert!(err(Some(5), None).contains("VulkanBackend::new_on(5): no such"));
    assert!(err(None, Some("VulkanX")).contains("expected `VulkanN`"));
    // The default's label shows once its device is gone.
    let gone = VulkanBackend::pick_device(&cell, std::slice::from_ref(&a), None, None);
    let msg = gone.unwrap_err().to_string();
    assert!(
        msg.contains("the default Vulkan device: the selected"),
        "{msg}"
    );
}

/// A driver's name that fills its array with no terminator is not read past it.
#[test]
fn an_unterminated_device_name_is_not_read_past_its_array() {
    let mut props = vk::PhysicalDeviceProperties::default();
    props.device_name.fill(b'a' as std::ffi::c_char);
    props.pipeline_cache_uuid.fill(b'b');
    assert_eq!(device_name(&props), "");
    props.device_name[3] = 0;
    assert_eq!(device_name(&props), "aaa");
}

/// An extension is matched by its whole name, and an unterminated entry matches nothing.
#[test]
fn an_extension_is_listed_by_its_whole_name() {
    let mut ext = vk::ExtensionProperties::default();
    for (dst, src) in ext.extension_name.iter_mut().zip(b"VK_KHR_x") {
        *dst = *src as std::ffi::c_char;
    }
    assert!(lists_extension(&[ext], c"VK_KHR_x"));
    assert!(!lists_extension(&[ext], c"VK_KHR_"));
    assert!(!lists_extension(&[], c"VK_KHR_x"));
    ext.extension_name.fill(b'a' as std::ffi::c_char);
    assert!(!lists_extension(&[ext], c"VK_KHR_x"));
}
