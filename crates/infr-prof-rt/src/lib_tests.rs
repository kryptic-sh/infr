use super::*;
use crate::device::{DEVICE_REPORT_ARMED, GPU, GPU_NONFINITE, UNTIMED_REPLAYS, untimed_replays};
use crate::report::{
    DeviceNotes, PROFILE_OUT, device_report_note, json_escape, profile_out, write_json,
    write_json_to, write_report, write_report_section,
};
use crate::span::{DROPPED, MAX_SITES, collect, global, run_at_exit_guarded};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::Ordering::Relaxed;

/// Serializes the tests that read or clear the process-global device aggregate.
static GPU_LOCK: Mutex<()> = Mutex::new(());

/// Serializes tests that mutate the process-global site registry (`global().names`), so one
/// test padding `names` up to `MAX_SITES` can never make another test's sites register past
/// the cap. Held across each such test's registration + `collect`.
static REG_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn nesting_and_recursion() {
    let _reg = REG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    static OUTER: Site = Site::new("m", "outer");
    static INNER: Site = Site::new("m", "inner");
    static REC: Site = Site::new("m", "rec");

    fn rec(n: u32) {
        let _g = enter(&REC);
        std::thread::sleep(std::time::Duration::from_millis(2));
        if n > 0 {
            rec(n - 1);
        }
    }
    {
        let _o = enter(&OUTER);
        {
            let _i = enter(&INNER);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    let recursion_started = std::time::Instant::now();
    rec(2);
    let recursion_elapsed = recursion_started.elapsed().as_nanos() as u64;

    let (rows, _, _) = collect();
    let get = |n: &str| rows.iter().find(|r| r.name == format!("m::{n}")).unwrap();
    let outer = get("outer");
    let inner = get("inner");
    let rec = get("rec");
    assert_eq!(outer.count, 1);
    assert_eq!(inner.count, 1);
    assert_eq!(rec.count, 3);
    // outer's self excludes inner's time
    assert!(outer.self_ns < outer.total_ns);
    assert!(inner.total_ns >= 5_000_000);
    assert!(outer.total_ns >= inner.total_ns);
    // Recursion: the inclusive total is counted ONCE at the outermost frame, so it can never
    // exceed the wall time of the `rec(2)` call it nests inside. Counting each of the three
    // levels would report about three times that. Bounding against the MEASURED elapsed time
    // rather than a constant is what makes this hold on a loaded runner: a fixed ceiling is an
    // assertion about how fast the machine sleeps, and `thread::sleep` overshoots freely.
    assert!(
        rec.total_ns <= recursion_elapsed,
        "inclusive total {} ns exceeds the {} ns the call itself took — levels double-counted",
        rec.total_ns,
        recursion_elapsed
    );
    assert!(rec.total_ns >= 6_000_000);
    assert!(rec.self_ns >= 6_000_000 && rec.self_ns <= rec.total_ns);
}

#[test]
fn json_strings_escape_control_characters() {
    assert_eq!(
        json_escape("a\"b\\c\nd\te\u{1}"),
        "a\\\"b\\\\c\\nd\\te\\u0001"
    );
}

#[test]
fn gpu_sort_total_cmp_no_nan_panic() {
    // Same comparator report() uses. A NaN `us` (bad timestamp delta) must NOT panic —
    // partial_cmp().unwrap() would abort the atexit reporter; total_cmp is a total order.
    let mut gpu: Vec<(String, f64, u64)> = vec![
        ("a".to_string(), 1.0, 1),
        ("nan".to_string(), f64::NAN, 1),
        ("b".to_string(), 2.0, 1),
    ];
    gpu.sort_by(|a, b| b.1.total_cmp(&a.1));
    assert_eq!(gpu.len(), 3);
}

#[test]
fn dropped_bucket_counts_over_cap() {
    let _reg = REG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Pad the registry to the cap so the next site's id lands at MAX_SITES (over-cap), then
    // restore it so serialized sibling tests still register below the cap.
    let saved_len = {
        let mut names = global().names.lock().unwrap_or_else(|e| e.into_inner());
        let saved = names.len();
        if names.len() < MAX_SITES {
            names.resize(MAX_SITES, ("", ""));
        }
        saved
    };
    static OVER: Site = Site::new("m", "over_cap");
    let before = DROPPED.load(Relaxed);
    {
        let _g = enter(&OVER);
    }
    assert_eq!(
        DROPPED.load(Relaxed),
        before + 1,
        "one over-cap enter must bump the dropped counter"
    );
    // collect() surfaces the aggregate as a single count-only `[dropped]` row.
    let (rows, _, _) = collect();
    let d = rows
        .iter()
        .find(|r| r.name == "[dropped]")
        .expect("[dropped] row present");
    assert!(d.count >= 1 && d.total_ns == 0 && d.self_ns == 0);
    // Restore the registry (drops the padding and OVER's over-cap registration).
    global()
        .names
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .truncate(saved_len);
}

/// A non-finite device time (a bad timestamp delta) never reaches the totals: the report's
/// percentages stay finite and the JSON carries no bare `NaN`/`inf`, which is not JSON.
#[test]
fn a_non_finite_device_time_does_not_poison_the_report() {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    gpu_reset();
    gpu_add("op_a", 30.0, 3);
    gpu_add("op_bad", f64::NAN, 1);
    gpu_add("op_bad", f64::INFINITY, 1);
    gpu_add("op_b", 10.0, 1);
    let gpu = GPU.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let dropped = GPU_NONFINITE.load(Relaxed);
    gpu_reset();
    assert_eq!(GPU_NONFINITE.load(Relaxed), 0, "reset clears the tally");

    let mut out = Vec::new();
    let wrote = write_report(
        &mut out,
        &[],
        &gpu,
        DeviceNotes {
            armed: true,
            untimed: 0,
            metal_untimed: 0,
            nonfinite: dropped,
        },
        1,
        1_000,
    )
    .unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(wrote);
    assert_eq!(dropped, 2);
    assert!(text.contains("dropped 2 device samples"), "{text}");
    assert!(!text.contains("NaN") && !text.contains("inf"), "{text}");
    assert!(text.contains(" 75.00%"), "{text}");
    assert!(text.contains(" 25.00%"), "{text}");

    let path = std::env::temp_dir().join(format!(
        "infr-prof-rt-nonfinite-{}.json",
        std::process::id()
    ));
    write_json(&path, &[], &gpu, 0, dropped, 1, 1_000).unwrap();
    let json = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(!json.contains("NaN") && !json.contains("inf"), "{json}");
}

/// A run whose only device samples were non-finite still reports that it dropped them.
#[test]
fn write_report_mentions_dropped_samples_when_nothing_else_is_there() {
    let mut out = Vec::new();
    let notes = DeviceNotes {
        armed: false,
        untimed: 0,
        metal_untimed: 0,
        nonfinite: 2,
    };
    let wrote = write_report(&mut out, &[], &[], notes, 1, 1_000).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(wrote, "{text:?}");
    assert!(text.contains("dropped 2 device samples"), "{text}");
}

/// The one-line note says why the device section is empty or short, and stays silent when
/// profiling was never asked for or nothing is missing.
#[test]
fn device_report_note_explains_an_empty_or_short_table() {
    assert_eq!(
        device_report_note(false, false, 7, 0),
        None,
        "never asked for"
    );
    assert_eq!(
        device_report_note(false, false, 0, 7),
        None,
        "never asked for (metal)"
    );
    assert_eq!(
        device_report_note(true, true, 0, 0),
        None,
        "nothing missing"
    );
    let empty_replay = device_report_note(true, false, 7, 0).unwrap();
    assert!(empty_replay.starts_with("== per-op device report: empty."));
    assert!(empty_replay.contains("7 replayed forwards ran from the replay tape"));
    assert!(empty_replay.contains("carries no timestamps"));
    assert!(empty_replay.contains("INFR_SEAM_REPLAY=0"));
    let empty_other = device_report_note(true, false, 0, 0).unwrap();
    assert!(empty_other.starts_with("== per-op device report: empty."));
    assert!(!empty_other.contains("replay"));
    let short = device_report_note(true, true, 3, 0).unwrap();
    assert!(short.contains("3 replayed forwards are not in this table"));
    assert!(short.contains("carries no timestamps"));
    assert!(short.contains("INFR_SEAM_REPLAY=0"));

    let metal_short = device_report_note(true, true, 0, 4).unwrap();
    assert!(metal_short.contains("4 replayed forwards are not in this table"));
    assert!(metal_short.contains("recorded token is attributed and replayed ones are not"));
    assert!(!metal_short.contains("carries no timestamps"));
    assert!(metal_short.contains("INFR_SEAM_REPLAY=0"));
    let metal_empty = device_report_note(true, false, 0, 4).unwrap();
    assert!(metal_empty.starts_with("== per-op device report: empty."));
    assert!(metal_empty.contains("4 replayed forwards ran on Metal without walking ops"));
    assert!(metal_empty.contains("only the recorded token is attributed"));
    assert!(!metal_empty.contains("carries no timestamps"));
    assert!(metal_empty.contains("INFR_SEAM_REPLAY=0"));

    let mixed_short = device_report_note(true, true, 2, 3).unwrap();
    assert!(mixed_short.contains("5 replayed forwards are not in this table"));
    assert!(mixed_short.contains("2 Vulkan"));
    assert!(mixed_short.contains("3 Metal"));
    let mixed_empty = device_report_note(true, false, 2, 3).unwrap();
    assert!(mixed_empty.contains("5 replayed forwards were not timed"));

    for line in [
        empty_replay,
        empty_other,
        short,
        metal_short,
        metal_empty,
        mixed_short,
        mixed_empty,
    ] {
        assert!(!line.contains('\n'), "one line: {line:?}");
    }
}

/// The notice fires once per process per backend kind, and every call counts its replays into the
/// window that [`gpu_reset`] clears with the aggregate.
#[test]
fn untimed_replay_notice_fires_once_and_counts_every_step() {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let armed_before = DEVICE_REPORT_ARMED.load(Relaxed);
    gpu_reset();
    assert!(
        note_untimed_replay(1),
        "the first Vulkan replay asks for the notice"
    );
    assert!(!note_untimed_replay(4), "later Vulkan replays do not");
    assert!(
        note_metal_untimed_replay(2),
        "the first Metal replay asks for its own notice independently"
    );
    assert!(!note_metal_untimed_replay(3), "later Metal replays do not");
    assert_eq!(untimed_replays_for(UntimedReplayKind::Vulkan), 5);
    assert_eq!(untimed_replays_for(UntimedReplayKind::Metal), 5);
    assert_eq!(untimed_replays(), 10);
    assert!(
        DEVICE_REPORT_ARMED.load(Relaxed),
        "a noted replay arms the report"
    );
    gpu_reset();
    assert_eq!(
        UNTIMED_REPLAYS[0].load(Relaxed),
        0,
        "Vulkan count resets with the aggregate"
    );
    assert_eq!(
        UNTIMED_REPLAYS[1].load(Relaxed),
        0,
        "Metal count resets with the aggregate"
    );
    assert!(
        !note_untimed_replay(2),
        "Vulkan still once per process after a reset"
    );
    assert!(
        !note_metal_untimed_replay(6),
        "Metal still once per process after a reset"
    );
    assert_eq!(untimed_replays_for(UntimedReplayKind::Vulkan), 2);
    assert_eq!(untimed_replays_for(UntimedReplayKind::Metal), 6);
    assert_eq!(untimed_replays(), 8);
    // Leave nothing for this test binary's own exit report to print.
    gpu_reset();
    DEVICE_REPORT_ARMED.store(armed_before, Relaxed);
}

fn report_text(
    gpu: &[(String, f64, u64)],
    armed: bool,
    untimed: u64,
    metal_untimed: u64,
) -> (bool, String) {
    let mut out = Vec::new();
    let wrote = write_report(
        &mut out,
        &[],
        gpu,
        DeviceNotes {
            armed,
            untimed,
            metal_untimed,
            nonfinite: 0,
        },
        1,
        1_000,
    )
    .unwrap();
    (wrote, String::from_utf8(out).unwrap())
}

/// Armed, the report prints its note even with nothing timed: in place of the device table
/// when that is empty, under it when it has rows. Never armed and empty, it prints nothing,
/// which is also what keeps [`report`] from writing its JSON.
#[test]
fn write_report_says_why_an_armed_device_section_is_empty() {
    assert_eq!(report_text(&[], false, 0, 0), (false, String::new()));
    let (wrote, text) = report_text(&[], true, 0, 0);
    assert!(wrote);
    assert!(
        text.contains("== per-op device report: empty. No dispatch was device-timed"),
        "{text}"
    );
    let (wrote, text) = report_text(&[], true, 4, 0);
    assert!(wrote);
    assert!(text.contains("empty. 4 replayed forwards ran"), "{text}");
    let (wrote, text) = report_text(&[("add".to_string(), 2.0, 1)], true, 3, 0);
    assert!(wrote);
    let table = text.find("== per-op device report: 1 ops").expect(&text);
    let note = text
        .find("(3 replayed forwards are not in this table")
        .expect(&text);
    assert!(table < note, "the note follows the table: {text}");

    let (wrote, text) = report_text(&[("Linear".to_string(), 5.0, 1)], true, 0, 4);
    assert!(wrote);
    let table = text.find("== per-op device report: 1 ops").expect(&text);
    let note = text
        .find("(4 replayed forwards are not in this table: on Metal the recorded token is")
        .expect(&text);
    assert!(table < note, "the Metal note follows the table: {text}");
}

/// The JSON carries the untimed count beside the two tables, so a run that timed nothing
/// still says how much it missed.
#[test]
fn write_json_carries_the_untimed_replay_count() {
    let path =
        std::env::temp_dir().join(format!("infr-prof-rt-untimed-{}.json", std::process::id()));
    write_json(&path, &[], &[], 7, 0, 1, 1_000).unwrap();
    let json = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(json.contains("\"untimed_replays\": 7,"), "{json}");
}

/// `prof.out` reaches the reporter by being PUSHED at startup — the report itself
/// never touches the environment. Round-trips the installed value, including the "unset =
/// stderr only" state; a non-empty value is what makes [`report`] write its JSON.
#[test]
fn profile_out_is_pushed_not_read_from_the_environment() {
    assert_eq!(profile_out(), None, "nothing installed by default");
    set_profile_out(Some(Path::new("/tmp/infr-profile.json")));
    assert_eq!(
        profile_out().as_deref(),
        Some(Path::new("/tmp/infr-profile.json"))
    );
    // The `INFR_PROF_OUT=` grammar: an empty path is stored, and `report` treats it as off.
    set_profile_out(Some(Path::new("")));
    assert_eq!(profile_out().as_deref(), Some(Path::new("")));
    set_profile_out(None);
    assert_eq!(profile_out(), None);
}

#[test]
fn write_json_propagates_flush_errors() {
    struct FailOnFlush {
        buf: Vec<u8>,
    }
    impl std::io::Write for FailOnFlush {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.buf.extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "injected flush error",
            ))
        }
    }

    let mut writer = std::io::BufWriter::new(FailOnFlush { buf: Vec::new() });
    let err = write_json_to(&mut writer, &[], &[], 0, 0, 1, 1_000)
        .expect_err("write_json_to must flush and propagate flush errors");
    assert_eq!(err.kind(), std::io::ErrorKind::WriteZero);
    assert!(err.to_string().contains("injected flush error"), "{err}");
}

/// A dependent crate's section runs from `report` with the report's own writer, and only once one
/// is installed: with none, or with a section that wrote nothing, it reports that it wrote nothing
/// so `report` can still decide to print nothing at all.
#[test]
fn a_registered_report_section_writes_into_the_report_once() {
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    fn probe(out: &mut dyn std::io::Write) -> bool {
        CALLS.fetch_add(1, Relaxed);
        let _ = writeln!(out, "[section] probe");
        true
    }
    fn silent(_out: &mut dyn std::io::Write) -> bool {
        false
    }

    let mut out = Vec::new();
    assert!(
        !write_report_section(&mut out),
        "nothing is registered before a crate asks for a section"
    );
    assert!(out.is_empty());

    set_report_section(probe);
    assert!(write_report_section(&mut out));
    assert_eq!(CALLS.load(Relaxed), 1, "the section runs once per report");
    assert_eq!(String::from_utf8(out).unwrap(), "[section] probe\n");

    set_report_section(silent);
    assert!(
        !write_report_section(&mut Vec::new()),
        "a section that wrote nothing says so"
    );
}

#[test]
fn atexit_guard_catches_panics_and_collect_recovers_from_poison() {
    run_at_exit_guarded(|| panic!("must never unwind across extern \"C\""));

    let _reg = REG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g = global();
    let _ = std::panic::catch_unwind(|| {
        let _names = g.names.lock().unwrap_or_else(|e| e.into_inner());
        panic!("poison names");
    });
    let _ = std::panic::catch_unwind(|| {
        let _tables = g.tables.lock().unwrap_or_else(|e| e.into_inner());
        panic!("poison tables");
    });
    let _ = std::panic::catch_unwind(|| {
        let _out = PROFILE_OUT.lock().unwrap_or_else(|e| e.into_inner());
        panic!("poison profile_out");
    });
    let _ = collect();
    let _ = profile_out();
}
