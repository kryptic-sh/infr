//! The time a chat template may render for, with a limit short enough to wait for, and what becomes
//! of the worker when the program that started it ends or loses its file first. See
//! `render_worker.rs` for why this file has a `main` of its own.

mod harness;

use std::time::{Duration, Instant};

use infr_chat::worker::init_with_time_limit;
use infr_chat::{RenderError, ThinkingVars, render_probe, render_template};
use serde_json::Value;

const LIMIT: Duration = Duration::from_secs(3);

/// Makes this binary the program a case starts: it renders the template that follows.
#[cfg(target_os = "linux")]
const RENDER_ARG: &str = "render";

const CASES: &[(&str, fn())] = &[
    (
        "a_render_without_end_is_an_error_at_the_limit",
        a_render_without_end_is_an_error_at_the_limit,
    ),
    (
        "a_probe_s_render_ends_at_the_probe_s_deadline",
        a_probe_s_render_ends_at_the_probe_s_deadline,
    ),
    #[cfg(target_os = "linux")]
    (
        "a_used_worker_lost_late_gives_the_render_no_more_time",
        a_used_worker_lost_late_gives_the_render_no_more_time,
    ),
    #[cfg(target_os = "linux")]
    (
        "a_worker_ends_with_its_program_in_the_middle_of_a_render",
        a_worker_ends_with_its_program_in_the_middle_of_a_render,
    ),
    #[cfg(target_os = "linux")]
    (
        "a_program_whose_file_is_gone_still_renders",
        a_program_whose_file_is_gone_still_renders,
    ),
];

fn main() {
    init_with_time_limit(LIMIT);
    #[cfg(target_os = "linux")]
    if std::env::args().nth(1).as_deref() == Some(RENDER_ARG) {
        let mut args = std::env::args().skip(2);
        let template = args.next().expect("the template to render");
        if let Some(file) = args.next() {
            std::fs::remove_file(file).expect("remove the file this runs from");
        }
        println!("{}", render(&template).expect("the render"));
        return;
    }
    harness::run(CASES);
}

fn render(template: &str) -> Result<String, RenderError> {
    render_template(template, vec![], Value::Null, "", "", true, true)
}

/// Compares two values with as many paths through them as 64 bits can count: few instructions, and
/// a walk that no one waits for.
const WITHOUT_END: &str = "{% set ns = namespace(a=1, b=1) %}{% for i in range(64) %}\
    {% set ns.a = [ns.a, ns.a] %}{% set ns.b = [ns.b, ns.b] %}{% endfor %}{{ ns.a == ns.b }}";

/// From a new worker and from a used one alike, and once: a second try would take as long again.
fn a_render_without_end_is_an_error_at_the_limit() {
    for used in [false, true] {
        if used {
            assert_eq!(render("plain").unwrap(), "plain");
        }
        let start = Instant::now();
        let err = render(WITHOUT_END).unwrap_err();
        let took = start.elapsed();
        assert!(
            err.to_string().contains("still rendering after 3s"),
            "{err}"
        );
        assert!((LIMIT..LIMIT * 2).contains(&took), "{took:?}, used: {used}");
    }
}

/// The thinking probe's renders share a deadline of their own, which a worker keeps where it
/// comes before the render limit.
fn a_probe_s_render_ends_at_the_probe_s_deadline() {
    let start = Instant::now();
    let flag = ThinkingVars::flag(true);
    render_probe(WITHOUT_END, flag, start + LIMIT / 3).unwrap_err();
    let took = start.elapsed();
    assert!((LIMIT / 3..LIMIT).contains(&took), "{took:?}");
}

/// The render is repeated in a new worker, which gets what is left of the time and not a limit of
/// its own.
#[cfg(target_os = "linux")]
fn a_used_worker_lost_late_gives_the_render_no_more_time() {
    assert_eq!(render("plain").unwrap(), "plain");
    let workers = harness::children(std::process::id());
    assert_eq!(workers.len(), 1, "{workers:?}");
    let start = Instant::now();
    let err = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(LIMIT / 2);
            harness::kill(&workers[0]);
        });
        render(WITHOUT_END).unwrap_err()
    });
    let took = start.elapsed();
    assert!(
        err.to_string().contains("still rendering after 3s"),
        "{err}"
    );
    assert!((LIMIT..LIMIT * 3 / 2).contains(&took), "{took:?}");
}

/// Wait for `done`, well short of the limit that would end the worker as well.
#[cfg(target_os = "linux")]
fn soon(what: &str, done: impl Fn() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < LIMIT / 2, "{what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[cfg(target_os = "linux")]
fn a_worker_ends_with_its_program_in_the_middle_of_a_render() {
    let mut program = std::process::Command::new(std::env::current_exe().unwrap())
        .args([RENDER_ARG, WITHOUT_END])
        .spawn()
        .unwrap();
    soon("no worker", || !harness::children(program.id()).is_empty());
    let worker = harness::children(program.id()).remove(0);
    // Its time on the CPU grows by the render only.
    let busy = || {
        let stat = std::fs::read_to_string(format!("/proc/{worker}/stat")).unwrap();
        let ticks = stat.rsplit(')').next().unwrap().split_whitespace().nth(11);
        ticks.unwrap().parse::<u64>().unwrap() > 10
    };
    soon("the render did not begin", busy);
    program.kill().unwrap();
    program.wait().unwrap();
    // Gone, or ended and not yet waited for by whoever inherited it.
    soon("the worker is still there", || {
        match std::fs::read_to_string(format!("/proc/{worker}/stat")) {
            Ok(stat) => stat
                .rsplit(')')
                .next()
                .unwrap()
                .trim_start()
                .starts_with('Z'),
            Err(e) => {
                // The second is what a read says when the process ends under it.
                let gone = e.kind() == std::io::ErrorKind::NotFound || e.raw_os_error() == Some(3);
                assert!(gone, "{e}");
                gone
            }
        }
    });
}

#[cfg(target_os = "linux")]
fn a_program_whose_file_is_gone_still_renders() {
    let copy = std::env::temp_dir().join(format!("infr-chat-worker-{}", std::process::id()));
    std::fs::copy(std::env::current_exe().unwrap(), &copy).unwrap();
    let out = std::process::Command::new(&copy)
        .args([RENDER_ARG, "plain"])
        .arg(&copy)
        .output()
        .unwrap();
    assert!(!copy.exists());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "plain\n", "{out:?}");
}
