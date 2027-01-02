//! Chat templates rendered through a worker process. The worker is this test binary, run again, so
//! [`infr_chat::worker::init_with_time_limit`] has to come before the test harness: this file has a
//! `main` of its own.

mod harness;

use std::time::Duration;

use infr_chat::worker::{WORKER_MEMORY_MAX_BYTES, init_with_time_limit};
use infr_chat::{RenderError, render_template, render_template_at};
use serde_json::{Value, json};

/// This binary's render limit. Some cases end a worker on purpose by recursing until its stack
/// overflows, which takes as long as a loaded machine makes it take; the limit itself is tested in
/// `render_time_limit.rs`. This one is generous enough that load cannot turn an expected crash into
/// a timeout.
const TEST_RENDER_TIME_MAX: Duration = Duration::from_secs(60 * 60);

const CASES: &[(&str, fn())] = &[
    (
        "a_template_that_ends_its_process_is_an_error_of_that_render",
        a_template_that_ends_its_process_is_an_error_of_that_render,
    ),
    (
        "a_render_past_the_memory_cap_is_an_error",
        a_render_past_the_memory_cap_is_an_error,
    ),
    (
        "what_earlier_renders_left_behind_refuses_no_later_one",
        what_earlier_renders_left_behind_refuses_no_later_one,
    ),
    #[cfg(target_os = "linux")]
    (
        "a_worker_started_early_serves_the_first_render",
        a_worker_started_early_serves_the_first_render,
    ),
    #[cfg(target_os = "linux")]
    (
        "a_worker_left_with_much_memory_is_not_kept",
        a_worker_left_with_much_memory_is_not_kept,
    ),
    #[cfg(target_os = "linux")]
    (
        "a_worker_is_given_nothing_it_does_not_need",
        a_worker_is_given_nothing_it_does_not_need,
    ),
    #[cfg(target_os = "linux")]
    (
        "a_used_worker_that_failed_is_replaced",
        a_used_worker_that_failed_is_replaced,
    ),
    (
        "text_arrives_as_it_was_rendered",
        text_arrives_as_it_was_rendered,
    ),
    (
        "values_arrive_as_they_were_sent",
        values_arrive_as_they_were_sent,
    ),
    (
        "an_engine_error_keeps_its_words_and_its_raise",
        an_engine_error_keeps_its_words_and_its_raise,
    ),
    (
        "renders_at_the_same_time_get_their_own_answers",
        renders_at_the_same_time_get_their_own_answers,
    ),
    (
        "a_fixed_clock_reaches_the_worker",
        a_fixed_clock_reaches_the_worker,
    ),
];

/// The files this process was started with.
#[cfg(target_os = "linux")]
static INHERITED: std::sync::OnceLock<Files> = std::sync::OnceLock::new();

/// What each file descriptor of a process is open on.
#[cfg(target_os = "linux")]
type Files = std::collections::BTreeMap<u32, String>;

fn main() {
    init_with_time_limit(TEST_RENDER_TIME_MAX);
    #[cfg(target_os = "linux")]
    INHERITED.get_or_init(|| open_files(std::fs::read_dir("/proc/self/fd").unwrap()));
    harness::run(CASES);
}

fn render(template: &str) -> Result<String, RenderError> {
    render_with(template, Value::Null)
}

fn render_with(template: &str, tools: Value) -> Result<String, RenderError> {
    let msgs = vec![json!({"role": "user", "content": "hi"})];
    render_template(template, msgs, tools, "<s>", "</s>", true, true)
}

const PLAIN: &str = "{{ messages[0].content }}";

/// Values nested and joined in the ways the engine recurses through: building one deep and
/// dropping it, and comparing, printing, sorting and hashing one that holds itself. Every one ends
/// the process it renders in, and the next render does not notice.
fn a_template_that_ends_its_process_is_an_error_of_that_render() {
    let grow = |value: &str| {
        format!(
            "{{% set ns = namespace(x=0) %}}\
             {{% for i in range(1000) %}}{{% for j in range(1000) %}}\
             {{% set ns.x = {value} %}}{{% endfor %}}{{% endfor %}}done"
        )
    };
    let holds_itself = |use_it: &str| {
        format!(
            "{{% set a = namespace() %}}{{% set b = namespace() %}}\
             {{% set a.x = [a] %}}{{% set b.x = [b] %}}{use_it}"
        )
    };
    for template in [
        grow("[ns.x]"),
        grow("{'a': ns.x}"),
        grow("namespace(x=ns.x)"),
    ] {
        let err = render(&template).expect_err(&template);
        assert!(
            err.to_string()
                .starts_with("the chat template ended the process it rendered in"),
            "{template}: {err}"
        );
        // A crash collector would be handed one for every such render.
        assert!(!err.to_string().contains("core dumped"), "{err}");
        assert_eq!(err.raised(), None);
        assert_eq!(render(PLAIN).unwrap(), "hi", "after {template}");
    }
    // Cyclic namespaces no longer crash the worker under jnjr: identity equality/hashing work
    // like Python objects, formatting detects cycles (`[...]`), and sorting fails cleanly.
    assert_eq!(render(&holds_itself("{{ a == b }}")).unwrap(), "False");
    assert_eq!(
        render(&holds_itself("{{ a.x ~ '' }}")).unwrap(),
        "[<Namespace {'x': [...]}>]"
    );
    assert_eq!(render(&holds_itself("{{ {a: 1} | length }}")).unwrap(), "1");
    let err =
        render(&holds_itself("{{ [a, b] | sort }}")).expect_err("namespaces are not orderable");
    assert_eq!(err.raised(), None);
    assert_eq!(render(PLAIN).unwrap(), "hi");
}

/// Allocates distinct 50 MiB strings in a list until the worker passes its memory cap.
/// (Each individual string stays under `jnjr`'s 100 MiB string-size limit so the worker cap
/// itself is what stops the render.)
fn a_render_past_the_memory_cap_is_an_error() {
    let chunk_bytes: u64 = 50_000_000;
    let count = WORKER_MEMORY_MAX_BYTES / chunk_bytes + 4;
    let template = format!(
        "{{% set chunk = 'x' * {chunk_bytes} %}}\
         {{% set a = [] %}}\
         {{% for i in range({count}) %}}{{% set _ = a.append(chunk ~ i) %}}{{% endfor %}}done"
    );
    let err = render(&template).expect_err("allocations past the worker cap");
    assert!(err.to_string().contains("ended the process"), "{err}");
    assert_eq!(render(PLAIN).unwrap(), "hi");
}

/// Each of these renders fits the cap and keeps its memory for good, as a value that holds itself
/// does; together they do not fit one worker.
fn what_earlier_renders_left_behind_refuses_no_later_one() {
    for i in 0..WORKER_MEMORY_MAX_BYTES / LEFT_BYTES + 1 {
        assert_eq!(
            render(&leaving(LEFT_BYTES)).as_deref(),
            Ok("done"),
            "render {i}"
        );
    }
}

/// Memory one render takes that fits the cap well.
const LEFT_BYTES: u64 = WORKER_MEMORY_MAX_BYTES / 8;

/// A template that renders `done` and keeps roughly `bytes` for good (in chunks under `jnjr`'s
/// 100 MiB per-string limit, pinned in a self-referential namespace).
fn leaving(bytes: u64) -> String {
    let chunk_bytes: u64 = 50_000_000;
    let count = bytes.div_ceil(chunk_bytes);
    format!(
        "{{% set chunk = 'x' * {chunk_bytes} %}}\
         {{% set a = namespace(buf=[]) %}}\
         {{% for i in range({count}) %}}{{% set _ = a.buf.append(chunk ~ i) %}}{{% endfor %}}\
         {{% set a.itself = a %}}done"
    )
}

#[cfg(target_os = "linux")]
fn a_worker_started_early_serves_the_first_render() {
    let workers = || harness::children(std::process::id());
    let before = workers();
    infr_chat::worker::start().unwrap();
    let started = workers();
    assert_eq!(started.len(), before.len() + 1, "{before:?}, {started:?}");
    assert_eq!(render(PLAIN).unwrap(), "hi");
    assert_eq!(workers(), started);
}

/// The next render would find it slow or short of memory, and until then it holds what others need.
#[cfg(target_os = "linux")]
fn a_worker_left_with_much_memory_is_not_kept() {
    let workers = || harness::children(std::process::id());
    assert_eq!(render(PLAIN).unwrap(), "hi");
    let before = workers();
    assert_eq!(render(PLAIN).unwrap(), "hi");
    assert_eq!(workers(), before, "a small one is kept");
    assert_eq!(render(&leaving(LEFT_BYTES)).unwrap(), "done");
    let after = workers();
    assert_eq!(after.len(), before.len() - 1, "{before:?}, {after:?}");
    assert_eq!(render(PLAIN).unwrap(), "hi");
}

/// No file this process opened, no variable that could hold a key, and no signal from the terminal.
/// It has a name that tells what it is.
#[cfg(target_os = "linux")]
fn a_worker_is_given_nothing_it_does_not_need() {
    let _listening = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    // This binary's runner sets many.
    assert!(std::env::vars_os().any(|(name, _)| name == "CARGO_MANIFEST_DIR"));
    // A new one: a worker kept from an earlier case started before the socket was open.
    let before = harness::children(std::process::id());
    infr_chat::worker::start().unwrap();
    let mut started = harness::children(std::process::id());
    started.retain(|worker| !before.contains(worker));
    assert_eq!(started.len(), 1, "{before:?}, {started:?}");
    let worker = started.remove(0);
    let name = std::fs::read_to_string(format!("/proc/{worker}/comm")).unwrap();
    assert_eq!(name, "chat-templates\n");
    match std::fs::read_dir(format!("/proc/{worker}/fd")) {
        // A worker that may not limit its core dump is not dumpable, which closes these to us.
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            let limits = std::fs::read_to_string("/proc/self/limits").unwrap();
            let core = limits.lines().find(|l| l.starts_with("Max core file size"));
            assert_eq!(core.unwrap().split_whitespace().nth(5), Some("0"), "{e}");
            infr_testkit::note_skip(&"a core limit of 0 hides the worker's files and environment");
        }
        files => assert_no_other_file_or_variable(&worker, open_files(files.unwrap())),
    }
    // The fields after the program's name: state, parent, process group.
    let stat = std::fs::read_to_string(format!("/proc/{worker}/stat")).unwrap();
    let group = stat.rsplit(')').next().unwrap().split_whitespace().nth(2);
    assert_eq!(group, Some(worker.as_str()), "a process group of its own");
}

/// The entries of a `/proc/<pid>/fd`, without the one that closed when the listing ended.
#[cfg(target_os = "linux")]
fn open_files(fds: std::fs::ReadDir) -> Files {
    let paths: Vec<_> = fds.map(|fd| fd.unwrap().path()).collect();
    let open = paths.iter().filter_map(|path| {
        let fd = path.file_name()?.to_str()?.parse().ok()?;
        Some((fd, std::fs::read_link(path).ok()?.to_string_lossy().into()))
    });
    open.collect()
}

/// Its two pipes and nothing to write errors to. What this process was itself started with, such as
/// a lock held for all it starts or the pipes of a CI runner, is passed on; what it opened is not.
#[cfg(target_os = "linux")]
fn assert_no_other_file_or_variable(worker: &str, files: Files) {
    let inherited = INHERITED.get().expect("`main` lists them");
    for (fd, file) in &files {
        match fd {
            0 | 1 => assert!(file.starts_with("pipe:"), "{files:?}"),
            2 => assert_eq!(file, "/dev/null", "{files:?}"),
            _ => assert_eq!(
                inherited.get(fd),
                Some(file),
                "{files:?}, not {inherited:?}"
            ),
        }
    }
    assert!((0..3).all(|fd| files.contains_key(&fd)), "{files:?}");
    let environ = std::fs::read(format!("/proc/{worker}/environ")).unwrap();
    for variable in String::from_utf8_lossy(&environ).split_terminator('\0') {
        let name = variable.split('=').next().unwrap();
        assert!(["TZ", "TZDIR", "LD_LIBRARY_PATH"].contains(&name), "{name}");
    }
}

#[cfg(target_os = "linux")]
fn a_used_worker_that_failed_is_replaced() {
    let workers = || harness::children(std::process::id());
    let kept = workers().len();
    assert_eq!(render(PLAIN).unwrap(), "hi");
    let before = workers();
    assert_eq!(
        before.len(),
        kept.max(1),
        "one render, one worker: {before:?}"
    );
    assert_eq!(render(PLAIN).unwrap(), "hi");
    assert_eq!(workers(), before, "the next render uses the same one");
    for worker in &before {
        harness::kill(worker);
    }
    assert_eq!(render(PLAIN).unwrap(), "hi");
    let after_kill = workers();
    assert_ne!(after_kill, before, "ended while idle");
    // What the template raised is its answer, whatever the state of the worker.
    render("{{ raise_exception('no') }}").unwrap_err();
    assert_eq!(workers(), after_kill, "a raise");
    render("{{ x.y.z }}").unwrap_err();
    assert_ne!(workers(), after_kill, "an error");
}

fn text_arrives_as_it_was_rendered() {
    let text = "é\u{0}\n\"\\ \u{1F600}{{ bos_token }}".repeat(100_000);
    let want = text.replace("{{ bos_token }}", "<s>");
    assert_eq!(render("").unwrap(), "");
    // As a value, since a template that long is refused.
    let got = render_with("{{ tools }}", json!(want)).unwrap();
    assert!(got == want, "{} bytes of {}", got.len(), want.len());
}

/// Numbers to the last digit, keys in their order, and values as deep as a request's parser takes
/// them.
fn values_arrive_as_they_were_sent() {
    let tools = json!({"z": 1e-25, "a": [0.1, -0.0, 1.0, u64::MAX, i64::MIN], "m": null});
    assert_eq!(
        render_with("{{ tools | tojson }}", tools).unwrap(),
        r#"{"z": 1e-25, "a": [0.1, -0.0, 1.0, 18446744073709551615, -9223372036854775808], "m": null}"#
    );
    const DEPTH: usize = 120;
    let deep = (0..DEPTH).fold(json!("core"), |inner, _| json!([inner]));
    let template = format!("{{{{ tools{} }}}}", "[0]".repeat(DEPTH));
    assert_eq!(render_with(&template, deep).unwrap(), "core");
}

fn an_engine_error_keeps_its_words_and_its_raise() {
    let err = render("{{ raise_exception('no \"system\" role') }}").unwrap_err();
    assert_eq!(err.raised(), Some("no \"system\" role"));
    assert!(err.to_string().contains("no \"system\" role"), "{err}");
    let err = render("{% if %}").unwrap_err();
    assert_eq!(err.raised(), None);
    assert!(!err.is_transient(), "{err}");
    let msg = err.to_string();
    assert!(msg.contains("(at 1:"), "{msg}");
    assert!(msg.contains("unexpected token"), "{msg}");
}

fn renders_at_the_same_time_get_their_own_answers() {
    std::thread::scope(|scope| {
        for i in 0..16 {
            scope.spawn(move || {
                for _ in 0..20 {
                    assert_eq!(render_with("{{ tools }}", json!(i)).unwrap(), i.to_string());
                }
            });
        }
    });
}

fn a_fixed_clock_reaches_the_worker() {
    let fixed = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_720_180_800);
    let want = infr_plat::localtime::strftime_local("%d %b %Y", fixed).unwrap();
    let got = render_template_at(
        "{{ strftime_now('%d %b %Y') }}",
        vec![],
        Value::Null,
        "",
        "",
        false,
        false,
        Some(fixed),
    )
    .unwrap();
    assert_eq!(got, want);
}
