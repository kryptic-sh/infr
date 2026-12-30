use super::*;
use std::time::{Duration, Instant};

/// [`render_here`], whose error keeps the engine's kind.
fn render_template(
    template: &str,
    msgs: Vec<Value>,
    tools: Value,
    bos_token: &str,
    eos_token: &str,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> Result<String, minijinja::Error> {
    render_here(RenderJob {
        template,
        msgs,
        tools,
        bos_token,
        eos_token,
        add_generation_prompt,
        enable_thinking,
        reasoning_effort: None,
        now: None,
    })
}

/// [`render_here`] with a caller-supplied clock for `strftime_now`.
fn render_at(src: &str, now: Option<SystemTime>) -> Result<String, minijinja::Error> {
    render_here(RenderJob {
        template: src,
        msgs: msgs(),
        tools: Value::Null,
        bos_token: "",
        eos_token: "",
        add_generation_prompt: true,
        enable_thinking: true,
        reasoning_effort: None,
        now,
    })
}

const TMPL: &str =
    "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}bos={{ bos_token }}";

fn msgs() -> Vec<Value> {
    vec![
        serde_json::json!({"role": "user", "content": "hi"}),
        serde_json::json!({"role": "assistant", "content": "yo"}),
    ]
}

#[test]
fn cache_returns_identical_renders() {
    // Rendering the same template twice (second hits the compiled-env cache) is byte-identical.
    let a = render_template(TMPL, msgs(), Value::Null, "<s>", "</s>", true, true).unwrap();
    let b = render_template(TMPL, msgs(), Value::Null, "<s>", "</s>", true, true).unwrap();
    assert_eq!(a, b);
    assert_eq!(a, "user:hi\nassistant:yo\nbos=<s>");
}

/// Every environment this crate hands out carries the [`CHAT_TEMPLATE_FUEL`] bound. Asserted on
/// `build_env` directly (and instantly) so a future edit that reorders or drops the
/// `set_fuel` call fails HERE, loudly, instead of only in the slow runaway test below.
#[test]
fn build_env_sets_the_fuel_bound() {
    let env = build_env(TMPL).expect("fixture template parses");
    assert_eq!(env.fuel(), Some(CHAT_TEMPLATE_FUEL));
}

/// A template that runs far past the budget must fail rather than run on: it comes with the model,
/// and `serve` renders it while holding a `--parallel` slot.
///
/// The loop is nested because minijinja caps a single `range()`, so a flat loop would be refused by
/// that cap and prove nothing about fuel.
///
/// Cost note: this test burns the REAL production budget (there is no smaller-fuel back door,
/// on purpose — the test must exercise the environment `render_template` actually builds), so
/// it runs for ~1s in release and ~5s in a debug `cargo test`.
#[test]
fn runaway_template_runs_out_of_fuel_instead_of_hanging() {
    const RUNAWAY: &str =
        "{% for i in range(100000) %}{% for j in range(100000) %}x{% endfor %}{% endfor %}";
    let err = render_template(RUNAWAY, msgs(), Value::Null, "<s>", "</s>", true, true)
        .expect_err("a 10^10-iteration template must be cut off, not rendered");
    assert_eq!(
        err.kind(),
        minijinja::ErrorKind::OutOfFuel,
        "must fail on the fuel bound, not incidentally: {err:#}"
    );
}

/// …and the bound does not clip legitimate work: an ordinary template renders as written.
/// Pairs with the runaway test — a fuel limit
/// that rejected real templates would "pass" that one for the wrong reason.
#[test]
fn fuel_bound_does_not_clip_a_normal_render() {
    let out = render_template(TMPL, msgs(), Value::Null, "<s>", "</s>", true, true).unwrap();
    assert_eq!(out, "user:hi\nassistant:yo\nbos=<s>");

    // A loop with real (but sane) trip count — 1000 iterations of string building — is far
    // under the budget too, so per-message work in a long conversation is never the thing that
    // trips the limit.
    const LOOPY: &str = "{% for i in range(1000) %}{{ i }},{% endfor %}";
    let out = render_template(LOOPY, msgs(), Value::Null, "", "", true, true)
        .expect("1000 iterations is legitimate work, not a runaway");
    assert!(out.starts_with("0,1,2,"), "{out}");
    assert!(out.ends_with(",999,"), "{out}");
}

/// A template rendered through every infr entry point, with `messages` = [`msgs`].
fn render(src: &str) -> Result<String, minijinja::Error> {
    render_template(src, msgs(), Value::Null, "", "", true, true)
}

/// Whitespace around tags renders the way llama.cpp's chat-template lexer renders it. Every
/// expected string here is what llama.cpp's `test-chat-template --no-common` printed for the
/// same template.
///
/// Some cases cannot fail under any minijinja option: the expression-tag cases and
/// the same-line text case (minijinja never trims at `{{ }}`, and strips only whitespace that
/// starts a line). They are not evidence for the options; they guard against a hand-written
/// whitespace preprocessor, or another engine, that trims more than the reference does.
#[test]
fn whitespace_around_tags_matches_the_reference() {
    let cases = [
        // trim_blocks: the newline right after a comment or a block tag goes…
        ("{# note #}\nA", "A"),
        ("{% if true %}\nA{% endif %}", "A"),
        // …but only the first one.
        ("{% if true %}\n\nA{% endif %}", "\nA"),
        // lstrip_blocks: indentation before a block tag or a comment goes…
        ("A\n  {% if true %}B{% endif %}", "A\nB"),
        ("A\n  {# note #}B", "A\nB"),
        // …but not text before the tag on the same line.
        ("X\nA  {% if true %}B{% endif %}", "X\nA  B"),
        // Expression tags are left alone on both sides.
        ("{{ 'A' }}\nB", "A\nB"),
        ("A\n  {{ 'B' }}", "A\n  B"),
        // One trailing newline of the template source is dropped.
        ("A\n", "A"),
    ];
    let wrong: Vec<String> = cases
        .iter()
        .filter_map(|&(src, want)| {
            let got = render(src).unwrap();
            (got != want).then(|| format!("{src:?}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// `strftime_now` with a specifier outside the accepted set is a template ERROR: the format string
/// comes from the template, and not every C library survives a specifier it does not know.
#[test]
fn strftime_now_bad_format_is_an_error_not_a_panic() {
    let err = render("{{ strftime_now('%Q') }}").expect_err("an unknown specifier must fail");
    assert_eq!(
        err.kind(),
        minijinja::ErrorKind::InvalidOperation,
        "{err:#}"
    );
    // …and a valid one still renders (a four-digit year).
    let year = render("{{ strftime_now('%Y') }}").unwrap();
    assert_eq!(year.len(), 4, "{year}");
    assert!(year.chars().all(|c| c.is_ascii_digit()), "{year}");
}

/// `strftime_now` formats the clock's current instant: its answer is the one `strftime_local`
/// gives for a `SystemTime::now()` read just before the render or just after it (both, so a
/// run that crosses a minute boundary still matches).
#[test]
fn strftime_now_reads_the_current_time() {
    const FORMAT: &str = "%Y-%m-%d %H:%M";
    let now = || infr_plat::localtime::strftime_local(FORMAT, std::time::SystemTime::now());
    let before = now().unwrap();
    let got = render(&format!("{{{{ strftime_now('{FORMAT}') }}}}")).unwrap();
    let after = now().unwrap();
    assert!(got == before || got == after, "{before} / {got} / {after}");
}

/// A fixed clock overrides `strftime_now` across repeated renders of a cached environment, switches
/// cleanly to another instant, and `None` still reads the live clock.
#[test]
fn strftime_now_uses_a_fixed_clock_and_restores_the_live_clock() {
    const SRC: &str = "{{ strftime_now('%d %b %Y') }}";
    let first = std::time::UNIX_EPOCH + Duration::from_secs(1_720_180_800); // 2024-07-05 12:00 UTC
    let second = std::time::UNIX_EPOCH + Duration::from_secs(1_700_000_000); // 2023-11-14 22:13 UTC
    let want_first = infr_plat::localtime::strftime_local("%d %b %Y", first).unwrap();
    let want_second = infr_plat::localtime::strftime_local("%d %b %Y", second).unwrap();
    assert_ne!(want_first, want_second);

    assert_eq!(render_at(SRC, Some(first)).unwrap(), want_first);
    // Second call hits ENV_CACHE and must still observe the thread-local clock.
    assert_eq!(render_at(SRC, Some(first)).unwrap(), want_first);
    assert_eq!(render_at(SRC, Some(second)).unwrap(), want_second);

    const LIVE_FMT: &str = "%Y-%m-%d %H:%M";
    let now = || infr_plat::localtime::strftime_local(LIVE_FMT, SystemTime::now()).unwrap();
    let before = now();
    let got = render_at(&format!("{{{{ strftime_now('{LIVE_FMT}') }}}}"), None).unwrap();
    let after = now();
    assert!(got == before || got == after, "{before} / {got} / {after}");
}

/// [`ClockGuard`] restores [`RENDER_NOW`] even when the render panics.
#[test]
fn clock_guard_restores_on_panic() {
    let fixed = std::time::UNIX_EPOCH + Duration::from_secs(1_720_180_800);
    assert_eq!(RENDER_NOW.with(Cell::get), None);
    let panicked = std::panic::catch_unwind(|| {
        let _guard = ClockGuard::enter(Some(fixed));
        assert_eq!(RENDER_NOW.with(Cell::get), Some(fixed));
        panic!("expected by the test");
    });
    assert!(panicked.is_err());
    assert_eq!(RENDER_NOW.with(Cell::get), None);
}

/// The format `strftime_now` takes is bounded in length: every conversion in it is a C library
/// call, and the template's own `*` builds one of any size in a single instruction.
#[test]
fn strftime_now_format_length_is_bounded() {
    let at_limit = "%Y".repeat(TEMPLATE_WIDTH_MAX / 2);
    assert_eq!(at_limit.len(), TEMPLATE_WIDTH_MAX);
    let year = render("{{ strftime_now('%Y') }}").unwrap();
    assert_eq!(
        render(&format!("{{{{ strftime_now('{at_limit}') }}}}")).unwrap(),
        year.repeat(TEMPLATE_WIDTH_MAX / 2)
    );
    for src in [
        format!("{{{{ strftime_now('{at_limit}x') }}}}"),
        // Far over the limit, built by the template itself.
        "{{ strftime_now('%c' * 100000) }}".to_string(),
    ] {
        let err = render(&src).expect_err("an over-long format must fail");
        assert_eq!(
            err.kind(),
            minijinja::ErrorKind::InvalidOperation,
            "{err:#}"
        );
        assert!(err.to_string().contains("chat-template limit"), "{err:#}");
    }
}

/// Every width a template can hand a native helper is bounded: the fuel bound does not see the
/// work of a native call.
#[test]
fn template_controlled_widths_are_bounded() {
    let huge = usize::MAX;
    for src in [
        format!("{{{{ messages|tojson(indent={huge}) }}}}"),
        format!("{{{{ 'a\nb'|indent({huge}) }}}}"),
        format!("{{{{ 'a\nb'|indent(width={huge}) }}}}"),
        format!("{{{{ '{{:{huge}}}'.format(1) }}}}"),
        format!("{{{{ '{{:.{huge}f}}'.format(1.5) }}}}"),
        format!("{{{{ '%{huge}d'|format(1) }}}}"),
        format!("{{{{ '%(k)0{huge}d'|format(1) }}}}"),
        // `}` as the fill character, and inside an index: both end a naive field scan early.
        format!("{{{{ '{{:}}>{huge}}}'.format(1) }}}}"),
        format!("{{{{ '{{0[}}]:{huge}}}'.format(1) }}}}"),
        format!("{{{{ [1, 2]|batch({huge}) }}}}"),
        format!("{{{{ [1, 2]|slice({huge}) }}}}"),
        format!("{{{{ 'x'|center({huge}) }}}}"),
    ] {
        let err = render(&src).expect_err(&src);
        assert_eq!(
            err.kind(),
            minijinja::ErrorKind::InvalidOperation,
            "{src}: {err:#}"
        );
    }
    // The bound is inclusive and the ordinary uses render exactly as before.
    let w = FORMAT_NUMBER_MAX;
    assert_eq!(
        render(&format!("{{{{ '{{:>{w}}}'.format(1) }}}}"))
            .unwrap()
            .len(),
        w
    );
    assert!(render(&format!("{{{{ '{{:>{}}}'.format(1) }}}}", w + 1)).is_err());
    // Many fields, each within the bound, whose widths add up to far more. Built in Rust rather
    // than with the template's own `*`.
    let many = format!("{{0:>{w}}}").repeat(100_000);
    // Checked on its own first, so a regressed bound fails here instead of attempting the pad.
    assert!(
        check_format("format", &many).is_err(),
        "summed widths were accepted"
    );
    let err = render(&format!("{{{{ '{many}'.format(1) }}}}")).expect_err("summed widths");
    assert_eq!(
        err.kind(),
        minijinja::ErrorKind::InvalidOperation,
        "{err:#}"
    );
    assert_eq!(
        render("{{ {'a': 1}|tojson(indent=2) }}").unwrap(),
        "{\n  \"a\": 1\n}"
    );
    assert_eq!(render("{{ 'a\nb'|indent(2) }}").unwrap(), "a\n  b");
    assert_eq!(
        render("{{ '{:>4}|{:.2f}'.format(7, 1.5) }}").unwrap(),
        "   7|1.50"
    );
    assert_eq!(
        render("{{ '%05d|%%|%s'|format(42, 'x') }}").unwrap(),
        "00042|%|x"
    );
    // Numbers in the format TEXT are not widths: a year or a token count renders.
    assert_eq!(render("{{ '2024: {}'.format(1) }}").unwrap(), "2024: 1");
    assert_eq!(render("{{ '{} in 2024'.format(1) }}").unwrap(), "1 in 2024");
    assert_eq!(
        render("{{ '%s of 4096 tokens'|format(7) }}").unwrap(),
        "7 of 4096 tokens"
    );
    assert_eq!(
        render("{{ [1, 2, 3]|batch(2)|list }}").unwrap(),
        "[[1, 2], [3]]"
    );
    assert_eq!(
        render("{{ [1, 2, 3]|slice(2)|list }}").unwrap(),
        "[[1, 2], [3]]"
    );
    let max_w = TEMPLATE_WIDTH_MAX;
    assert_eq!(
        render(&format!("{{{{ 'x'|center({max_w}) }}}}"))
            .unwrap()
            .len(),
        max_w
    );
    assert!(render(&format!("{{{{ 'x'|center({}) }}}}", max_w + 1)).is_err());
}

/// A precision the formatter cannot take is refused with an error, in every conversion that
/// reads one.
#[test]
fn a_format_precision_past_the_formatter_is_refused() {
    // Far past the bound, and one past it.
    for over in [70_000, FORMAT_PRECISION_MAX + 1] {
        assert_precision_refused(over);
    }
    // The bound itself renders. `g` asks the formatter for the most digits past the precision,
    // on a value just large enough to stay in fixed notation.
    let max = FORMAT_PRECISION_MAX;
    for src in [
        format!("{{{{ '%.{max}f'|format(1.5) }}}}"),
        format!("{{{{ '%.{max}e'|format(1.5) }}}}"),
        format!("{{{{ '%.{max}g'|format(0.0001) }}}}"),
        format!("{{{{ '{{:.{max}}}'.format(0.0001) }}}}"),
    ] {
        render(&src).unwrap_or_else(|e| panic!("{src}: {e:#}"));
    }
}

fn assert_precision_refused(over: usize) {
    for src in [
        format!("{{{{ '%.{over}f'|format(1.5) }}}}"),
        format!("{{{{ '%.{over}e'|format(1.5) }}}}"),
        format!("{{{{ '%.{over}g'|format(0.0001) }}}}"),
        format!("{{{{ '{{:.{over}f}}'.format(1.5) }}}}"),
        format!("{{{{ '{{:.{over}E}}'.format(1.5) }}}}"),
        format!("{{{{ '{{:.{over}g}}'.format(0.0001) }}}}"),
        format!("{{{{ '{{:.{over}}}'.format(1.5) }}}}"),
        // An integer read as a float takes the precision too.
        format!("{{{{ '{{:.{over}f}}'.format(1) }}}}"),
        // A float takes it whatever the type letter, where it is not converted to a string first.
        format!("{{{{ '%(a)f %(a).{over}s'|format(a=1.5) }}}}"),
        // A key of a map passed as the argument.
        format!("{{{{ '%(a).{over}s'|format({{'a': 1.5}}) }}}}"),
        // What a lookup yields is judged by the type letter.
        format!("{{{{ '{{0[0]:.{over}f}}'.format([1.5]) }}}}"),
    ] {
        let err = render(&src).expect_err(&src);
        assert_eq!(
            err.kind(),
            minijinja::ErrorKind::InvalidOperation,
            "{src}: {err:#}"
        );
        assert!(err.to_string().contains("precision"), "{src}: {err:#}");
    }
}

/// Digits after a `.` that are not the precision of a number are not held to its bound.
#[test]
fn only_the_precision_of_a_number_is_bounded() {
    let over = FORMAT_PRECISION_MAX + 1;
    for (src, want) in [
        ("{{ '0.123456 %d'|format(1) }}".to_owned(), "0.123456 1"),
        (
            "{{ 'pi is 3.141592, {}'.format(1) }}".to_owned(),
            "pi is 3.141592, 1",
        ),
        (format!("{{{{ '%.{over}s'|format('ab') }}}}"), "ab"),
        (format!("{{{{ '{{:.{over}}}'.format('ab') }}}}"), "ab"),
        (
            format!("{{{{ '{{0[0]:.{over}s}}'.format(['ab']) }}}}"),
            "ab",
        ),
        (
            format!("{{{{ '%(a).{over}s'|format({{'a': 'ab'}}) }}}}"),
            "ab",
        ),
    ] {
        assert_eq!(render(&src).unwrap(), want, "{src}");
    }
}

/// A format string the parsers do not read goes unchecked, and the formatter's panic on it is an
/// error of the render.
#[test]
fn an_unread_format_string_past_the_precision_bound_is_an_error() {
    let over = FORMAT_PRECISION_MAX + 4;
    for src in [
        format!("{{{{ '{{0[}}]:.{over}f}}'.format({{'}}': 1.5}}) }}}}"),
        format!("{{{{ '%(a(b).{over}f'|format({{'a(b': 1.5}}) }}}}"),
    ] {
        let err = render(&src).expect_err(&src);
        assert!(err.to_string().contains("panicked"), "{src}: {err:#}");
    }
}

/// A template over [`CHAT_TEMPLATE_BYTES_MAX`] is refused; one of exactly that size renders.
#[test]
fn a_template_past_the_size_bound_is_refused() {
    let at = "x".repeat(CHAT_TEMPLATE_BYTES_MAX);
    assert_eq!(render(&at).unwrap().len(), at.len());
    let err = render(&format!("{at}x")).expect_err("one byte over");
    assert_eq!(err.kind(), minijinja::ErrorKind::InvalidOperation);
    assert!(err.to_string().contains("the limit is"), "{err}");
}

/// `head`, as many `unit`s as fit in `len` bytes with `tail` after them.
fn chain(head: &str, unit: &str, tail: &str, len: usize) -> String {
    let units = (len - head.len() - tail.len()) / unit.len();
    format!("{head}{}{tail}", unit.repeat(units))
}

/// Every construct whose compiled depth grows with the template compiles on the stack its length
/// buys, without the fixed [`TEMPLATE_STACK_BASE`], so [`COMPILE_STACK_PER_BYTE`] covers it.
/// Stack use is linear in depth, so a few thousand bytes show the rate; a shortfall overflows.
#[test]
fn the_compile_stack_per_byte_covers_every_chain() {
    const LEN: usize = 8 * 1024;
    let mut cases: Vec<String> = [
        "+1", "-1", "*1", "**1", "~1", " and 1", " or 1", ".a", "[0]", "[:]", "()", "|a", " is a",
        " if x",
    ]
    .iter()
    .map(|unit| chain("{{ x", unit, " }}", LEN))
    .collect();
    for unit in ["-", "not ", "1 if x else "] {
        cases.push(chain("{{ ", unit, "x }}", LEN));
    }
    cases.push(chain("{% if x %}", "{% elif x %}", "{% endif %}", LEN));
    cases.push(chain("{% set y | a", "|a", " %}z{% endset %}", LEN));
    cases.push(chain("{% filter a", "|a", " %}z{% endfilter %}", LEN));
    cases.push(chain("{% macro m() %}{{ x", "+1", " }}{% endmacro %}", LEN));
    let half = (LEN - 16) / 2;
    cases.push(format!(
        "{{% set {}a{} = x %}}",
        "(".repeat(half),
        ")".repeat(half)
    ));
    cases.push(format!(
        "{{% for {}a{} in x %}}{{% endfor %}}",
        "(".repeat(half - 8),
        ")".repeat(half - 8)
    ));
    for src in cases {
        on_template_thread(src.len() * COMPILE_STACK_PER_BYTE, || build_env(&src))
            .unwrap_or_else(|e| panic!("{}: {e:#}", &src[..40]));
    }
}

/// Templates at the size bound compile through the renderer, from a test thread's small stack:
/// chains of constants, attributes, subscripts, calls, filters and `elif`s.
/// [`the_compile_stack_per_byte_covers_every_chain`] covers every chain.
#[test]
fn a_template_at_the_size_bound_compiles() {
    let len = CHAT_TEMPLATE_BYTES_MAX;
    for src in [
        chain("{{ 1", "+1", " }}", len),
        chain("{{ 1", "~1", " }}", len),
        chain("{{ x", ".a", " }}", len),
        chain("{{ x", "[0]", " }}", len),
        chain("{{ x", "()", " }}", len),
        chain("{{ x", "|string", " }}", len),
        chain("{% if x %}", "{% elif x %}", "{% endif %}", len),
    ] {
        // Whether the render succeeds is the template's business: it compiled.
        let _ = render(&src);
        assert!(env_cache().contains_key(&src), "{}", &src[..40]);
    }
}

/// Brackets, calls and blocks nested to minijinja's depth limit compile or are refused by it.
#[test]
fn templates_nested_to_the_depth_limit_compile_or_are_refused() {
    let nest = |open: &str, core: &str, close: &str| {
        format!("{}{core}{}", open.repeat(149), close.repeat(149))
    };
    for (open, close) in [
        ("(", ")"),
        ("[", "]"),
        ("a(", ")"),
        ("x[", "]"),
        ("x|a(", ")"),
    ] {
        let src = format!("{{{{ {} }}}}", nest(open, "x", close));
        let err = render(&src).expect_err(&src);
        assert_eq!(err.kind(), minijinja::ErrorKind::SyntaxError, "{err:#}");
    }
    for (open, close) in [
        ("{% if x %}", "{% endif %}"),
        ("{% for y in x %}", "{% endfor %}"),
        ("{% with %}", "{% endwith %}"),
    ] {
        render(&nest(open, "z", close)).unwrap();
    }
}

/// A thread the system cannot provide, and a panic on the thread, are errors.
#[test]
fn a_refused_or_panicking_template_thread_is_an_error() {
    let err = on_template_thread(usize::MAX / 2, || Ok(())).expect_err("no system has this much");
    assert!(err.to_string().contains("cannot start a thread"), "{err}");
    let err = on_template_thread::<()>(TEMPLATE_STACK_BASE, || panic!("expected by the test"))
        .expect_err("the thread panicked");
    assert!(err.to_string().contains("panicked"), "{err}");
}

/// A template that recurses up to minijinja's own limit ends in that error, from a caller with
/// little stack, both when it is compiled for the render and when it already was.
#[test]
fn a_template_recursing_to_the_engine_limit_renders_on_its_own_stack() {
    const SRC: &str = "{% block a %}{{ self.a() }}{% endblock %}";
    std::thread::Builder::new()
        .stack_size(256 << 10)
        .spawn(|| {
            for _ in 0..2 {
                let err = render(SRC).expect_err("unbounded recursion");
                assert!(format!("{err:#}").contains("recursion limit"), "{err:#}");
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

/// When a test gives up on what another thread was to do.
fn deadline() -> Instant {
    Instant::now() + Duration::from_secs(60)
}

/// [`ENV_CACHE`], taken from inside a compile. Another test may hold it for a lookup, so this tries
/// until `deadline`; a lock held across the compile is not let go by then, and fails the test.
fn cache_during_compile(deadline: Instant) -> MutexGuard<'static, HashMap<String, Arc<CacheSlot>>> {
    loop {
        if let Ok(cache) = ENV_CACHE.try_lock() {
            return cache;
        }
        assert!(
            Instant::now() < deadline,
            "the cache is locked while a template compiles"
        );
        std::thread::yield_now();
    }
}

/// A render does not wait for another template's compile.
#[test]
fn a_render_does_not_wait_for_another_templates_compile() {
    const CACHED: &str = "rendered while another compiles";
    render(CACHED).unwrap();
    cached_env("compiling meanwhile", |src| {
        let (send, rendered) = std::sync::mpsc::channel();
        std::thread::spawn(move || send.send(render(CACHED)));
        rendered
            .recv_timeout(Duration::from_secs(60))
            .expect("the render waited for this compile")?;
        build_env(src)
    })
    .unwrap();
}

/// A request for a template that is compiling takes that compile's result.
#[test]
fn a_template_is_compiled_once() {
    const SRC: &str = "compiled once";
    let mut other = None;
    let first = cached_env(SRC, |src| {
        let slot = cache_during_compile(deadline())[src].clone();
        assert!(slot.compiling.try_lock().is_err(), "compiles unguarded");
        other = Some(std::thread::spawn(|| {
            cached_env(SRC, |_| panic!("compiled twice"))
        }));
        build_env(src)
    })
    .unwrap();
    let second = other.expect("it compiled").join().unwrap().unwrap();
    assert!(Arc::ptr_eq(&first, &second));
}

/// A request that waited for a compile that then failed compiles the template itself, and caches it.
#[test]
fn a_request_waiting_on_a_failed_compile_compiles_again() {
    const SRC: &str = "compiled by the request that waited";
    let mut waiter = None;
    let err = cached_env(SRC, |src| {
        let deadline = deadline();
        let slot = cache_during_compile(deadline)[src].clone();
        let held = Arc::strong_count(&slot);
        waiter = Some(std::thread::spawn(|| cached_env(SRC, build_env)));
        // Until the other request holds the slot this compile is in.
        while Arc::strong_count(&slot) == held {
            assert!(
                Instant::now() < deadline,
                "the other request never took the slot"
            );
            std::thread::yield_now();
        }
        build_env("{% if")
    })
    .expect_err("a syntax error");
    assert_eq!(err.kind(), minijinja::ErrorKind::SyntaxError, "{err:#}");
    waiter.expect("it compiled").join().unwrap().unwrap();
    assert!(compiled_env(SRC).is_some());
}

/// A compile that fails or panics is an error, caches nothing and is tried again when asked.
#[test]
fn a_failed_compile_is_not_cached() {
    const SRC: &str = "compiled at the third try";
    let err = cached_env(SRC, |_| build_env("{% if")).expect_err("a syntax error");
    assert_eq!(err.kind(), minijinja::ErrorKind::SyntaxError, "{err:#}");
    assert!(!env_cache().contains_key(SRC));
    let err = cached_env(SRC, |_| panic!("expected by the test")).expect_err("a panic");
    assert!(err.to_string().contains("panicked"), "{err}");
    assert!(!env_cache().contains_key(SRC));
    cached_env(SRC, build_env).unwrap();
}

/// An assistant's replayed tool call keeps its id in the template context, so a template that
/// pairs calls with results by id sees both halves. The probe is the id check Mistral's
/// template runs, which `raise_exception`s on a missing or malformed id.
#[test]
fn replayed_tool_call_ids_reach_the_template() {
    const PAIRS: &str = "{% for m in messages %}{% for tc in m.tool_calls or [] %}\
        {% if tc.id is not defined or tc.id|length != 9 %}\
        {{ raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}\
        {% endif %}call[{{ tc.id }}]={{ tc.function.name }} {% endfor %}\
        {% if m.tool_call_id %}result[{{ m.tool_call_id }}]{% endif %}{% endfor %}";
    let history = [
        ChatMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![crate::ToolCall {
                name: "get_weather".into(),
                arguments: serde_json::json!({"city": "Paris"}),
                id: Some("a1B2c3D4e".into()),
            }]),
            ..Default::default()
        },
        ChatMessage {
            role: "tool".into(),
            content: "sunny".into(),
            tool_call_id: Some("a1B2c3D4e".into()),
            ..Default::default()
        },
    ];
    let msgs = history.iter().map(message_to_json).collect();
    let out = render_template(PAIRS, msgs, Value::Null, "", "", false, true).unwrap();
    assert_eq!(out, "call[a1B2c3D4e]=get_weather result[a1B2c3D4e]");
}

/// A replayed assistant turn's `reasoning_content` reaches the chat template so thinking models
/// like Qwen3 render it inside `<think>` on multi-step tool loops, while `None` omits the key.
#[test]
fn replayed_reasoning_content_reaches_the_template() {
    const QWEN3: &str = include_str!("../tests/fixtures/qwen3_chat_template.jinja");
    let history = [
        ChatMessage {
            role: "user".into(),
            content: "What is the weather in Paris?".into(),
            ..Default::default()
        },
        ChatMessage {
            role: "assistant".into(),
            reasoning_content: Some("Need to call get_weather for Paris.".into()),
            tool_calls: Some(vec![crate::ToolCall {
                name: "get_weather".into(),
                arguments: serde_json::json!({"city": "Paris"}),
                id: Some("a1B2c3D4e".into()),
            }]),
            ..Default::default()
        },
        ChatMessage {
            role: "tool".into(),
            content: "sunny, 22C".into(),
            tool_call_id: Some("a1B2c3D4e".into()),
            ..Default::default()
        },
    ];

    let msgs: Vec<Value> = history.iter().map(message_to_json).collect();
    assert!(
        !msgs[0]
            .as_object()
            .unwrap()
            .contains_key("reasoning_content"),
        "None reasoning_content must omit the key"
    );
    assert_eq!(
        msgs[1]["reasoning_content"],
        "Need to call get_weather for Paris."
    );

    let out = render_template(QWEN3, msgs, Value::Null, "", "", true, true).unwrap();
    assert!(
        out.contains(
            "<|im_start|>assistant\n<think>\nNeed to call get_weather for Paris.\n</think>\n\n\
             <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n\
             </tool_call><|im_end|>\n"
        ),
        "unexpected Qwen3 render:\n{out}"
    );

    // Without reasoning_content, the assistant turn renders without a `<think>` block.
    let mut no_reasoning = history;
    no_reasoning[1].reasoning_content = None;
    let msgs: Vec<Value> = no_reasoning.iter().map(message_to_json).collect();
    assert!(
        !msgs[1]
            .as_object()
            .unwrap()
            .contains_key("reasoning_content")
    );
    let out = render_template(QWEN3, msgs, Value::Null, "", "", true, true).unwrap();
    assert!(
        !out.contains("<think>"),
        "omitted reasoning_content should not emit <think>:\n{out}"
    );
}

#[test]
fn cache_is_keyed_by_source() {
    // A distinct template source must not collide with a previously-cached one.
    let other = "ONLY:{{ messages[0].content }}";
    let a = render_template(TMPL, msgs(), Value::Null, "<s>", "</s>", true, true).unwrap();
    let b = render_template(other, msgs(), Value::Null, "<s>", "</s>", true, true).unwrap();
    assert_ne!(a, b);
    assert_eq!(b, "ONLY:hi");
}

/// `sampling.think` drives the template's `enable_thinking`, read off a `Config` VALUE —
/// never the environment. The truth table the env layer feeds this with:
///
/// | `INFR_THINK` | env layer emits | `sampling.think` | `enable_thinking`  |
/// | ------------ | --------------- | ---------------- | ------------------ |
/// | unset        | `None`          | `true`           | `true`  (thinking) |
/// | `"1"`        | `Some(true)`    | `true`           | `true`  (thinking) |
/// | `""`         | `Some(false)`   | `false`          | `false` (off)      |
/// | `"0"`        | `Some(false)`   | `false`          | `false` (off)      |
#[test]
fn the_think_switch_drives_enable_thinking() {
    let mut cfg = Config::default();
    assert!(thinking_enabled(&cfg), "default = thinking ON");
    cfg.sampling.think = false;
    assert!(
        !thinking_enabled(&cfg),
        "sampling.think = false: thinking OFF"
    );

    // …and the flag really reaches the template context, printed as Python prints a bool.
    const PROBE: &str = "think={{ enable_thinking }}";
    let mut cfg = Config::default();
    let on = render_template(
        PROBE,
        msgs(),
        Value::Null,
        "",
        "",
        true,
        thinking_enabled(&cfg),
    )
    .unwrap();
    cfg.sampling.think = false;
    let off = render_template(
        PROBE,
        msgs(),
        Value::Null,
        "",
        "",
        true,
        thinking_enabled(&cfg),
    )
    .unwrap();
    assert_eq!(on, "think=True");
    assert_eq!(off, "think=False");
}

fn render_err(template: &str) -> TemplateError {
    let e = render_template(template, msgs(), Value::Null, "", "", true, true)
        .expect_err("the template fails");
    TemplateError::Render(e.into())
}

/// `raise_exception` is told apart from a fault of the template, including one raised inside a
/// macro; `strftime_now` fails with the same error kind and is not a raise.
#[test]
fn raised_is_the_message_of_raise_exception_only() {
    let direct = render_err("{{ raise_exception('roles must alternate') }}");
    assert_eq!(direct.raised(), Some("roles must alternate"));
    let in_macro = render_err(
        "{% macro refuse(why) %}{{ raise_exception(why) }}{% endmacro %}{{ refuse('from macro') }}",
    );
    assert_eq!(in_macro.raised(), Some("from macro"));
    assert_eq!(render_err("{{ strftime_now('%Q') }}").raised(), None);
    assert_eq!(TemplateError::NoTemplate.raised(), None);
}

/// minijinja wraps the error of an `include` (and of `super()` and recursion) around the
/// inner one as its source; no template here can include another, so the wrapping is built by
/// hand, the way minijinja builds it.
#[test]
fn raised_is_found_through_a_wrapping_error() {
    let wrapped = minijinja::Error::new(
        minijinja::ErrorKind::BadInclude,
        "could not render include 'other'",
    )
    .with_source(raise_error("inner refusal".into()));
    assert_eq!(
        TemplateError::Render(wrapped.into()).raised(),
        Some("inner refusal")
    );
    let unmarked = minijinja::Error::new(minijinja::ErrorKind::BadInclude, "x").with_source(
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, "not a raise"),
    );
    assert_eq!(TemplateError::Render(unmarked.into()).raised(), None);
}

/// A `tokenizer.ggml.bos_token_id` above `u32::MAX` (such as `u32::MAX as u64 + 1`) must not
/// silently truncate via `as u32` to token id `0` and inject token 0 as `bos_token`.
#[test]
fn overflowing_bos_token_id_does_not_wrap_to_token_zero() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use tknz::{BpeConfig, BpeModel, TokenKind, Vocab};

    struct TempFile(std::path::PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let write_gguf = |bos_id: u64| -> TempFile {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let mut b = Vec::new();
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        b.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // "GGUF"
        b.extend_from_slice(&3u32.to_le_bytes()); // version 3
        b.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
        b.extend_from_slice(&2u64.to_le_bytes()); // n_kv
        // KV 1: tokenizer.chat_template (STRING = 8)
        push_str(&mut b, "tokenizer.chat_template");
        b.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut b, "{{ bos_token }}{{ messages[0].content }}");
        // KV 2: tokenizer.ggml.bos_token_id (UINT64 = 10)
        push_str(&mut b, "tokenizer.ggml.bos_token_id");
        b.extend_from_slice(&10u32.to_le_bytes());
        b.extend_from_slice(&bos_id.to_le_bytes());

        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "infr-chat-bos-wrap-{}-{n}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, b).expect("write temp gguf");
        TempFile(path)
    };

    let mut vb = Vocab::builder();
    vb.add_token("<bos>", TokenKind::Control, None).unwrap();
    vb.add_token("hi", TokenKind::Normal, None).unwrap();
    let model = BpeModel::without_merges(vb.build().unwrap(), BpeConfig::default()).unwrap();
    let tok = Tokenizer::builder(model).build().unwrap();
    let cfg = Config::default();

    // Sanity check: id 0 resolves to `<bos>`.
    let ok_file = write_gguf(0);
    let ok_gguf = Gguf::open(&ok_file.0).expect("open valid gguf");
    assert_eq!(
        render_chat_jinja(&ok_gguf, &tok, Some(1), &[("user", "hi")], true, &cfg).unwrap(),
        "<bos>hi"
    );

    // `u32::MAX as u64 + 1` wraps to 0 under `as u32`, which must NOT produce `<bos>`.
    let over_file = write_gguf(u64::from(u32::MAX) + 1);
    let over_gguf = Gguf::open(&over_file.0).expect("open overflowing gguf");
    assert_eq!(
        render_chat_jinja(&over_gguf, &tok, Some(1), &[("user", "hi")], true, &cfg).unwrap(),
        "hi"
    );
}

#[test]
fn load_template_file_reads_valid_file_and_names_path_on_errors() {
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempFile(std::path::PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let next_path = |tag: &str| {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "infr-chat-tpl-{tag}-{}-{n}.jinja",
            std::process::id()
        ))
    };

    // Valid file compiles and returns its contents verbatim.
    let ok_path = TempFile(next_path("ok"));
    let src = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}";
    std::fs::write(&ok_path.0, src).unwrap();
    assert_eq!(load_template_file(&ok_path.0).unwrap(), src);

    // Missing file errors naming the path.
    let missing = next_path("missing");
    let err = load_template_file(&missing).unwrap_err();
    assert!(matches!(err, TemplateFileError::Io { .. }), "{err:?}");
    assert!(
        err.to_string().contains(&missing.display().to_string()),
        "{err}"
    );

    // Invalid UTF-8 errors naming the path.
    let bad_utf8 = TempFile(next_path("utf8"));
    std::fs::write(&bad_utf8.0, [0xff, 0xfe, 0xfd]).unwrap();
    let err = load_template_file(&bad_utf8.0).unwrap_err();
    assert!(matches!(err, TemplateFileError::Utf8 { .. }), "{err:?}");
    assert!(
        err.to_string().contains(&bad_utf8.0.display().to_string()),
        "{err}"
    );

    // Invalid Jinja syntax errors naming the path.
    let bad_syntax = TempFile(next_path("syntax"));
    std::fs::write(&bad_syntax.0, "{% if messages %}unclosed").unwrap();
    let err = load_template_file(&bad_syntax.0).unwrap_err();
    assert!(matches!(err, TemplateFileError::Parse { .. }), "{err:?}");
    assert!(
        err.to_string()
            .contains(&bad_syntax.0.display().to_string()),
        "{err}"
    );

    // Oversized file errors naming the path.
    let huge = TempFile(next_path("huge"));
    std::fs::write(&huge.0, vec![b'a'; CHAT_TEMPLATE_BYTES_MAX + 1]).unwrap();
    let err = load_template_file(&huge.0).unwrap_err();
    assert!(matches!(err, TemplateFileError::TooLarge { .. }), "{err:?}");
    assert!(
        err.to_string().contains(&huge.0.display().to_string()),
        "{err}"
    );
}

#[test]
fn template_override_replaces_embedded_template_and_allows_templateless_gguf() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use tknz::{BpeConfig, BpeModel, TokenKind, Vocab};

    struct TempFile(std::path::PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let write_gguf = |embedded: Option<&str>| -> TempFile {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let mut b = Vec::new();
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        b.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // "GGUF"
        b.extend_from_slice(&3u32.to_le_bytes()); // version 3
        b.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
        let n_kv = u64::from(embedded.is_some());
        b.extend_from_slice(&n_kv.to_le_bytes());
        if let Some(tpl) = embedded {
            push_str(&mut b, "tokenizer.chat_template");
            b.extend_from_slice(&8u32.to_le_bytes()); // STRING
            push_str(&mut b, tpl);
        }
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "infr-chat-override-{}-{n}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, b).expect("write temp gguf");
        TempFile(path)
    };

    let mut vb = Vocab::builder();
    vb.add_token("hi", TokenKind::Normal, None).unwrap();
    let model = BpeModel::without_merges(vb.build().unwrap(), BpeConfig::default()).unwrap();
    let tok = Tokenizer::builder(model).build().unwrap();
    let cfg = Config::default();
    let custom = "CUSTOM:{{ messages[0].content }}";

    // Overrides an existing embedded template.
    let with_tpl = write_gguf(Some("EMBEDDED:{{ messages[0].content }}"));
    let gguf_with = Gguf::open(&with_tpl.0).unwrap();
    assert_eq!(
        render_chat_jinja_with(
            &gguf_with,
            &tok,
            Some(0),
            None,
            &[("user", "hi")],
            true,
            &cfg
        )
        .unwrap(),
        "EMBEDDED:hi"
    );
    assert_eq!(
        render_chat_jinja_with(
            &gguf_with,
            &tok,
            Some(0),
            Some(custom),
            &[("user", "hi")],
            true,
            &cfg
        )
        .unwrap(),
        "CUSTOM:hi"
    );

    // Supplies a template for a GGUF that has no `tokenizer.chat_template`.
    let without_tpl = write_gguf(None);
    let gguf_without = Gguf::open(&without_tpl.0).unwrap();
    assert!(matches!(
        render_chat_jinja_with(
            &gguf_without,
            &tok,
            Some(0),
            None,
            &[("user", "hi")],
            true,
            &cfg
        ),
        Err(TemplateError::NoTemplate)
    ));
    assert_eq!(
        render_chat_jinja_with(
            &gguf_without,
            &tok,
            Some(0),
            Some(custom),
            &[("user", "hi")],
            true,
            &cfg
        )
        .unwrap(),
        "CUSTOM:hi"
    );
}

#[test]
fn developer_role_maps_to_system_unless_template_uses_channels() {
    let qwen_like = "\
{% for m in messages %}\
{% if m.role == 'system' %}SYS:{{ m.content }}\n{% endif %}\
{% if m.role == 'user' %}USR:{{ m.content }}\n{% endif %}\
{% endfor %}";
    let msgs = vec![
        serde_json::json!({"role": "developer", "content": "be brief"}),
        serde_json::json!({"role": "user", "content": "hi"}),
    ];
    let rendered =
        super::render_template(qwen_like, msgs.clone(), Value::Null, "", "", true, false).unwrap();
    assert_eq!(rendered, "SYS:be brief\nUSR:hi\n");

    let channel_tmpl = "\
{% for m in messages %}\
<|channel|>{{ m.role }}:{{ m.content }}\n\
{% endfor %}";
    let rendered =
        super::render_template(channel_tmpl, msgs, Value::Null, "", "", true, false).unwrap();
    assert_eq!(
        rendered,
        "<|channel|>developer:be brief\n<|channel|>user:hi\n"
    );
}

#[test]
fn int_filter_matches_jinja2_default_and_base() {
    let cases = [
        ("{{ '42' | int }}", "42"),
        ("{{ ' \u{3000}+42\u{3000} ' | int }}", "42"),
        ("{{ '1_000_000' | int }}", "1000000"),
        ("{{ '1__000' | int }}", "0"),
        ("{{ '_1000' | int }}", "0"),
        ("{{ '1000_' | int }}", "0"),
        ("{{ '42.9' | int }}", "42"),
        ("{{ '-42.9' | int }}", "-42"),
        ("{{ '42.9' | int(-1, 16) }}", "42"),
        ("{{ 'abc' | int }}", "0"),
        ("{{ '' | int }}", "0"),
        ("{{ 'abc' | int(-1) }}", "-1"),
        ("{{ 'abc' | int(default=-7) }}", "-7"),
        ("{{ 'abc' | int(none) }}", "None"),
        ("{{ 'abc' | int('fallback') }}", "fallback"),
        ("{{ '0xff' | int(0, 16) }}", "255"),
        ("{{ '0xff' | int(base=16) }}", "255"),
        ("{{ '0xff' | int(base=0) }}", "255"),
        ("{{ '0x_ff' | int(0, 16) }}", "255"),
        ("{{ '0x_ff' | int(0, 0) }}", "255"),
        ("{{ '0b101' | int(0, 2) }}", "5"),
        ("{{ '0o10' | int(0, 8) }}", "8"),
        ("{{ '  -0x10  ' | int(0, 16) }}", "-16"),
        ("{{ '010' | int(0, 0) }}", "10"),
        ("{{ '010' | int(-1, 8) }}", "8"),
        ("{{ '00' | int(0, 0) }}", "0"),
        ("{{ '0x+1' | int(-1, 16) }}", "-1"),
        ("{{ 'ff' | int(-1, 1) }}", "-1"),
        ("{{ 'ff' | int(-1, 37) }}", "-1"),
        ("{{ 10 | int(0, 'bad') }}", "10"),
        ("{{ '10' | int(0, 'bad') }}", "10"),
        ("{{ 'inf' | int(-1) }}", "-1"),
        ("{{ 'nan' | int(-1) }}", "-1"),
        ("{{ none | int }}", "0"),
        ("{{ none | int(-1) }}", "-1"),
        ("{{ true | int }}", "1"),
        ("{{ false | int }}", "0"),
        ("{{ [1] | int }}", "0"),
        ("{{ [1] | int(-1) }}", "-1"),
        ("{{ 1e16 | int }}", "10000000000000000"),
    ];
    for (src, want) in cases {
        assert_eq!(render(src).unwrap(), want, "{src}");
    }
    for bad in [
        "{{ '1' | int(0, default=1) }}",
        "{{ '1' | int(0, 10, 2) }}",
        "{{ '1' | int(extra=1) }}",
    ] {
        assert!(render(bad).is_err(), "{bad}");
    }
}

#[test]
fn float_filter_matches_jinja2_default_and_parsing() {
    let cases = [
        ("{{ 3 | float }}", "3.0"),
        ("{{ '3.5' | float }}", "3.5"),
        ("{{ ' \u{3000}+3.5\u{3000} ' | float }}", "3.5"),
        ("{{ '1_000.5_0' | float }}", "1000.5"),
        ("{{ '1_.5' | float(-1.0) }}", "-1.0"),
        ("{{ '1._5' | float(-1.0) }}", "-1.0"),
        ("{{ '1_e5' | float(-1.0) }}", "-1.0"),
        ("{{ 'abc' | float }}", "0.0"),
        ("{{ '' | float }}", "0.0"),
        ("{{ 'abc' | float(-1.5) }}", "-1.5"),
        ("{{ 'abc' | float(default=2.25) }}", "2.25"),
        ("{{ 'abc' | float(none) }}", "None"),
        ("{{ 'inf' | float }}", "inf"),
        ("{{ '-INF' | float }}", "-inf"),
        ("{{ 'infinity' | float }}", "inf"),
        ("{{ '-infinity' | float }}", "-inf"),
        ("{{ '+nan' | float }}", "nan"),
        ("{{ none | float }}", "0.0"),
        ("{{ none | float(-1.0) }}", "-1.0"),
        ("{{ true | float }}", "1.0"),
        ("{{ false | float }}", "0.0"),
        ("{{ [1] | float }}", "0.0"),
        ("{{ [1] | float(9.9) }}", "9.9"),
    ];
    for (src, want) in cases {
        assert_eq!(render(src).unwrap(), want, "{src}");
    }
    for bad in [
        "{{ '1' | float(0.0, default=1.0) }}",
        "{{ '1' | float(0.0, 1.0) }}",
        "{{ '1' | float(extra=1.0) }}",
    ] {
        assert!(render(bad).is_err(), "{bad}");
    }
}

#[test]
fn round_filter_matches_jinja2_methods_and_ties_to_even() {
    let cases = [
        ("{{ 2.5 | round }}", "2.0"),
        ("{{ 3.5 | round }}", "4.0"),
        ("{{ -2.5 | round }}", "-2.0"),
        ("{{ -3.5 | round }}", "-4.0"),
        ("{{ (-0.0) | round }}", "-0.0"),
        ("{{ (-0.5) | round }}", "-0.0"),
        ("{{ (0.5) | round }}", "0.0"),
        ("{{ (-0.1) | round }}", "-0.0"),
        ("{{ 2.55 | round(1) }}", "2.5"),
        ("{{ 2.65 | round(1) }}", "2.6"),
        ("{{ 2.675 | round(2) }}", "2.67"),
        ("{{ 1.005 | round(2) }}", "1.0"),
        ("{{ 0.005 | round(2) }}", "0.01"),
        ("{{ 0.015 | round(2) }}", "0.01"),
        ("{{ 0.025 | round(2) }}", "0.03"),
        ("{{ 2.567 | round(2) }}", "2.57"),
        ("{{ 1234 | round(-2) }}", "1200"),
        ("{{ 1250 | round(-2) }}", "1200"),
        ("{{ 1350 | round(-2) }}", "1400"),
        ("{{ -1250 | round(-2) }}", "-1200"),
        ("{{ -1350 | round(-2) }}", "-1400"),
        ("{{ 3 | round }}", "3"),
        ("{{ 3 | round(1) }}", "3"),
        ("{{ 3 | round(-1) }}", "0"),
        ("{{ true | round }}", "1"),
        ("{{ 2.5 | round(0, 'ceil') }}", "3.0"),
        ("{{ -2.5 | round(0, 'ceil') }}", "-2.0"),
        ("{{ 2.5 | round(0, 'floor') }}", "2.0"),
        ("{{ -2.5 | round(0, 'floor') }}", "-3.0"),
        ("{{ (-0.0) | round(0, 'ceil') }}", "0.0"),
        ("{{ (-0.0) | round(0, 'floor') }}", "0.0"),
        ("{{ (-0.1) | round(0, 'ceil') }}", "0.0"),
        ("{{ (-0.1) | round(0, 'floor') }}", "-1.0"),
        ("{{ 2.51 | round(1, 'floor') }}", "2.5"),
        ("{{ 2.51 | round(1, 'ceil') }}", "2.6"),
        ("{{ 3 | round(0, 'floor') }}", "3.0"),
        ("{{ 3 | round(-1, 'floor') }}", "0.0"),
        ("{{ 3 | round(-1, 'ceil') }}", "10.0"),
        ("{{ 2.5 | round(method='floor') }}", "2.0"),
        ("{{ 2.5 | round(precision=1, method='ceil') }}", "2.5"),
        ("{{ ('nan' | float) | round }}", "nan"),
        ("{{ ('inf' | float) | round }}", "inf"),
        ("{{ 1e20 | round(2) }}", "1e+20"),
        ("{{ 1e-20 | round(2) }}", "0.0"),
    ];
    for (src, want) in cases {
        assert_eq!(render(src).unwrap(), want, "{src}");
    }
    for bad in [
        "{{ 2.5 | round(0, 'bad') }}",
        "{{ 2.5 | round(1.0) }}",
        "{{ '2.5' | round }}",
        "{{ none | round }}",
        "{{ ('nan' | float) | round(0, 'ceil') }}",
        "{{ 2.5 | round(0, precision=1) }}",
        "{{ 2.5 | round(0, 'floor', method='ceil') }}",
        "{{ 2.5 | round(0, 'floor', 'extra') }}",
    ] {
        assert!(render(bad).is_err(), "{bad}");
    }
}

#[test]
fn replace_filter_supports_count_and_non_strings() {
    let cases = [
        ("{{ 'aaaaargh' | replace('a', 'x', 2) }}", "xxaaargh"),
        ("{{ 'aaaaargh' | replace('a', 'x', 0) }}", "aaaaargh"),
        ("{{ 'aaaaargh' | replace('a', 'x', -1) }}", "xxxxxrgh"),
        ("{{ 'aaaaargh' | replace('a', 'x', count=2) }}", "xxaaargh"),
        ("{{ 'aaaaargh' | replace('a', 'x', none) }}", "xxxxxrgh"),
        (
            "{{ 'aaaaargh' | replace(old='a', new='x', count=1) }}",
            "xaaaargh",
        ),
        ("{{ '' | replace('', 'x', 2) }}", "x"),
        ("{{ 'ab' | replace('', '-', 2) }}", "-a-b"),
        ("{{ true | replace('T', 'X', 1) }}", "Xrue"),
        ("{{ 'aaa' | replace('a', 'b', true) }}", "baa"),
        ("{{ 'aaa' | replace('a', 'b', false) }}", "aaa"),
    ];
    for (src, want) in cases {
        assert_eq!(render(src).unwrap(), want, "{src}");
    }
    for bad in [
        "{{ 'aaa' | replace('a', 'b', 1.0) }}",
        "{{ 'aaa' | replace('a', 'b', 1, count=2) }}",
        "{{ 'aaa' | replace('a') }}",
        "{{ 'aaa' | replace('a', 'b', 1, 2) }}",
    ] {
        assert!(render(bad).is_err(), "{bad}");
    }
}

#[test]
fn center_wordcount_and_striptags_match_jinja2() {
    let cases = [
        ("{{ 'x' | center(0) }}", "x"),
        ("{{ 'x' | center(-2) }}", "x"),
        ("{{ 'x' | center(2) }}", "x "),
        ("{{ 'x' | center(3) }}", " x "),
        ("{{ 'x' | center(4) }}", " x  "),
        ("{{ 'x' | center(5) }}", "  x  "),
        ("{{ 'xx' | center(3) }}", " xx"),
        ("{{ 'xx' | center(4) }}", " xx "),
        ("{{ 'xx' | center(5) }}", "  xx "),
        ("{{ 'é' | center(4) }}", " é  "),
        ("{{ 'hello' | center(3) }}", "hello"),
        ("{{ 'x' | center | length }}", "80"),
        ("{{ 'x' | center(width=5) }}", "  x  "),
        ("{{ true | center(8) }}", "  True  "),
        ("{{ none | center(6) }}", " None "),
        ("{{ '' | wordcount }}", "0"),
        ("{{ '   ' | wordcount }}", "0"),
        ("{{ 'hello world' | wordcount }}", "2"),
        ("{{ 'hello, world! foo_bar 123' | wordcount }}", "4"),
        ("{{ \"it's well-known\" | wordcount }}", "4"),
        ("{{ 'café 日本' | wordcount }}", "2"),
        ("{{ none | wordcount }}", "1"),
        ("{{ true | wordcount }}", "1"),
        ("{{ ['a', 'b'] | wordcount }}", "2"),
        (
            "{{ '<span>Hello &amp; World</span>' | striptags }}",
            "Hello & World",
        ),
        ("{{ '<!-- hidden -->a   \n\t b' | striptags }}", "a b"),
        ("{{ '<b>unclosed' | striptags }}", "unclosed"),
        ("{{ '&lt;b&gt;hi&lt;/b&gt;' | striptags }}", "<b>hi</b>"),
        ("{{ '&#65;&#x42;' | striptags }}", "AB"),
        ("{{ none | striptags }}", "None"),
        ("{{ true | striptags }}", "True"),
    ];
    for (src, want) in cases {
        assert_eq!(render(src).unwrap(), want, "{src}");
    }
    for bad in [
        "{{ 'x' | center(none) }}",
        "{{ 'x' | center(4.0) }}",
        "{{ 'x' | center(4, width=5) }}",
        "{{ 'x' | center(4, 5) }}",
        "{{ 'x' | wordcount(1) }}",
        "{{ 'x' | striptags(1) }}",
    ] {
        assert!(render(bad).is_err(), "{bad}");
    }
}
