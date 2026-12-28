use std::cell::Cell;
use std::time::SystemTime;

use serde_json::{Value, json};

use super::*;
use crate::probe::{PROBE_CACHE_CAPACITY, PROBE_RETRY_DELAY, PROBE_TIME_MAX, lock};
use crate::template::render_template_vars;

const QWEN3: &str = include_str!("../tests/fixtures/qwen3_chat_template.jinja");
const QWEN35: &str = include_str!("../tests/fixtures/qwen35_chat_template.jinja");
const SMOLLM3: &str = include_str!("../tests/fixtures/smollm3_chat_template.jinja");
const LFM3: &str = include_str!("../tests/fixtures/lfm3_chat_template.jinja");

/// Switches off by the flag, ahead of what else a template does.
const FLAG: &str = "{% if enable_thinking is false %}quiet{% endif %}";

fn support(template: &str) -> Arc<ThinkingSupport> {
    thinking_support(template).expect("probed")
}

const OFF: ThinkingVars = ThinkingVars::flag(false);
const OFF_BY_EFFORT: ThinkingVars = ThinkingVars {
    enable_thinking: false,
    reasoning_effort: Some("none"),
};

#[test]
fn a_template_with_the_flag_switches_off_by_it_and_reads_no_level() {
    for template in [QWEN3, QWEN35, SMOLLM3, LFM3] {
        let s = support(template);
        assert_eq!(Thinking::Off.vars(Some(&s)), OFF, "{template:.40}");
        assert_eq!(s.can_switch_off(), Some(true), "{template:.40}");
        assert!(!s.reads_effort(), "{template:.40}");
        assert_eq!(s.accepted_levels(), None);
    }
}

/// However the level is spelled when it is written, writing it is no switch, and a template that
/// has one in the flag keeps it.
#[test]
fn a_template_that_writes_the_level_has_no_switch() {
    for filter in ["", " | upper", " | capitalize", " | title"] {
        let echo = format!("Reasoning: {{{{ reasoning_effort | default('medium'){filter} }}}}\n");
        let s = support(&echo);
        assert!(s.reads_effort(), "{echo}");
        assert_eq!(s.can_switch_off(), Some(false), "{echo}");
        assert_eq!(s.refusal(Effort::Minimal), None);
        let flagged = support(&format!("{FLAG}{echo}"));
        assert_eq!(Thinking::Off.vars(Some(&flagged)), OFF, "{echo}");
    }
}

/// Where only a part of the level is written, the renders cannot tell a switch from that.
#[test]
fn a_template_that_writes_a_part_of_the_level_is_not_known_to_switch() {
    let echo = "R: {{ (reasoning_effort | default('medium'))[0] }}";
    let s = support(echo);
    assert_eq!(s.can_switch_off(), None);
    assert_eq!(Thinking::Off.vars(Some(&s)), OFF);
    let flagged = support(&format!("{FLAG}{echo}"));
    assert_eq!(flagged.can_switch_off(), Some(true));
    assert_eq!(Thinking::Off.vars(Some(&flagged)), OFF);
}

#[test]
fn a_template_that_reads_none_switches_off_by_it() {
    for template in [
        "{% if reasoning_effort is defined and reasoning_effort == 'none' %}off{% endif %}",
        // It writes the level and also reads `none`.
        "R: {{ reasoning_effort | default('high') }}\
         {% if reasoning_effort is defined and reasoning_effort == 'none' %}<off>{% endif %}",
        // It refuses what it does not know, and writes no level.
        "{% if reasoning_effort is defined %}\
         {% if reasoning_effort not in ['none', 'low', 'high'] %}{{ raise_exception('no') }}\
         {% endif %}{% if reasoning_effort == 'none' %}off{% endif %}{% endif %}",
        // It knows `none` among its levels and only writes it, as thinkingmachines-Inkling
        // writes the number it maps it to.
        "{% if reasoning_effort is defined %}\
         {% if reasoning_effort not in ['none', 'high'] %}{{ raise_exception('no') }}{% endif %}\
         {{ reasoning_effort }}{% endif %}",
    ] {
        let s = support(template);
        assert_eq!(Thinking::Off.vars(Some(&s)), OFF_BY_EFFORT, "{template}");
    }
}

/// A flag that works alone is told alone, whatever the template also makes of `none`.
#[test]
fn a_flag_that_works_alone_is_preferred_to_the_effort() {
    let both = "{% if reasoning_effort is defined and reasoning_effort == 'none' %}a{% endif %}\
        {% if enable_thinking is false %}b{% endif %}";
    assert_eq!(Thinking::Off.vars(Some(&support(both))), OFF);
}

/// A template that raises on `none` and has no flag may have a word of its own for off.
#[test]
fn a_template_that_refuses_none_is_not_known_to_switch_off() {
    let own_word = "{% set e = reasoning_effort | default('no_think') %}\
        {% if e not in ['no_think', 'low', 'high'] %}{{ raise_exception('no') }}{% endif %}\
        {{ e }}";
    assert_eq!(support(own_word).can_switch_off(), None);
    let flagged = support(&format!("{FLAG}{own_word}"));
    assert_eq!(flagged.can_switch_off(), Some(true));
}

#[test]
fn only_a_model_with_no_sign_of_reasoning_does_not_reason() {
    for template in [
        "{{ messages[0].content }}<think>",
        "[THINK]{{ messages[0].content }}",
        FLAG,
        "{{ reasoning_effort }}",
        "<seed:think>{{ messages[0].content }}",
        "{{ thinking_budget }}",
        "{{ messages[0].Reasoning_content }}",
    ] {
        assert!(may_reason(Some(template), true, false), "{template}");
    }
    let plain = "{{ messages[0].content }}";
    assert!(!may_reason(Some(plain), true, false));
    assert!(may_reason(Some(plain), true, true));
    assert!(may_reason(Some(plain), false, false));
    assert!(!may_reason(None, false, false));
    assert!(may_reason(None, false, true));
}

#[test]
fn the_levels_a_template_raises_on_are_told_from_the_others() {
    let s = support(
        "{% if reasoning_effort is defined %}\
         {% if reasoning_effort not in ['low', 'xhigh'] %}\
         {{ raise_exception('low or xhigh, not ' ~ reasoning_effort) }}{% endif %}\
         {{ reasoning_effort }}{% endif %}",
    );
    assert_eq!(s.refusal(Effort::High), Some("low or xhigh, not high"));
    assert_eq!(s.accepted_levels(), Some(vec![Effort::Low, Effort::Xhigh]));
    assert_eq!(s.can_switch_off(), None, "it raises on `none`");

    let none_taken = support(
        "{% if reasoning_effort is defined %}{{ raise_exception('no levels') }}{% endif %}",
    );
    assert_eq!(none_taken.refusal(Effort::Low), Some("no levels"));
    assert_eq!(none_taken.accepted_levels(), None);
}

#[test]
fn a_long_refusal_is_kept_shortened() {
    let long = "x".repeat(2 * TEMPLATE_MESSAGE_CAPACITY);
    let s = support(&format!(
        "{{% if reasoning_effort is defined %}}{{{{ raise_exception('{long}') }}}}{{% endif %}}"
    ));
    let kept = s.refusal(Effort::Low).expect("refused");
    let cut = format!("{}…", &long[..TEMPLATE_MESSAGE_CAPACITY]);
    assert_eq!(kept, cut);
    assert_eq!(bounded_message(kept), cut, "cut once only");
    let whole = &long[..TEMPLATE_MESSAGE_CAPACITY];
    assert_eq!(bounded_message(whole), whole, "nothing to mark");
}

/// The probe renders at a fixed instant, the epoch, in whatever time zone.
#[test]
fn the_probe_renders_at_a_fixed_instant() {
    let s = support(
        "{% if strftime_now('%Y') not in ['1969', '1970'] %}{{ raise_exception('the clock') }}\
         {% endif %}{{ strftime_now('%H:%M:%S') }}",
    );
    assert_eq!(s.can_switch_off(), Some(false));
}

#[test]
fn a_template_that_reads_neither_variable_has_neither() {
    let s = support("{{ messages[0].content }}");
    assert_eq!(s.can_switch_off(), Some(false));
    assert!(!s.reads_effort());
}

#[test]
fn what_is_asked_maps_to_the_variables() {
    let high = Thinking::On {
        effort: Some(Effort::High),
    };
    let told = ThinkingVars {
        enable_thinking: true,
        reasoning_effort: Some("high"),
    };
    assert_eq!(high.vars(None), told);
    assert_eq!(
        Thinking::On { effort: None }.vars(None),
        ThinkingVars::flag(true)
    );
    assert_eq!(Thinking::Off.vars(None), OFF);
}

/// A render that got no answer, as one that ran out of time.
fn unanswered() -> RenderError {
    RenderError {
        message: "the render took too long".into(),
        raised: None,
        transient: true,
    }
}

/// An error of the template's own.
fn broken() -> RenderError {
    RenderError {
        transient: false,
        ..unanswered()
    }
}

#[test]
fn a_template_is_probed_once() {
    let cache = Cache::default();
    let renders = Cell::new(0);
    let now = Instant::now();
    let render = |_, _| {
        renders.set(renders.get() + 1);
        Ok("same".to_owned())
    };
    assert!(support_in(&cache, "t", now, render).is_some());
    let first = renders.get();
    assert!(first > 0);
    assert!(support_in(&cache, "t", now, render).is_some());
    assert_eq!(renders.get(), first);
}

/// The probe ends at the render that fails, whichever it is. A template's own error is kept; a
/// render with no answer is tried again, but not before the delay is over.
#[test]
fn a_failed_probe_is_tried_again_only_where_it_got_no_answer() {
    for failing in [1, 4, 9] {
        for (error, retried) in [(unanswered(), true), (broken(), false)] {
            let cache = Cache::default();
            let renders = Cell::new(0);
            let start = Instant::now();
            let at = |now| {
                support_in(&cache, "t", now, |_, _| {
                    renders.set(renders.get() + 1);
                    match renders.get() == failing {
                        true => Err(error.clone()),
                        false => Ok("same".to_owned()),
                    }
                })
            };
            assert_eq!(at(start), None, "render {failing}");
            assert_eq!(renders.get(), failing, "the probe ends at the failure");
            assert_eq!(at(start + PROBE_RETRY_DELAY / 2), None);
            assert_eq!(renders.get(), failing, "no render within the delay");
            assert_eq!(at(start + PROBE_RETRY_DELAY).is_some(), retried);
            assert_eq!(renders.get() > failing, retried);
        }
    }
}

/// All the renders share one deadline, and none starts after it.
#[test]
fn no_render_starts_after_the_probe_s_time_is_up() {
    let cache = Cache::default();
    let renders = Cell::new(0);
    let long_ago = Instant::now()
        .checked_sub(2 * PROBE_TIME_MAX)
        .expect("a machine that has been up that long");
    let found = support_in(&cache, "t", long_ago, |_, _| {
        renders.set(renders.get() + 1);
        Ok("same".to_owned())
    });
    assert_eq!((found, renders.get()), (None, 0));

    let now = Instant::now();
    let mut deadlines = Vec::new();
    support_in(&cache, "u", now, |_, deadline| {
        deadlines.push(deadline);
        Ok("same".to_owned())
    });
    assert!(deadlines.len() > 1);
    assert!(deadlines.iter().all(|&d| d == now + PROBE_TIME_MAX));
}

#[test]
fn a_template_that_refuses_the_probe_is_not_known() {
    let template = "{{ raise_exception('a system message first') }}";
    assert_eq!(thinking_support(template), None);
}

#[test]
fn the_cache_is_bounded() {
    let cache = Cache::default();
    for i in 0..=PROBE_CACHE_CAPACITY {
        support_in(&cache, &i.to_string(), Instant::now(), |_, _| {
            Ok(String::new())
        });
        assert!(lock(&cache).len() <= PROBE_CACHE_CAPACITY);
    }
}

/// The documented limit: the probe's conversation has no system message, so the mode SmolLM3
/// takes from one is not seen.
#[test]
fn a_conversation_that_overrides_the_switch_is_not_seen() {
    let render = |enable| {
        let messages = vec![
            json!({"role": "system", "content": "Be brief. /no_think"}),
            json!({"role": "user", "content": "hi"}),
        ];
        let vars = ThinkingVars::flag(enable);
        let now = Some(SystemTime::UNIX_EPOCH);
        render_template_vars(SMOLLM3, messages, Value::Null, "", "", true, vars, now)
            .expect("render")
    };
    assert_eq!(support(SMOLLM3).can_switch_off(), Some(true));
    assert_eq!(render(true), render(false));
}
