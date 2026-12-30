//! Chat templates turn values into text as Python's Jinja2 does: Hugging Face's
//! `apply_chat_template` renders with it, so it is what a model was trained on. Every row of
//! `fixtures/jinja2_text.json` is a template, the variables it is rendered with, and what Jinja2
//! printed (or that it raised); `fixtures/jinja2_text.py` generated it, and says how to regenerate.
//! Each row is rendered here through `render_template`, so no Python is needed at test time.

use infr_chat::render_template;
use serde_json::Value;

const FIXTURE: &str = include_str!("fixtures/jinja2_text.json");

/// How the generator hands a row its variables: they travel as `tools`, read as `v`.
const VARS_PREFIX: &str = "{% set v = tools %}";

/// Rows where infr does not print what Jinja2 prints, with what infr prints today (`None`: it
/// refuses the template). Each is asserted as it stands, so a change to any of them is noticed:
/// a row that starts matching Python fails here until its entry is deleted.
const KNOWN_GAPS: &[(&str, Option<&str>)] = &[
    // A deliberate limit: a value nested deeper than `jnjr::limits::DEFAULT_MAX_NESTING_DEPTH`
    // (128) is refused rather than walked (it would otherwise recurse on the stack as deep as the
    // template likes).
    (
        "{% set ns = namespace(x=[]) %}{% for i in range(200) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x | string | length }}",
        None,
    ),
    // Also deliberate (`jnjr::limits::DEFAULT_MAX_REPEATED_BYTES`): a string repeated past
    // 100,000,000 bytes is refused.
    ("{{ ('x' * 100000001) | length }}", None),
];

/// Whole templates from `fixtures/`, rendered by the generator through Jinja2 (its
/// `TEMPLATE_RENDERS`, the fixture's `renders`) and here through infr with the same variables.
/// Qwen3.5 prints each scalar argument of a replayed tool call with `| string`: a bool, none, an
/// exponent-range float and a tie float are where infr used to differ.
#[test]
fn whole_templates_render_as_python_jinja2_renders_them() {
    let doc: Value = serde_json::from_str(FIXTURE).expect("fixture parses");
    let renders = doc["renders"].as_array().expect("renders");
    assert!(!renders.is_empty());
    for case in renders {
        let name = case["template"].as_str().expect("template name");
        let source = match name {
            "qwen35_chat_template.jinja" => include_str!("fixtures/qwen35_chat_template.jinja"),
            other => panic!("no include for {other}"),
        };
        let messages = case["messages"].as_array().expect("messages").clone();
        let got = render_template(
            source,
            messages,
            case["tools"].clone(),
            "<s>",
            "</s>",
            true,
            true,
        )
        .expect("renders");
        assert_eq!(got, case["python"].as_str().expect("python text"), "{name}");
    }
}

/// What a row expects: Jinja2's text, or `None` when Jinja2 raised.
fn python(row: &Value) -> Option<&str> {
    row.get("python").map(|p| p.as_str().expect("text"))
}

#[test]
fn values_become_text_as_python_jinja2_writes_them() {
    let doc: Value = serde_json::from_str(FIXTURE).expect("fixture parses");
    let vars = doc["vars"].clone();
    let rows = doc["rows"].as_array().expect("rows");
    assert!(rows.len() > 600, "only {} rows", rows.len());
    let mut wrong = Vec::new();
    let mut gaps_seen = 0;
    for row in rows {
        let template = row["template"].as_str().expect("template");
        let expr = template.strip_prefix(VARS_PREFIX).unwrap_or(template);
        let got = render_template(template, vec![], vars.clone(), "", "", false, true).ok();
        let want = python(row);
        match KNOWN_GAPS.iter().find(|(gap, _)| *gap == expr) {
            Some(&(_, today)) => {
                gaps_seen += 1;
                if got.as_deref() != today {
                    wrong.push(format!(
                        "{expr}\n  known gap changed: got {got:?}, recorded {today:?}"
                    ));
                } else if got.as_deref() == want {
                    wrong.push(format!(
                        "{expr}\n  matches Python now: delete it from KNOWN_GAPS"
                    ));
                }
            }
            None if got.as_deref() != want => {
                wrong.push(format!("{expr}\n  got  {got:?}\n  want {want:?}"));
            }
            None => {}
        }
    }
    assert_eq!(
        gaps_seen,
        KNOWN_GAPS.len(),
        "a KNOWN_GAPS entry names no fixture row"
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
