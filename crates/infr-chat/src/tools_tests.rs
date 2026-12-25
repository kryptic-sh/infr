use super::pipe::{STR_DELIM, parse_value};
use super::trace::remove_spans;
use super::*;
use crate::{split_channels, split_think};
use serde_json::json;

/// No tool declared: the marked dialects parse, a bare-JSON object never is a call.
fn no_tools() -> ToolSchemas {
    ToolSchemas::default()
}

/// The tools the dialect tests call: `ls`, `get_weather` and `bash`, no parameter typed.
fn declared() -> ToolSchemas {
    ToolSchemas::from_tools(&json!([
        {"type": "function", "function": {"name": "ls"}},
        {"type": "function", "function": {"name": "get_weather"}},
        {"type": "function", "function": {"name": "bash"}},
    ]))
}

/// `write_file(path: string, content: string, n: integer, any: no type, mixed: string|number)`.
fn write_file_tools() -> ToolSchemas {
    ToolSchemas::from_tools(&json!([{"type": "function", "function": {
        "name": "write_file",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
            "n": {"type": "integer"},
            "any": {},
            "mixed": {"type": ["string", "number"]},
            "maybe": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        }},
    }}]))
}

fn xml_call(params: &str) -> String {
    format!("<tool_call>\n<function=write_file>\n{params}</function>\n</tool_call>")
}

// --- split_channels --------------------------------------------------

#[test]
fn split_channels_reasoning_and_answer() {
    let full = "<|channel>thought\nI need to think about this.\n<channel|>The answer is 42.";
    let (r, c) = split_channels(full);
    assert_eq!(r, "I need to think about this.", "reasoning mismatch");
    assert_eq!(c, "The answer is 42.", "content mismatch");
}

#[test]
fn split_channels_no_marker_returns_reasoning_only() {
    let full = "<|channel>thought\nOnly reasoning here, no final marker.";
    let (r, c) = split_channels(full);
    assert_eq!(r, "Only reasoning here, no final marker.");
    assert_eq!(c, "", "content should be empty when marker absent");
}

#[test]
fn split_channels_strips_all_marker_variants() {
    // Both head and tail may contain stray markers from the model.
    let full = "<|channel|>thought\nsome thought<|channel|><channel|>the answer";
    let (r, c) = split_channels(full);
    assert!(!r.contains("<|channel"), "stray markers in reasoning");
    assert!(!c.contains("<channel|"), "stray markers in content");
    assert_eq!(r, "some thought");
    assert_eq!(c, "the answer");
}

#[test]
fn split_channels_empty_input() {
    let (r, c) = split_channels("");
    assert_eq!(r, "");
    assert_eq!(c, "");
}

// --- parse_tool_calls ------------------------------------------------

#[test]
fn parse_tool_calls_bash_single_arg() {
    // Strings wrapped in <|"|>…<|"|>
    let text = r#"<|tool_call>call:bash{command:<|"|>ls<|"|>}<tool_call|>"#;
    let (clean, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "bash");
    assert_eq!(calls[0].arguments, json!({"command": "ls"}));
    assert_eq!(
        clean.trim(),
        "",
        "clean should have no leftover tool-call text"
    );
}

#[test]
fn parse_tool_calls_multi_arg() {
    let text = r#"<|tool_call>call:write_file{path:<|"|>/tmp/x.txt<|"|>,content:<|"|>hello<|"|>}<tool_call|>"#;
    let (_, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "write_file");
    assert_eq!(
        calls[0].arguments,
        json!({"path": "/tmp/x.txt", "content": "hello"})
    );
}

#[test]
fn parse_tool_calls_nested_values() {
    // Nested object + array
    let text = r#"<|tool_call>call:query{filter:{field:<|"|>name<|"|>,values:[<|"|>a<|"|>,<|"|>b<|"|>]}}<tool_call|>"#;
    let (_, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "query");
    let args = &calls[0].arguments;
    assert_eq!(args["filter"]["field"], json!("name"));
    assert_eq!(args["filter"]["values"], json!(["a", "b"]));
}

#[test]
fn parse_tool_calls_numeric_and_bool_args() {
    let text = r#"<|tool_call>call:set_config{timeout:30,enabled:true,ratio:0.5}<tool_call|>"#;
    let (_, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments["timeout"], json!(30));
    assert_eq!(calls[0].arguments["enabled"], json!(true));
    // f64 comparison via as_f64
    let ratio = calls[0].arguments["ratio"].as_f64().unwrap();
    assert!((ratio - 0.5).abs() < 1e-9);
}

#[test]
fn parse_tool_calls_no_tool_call_empty_vec() {
    let text = "Just a plain answer with no tool calls.";
    let (clean, calls) = parse_tool_calls(text);
    assert!(calls.is_empty());
    assert_eq!(clean, text);
}

#[test]
fn unexpected_container_delimiter_is_not_a_value() {
    assert!(
        parse_value(b"}", 0, 0).is_none(),
        "a value parser must reject a delimiter without consuming it"
    );
}

#[test]
fn malformed_array_delimiter_does_not_loop() {
    let (_, calls) = parse_tool_calls("<|tool_call>call:x{a:[}]}<tool_call|>");
    assert!(calls.is_empty());
}

/// Where the delimiter rejection draws its line, asserted rather than described. A valueless
/// entry costs THAT ENTRY and nothing else — the surrounding call survives with the pairs that
/// did parse, which is the whole point: a model that fumbles one argument should not lose the
/// others. Only a malformation with no entry to drop (a stray delimiter inside an ARRAY)
/// takes the call down, because there the loop cannot otherwise advance.
#[test]
fn a_valueless_entry_costs_only_itself() {
    let args = |t: &str| {
        let (_, calls) = parse_tool_calls(t);
        calls.first().map(|c| c.arguments.clone())
    };

    // The entry goes; its siblings, on both sides of it, stay.
    assert_eq!(
        args(r#"<|tool_call>call:x{a:,b:<|"|>We have something<|"|>}<tool_call|>"#),
        Some(serde_json::json!({ "b": "We have something" }))
    );
    assert_eq!(
        args("<|tool_call>call:x{a:1,b:,c:3}<tool_call|>"),
        Some(serde_json::json!({ "a": 1, "c": 3 }))
    );
    // Sole entry valueless → the call still fires, with no arguments.
    assert_eq!(
        args("<|tool_call>call:x{a:}<tool_call|>"),
        Some(serde_json::json!({}))
    );

    // Truncated rather than valueless: the value position runs off the end.
    assert_eq!(
        args("<|tool_call>call:x{a:<tool_call|>"),
        Some(serde_json::json!({ "a": null })),
        "a stream cut mid-value must still yield a best-effort call"
    );

    // Well-formed input is untouched, including empty containers.
    assert_eq!(
        args("<|tool_call>call:x{a:1,b:[1,2],c:{}}<tool_call|>"),
        Some(serde_json::json!({ "a": 1, "b": [1, 2], "c": {} }))
    );

    // No entry to drop and no way forward: the array arm still takes the whole call down,
    // which is what stops the unbounded-allocation loop.
    assert!(
        parse_tool_calls("<|tool_call>call:x{a:[}]}<tool_call|>")
            .1
            .is_empty()
    );
}

/// Every container loop must advance its cursor on every path.
///
/// This parser runs on model output, which in `infr serve` a request can steer, and a loop that
/// leaves the cursor parked never ends. The object arm's valueless-entry skip is one place that
/// has to get this right.
///
/// Cheap enough to be exhaustive rather than sampled, which is what makes it a regression test
/// and not a fuzz run: every 6-byte body over the punctuation that drives those loops. There is
/// nothing to assert about the RESULTS — the property is only that each call returns at all, so
/// a regression shows up as this test hanging or exhausting memory rather than failing.
#[test]
fn delimiter_soup_always_terminates() {
    let alphabet = ["{", "}", "[", "]", ",", ":", "a", "\"", STR_DELIM];
    let mut n = 0u64;
    for w in 0..alphabet.len().pow(6) {
        let mut body = String::new();
        let mut x = w;
        for _ in 0..6 {
            body.push_str(alphabet[x % alphabet.len()]);
            x /= alphabet.len();
        }
        let text = format!("<|tool_call>call:x{body}<tool_call|>");
        let _ = parse_tool_calls(&text);
        n += 1;
    }
    assert_eq!(n, 531_441, "every case must have returned");
}

#[test]
fn parse_tool_calls_multiple_calls() {
    let text = "<|tool_call>call:foo{x:<|\"|>1<|\"|>}<tool_call|> middle <|tool_call>call:bar{y:<|\"|>2<|\"|>}<tool_call|> suffix.";
    let (clean, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "foo");
    assert_eq!(calls[1].name, "bar");
    assert!(clean.contains("middle"));
    assert!(clean.contains("suffix"));
}

#[test]
fn parse_tool_calls_text_preserved_around_blocks() {
    let text = "Before.<|tool_call>call:ping{}<tool_call|>After.";
    let (clean, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "ping");
    assert!(
        clean.contains("Before.") || clean.contains("After."),
        "surrounding text should survive: {clean:?}"
    );
}

// --- parse_hermes_tool_calls (Qwen3 / Hermes) ------------------------

#[test]
fn hermes_single_call_object_args() {
    let text =
        "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "bash");
    assert_eq!(calls[0].arguments, json!({"command": "ls"}));
    assert_eq!(clean, "");
}

#[test]
fn hermes_string_args_are_reparsed() {
    // Some templates emit arguments as an embedded JSON string.
    let text = r#"<tool_call>{"name":"get","arguments":"{\"id\":7}"}</tool_call>"#;
    let (_, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, json!({"id": 7}));
}

#[test]
fn hermes_accepts_parameters_key() {
    // Object form under `parameters`.
    let text = r#"<tool_call>{"name":"get_weather","parameters":{"city":"Paris"}}</tool_call>"#;
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert_eq!(clean, "");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, json!({"city": "Paris"}));

    // Stringified JSON form under `parameters`.
    let text =
        r#"<tool_call>{"name":"get_weather","parameters":"{\"city\":\"Paris\"}"}</tool_call>"#;
    let (_, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, json!({"city": "Paris"}));

    // When both keys are present, `arguments` wins.
    let text = r#"<tool_call>{"name":"get_weather","arguments":{"city":"Lyon"},"parameters":{"city":"Paris"}}</tool_call>"#;
    let (_, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, json!({"city": "Lyon"}));
}

#[test]
fn hermes_wraps_non_object_arguments_in_value_object() {
    for (raw, want) in [
        (
            r#"<tool_call>{"name":"f","arguments":[1,2]}</tool_call>"#,
            json!({"value": [1, 2]}),
        ),
        (
            r#"<tool_call>{"name":"f","arguments":42}</tool_call>"#,
            json!({"value": 42}),
        ),
        (
            r#"<tool_call>{"name":"f","arguments":"raw text"}</tool_call>"#,
            json!({"value": "raw text"}),
        ),
        (
            r#"<tool_call>{"name":"f","parameters":[true]}</tool_call>"#,
            json!({"value": [true]}),
        ),
    ] {
        let (_, calls) = parse_hermes_tool_calls(raw, &no_tools());
        assert_eq!(calls.len(), 1, "{raw}");
        assert_eq!(calls[0].arguments, want, "{raw}");
    }
}

#[test]
fn hermes_multiple_calls_and_surrounding_text() {
    let text = "ok <tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call> then <tool_call>{\"name\":\"b\",\"arguments\":{\"x\":1}}</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "a");
    assert_eq!(calls[1].name, "b");
    assert!(clean.contains("ok") && clean.contains("then"));
}

#[test]
fn hermes_no_calls_passes_text_through() {
    let text = "Just an answer.";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert!(calls.is_empty());
    assert_eq!(clean, "Just an answer.");
}

#[test]
fn hermes_malformed_body_is_skipped() {
    let text = "<tool_call>not json</tool_call>";
    let (_, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert!(calls.is_empty());
}

#[test]
fn hermes_empty_name_is_rejected() {
    let text = r#"<tool_call>{"name":"","arguments":{}}</tool_call>"#;
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert!(calls.is_empty());
    assert_eq!(clean, text);
}

/// An unterminated `<tool_call>` (the turn ran out of budget mid-call) makes no call, so it
/// stays in `clean`: what the model wrote is shown rather than silently lost — the same rule
/// `parse_tool_calls_dangling_opener_is_kept` pins for the pipe-marker dialect.
#[test]
fn hermes_dangling_opener_is_kept() {
    let text = "Answer text.<tool_call>{\"name\":\"foo\",\"argum";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert!(calls.is_empty());
    assert_eq!(clean, text);
}

/// A block whose body parses as NEITHER dialect makes no call — that half is
/// `hermes_malformed_body_is_skipped` — and stays in `clean` verbatim, alone or beside a
/// block that did parse, which is removed with nothing else but the second of the two gaps it
/// sat between.
#[test]
fn hermes_unparseable_block_is_kept() {
    let text = "Sure.<tool_call>not json</tool_call>Done.";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert!(calls.is_empty());
    assert_eq!(clean, text);

    let good = "<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(&format!("A {good} B{}", &text[5..]), &no_tools());
    assert_eq!(calls.len(), 1);
    assert_eq!(clean, "A B<tool_call>not json</tool_call>Done.");
}

// --- split_think -----------------------------------------------------

#[test]
fn think_splits_reasoning_and_content() {
    let (r, c) = split_think("<think>\nplanning\n</think>\nThe answer is 42.", true);
    assert_eq!(r, "planning");
    assert_eq!(c, "The answer is 42.");
}

#[test]
fn think_prefilled_open_marker() {
    // Template prefilled `<think>`, so output begins mid-reasoning with only the close marker.
    let (r, c) = split_think("reasoning here</think>answer", true);
    assert_eq!(r, "reasoning here");
    assert_eq!(c, "answer");
}

#[test]
fn think_off_reads_only_a_leading_block() {
    // The quoted tags are prose when thinking is off: they stay content.
    let (r, c) = split_think("Wrap it in <think>plan</think> tags.", false);
    assert_eq!(
        (r.as_str(), c.as_str()),
        ("", "Wrap it in <think>plan</think> tags.")
    );
    let (r, c) = split_think("reasoning</think>answer", false);
    assert_eq!((r.as_str(), c.as_str()), ("", "reasoning</think>answer"));
    // A leading block still is reasoning; a second one after it is content.
    let (r, c) = split_think("<think>a</think>x<think>b</think>y", false);
    assert_eq!((r.as_str(), c.as_str()), ("a", "x<think>b</think>y"));
    let (r, c) = split_think("<think>a", false);
    assert_eq!((r.as_str(), c.as_str()), ("a", ""));
    // Thinking on reads the same quoted text as reasoning.
    let (r, c) = split_think("Wrap it in <think>plan</think> tags.", true);
    assert_eq!((r.as_str(), c.as_str()), ("plan", "Wrap it in  tags."));
}

#[test]
fn think_absent_is_all_content() {
    let (r, c) = split_think("plain answer", true);
    assert_eq!(r, "");
    assert_eq!(c, "plain answer");
}

#[test]
fn parses_xml_function_tool_call_qwen36() {
    let text =
        "<tool_call>\n<function=ls>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert!(clean.is_empty(), "clean: {clean:?}");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "ls");
    assert_eq!(calls[0].arguments["path"], serde_json::json!("."));
}

#[test]
fn any_dialect_pipe_marker_gemma4() {
    let text = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>";
    let (_, calls) = parse_any_tool_calls(text, &declared());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
}

#[test]
fn any_dialect_xml_function_qwen36() {
    let text =
        "<tool_call>\n<function=ls>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>";
    let (_, calls) = parse_any_tool_calls(text, &declared());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "ls");
}

#[test]
fn any_dialect_bare_json_llama3() {
    let text = "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}";
    let (clean, calls) = parse_any_tool_calls(text, &declared());
    assert!(clean.is_empty());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments["city"], serde_json::json!("Paris"));

    // Stringified non-object arguments wrap in `{"value": ...}`, keeping `arguments` an object.
    let text = r#"{"name": "ls", "arguments": "[1,2]"}"#;
    let (clean, calls) = parse_any_tool_calls(text, &declared());
    assert!(clean.is_empty());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "ls");
    assert_eq!(calls[0].arguments, json!({"value": [1, 2]}));
}

#[test]
fn a_bare_json_object_naming_no_declared_tool_is_not_a_call() {
    let text = r#"{"name": "Alice", "age": 30}"#;
    for tools in [no_tools(), declared()] {
        let (clean, calls) = parse_any_tool_calls(text, &tools);
        assert!(calls.is_empty(), "{calls:?}");
        assert_eq!(clean, text);
    }
}

#[test]
fn xml_string_parameters_stay_literal() {
    let text = xml_call(
        "<parameter=path>\ntrue\n</parameter>\n\
         <parameter=content>\n{\"a\": 1}\n</parameter>\n\
         <parameter=n>\n123\n</parameter>\n",
    );
    let (_, calls) = parse_hermes_tool_calls(&text, &write_file_tools());
    assert_eq!(
        calls[0].arguments,
        json!({"path": "true", "content": "{\"a\": 1}", "n": 123})
    );
    let (_, calls) = parse_hermes_tool_calls(
        &xml_call("<parameter=content>\n123\n</parameter>\n"),
        &write_file_tools(),
    );
    assert_eq!(calls[0].arguments, json!({"content": "123"}));
}

#[test]
fn a_string_parameter_keeps_its_indentation_and_blank_lines() {
    let text = xml_call("<parameter=content>\n    fn main() {}\n\n</parameter>\n");
    let (_, calls) = parse_hermes_tool_calls(&text, &write_file_tools());
    assert_eq!(calls[0].arguments, json!({"content": "    fn main() {}\n"}));
}

#[test]
fn xml_union_types_coerce_only_to_declared_types() {
    let call = |param: &str, raw: &str| {
        let text = xml_call(&format!("<parameter={param}>\n{raw}\n</parameter>\n"));
        parse_hermes_tool_calls(&text, &write_file_tools()).1[0].arguments[param].clone()
    };
    assert_eq!(call("mixed", "12"), json!(12));
    assert_eq!(call("mixed", "true"), json!("true"));
    assert_eq!(call("mixed", "\"q\""), json!("\"q\""));
    assert_eq!(call("maybe", "null"), json!(null));
    assert_eq!(call("maybe", "7"), json!("7"));
    // No string among the kinds: JSON, else the text.
    assert_eq!(call("n", "7"), json!(7));
    assert_eq!(call("n", "seven"), json!("seven"));
}

#[test]
fn xml_undeclared_parameter_keeps_json_coercion() {
    let text = "<tool_call>\n<function=other>\n<parameter=a>\n12\n</parameter>\n\
                <parameter=b>\nhi\n</parameter>\n</function>\n</tool_call>";
    for tools in [no_tools(), write_file_tools()] {
        let (_, calls) = parse_hermes_tool_calls(text, &tools);
        assert_eq!(calls[0].arguments, json!({"a": 12, "b": "hi"}));
    }
    // A declared tool's undeclared parameter, and a parameter declared with no `type`.
    let text = xml_call("<parameter=zzz>\n5\n</parameter>\n<parameter=any>\ntrue\n</parameter>\n");
    let (_, calls) = parse_hermes_tool_calls(&text, &write_file_tools());
    assert_eq!(calls[0].arguments, json!({"zzz": 5, "any": true}));
}

#[test]
fn an_xml_block_with_an_unclosed_parameter_is_shown_not_called() {
    let text = "<tool_call>\n<function=f><parameter=a>1</parameter><parameter=b>2</function>\n</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert!(calls.is_empty());
    assert_eq!(clean, text);
}

#[test]
fn an_xml_parameter_with_no_key_terminator_is_shown_not_called() {
    let text =
        "<tool_call>\n<function=f><parameter=a>1</parameter><parameter=b</function>\n</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert!(calls.is_empty());
    assert_eq!(clean, text);
}

#[test]
fn an_xml_value_containing_another_parameter_opener_is_shown_not_called() {
    let text = "<tool_call>\n<function=f><parameter=a>1<parameter=b>2</parameter></function>\n</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert!(calls.is_empty());
    assert_eq!(clean, text);
}

#[test]
fn a_framed_xml_value_may_mention_the_parameter_tag() {
    let text = "<tool_call>\n<function=f>\n<parameter=content>\nUse <parameter=x> tags\n</parameter>\n</function>\n</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert_eq!(clean, "");
    assert_eq!(
        calls[0].arguments,
        json!({"content": "Use <parameter=x> tags"})
    );
}

#[test]
fn a_framed_xml_value_keeps_a_literal_close_tag_that_no_newline_precedes() {
    let text = "<tool_call>\n<function=f>\n<parameter=content>\nend with </parameter> mid-line\nmore\n</parameter>\n<parameter=n>\n7\n</parameter>\n</function>\n</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert_eq!(clean, "");
    assert_eq!(
        calls[0].arguments,
        json!({"content": "end with </parameter> mid-line\nmore", "n": 7})
    );
}

#[test]
fn a_framed_value_closed_with_the_next_parameter_directly_after_still_parses() {
    for gap in ["", " ", "\r\n"] {
        let text = format!(
            "<tool_call>\n<function=f>\n<parameter=a>\nfoo\n</parameter>{gap}<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>"
        );
        let (clean, calls) = parse_hermes_tool_calls(&text, &no_tools());
        assert_eq!(clean, "", "{gap:?}");
        assert_eq!(calls[0].arguments, json!({"a": "foo", "b": 2}), "{gap:?}");
    }
}

#[test]
fn an_empty_framed_xml_value_is_an_empty_string() {
    let text = "<tool_call>\n<function=f>\n<parameter=a>\n</parameter>\n</function>\n</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert_eq!(clean, "");
    assert_eq!(calls[0].arguments, json!({"a": ""}));
}

#[test]
fn a_framed_value_close_followed_by_other_text_is_shown_not_called() {
    let text = "<tool_call>\n<function=f>\n<parameter=a>\nfoo\n</parameter>\nstray words\n</function>\n</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert!(calls.is_empty());
    assert_eq!(clean, text);
}

#[test]
fn a_framed_value_close_before_another_parameter_ends_the_value() {
    // Ambiguous: the text may be one value holding a close line, or two parameters. Pinned as
    // two, the reading the format's own framing gives.
    let text = "<tool_call>\n<function=f>\n<parameter=content>\nx\n</parameter>\n<parameter=y>\nz\n</parameter>\n</function>\n</tool_call>";
    let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
    assert_eq!(clean, "");
    assert_eq!(calls[0].arguments, json!({"content": "x", "y": "z"}));
}

#[test]
fn an_undeclared_parameter_inside_a_framed_value_stays_in_the_value() {
    let text =
        xml_call("<parameter=content>\nline1\n</parameter>\n<parameter=foo>\nbar\n</parameter>\n");
    let (clean, calls) = parse_hermes_tool_calls(&text, &write_file_tools());
    assert_eq!(clean, "");
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments,
        json!({"content": "line1\n</parameter>\n<parameter=foo>\nbar"})
    );

    // Scanning continues past an undeclared parameter and closes at the next declared one.
    let text = xml_call(
        "<parameter=content>\nline1\n</parameter>\n<parameter=foo>\nbar\n</parameter>\n\
         <parameter=path>\nout.txt\n</parameter>\n",
    );
    let (clean, calls) = parse_hermes_tool_calls(&text, &write_file_tools());
    assert_eq!(clean, "");
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments,
        json!({
            "content": "line1\n</parameter>\n<parameter=foo>\nbar",
            "path": "out.txt",
        })
    );
}

#[test]
fn a_declared_parameter_closes_a_framed_value() {
    for opener in ["<parameter=path>", "<parameter= path >"] {
        let text = xml_call(&format!(
            "<parameter=content>\nhello\n</parameter>\n{opener}\nout.txt\n</parameter>\n"
        ));
        let (clean, calls) = parse_hermes_tool_calls(&text, &write_file_tools());
        assert_eq!(clean, "", "{opener}");
        assert_eq!(calls.len(), 1, "{opener}");
        assert_eq!(
            calls[0].arguments,
            json!({"content": "hello", "path": "out.txt"}),
            "{opener}"
        );
    }
}

#[test]
fn an_undeclared_tool_closes_a_framed_value_before_any_parameter() {
    let text = "<tool_call>\n<function=other>\n<parameter=content>\nx\n</parameter>\n<parameter=foo>\ny\n</parameter>\n</function>\n</tool_call>";
    for tools in [no_tools(), write_file_tools()] {
        let (clean, calls) = parse_hermes_tool_calls(text, &tools);
        assert_eq!(clean, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"content": "x", "foo": "y"}));
    }
}

#[test]
fn a_tool_with_empty_parameters_closes_a_framed_value_before_any_parameter() {
    let empty_props = ToolSchemas::from_tools(&json!([{
        "type": "function",
        "function": {
            "name": "ls",
            "parameters": {"type": "object", "properties": {}},
        },
    }]));
    let text = "<tool_call>\n<function=ls>\n<parameter=content>\nx\n</parameter>\n<parameter=foo>\ny\n</parameter>\n</function>\n</tool_call>";
    for tools in [declared(), empty_props] {
        let (clean, calls) = parse_hermes_tool_calls(text, &tools);
        assert_eq!(clean, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"content": "x", "foo": "y"}));
    }
}

#[test]
fn xml_text_around_the_parameters_makes_the_block_shown_not_called() {
    for body in [
        "<function=f>junk<parameter=a>1</parameter></function>",
        "<function=f><parameter=a>1</parameter>junk<parameter=b>2</parameter></function>",
        "<function=f><parameter=a>1</parameter>junk</function>",
        "<function=f><parameter=a>1</parameter></function>junk",
    ] {
        let text = format!("<tool_call>\n{body}\n</tool_call>");
        let (clean, calls) = parse_hermes_tool_calls(&text, &no_tools());
        assert!(calls.is_empty(), "{body}");
        assert_eq!(clean, text);
    }
}

#[test]
fn a_compact_xml_call_with_no_newlines_or_closing_function_tag_parses() {
    for tail in ["</function>", ""] {
        let text = format!(
            "<tool_call><function=f><parameter=a>1</parameter><parameter=b>hi</parameter>{tail}</tool_call>"
        );
        let (clean, calls) = parse_hermes_tool_calls(&text, &no_tools());
        assert_eq!(clean, "");
        assert_eq!(calls[0].arguments, json!({"a": 1, "b": "hi"}));
    }
}

#[test]
fn any_dialect_prose_with_json_is_not_a_call() {
    let text = "The config looks like {\"name\": \"x\"} but I did not call anything.";
    let (clean, calls) = parse_any_tool_calls(text, &declared());
    assert!(calls.is_empty());
    assert_eq!(clean, text);
}

// --- parse_value corruption fixes ------------------------------------

#[test]
fn a_delimited_string_keeps_backslash_sequences_literally() {
    let text = r#"<|tool_call>call:write{content:<|"|>a\nb\tc\u0041<|"|>}<tool_call|>"#;
    let (_, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments["content"], json!(r"a\nb\tc\u0041"));
}

#[test]
fn a_json_quoted_string_still_decodes_surrogate_pair_escapes() {
    // The kept JSON-quoted arm: U+1F600 as a surrogate pair.
    let text = r#"<|tool_call>call:emoji{c:"\uD83D\uDE00"}<tool_call|>"#;
    let (_, calls) = parse_tool_calls(text);
    assert_eq!(calls[0].arguments["c"], json!("\u{1F600}"));
}

/// Each case's expected arguments follow llama.cpp's `gemma4-string` rule
/// (`common/parsers/gemma4.cpp`: delimiter, `until(delimiter)`, delimiter) and
/// `gemma4_to_json` (`common/chat-peg-parser.cpp`, the `STRING_CONTENT` branch escapes the
/// content as a literal), so the decoded string is the raw text between the delimiters.
/// The cases that put a JSON-quoted string beside a delimited one are the exception: that
/// is infr's own leniency (`parse_value`'s quote arm), and llama.cpp, whose `gemma4-value` has
/// no JSON-quoted string, rejects those calls.
fn gemma_string_cases() -> Vec<(String, Value)> {
    let d = STR_DELIM;
    let tricky = "a},b:[x]: <|tool_call>";
    vec![
        (
            format!(r#"call:bash{{command:{d}echo "hi" > C:\new{d}}}"#),
            json!({"command": r#"echo "hi" > C:\new"#}),
        ),
        (
            format!("call:w{{c:{d}line1\nline2{d}}}"),
            json!({"c": "line1\nline2"}),
        ),
        (format!("call:w{{c:{d}{d}}}"), json!({"c": ""})),
        (
            format!("call:w{{c:{d}{d},e:{d}x{d}}}"),
            json!({"c": "", "e": "x"}),
        ),
        (format!("call:w{{c:{d}ends{d}}}"), json!({"c": "ends"})),
        (
            format!(r#"call:w{{a:{d}x{d},b:"y"}}"#),
            json!({"a": "x", "b": "y"}),
        ),
        (
            format!(r#"call:w{{b:"y",a:{d}x"z{d}}}"#),
            json!({"a": "x\"z", "b": "y"}),
        ),
        (format!("call:w{{c:{d}\"{d}}}"), json!({"c": "\""})),
        (format!("call:w{{c:{d}{tricky}{d}}}"), json!({"c": tricky})),
        (
            format!("call:w{{{d}k, \"j{d}:{d}v{d}}}"),
            json!({"k, \"j": "v"}),
        ),
    ]
}

#[test]
fn a_gemma_string_holds_quotes_and_backslashes_raw() {
    for (body, want) in gemma_string_cases() {
        let text = format!("<|tool_call>{body}<tool_call|>");
        let (clean, calls) = parse_tool_calls(&text);
        assert_eq!(calls.len(), 1, "{text}");
        assert_eq!(calls[0].arguments, want, "{text}");
        assert_eq!(clean, "", "{text}");
    }
}

#[test]
fn a_delimited_key_is_read_raw() {
    let d = STR_DELIM;
    let text = format!("<|tool_call>call:f{{{d} a:b {d}:1,{d}x\"y{d}:{d}z{d}}}<tool_call|>");
    let (_, calls) = parse_tool_calls(&text);
    assert_eq!(calls[0].arguments, json!({" a:b ": 1, "x\"y": "z"}));
    // An unclosed key, or one with no colon after it, is no call.
    for bad in [
        format!("call:f{{{d}k:1}}"),
        format!("call:f{{{d}k{d}}}"),
        format!("call:f{{{d}k{d} :1}}"),
    ] {
        let (clean, calls) = parse_tool_calls(&format!("<|tool_call>{bad}<tool_call|>"));
        assert!(calls.is_empty(), "{bad}");
        assert!(clean.contains("call:f"), "{bad}");
    }
}

#[test]
fn tool_call_close_inside_a_gemma_string_does_not_end_the_call() {
    let d = STR_DELIM;
    let text = format!("<|tool_call>call:w{{c:{d}a<tool_call|>b{d}}}<tool_call|>tail");
    let (clean, calls) = parse_tool_calls(&text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, json!({"c": "a<tool_call|>b"}));
    assert_eq!(clean, "tail");
}

#[test]
fn an_unterminated_gemma_string_is_no_call_and_later_calls_fire() {
    let d = STR_DELIM;
    let text = format!(
        "<|tool_call>call:a{{c:{d}oops}}<tool_call|> mid <|tool_call>call:b{{c:{d}ok{d}}}<tool_call|>"
    );
    let (clean, calls) = parse_tool_calls(&text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "b");
    assert_eq!(calls[0].arguments, json!({"c": "ok"}));
    assert!(
        clean.contains("call:a"),
        "the broken block is shown: {clean:?}"
    );
}

#[test]
fn pipe_block_end_skips_markers_inside_strings() {
    let d = STR_DELIM;
    let text = format!("x{d}<tool_call|>{d}<tool_call|>y");
    assert_eq!(
        pipe_block_end(&text, 1),
        Some(1 + 2 * d.len() + TC_CLOSE.len())
    );
    // Never closed: the first plain marker.
    let open = format!("a{d}b<tool_call|>c");
    assert_eq!(pipe_block_end(&open, 0), Some(1 + d.len() + 1));
    assert_eq!(pipe_block_end("no close", 0), None);
}

/// The incremental scan gives the answer `pipe_block_end` gives for the whole text, however
/// the text arrived: closers and delimiters split across pushes, a string holding a closer, a
/// delimiter never closed, no closer at all.
#[test]
fn pipe_end_agrees_with_pipe_block_end_at_every_split() {
    let d = STR_DELIM;
    for text in [
        format!("x{d}<tool_call|>{d}<tool_call|>y"),
        format!("a{d}b<tool_call|>c<tool_call|>"),
        format!("a{d}b<tool_call|>c{d}<tool_call|>"),
        "no close".to_owned(),
        "<tool_call|>".to_owned(),
        format!("{d}{d}{d}<tool_call|>"),
    ] {
        let want = pipe_block_end(&text, 0);
        for at in 0..=text.len() {
            let mut end = PipeEnd::new(0);
            let early = end.advance(&text[..at], false);
            if let Some(e) = early {
                assert_eq!(Some(e), want, "{text:?} cut at {at}");
            }
            assert_eq!(end.advance(&text, true), want, "{text:?} cut at {at}");
        }
    }
}

#[test]
fn parse_tool_calls_non_finite_becomes_string() {
    let text = r#"<|tool_call>call:f{a:inf,b:NaN}<tool_call|>"#;
    let (_, calls) = parse_tool_calls(text);
    assert_eq!(calls[0].arguments["a"], json!("inf"));
    assert_eq!(calls[0].arguments["b"], json!("NaN"));
}

#[test]
fn parse_tool_calls_multibyte_key_preserved() {
    let text = r#"<|tool_call>call:f{café:<|"|>x<|"|>}<tool_call|>"#;
    let (_, calls) = parse_tool_calls(text);
    assert_eq!(calls[0].arguments["café"], json!("x"));
}

#[test]
fn parse_tool_calls_dangling_opener_is_kept() {
    // Unterminated `<|tool_call>` (no close) makes no call, so it stays in `clean`.
    let text = "Answer text.<|tool_call>call:foo{x:1}";
    let (clean, calls) = parse_tool_calls(text);
    assert!(calls.is_empty());
    assert_eq!(clean, text);
}

// --- depth / scan-bound hardening ------------------------------------

/// Deeply nested arguments must not recurse `parse_value` off the stack: in `infr serve` a request
/// can steer the model's output. The call is dropped rather than reported with truncated
/// arguments; like any block that does not parse, it stays in `clean`.
#[test]
fn parse_tool_calls_deeply_nested_object_is_rejected() {
    let depth = 50_000;
    let mut body = String::from("<|tool_call>call:x{");
    for _ in 0..depth {
        body.push_str("a:{");
    }
    body.push_str("}".repeat(depth + 1).as_str());
    body.push_str("<tool_call|>");

    let (clean, calls) = parse_tool_calls(&body);
    assert!(
        calls.is_empty(),
        "over-deep arguments must not yield a ToolCall, got {calls:?}"
    );
    assert_eq!(clean, body);
}

/// Same for arrays — `[` recurses through the other container arm, and a value that
/// bailed without advancing the cursor there would spin the array loop forever, so this
/// also pins that the rejection terminates rather than hangs.
#[test]
fn parse_tool_calls_deeply_nested_array_is_rejected() {
    let depth = 50_000;
    let mut body = String::from("<|tool_call>call:x{a:");
    body.push_str("[".repeat(depth).as_str());
    body.push_str("]".repeat(depth).as_str());
    body.push_str("}<tool_call|>");

    let (_, calls) = parse_tool_calls(&body);
    assert!(
        calls.is_empty(),
        "over-deep array arguments must not yield a ToolCall, got {calls:?}"
    );
}

/// Nesting that stays under the ceiling is untouched — the guard must not cost leniency
/// for the one or two levels real tool schemas use.
#[test]
fn parse_tool_calls_moderate_nesting_still_parses() {
    let text = r#"<|tool_call>call:q{a:{b:{c:{d:[1,2,[3]]}}}}<tool_call|>"#;
    let (_, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments["a"]["b"]["c"]["d"], json!([1, 2, [3]]));
}

/// A valueless entry (`{foo}`) followed by a colon somewhere later in the body must not
/// make the key scan swallow everything up to that far-away colon. Without the bound the
/// key comes out as `foo} note` and the value parse resumes mid-token, producing a call
/// that LOOKS well-formed but carries a garbage argument — worse than no parse, because
/// the caller acts on it.
#[test]
fn parse_tool_calls_key_scan_stops_at_closing_brace() {
    let text = "<|tool_call>call:f{foo} note: see http://example.com<tool_call|>";
    let (_, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "f");
    assert_eq!(
        calls[0].arguments,
        json!({}),
        "no garbage key may be invented from text past the closing brace"
    );
}

/// The same bound at a `,`: a valueless entry is dropped and the following well-formed
/// pair still parses, instead of the key scan running through the comma to a later colon.
#[test]
fn parse_tool_calls_key_scan_stops_at_comma() {
    let text = r#"<|tool_call>call:f{foo,bar:<|"|>ok<|"|>}<tool_call|>"#;
    let (_, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, json!({"bar": "ok"}));
}

/// The scan is quote-aware, so a quoted key containing `,` or `}` is still one key.
#[test]
fn parse_tool_calls_quoted_key_with_punctuation() {
    let text = r#"<|tool_call>call:f{"a,b}c":<|"|>v<|"|>}<tool_call|>"#;
    let (_, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, json!({"a,b}c": "v"}));
}

/// Quoted channel markers beside a parsed call stay in `clean` verbatim (channel stripping
/// belongs to the channel-format splitter, not the tool-call parser).
#[test]
fn parse_tool_calls_keeps_quoted_channel_markers() {
    let text = "<|tool_call>call:f{}<tool_call|> mentioning <|channel> and <channel|> here";
    let (clean, calls) = parse_tool_calls(text);
    assert_eq!(calls.len(), 1);
    assert_eq!(clean, " mentioning <|channel> and <channel|> here");
}

/// The traced parse gives the same clean text as the plain one, and each kept byte's origin
/// in the reply: a gap the cut rewrote is the parser's own, and quoted channel markers survive
/// with their original byte offsets.
#[test]
fn traced_parse_maps_kept_bytes_to_the_reply() {
    let reply = "A <tool_call>{\"name\": \"f\"}</tool_call>\tB<|channel>C";
    let (clean, calls) = parse_any_tool_calls_traced::<Origins>(reply, &declared());
    assert_eq!(calls.len(), 1);
    assert_eq!(
        (clean.text.clone(), calls),
        parse_any_tool_calls(reply, &declared())
    );
    assert_eq!(clean.text, "A B<|channel>C");
    let b = reply.find('B').unwrap();
    let mut expected = vec![Some(0), None];
    expected.extend((b..reply.len()).map(Some));
    assert_eq!(clean.origin, expected);
    for (i, o) in clean.origin.iter().enumerate() {
        if let Some(o) = o {
            assert_eq!(clean.text.as_bytes()[i], reply.as_bytes()[*o]);
        }
    }
}

#[test]
fn remove_spans_matches_manual_removal() {
    assert_eq!(
        remove_spans("abcDEFghiJKLmno", vec![(3, 6), (9, 12)]),
        "abcghimno"
    );
    assert_eq!(remove_spans("hello", vec![]), "hello");
    assert_eq!(remove_spans("xyz", vec![(0, 3)]), "");
}

/// A cut between two gaps leaves one — the one holding a line break, else a single space —
/// and a gap on one side only is kept, so removing a call never glues the words around it nor
/// merges a paragraph or list item into the line before.
#[test]
fn remove_spans_keeps_one_gap_per_cut() {
    assert_eq!(remove_spans("A <c> B", vec![(2, 5)]), "A B");
    assert_eq!(remove_spans("A <c>\n\nB", vec![(2, 5)]), "A\n\nB");
    assert_eq!(
        remove_spans("Running: <c>\n\n- item", vec![(9, 12)]),
        "Running:\n\n- item"
    );
    assert_eq!(remove_spans("A\n<c>\n\nB", vec![(2, 5)]), "A\n\nB");
    assert_eq!(remove_spans("A  <c>   B", vec![(3, 6)]), "A B");
    assert_eq!(remove_spans("A<c> B", vec![(1, 4)]), "A B");
    assert_eq!(remove_spans("A <c>B", vec![(2, 5)]), "A B");
    assert_eq!(remove_spans("A<c>B", vec![(1, 4)]), "AB");
    assert_eq!(
        remove_spans("A <c> and <d> B", vec![(2, 5), (10, 13)]),
        "A and B"
    );
}
