#![no_main]

use std::sync::LazyLock;

use infr_chat::{
    ChatStream, Delta, OutputFormat, ToolCall, ToolSchemas, parse_any_tool_calls, parse_tool_calls,
};
use libfuzzer_sys::fuzz_target;

static SCHEMAS: LazyLock<ToolSchemas> = LazyLock::new(|| {
    ToolSchemas::from_tools(&serde_json::json!([
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" },
                        "timeout": { "type": "integer" },
                        "strict": { "type": "boolean" }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "tags": { "type": "array" },
                        "options": { "type": "object" },
                        "mixed": { "type": ["string", "number", "null"] }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "x",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": { "type": "string" },
                        "b": { "type": "integer" }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "ping"
            }
        }
    ]))
});

static EMPTY_SCHEMAS: LazyLock<ToolSchemas> = LazyLock::new(ToolSchemas::default);

/// Checks that parsed clean text and tool calls remain bounded relative to the input text.
fn assert_bounded_parse(input_len: usize, clean: &str, calls: &[ToolCall]) {
    assert!(
        clean.len() <= input_len,
        "clean output grew beyond input: {} > {input_len}",
        clean.len()
    );
    assert!(
        calls.len() <= input_len,
        "call count exceeded input length: {} > {input_len}",
        calls.len()
    );
    if !calls.is_empty() {
        let arg_bytes: usize = calls
            .iter()
            .map(|c| {
                c.name.len()
                    + serde_json::to_string(&c.arguments)
                        .map(|s| s.len())
                        .unwrap_or(0)
            })
            .sum();
        let limit = input_len.saturating_mul(8).saturating_add(256);
        assert!(
            arg_bytes <= limit,
            "parsed tool calls exceeded bound: {arg_bytes} > {limit}"
        );
    }
}

/// Feeds `text` through `ChatStream` in char-boundary chunks and verifies bounded deltas.
fn fuzz_stream(text: &str, tools: &ToolSchemas, flags: u8) {
    let format = match (flags >> 1) & 0x03 {
        0 => OutputFormat::Tagged,
        1 => OutputFormat::Mistral {
            call_id: (flags & 0x04) != 0,
        },
        2 => OutputFormat::Harmony,
        _ => OutputFormat::Tagged,
    };
    let thinking = (flags & 0x08) != 0;
    let single = (flags & 0x01) != 0;
    let chunk_chars = ((flags >> 4) & 0x07) as usize + 1;

    let mut stream = ChatStream::new(Some(tools.clone()), thinking, format)
        .single_call(single)
        .header_names(tools);

    let mut content_bytes = 0usize;
    let mut reasoning_bytes = 0usize;
    let mut call_count = 0usize;
    let mut arg_bytes = 0usize;
    let mut on_delta = |delta| match delta {
        Delta::Content(s) => content_bytes += s.len(),
        Delta::Reasoning(s) => reasoning_bytes += s.len(),
        Delta::ToolCall { name, arguments } => {
            call_count += 1;
            arg_bytes += name.len() + arguments.len();
        }
        Delta::CustomToolCall { name, input } => {
            call_count += 1;
            arg_bytes += name.len() + input.len();
        }
        Delta::Logprob(_) => {}
    };

    let mut start = 0;
    let mut count = 0;
    for (idx, _) in text.char_indices() {
        if count == chunk_chars {
            stream.push(&text[start..idx], &mut on_delta);
            start = idx;
            count = 0;
        }
        count += 1;
    }
    if start < text.len() {
        stream.push(&text[start..], &mut on_delta);
    }
    if (flags & 0x40) != 0 {
        stream.cut_short();
    }
    stream.finish(&mut on_delta);

    let text_len = text.len();
    assert!(
        content_bytes + reasoning_bytes <= text_len,
        "streamed text grew beyond input: {} > {text_len}",
        content_bytes + reasoning_bytes
    );
    assert!(
        call_count <= text_len,
        "streamed call count exceeded input length: {call_count} > {text_len}"
    );
    let limit = text_len.saturating_mul(8).saturating_add(256);
    assert!(
        arg_bytes <= limit,
        "streamed tool calls exceeded bound: {arg_bytes} > {limit}"
    );
}

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let flags = data.last().copied().unwrap_or(0);
    let tools = if (flags & 0x80) != 0 {
        &*EMPTY_SCHEMAS
    } else {
        &*SCHEMAS
    };

    let (clean, calls) = parse_tool_calls(&text);
    assert_bounded_parse(text.len(), &clean, &calls);

    let (clean, calls) = parse_any_tool_calls(&text, tools);
    assert_bounded_parse(text.len(), &clean, &calls);

    let single = (flags & 0x01) != 0;
    let call_id = (flags & 0x04) != 0;
    let (clean, calls) = if single {
        OutputFormat::Tagged.parse_first_call(&text, tools)
    } else {
        OutputFormat::Tagged.parse_calls(&text, tools)
    };
    assert_bounded_parse(text.len(), &clean, &calls);

    let mistral = OutputFormat::Mistral { call_id };
    let (clean, calls) = if single {
        mistral.parse_first_call(&text, tools)
    } else {
        mistral.parse_calls(&text, tools)
    };
    assert_bounded_parse(text.len(), &clean, &calls);

    let (clean, calls) = if single {
        OutputFormat::Harmony.parse_first_call(&text, tools)
    } else {
        OutputFormat::Harmony.parse_calls(&text, tools)
    };
    assert_bounded_parse(text.len(), &clean, &calls);

    fuzz_stream(&text, tools, flags);
});
