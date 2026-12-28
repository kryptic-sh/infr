#!/usr/bin/env python3
"""Writes gpt_oss_prompts.json: llama.cpp's prompt for each case below, from a llama-server
running gpt-oss-20b (llama.cpp 89a6a470).

    llama-server -m gpt-oss-20b-MXFP4.gguf --host 127.0.0.1 --port 8089 --jinja
    python3 -I gpt_oss_prompts.py http://127.0.0.1:8089

The server stamps today's date, which is replaced by DATE, the date the test pins.
"""

import datetime
import json
import pathlib
import sys
import urllib.request

DATE = "2026-01-02"

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather",
        "parameters": {
            "type": "object",
            "properties": {
                "zone": {"type": "string", "description": "Where", "enum": ["a", "b"]},
                "city": {"type": "string"},
                "days": {"type": "integer", "default": 3},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["city"],
        },
    },
}
BARE = {"type": "function", "function": {"name": "ping"}}


def call(ident, name, arguments):
    return {
        "id": ident,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


USER = {"role": "user", "content": "Hi there"}
SYSTEM = {"role": "system", "content": "Be brief."}
ASKED = {"role": "user", "content": "Weather in Oslo?"}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": '-7 C, "snow" é'}
CALLED = {
    "role": "assistant",
    "content": "",
    "reasoning_content": "Use the tool.",
    "tool_calls": [call("c1", "get_weather", {"city": "Oslo", "days": 1})],
}

CASES = [
    ("plain", [USER], None, None),
    ("system", [SYSTEM, USER], None, None),
    ("developer", [{"role": "developer", "content": "Be brief."}, USER], None, None),
    (
        "multi_turn",
        [
            SYSTEM,
            USER,
            {"role": "assistant", "content": "Hello.", "reasoning_content": "Greet."},
            ASKED,
        ],
        None,
        None,
    ),
    ("tools", [ASKED], [WEATHER, BARE], None),
    ("call_and_result", [SYSTEM, ASKED, CALLED, RESULT], [WEATHER], None),
    (
        "call_without_reasoning",
        [ASKED, {k: v for k, v in CALLED.items() if k != "reasoning_content"}, RESULT],
        [WEATHER],
        None,
    ),
    (
        "call_with_empty_reasoning",
        [ASKED, {**CALLED, "content": "Pre", "reasoning_content": ""}, RESULT],
        [WEATHER],
        None,
    ),
    (
        "call_then_answer",
        [
            ASKED,
            CALLED,
            RESULT,
            {"role": "assistant", "content": "Snow, -7.", "reasoning_content": "Report."},
            {"role": "user", "content": "Thanks"},
        ],
        [WEATHER],
        None,
    ),
    ("low", [USER], None, "low"),
    ("medium", [USER], None, "medium"),
    ("high", [USER], None, "high"),
]


def main(base):
    today = datetime.date.today().isoformat()
    out = []
    for name, messages, tools, effort in CASES:
        body = {"messages": messages}
        if tools:
            body["tools"] = tools
        if effort:
            body["chat_template_kwargs"] = {"reasoning_effort": effort}
        request = urllib.request.Request(
            base + "/apply-template",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            prompt = json.load(response)["prompt"]
        line = f"Current date: {today}"
        assert line in prompt, prompt
        out.append(
            {
                "name": name,
                "messages": messages,
                "tools": tools,
                "effort": effort,
                "prompt": prompt.replace(line, f"Current date: {DATE}"),
            }
        )
    path = pathlib.Path(__file__).with_name("gpt_oss_prompts.json")
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
