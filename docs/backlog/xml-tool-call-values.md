# XML tool calls: values that contain a closing tag

2026-12-15.

- **Wrong arguments:** a newline-framed value holding a `\n</parameter>` line
  followed by `<parameter=` or `</function>` is cut there and the call still
  fires (`a_framed_value_close_before_another_parameter_ends_the_value` pins
  it). The text is ambiguous. Possible help: when the tool declares its
  parameters, read an undeclared name as part of the value; llama.cpp accepts
  declared names only (`common/parsers/qwen3-coder.cpp`).
- **Compact values** (no leading newline) end at the first `</parameter>`, and a
  `<parameter=` inside one makes the whole block content. llama.cpp has no
  compact form. Whether models emit it is unverified.
- **`</function>` is optional** here and required in llama.cpp. Check real
  output before requiring it.
