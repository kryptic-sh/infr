# XML tool calls: values that contain a closing tag

2026-12-15.

- **Compact values** (no leading newline) end at the first `</parameter>`, and a
  `<parameter=` inside one makes the whole block content. llama.cpp has no
  compact form. Whether models emit it is unverified.
- **`</function>` is optional** here and required in llama.cpp. Check real
  output before requiring it.
