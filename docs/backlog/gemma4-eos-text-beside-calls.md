# Gemma 4 E2B writes `<eos>` as text beside its tool calls

2026-12-29.

In chat completions with tools and `parallel_tool_calls` unset, Gemma 4 E2B
`Q4_K_M` left literal `<eos>` text, 4 to 12 times, in the message's content,
streamed and whole (RX 9060 XT, RADV). The calls were right. With
`parallel_tool_calls: false`, where generation stops at the call, the content
was empty.

**Not checked:** whether v0.11.1 does the same, and whether the model writes the
end token itself or spells it from ordinary tokens.

**Next:** print the ids after the last call and compare them with
`Config::eos_ids`; see what llama.cpp stops on for this file.
