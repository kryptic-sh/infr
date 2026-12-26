# Stop the decode at the first call when a reply may make one

2026-12-27

With `parallel_tool_calls: false` the calls after the first are dropped from the
reply (`CallLimit` in `infr-chat`), but the model goes on generating them: the
client waits for tokens it never sees, and `usage` counts them.

Stopping needs the splitter to say, while the reply streams, that a call has
closed and parses. `ChatStream` holds everything from a call's opener until the
reply ends and settles it then, so it needs a detector for each dialect: the
closer of a `<tool_call>` or `<|tool_call>` block that is not inside a string
argument, the closing brace of a bare-JSON call that nothing follows, and the
end of a Mistral call, which `MarkedStream` already knows. The generator would
then abort as it does for a stop sequence, keeping
`finish_reason: "tool_calls"`. A detector that fires too early cuts a good call,
so each dialect wants a test fed one byte at a time, with the closer inside an
argument.

It also ends any text the model would have written after the call, which the
reply keeps today.
