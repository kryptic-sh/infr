# Two templates still lose text around a system message

2026-12-28.

Found by rendering up to 17 message orders on 108 chat template files
(llama.cpp's, the repo's fixtures and cached GGUFs, some of them duplicates) for
the fold of later system messages on `/v1/chat/completions`. Neither is reported
by a user.

- **A template that renders no `tool` messages loses the system message** folded
  into a tool result (`fold_system_messages` in `infr-chat`; seen on rwkv-world
  with `[user, call, tool, system, tool]` and
  `[user, call, tool, system, user]`). On the chat route this is new: before the
  fold, that template showed the message, moved to the front. The result itself
  was never shown. A fix would probe whether the template shows a tool result.
  Where it does not, the message goes into the user turn that follows, or is a
  user turn of its own where none does.
- **gemma-4 drops a tool result** when a system message stands between the call
  and its result. It takes a later system message, so nothing is folded, and the
  same request lost the result before the fold too. The probe
  (`takes_later_system`) does not try that place. Trying it there would give the
  whole template the other verdict, so that gemma-4's later system messages were
  all folded, those it renders in place today included.

Both need a client that puts a system message inside a tool exchange or right
after one, so they are small gaps.
