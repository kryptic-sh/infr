# Fold a later system message on the chat route too

2026-12-28.

Today gpt-oss's template drops a `system` message after the first, and
`/v1/chat/completions` answers without a word about it
([server.md](../server.md#harmony-format)). The fold, only where the template
takes no later `system` message, is in work on a `windows-9060xt/…` branch of
the Windows machine.
