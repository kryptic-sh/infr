# `infr run` drops a character that the reply cuts

2026-12-07, decided by the owner 2027-01-02.

A non-streamed server reply returns a held incomplete UTF-8 tail as U+FFFD
(`finish_stream`). `infr run` drops it without a word, since it has no
`RequestCtx`.

**Decided:** `infr run` flushes at the end of a turn and shows U+FFFD, as the
server does.

An SPM vocabulary gives one U+FFFD per byte, llama.cpp one per sequence. That is
accepted for now; carrying the raw bytes to the flush would change it.

Untested, read only: the flush on the Metal speculative path and on the parallel
Vulkan server.
