# Decode gets a submit cap of its own

2026-12-28.

**Tag:** vulkan · dispatch · **Kind:** performance · **Decided by the owner,
2026-12-28**

`observe_forward` lowers the dispatch cap for good after one slow submit. That
is right for prefill, but decode shares the cap: a card that armed it during a
long prompt also loses chained decode (`max_decode_chain` falls to 1), although
its decode submits were never slow.

- **Decided:** decode keeps a cap of its own, lowered only by what decode
  submits measure. Prefill keeps its small pieces and its one-way ratchet.
- **Who:** the contributor who measured it on the Arc A750 sends it as a small
  pull request of its own.
- **Evidence:** on that card the taller prefill chunk of 30b367d2e arms the
  splitter, and replies deep in a long context are about 2% slower on one model.
- **Test it needs:** a slow prefill submit followed by fast decode submits
  leaves the decode cap alone; a slow decode submit still lowers it.
