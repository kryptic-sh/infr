# Would a keep-warm after a reply save the next turn's slow start?

2026-12-28.

After a pause the RX 9060 XT runs its first half second of work near 1790 MHz in
place of 2640, which cost infr about 115 ms on Qwen3-8B `pp512@d16384` and 130
ms on `pp2048`
([measured](../perf/benchmarking.md#what-a-pause-does-to-the-rx-9060-xts-clock)).
An agent whose next turn follows within a second or two pays that every turn.

- **The idea, untried:** small dispatches for a short, bounded time after a
  reply, so that the clock does not drop.
- **Measure first:** how much work holds the clock, and what it draws. A 10 ms
  pause cost nothing and a 100 ms one did. Then the same pause curve on another
  card and driver, since the governor may differ there.
- **Not worth trying for this:** earlier submits or larger first batches. The
  host's share of such a turn was 1 to 3 ms.
- It would be a setting, off by default, since it spends power on a guess about
  the next request.
