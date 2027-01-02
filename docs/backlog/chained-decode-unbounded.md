# Chained decode has no time bound on a slow-class card before its cap tightens

2026-12-08, cut down 2026-12-28.

**Tag:** vulkan · dispatch · **Kind:** risk · **Severity:** medium

A discrete slow-class device starts with a dispatch cap that spares decode
(`split_prefill_only`), so `max_decode_chain` answers `usize::MAX` there until a
measured forward tightens the cap, and the default chain of 8 steps goes into
one submit. A step of about 150 ms makes that 1.2 s or more. A device whose
decode has a cap of its own cuts its chains by time (`pacing::chain_steps`);
these cards could take the same rule.

- **Evidence:** read, not run; the 150 ms step is a hypothetical.
- **Needs:** a slow-class card to measure on, and a test of the rule there: the
  existing one skips on a card whose decode has no cap of its own.
