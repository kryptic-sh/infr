# A resident placement clamps the context below the request where streaming would hold it

2026-12-07.

When the weights only just fit resident, the dense placement picks resident and
the measured fit then clamps the context below the request, rather than
streaming the weights at the full requested context. More free VRAM can then
mean less context: a run that streamed fine fails once the device has room for
the weights.

Evidence, RX 7900 XTX (RADV Mesa 26.3.1), `gemma-4-31B-it-UD-Q5_K_XL.gguf`,
`INFR_PROF_VRAM=1 infr bench <gguf> --dev Vulkan0 --pg 16384,64 -r 1`:

- With another process holding about 1.7 GiB of VRAM (driver budget 22774.2 MiB
  at the post-fit checkpoint), `7772c0f1` printed "dense streaming: 350 weight
  blocks across 16 pools, 266 slots cached (15.69 GB arena + 2.15 GB ring;
  budget 18.26 GB; ctx=16464; chunk=128)" and ran pg16384+64 at 270.5 t/s.
- With the device free (budget 24518.7 MiB), the same `7772c0f1` binary and
  `35a96771` both print "dense placement: resident with a 256-row prefill
  chunk", then "ctx clamp (measured): 16464 -> 13312 tokens against the 2.69 GiB
  the device reports free after the weights are resident", and the run ends
  "prompt 16384 + gen 64 exceeds the session KV capacity 13312".

Not a regression: the two binaries agree on the same free VRAM. The MX550 shows
the same boundary in small (Qwen3-1.7B on `7772c0f1`: the pre-load fit chose
streamed at 3072, the post-load fit refused it).

Proposed rule: honour an explicit context request (`--ctx`, or a bench shape
that sizes it) over residency, streaming rather than clamping below what was
asked, and keep "resident, clamp the default context" when no size was asked
for, since resident is faster for short work. The slice states the stream's cost
at that context, measured at both ends (pp and tg, shallow and deep), on the XTX
and the MX550.

Sequencing: its own slice, after the small-heap reserves work (S2a, S3), not
folded into it. S2a and S3 move the boundary where "resident fits" ends, so
policy evidence taken earlier would need retaking, and accounting and policy are
reviewed separately. Assigned to office-infr after S3; the XTX evidence comes
from the XTX session on request.
