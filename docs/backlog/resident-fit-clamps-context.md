# A resident placement clamps a bench or automatic context that streaming would hold

2026-12-07.

When the weights only just fit resident, the dense placement picks resident and
the measured fit then clamps a context the user did not set, rather than
streaming the weights at that context. More free VRAM can then mean less
context: a run that streamed fine fails once the device has room for the
weights.

An explicit `--ctx` is no longer cut (`2a9e1f2e`: served, or its KV cache
spilled). A `--pg` bench shape and an automatic context still are. The
2026-12-07 evidence on the RX 7900 XTX and MX550 is in
[`internals/disk-streaming.md`](../internals/disk-streaming.md), "A resident
placement can clamp the context below the request".

Open: decide between clamping, spilling and streaming for a context a bench
shape sizes, and whether an explicit window should stream instead of spilling.
The proposal was to stream where the shape asks for it and keep "resident, clamp
the default context" when no size is asked for, since resident is faster for
short work. Either way, state the cost measured at both ends (pp and tg, shallow
and deep) on the XTX and the MX550.
