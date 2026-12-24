# Split kernel-tuning.md into a hub and one doc per area

2026-12-13.

A hub plus
`kernel-tuning/{gemv,gemm,moe,attention,exl3,device-memory-submit}.md`, with
real headings. Document the registry parameters the doc lacks (the registry at
the time is the list; on 2026-12-24 among them `attn_canvas.chunks`,
`attn_flash.splits`, `attn_pv.*`, `attn_split.{min,target,max}_chunk`,
`gemv_rm.*`, `rmsnorm.wide`). Drop the history of what it replaced; device
measurements go to their pages.
