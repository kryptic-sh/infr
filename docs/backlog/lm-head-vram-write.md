# Why the LM head slows down when it writes VRAM under replay on the RX 7900 XTX

2026-12-07.

`HostLogits` gives the decode logits row a device-local buffer. On the RX 7900
XTX (RADV, Mesa 26.3.1) that costs Qwen3-0.6B `tg128` 5.3% (653.45 to 618.75
t/s), so the row `radv-rx7900xtx-logits-direct` keeps the host buffer there. No
other card measured loses more than about 1%, and the MX550 gains 11.4%. The
figures and what is ruled out are in `docs/kernel-tuning.md`,
`logits.decode_row`, and on the device pages.

**To find:** why the head no longer overlaps with the next dispatch: a barrier
or cache flush the VRAM write brings, a write-combining or L2 effect, or its
scattered 151,936-float write pattern. Take a GPU timestamp per dispatch of the
replayed tape with the row in each place.

If a kernel fix (a coalesced write, a barrier placed later) makes VRAM as fast,
`auto` can be the rule again and the row goes. Not checked: this card under AMD
Windows with a larger model, and any other RDNA3 card.
