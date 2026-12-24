# A tensor larger than a tier's whole budget

2026-11-13.

A streamed block is a whole weight group and the arena's floor is one batch of
blocks, so an embedding or output head larger than the arena or a staging-ring
half has no path. What a user sees today (an error, or a panic) was never
checked: do that first. The shape to extend is the chunked GEMV that already
splits weights past the 32-bit element limit.
