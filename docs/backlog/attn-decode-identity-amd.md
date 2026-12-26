# AMD's 26.12.1 driver sums the one-head `attn_decode` differently

2026-12-24.

**Tag:** vulkan · accuracy · amd · **Goes in:** one slice with
[`mla-sg-batch-order`](mla-sg-batch-order.md)

`attn_decode_is_bit_identical_to_attn_partial` and
`attn_decode_gqa_heads_are_bit_identical` fail on the RX 9060 XT under AMD's
Windows driver 26.12.1. The code from before the refactor (f9f6138c) fails them
too, so it is the driver.

| Device, driver                          | Both tests                       |
| --------------------------------------- | -------------------------------- |
| RX 9060 XT, Windows 26.11.2, 2026-12-23 | pass                             |
| RX 9060 XT, Windows 26.12.1, 2026-12-24 | fail, 72 of 96 comparisons       |
| Raphael iGPU, Windows 26.12.1           | pass, 0 of 96 comparisons differ |
| RX 9060 XT and Raphael, RADV 26.3.1     | pass                             |

Each test stops at its first differing shape, hd128 gqa8 kv2048 c512, where
2,216 of 4,096 outputs differ. A run of every shape at fda2d566, on both call
paths, shows which kernels differ:

- **The one-head hd128 build is the odd one.** All 12 shapes without a sliding
  window differ from `attn_partial`, from 40 keys to 32,768. The 11 of them with
  an even number of query heads per kv head differ from `attn_decode_g2` and
  `attn_decode_g4` in the same number of outputs, by the same largest distance.
- **`attn_decode_swa`** differs in 2 of 5 shapes, by at most 64 ulp in 41 of
  2,048 outputs.
- **The hd256 and hd512 builds** are identical in every shape.
- The distance grows with depth, from 79 ulp at 40 keys to 14,979 ulp at 32,768.
  It is the largest of any output, small ones included, so it says nothing about
  the error.
- **The differing kernels are accurate, only rounded differently.** A scratch
  test scored every `attn_decode*` build and `attn_partial` against
  `attn_partial`'s emulated order, over 28 shapes up to 32,768 keys, static and
  replayed: 130 runs a card, none out of bounds. The one-head build's worst RMS
  error is 1.07 times its floor on the RX 9060 XT and 1.05 on the Raphael;
  `attn_decode_swa`'s is 1.15 on both.
- **No test on `main` holds them to a reference:**
  `attn_decode_matches_its_emulation` runs `attn_kv` and `attn_partial`. The
  one-head build runs models with a 128-wide head and as many kv heads as query
  heads.

**What a user sees: nothing within one run on this card.** Under this driver
`attn_split.decode_gqa_heads` is a fixed 2 on both devices, a layer's head
counts do not change, and decode's chunk never passes `ATTN_DECODE_MAX_CHUNK`.
So depth moves no layer from one of these kernels to another. The rows that set
a ladder, which does change with depth, are for the Xe1 (ANV), the MX550
(NVIDIA) and the RX 9060 XT under RADV.

**The cause is not shown.** A guess is the one behind `mla_sg`: nothing in
`attn_decode.comp` pins the order or the contraction of its sums.

**To do:**

- Add a precision case that runs `attn_decode*` itself: head widths 128, 256 and
  512, with and without a window, static and replayed. The scratch test to start
  from is `scratch_decode_family_errors` on
  `windows-9060xt/attn-decode-errors-parked` (`1704e5597`, based on
  `a516e3660`).
- Time what pinning the kernel's dot product costs at 16k and 32k, on this
  driver and under RADV.
- The owner decides what becomes of the two bit-identity tests. Until then they
  stay as strict as they are.
- Until then a run on 26.12.1 is expected to fail both tests at that shape with
  that count. Another shape or count is a new finding.
