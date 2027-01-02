# ERNIE F16 prefill on the Raphael trails llama.cpp, cause not found

2027-01-02.

On the Raphael under RADV, ERNIE-4.5-0.3B F16 reaches 0.59 of llama.cpp at
`pp512@d0` and 0.41 at `pp16@d0` (its device page), while Qwen3's `Q4_K_M` is
level at `pp512@d0`. That points at the float kernels and not at attention, but
no profile was taken.

To do: a per-op profile of `pp16` and `pp512` against llama.cpp's. The slow
float prefill of quantized models on the same GPU is
[`igpu-float-prefill-slow`](igpu-float-prefill-slow.md). The MX550 has the same
gap ([`ernie-f16-mx550-prefill`](ernie-f16-mx550-prefill.md)), and the work on
the kernels is [`f16-gemv-structure`](f16-gemv-structure.md).
