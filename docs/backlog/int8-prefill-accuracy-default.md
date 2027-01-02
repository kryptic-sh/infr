# Turn the int8 cooperative-matrix prefill off on AMD Windows

2026-11-15, decided by the owner 2027-01-02.

**Tag:** vulkan · precision

`gemm_i8cm_kq.enabled` is off in the built-in defaults. The row
`amd-proprietary-i8cm-kq` in `table.toml` turns it on under the AMD Windows
driver, outside RDNA4. There pp512 is 1.56 to 1.72 times faster with it on the
RX 7900 XTX, and on Qwen3-1.7B Q4_K_M the top word agrees with the CPU reference
at 0.9765 of the positions instead of 0.9987
(`docs/internals/int8-activations.md`, "What int8 prefill activations cost").

**Decided:** off, since accuracy comes before speed. Remove the row, and
`amd-proprietary-rdna4-i8cm-kq-off` with it, which only exempts RDNA4 from it.
The parameter stays, so `INFR_TUNE=gemm_i8cm_kq.enabled=true` opts in. Users see
a slower prefill on such a card: it needs a changelog entry, a word on the
`rx7900xtx-amdwin` page that its prefill figures had it on, and a check of the
tests and docs that name either row.

**Open again since the three accuracy gates** (2027-01-02, the same day;
[engineering rules](../contributing/engineering-rules.md#what-to-work-on)):
against the f32 reference its mean KL is level with llama.cpp's Vulkan backend
on that card, 0.001479 to 0.001792 on Qwen3-1.7B and 0.000335 to 0.000328 on
SmolLM3-3B, so it may pass the third gate. Measured on 512-token windows of two
models only. Waiting on the owner:

- a) the gates decide, for every int8 kernel: it stays on, is measured at depth
  and on more models, and goes off where it fails (recommended);
- b) off as decided, and an int8 kernel loses to a more exact float one.
