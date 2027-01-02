# Take AMD Windows' int8 prefill through the third accuracy gate

2026-11-15; decided by the owner 2027-01-02.

**Tag:** vulkan · precision

`gemm_i8cm_kq.enabled` is off in the built-in defaults. The row
`amd-proprietary-i8cm-kq` in `table.toml` turns it on under the AMD Windows
driver, outside RDNA4. There pp512 is 1.56 to 1.72 times faster with it on the
RX 7900 XTX. What it costs on real text is in
[`int8-activations.md`](../internals/int8-activations.md), "What int8 prefill
activations cost": its mean KL to the f32 reference is level with llama.cpp's on
that card, and the top word agrees less often than without it.

**Decided:** the three accuracy gates
([engineering rules](../contributing/engineering-rules.md#what-to-work-on))
decide, for this and for every int8 kernel. The row stays until they have been
measured, and goes if it fails one (then `amd-proprietary-rdna4-i8cm-kq-off`
goes with it, with a changelog entry and a word on the `rx7900xtx-amdwin` page).
This replaces the decision of the same day to turn it off.

**Open:** the third gate was measured on 512-token windows of Qwen3-1.7B and
SmolLM3-3B only. Left: 16k windows, and more models and formats, a Bonsai `Q2_0`
among them ([`i8cm-kq-per-format`](i8cm-kq-per-format.md)). The kernel also runs
under RADV with the parameter on, so its rounding can be scored on the RX 7900
XTX without Windows, beside llama.cpp with its int8 cooperative matrices on. The
tool is [`real-text-accuracy-gate`](real-text-accuracy-gate.md).
