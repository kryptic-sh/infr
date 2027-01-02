# DiffusionGemma's device `sc_embT` buffer is zero-filled for nothing

2026-12-31, cut down 2027-01-02.

**Tag:** perf · metal · vulkan · DiffusionGemma

`build_sc_embt` (`seam/sc.rs`) gets the weight from `alloc`, so Metal zero-fills
1.48 GB that `embed_transpose` then overwrites; `alloc_uninit` would not.
Vulkan's `alloc` zero-fills here too. The saving is not measured: the whole
build is 0.11 s on an M3 Max and 0.13 s on the RX 7900 XTX
([Session start on the device](../models/diffusion-gemma.md#session-start-on-the-device)).

Metal's `alloc_uninit` does not advance the weight-load progress bar while
`alloc` does, so a switch has to handle that.
