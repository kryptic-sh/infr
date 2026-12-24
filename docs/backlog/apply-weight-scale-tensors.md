# Apply per-tensor `.scale` weights instead of refusing the file

2026-11-12.

`refuse_unapplied_weight_scales` refuses a file whose `.scale` tensors llama.cpp
applies (NVFP4, ModelOpt). Design (2026-11-13): dense, an `Op::Scale` after the
Linear where `build_lora_mm` multiplies, none at 1.0; MoE, the output side in
the existing `down_scale` table and the input side a new `MoeFfn.in_scale`,
which Metal takes on the host path. Do not fold a scale into the weights: NVFP4
blocks would lose precision. Then delete the refusal.

With it: expert parallelism refuses the dual-FFN MoE (gemma4moe,
`expert_parallel_guard`), because its dense branch's output is lost at the MoE
cut and the scale table is indexed by global expert id. Carry every tensor that
crosses the cut as a replicated buffer and split both scale tables like an
expert bank. Test: two ranks on one device against one.
