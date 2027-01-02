# The full-softmax MoE weight has no regression test

2026-08-10, updated 2027-01-02.

`moe_topk.comp`'s softmax without renormalization once took its maximum over the
selected experts only, so a large raw logit left unselected (by a router bias or
a group mask) overflowed the denominator and zeroed every weight. It takes the
maximum over all experts now, as the CPU does. Nothing guards that.

A test needs a weight below 2.9e-39, in the subnormal range, since the broken
denominator has to pass f32's maximum. On an RX 7900 XTX (RADV, no
denorm-preserve mode) 1.8e-35 comes back exactly and 5.5e-42 as `0.0`, so the
fixed and the broken kernel return the same bytes. A test was written, measured
and deleted for that reason. The numbers are also in the shader, beside the fix.

To do, either:

- **Run it on lavapipe**, a CPU implementation expected to preserve subnormals.
  The first try was refused because its subgroups are 8 wide. Width 8 is
  supported now, but CPU devices are no longer listed (`listed_devices`), so a
  test needs its own way to open one.
- **Or turn on denorm-preserve** (`VK_KHR_shader_float_controls`) for the
  pipeline and run the case again.

Not measured: the extra serial scan over all experts runs once per token and MoE
layer on V2-Lite (softmax gating, `norm_topk_prob = false`).
