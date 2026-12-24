# Int8 tests that expect a measured AMD card or a variable

2026-12-24.

**Tag:** tests · vulkan · int8

On the Xe1 (ANV) and the MX550 eight ignored `infr-llama` tests fail because of
what they expect of the device, not because of an output:

- **Six `every_int8_linear_with_a_declared_order_*` (`gpu_op_tap.rs`)** end in
  "int8 Linears with no declared order". Orders are declared only where
  `int8_reading` has a measurement: RDNA2, RDNA3 and RDNA4 under RADV. Fix: skip
  with a printed line on a device without one. `int8_reading` is private to
  `infr-vulkan`, so this needs a public way to ask; skipping whenever nothing
  was declared would also hide a lost declaration on RADV.
- **`list_the_kernels_of_the_binding_cells` and
  `the_emulated_min_term_follows_the_gpu_kernels`** find no int8 kernel in
  decode: `gemv.kq_warp` and `gemv.kq_fma` are on there, and the route asks both
  before `mmv_mw.decode_int8`. Fix: pin both off in the tests, since the int8
  kernels exist on these cards.
- **The min-term test then fails on the Xe1 for a second reason:** it wants the
  stored min sum closer to the GPU than the decoded one, but a two-code kernel
  (`native_gemm_mmq_q4k_lo`) adds the second code's sum (`slo`), which makes the
  two agree to f32 rounding (rms 5.137e-4 and 5.123e-4). Fix: for the two-code
  form, require the two emulations to agree within a derived rounding bound.
- **On any machine, `cpu_act_quant`:** three measurements panic when
  `INFR_AQ_MODELS`, or `INFR_LLAMA_DUMP` and `INFR_LLAMA_DUMP_MODEL`, are not
  set. Fix: skip with a line that names the variable.
