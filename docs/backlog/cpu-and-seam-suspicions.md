# Suspicions from the 2026-11-12 CPU and seam reads

2026-11-12.

None reproduced.

- In `vulkan_moe_binder`, an expert bank of a paged layer that does not arrive
  as `WBytes::Mmap` is uploaded whole, after the pager has budgeted for it. Find
  out whether any architecture hands over such a bank; if not, make it an error.
- `turbo.rs`: `quantize_block` stores `grp_norm / recon_norm` as f16, which
  overflows to infinity for a very large group. `dequant_prefix_orig` leaves
  zeros when the length is not a multiple of its group.
- `pool.rs`: a panic payload whose own `Drop` panics could kill a worker and
  leave `run` spinning.
- `turbo.rs` has not been compared with a reference; llama.cpp has no
  counterpart.
