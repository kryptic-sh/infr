# Some GEMV and GEMM entries check block alignment in debug only

2026-12-23.

`debug_assert`s on `in_f`, `w_base` and, for one, the weight address guard the
Q2_0 warp entries (`recorder/linear_mmv.rs`), the `kq_fma` and `kq_warp` entries
(`recorder/linear_kq.rs`), `linear_f32_mo_at` (`recorder/linear.rs`), and
`kq_fma_slices_at` (`recorder/matmul_fma.rs`). By reading, a violation in
release reads the wrong blocks or drops the end of a row, silently. The
adapter's predicates check the same conditions first, so no route is known to
break one. To do: make them release checks like `Recorder::native_k_fits`, each
with a test that goes red.
