# The row-major split-K builds are not tested above head size 128, nor without the head-size specialization

2026-12-22.

`attn_partial_rows_x_matches_bitwise`
(`recorder/recorder_tests/attention_split_kv.rs`) compares `attn_split.rows_x`
on with off bit for bit, and the mrows tests hold `attn_partial_bda_rx` to their
bound, but every case has head size 128 or less. Not covered by any kernel-level
GPU test, found by reading:

- `attn_partial_nohd_rx` and `attn_partial_nohd_bda_rx`, which the recorder
  dispatches when `attn_split.hd_spec` is off
  (`INFR_TUNE=attn_split.hd_spec=false`; on by default) and `attn_split.rows_x`
  is on;
- head sizes 256 and 512 on the `_rx` builds. gemma-3 1B has 256, and the
  MX550's row turns the setting on. Whether that model's tolerance gate reaches
  them there was not checked.

To do: add 256 and 512 cases to the bitwise test, and run it with
`attn_split.hd_spec` off as well. Nothing is known to be wrong.
