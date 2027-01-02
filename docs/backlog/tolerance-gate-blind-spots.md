# What the GPU tolerance gate (`testing/gpu-tolerance.md`) cannot see, and left

2026-11-18.

**Tag:** gpu · tests · tolerance · **Kind:** coverage gaps, findings, decisions

`docs/testing/gpu-tolerance.md` describes the gate; `tolerance::table::TABLE`
holds its values. What it leaves:

- **The int8 class only catches gross bugs, and a single mis-scaled block is
  invisible.** An op-level check of each int8 kernel against its own
  decomposition, for every family the tuning table can switch, would close the
  first; only the dequant parity tests cover the second.

Routed-expert (MoE) models:

- **A real MoE row is the owner's decision.** ERNIE-4.5-21B-A3B and
  Qwen3-30B-A3B have no row or gate test. Recommended: keep the default; give a
  real MoE row's Int8 class no routing check and let its Float rows carry the
  routing (4.0e-5 ERNIE, 5.1e-4 Qwen3-30B-A3B, by the 1.5x rule). That needs
  `route_near_tie` settable per class to "not checked", which `Entry` cannot say
  (`None` means "no router"). Alternatives: move MoE models to float kernels
  (cost unmeasured), or take the `experts_hi` leftovers first. Whether the gate
  carries a 13 to 19 GB model (about 39 GB and 50 GB of free host memory on the
  integrated GPU) is the owner's call.
- **`quant_q8.experts_hi` leftovers:** the prefill and decode A/B (commands in
  the doc); the paged expert path (`_xpg`) and other expert formats keep the
  shipped quantizer; the integrated GPU's int8 dense prefill GEMM
  (`nc_gemm_choice`'s `mmq` tile) and the dense decode GEMVs have no outlier
  handling; Windows has run none of it.
- **The float alternatives' decode and prefill cost** was timed once, not in a
  quiet window (`docs/testing/gpu-tolerance/findings.md`, "Cost." in "MoE
  routing, int8 against float", with the A/B commands).
- **The CPU production path is far from the reference on both MoE models**
  (forced: 1003 and 1135 selections differ). Next: rerun `cpu_act_quant`'s
  `per_position_against_the_reference` with the router and expert banks
  simulated (`ActEmu::Candidate` reaches them since
  [tolerance-by-data-type](../plan/tolerance-by-data-type.md) S3b), then decide
  the CPU block size with its speed measured.
- **The routing near tie has no rule for a model that never selects
  differently.** `synthetic-mla`'s is decided: the smallest value that is still
  a set one, below every margin of its reference. That fails the first device
  that differs at a real near tie; a selection-score floor, like the top-1 near
  tie's, would have to be argued per model. Not decided for others.
- **A paged MoE model cannot be forced:** `execute_paged_moe` refuses
  `expert_ids`.
- **`Op::MoeRoute` repeats the router dispatch choice** at four sites under
  `crates/infr-vulkan/src/adapter/`: `moe_route` (`lower/moe.rs`),
  `route_into_buckets` (`lower/moe/batched.rs`), `small_m_ffn`
  (`lower/moe/small_m.rs`) and `execute_paged_moe` (`paged_moe.rs`); one helper
  would end the drift risk. The one guard,
  `gpu_seam_tolerance_own_routing_is_the_selection_it_runs`, covers the small-m
  f32 branch only.
- **The gate reads back Vulkan's selection, not its scores**, so only a CPU run
  can be a routing reference. Vulkan can write `Op::MoeRoute::dst_scores` since
  2026-12-30 (`moe_route_dst_scores_matches_cpu_reference`); nothing asks for it
  yet. Metal runs `Op::MoeRoute`; there is no `ForcedOn::Metal` arm.
- **The dual dense-and-MoE layers** (gemma-4 MoE, DiffusionGemma) take a
  supplied selection through `emit_route`: not run, no such model cached.
- **A forced run does not run the path from a router's own pick into its
  experts;** that the two compute the same bits is shown on the synthetic model
  only, not on a batched prefill or quantized expert banks.
- **A 1% scale of one layer's routed down bank is missed** by the synthetic row
  (0.35 of the KL bound, 0.77 of the mean bound on the CPU reference; 1.36 times
  the mean bound on both GPUs). The shared expert is not scaled.
- **Gate and up swapped (e) gives NaN logits on the RX 7900 XTX and finite ones
  on the integrated GPU** (RADV, Qwen3-0.6B): why is not looked into.

gemma-3-1b (rows re-set on RADV 2026-11-23):

- **Windows has not run the new rows.** Owed there: `gpu_seam_tolerance_gemma3`
  on both GPUs, and `measure_gpu_tolerance` for gemma with the three
  `gpu-float-nocoopmat*` configurations, natively and wave64 forced. The one
  older Windows figure that may be of that path, the integrated GPU's Float
  worst of 1.6e-3 (no printed run, the code of 2026-11-18), sets nothing. A run
  outside the row is a finding, not a reason to widen it.
- **The fine row's gap to (d) is thin:** a 1% scale of one layer's FFN output is
  1.26 times the KL bound and 2.5 times the first rows' mean bound; (c) is 14
  times over.
- **The Int8 smoke row does not hold at moved prompt ends** (`INFR_TOL_SPLIT`):
  the RX 7900 XTX measures a decode worst KL of 0.618 and 0.70 and a top-1 miss
  at a 1.349-nat margin; the integrated GPU's prefill mean goes over (3.2e-2 to
  4.0e-2). No gate configuration ends a prompt there. Needs a decision:
  re-derive the row with the moved ends in, or first find why those rows are
  that far (is it all activation quantization?).
- **The Int8 row's margins at the gated ends are thin on the integrated GPU:**
  worst KL 1.7, mean KL 1.63 and logit deviation 1.30 times under their bounds
  (the rule asks 2, 2 and 1.5).
- **The coopmat-free runs repeat the Float runs on a device without the tier**
  (the integrated GPU; wave64 forced): gemma's test went from 116 s to 202 s.
  Skip them when the two kernel lists are equal, which
  `gpu_seam_tolerance_nocoopmat_runs_build_no_coopmat_gemm` already computes,
  and hold the Float runs to the fine row there.
- **The f16 cooperative-matrix prefill path's accuracy cost is unfixed:**
  gemma's Float runs on the RX 7900 XTX (RADV) measure 1.02e-2 worst KL where
  the f32-operand path measures 7.14e-4. Option: run a prefill's first positions
  through f32-operand kernels; a handful of rows is not reliably enough, it
  costs short-prompt prefill speed, and its size needs the first-rows curve on a
  GPU and more than one prompt. Also not done: the split-K builds against a host
  model, and a planted bug that lives only in a cooperative-matrix GEMM.
- **Why positions 0 to 2 keep every digit with `gemm.dp4a_kq` off is not
  explained** (RADV, `Vulkan1`, Linux; gemma-3's Int8 smoke row, prompt 2: 0.68,
  0.81 and 0.18 unchanged while the decode worst KL goes from 0.180 to 2.17e-2
  and the prefill mean from 1.53e-2 to 5.9e-3).
- **Should every model have a FloatNoCoopmat row?** Only gemma-3 has one. Every
  other model's Float row carries the same f16-operand cost inside its bounds
  (Qwen3-0.6B at 0.31 of its KL bound on the RX 7900 XTX); not measured, and
  three more runs per model in the gate.

What the greedy check leaves (`docs/testing/gpu-tolerance.md`, "The greedy
check"):

- **Lost with the retired tests:** the old exact prompts and lengths (32/48
  tokens vs. 33 in the greedy check), end-to-end detokenized text hashing (the
  greedy check compares token ids), exact-token matching across near ties, and
  re-proving the old red paths (Vulkan rope base cut 1000x, halved attention
  scale, LFM3's history rebuild) on the gate cases.
- **The integrated GPU chains nothing** (`Backend::max_decode_chain` is 1
  there), so the chained decode is compared on the RX 7900 XTX alone.
- **A chained step's logits are never read:** an error in the head or argmax of
  a chained step that flips no token is not seen; a forced chain would need to
  read back every step's logits.
- **Not exercised:** the chained sampler (`Op::Sample`, temperature above 0), a
  chain length other than `spec.decode_chain`, KV formats other than f16 and
  coupled q8_0, a session continued from an earlier turn, and every model
  without a gate case.
- **The token rule sees gross bugs only** (`gpu_planted_greedy_tokens`); the
  logit rows of the forced runs catch the rest.
- **The stop rule and the chained count were shown red by throwaway edits,** not
  a committed test; a planted bug for each would make that permanent.
- **A routed-expert model's greedy tokens are not held to the reference** (a run
  on its own routers parts from it at a near tie, which the token rule cannot
  tell from a wrong token); a rule reading the routing along the GPU's own
  tokens is needed. The synthetic MoE is the only gate case, and it does not
  chain; the synthetic models never chain (the embedding is gathered on the
  host).

Other:

- **The `Vulkan1` table rows were set from the pre-2026-11-22 workaround runs**
  (last row of each chunk, submit cap 4); `measure_gpu_tolerance` has not been
  rerun there with the full head to see how much room is left under them.
- **The int8-free check's marker list is typed by hand** (`INT8_KERNEL_MARKERS`
  in `tests/gpu_tolerance.rs`): an int8 kernel named outside it passes unseen. A
  per-kernel "reads int8 activations" fact beside `tuning/classes.rs` would
  close it.
- **The q8_0 KV class sits two orders above the float class** (Qwen3-0.6B worst
  KL about 2e-2 against 4e-5). K=f16 V=turbo3 measured KL 0.34 to 0.37 against
  the CPU running turbo3 (V=q4_0: 0.12 to 0.17), with top-1 flips at 1.3 to 1.6
  nats: check that the GPU and CPU turbo3 codecs agree. No low-bit KV row.
- **Qwen2.5-0.5B's float prefill is twenty times further than the other Qwens'**
  (worst KL 8.1e-4, one top-1 flip; q/k/v biases). Not looked into; no gate row.
- **On the integrated GPU the gate filter leaves out every test named `moe` or
  `ernie`** (`& not (test(moe) | test(ernie))`, doc "Running it"), which drops
  the 240 MB ERNIE-4.5-0.3B and the synthetic MoE cases with the real MoE
  models. `test(moe)` alone would keep the real ones out and let the small ERNIE
  cases back in. Not changed: the filter is the record of what was run.
- **Tests still to convert** are in
  [retire-exact-tests](../plan/retire-exact-tests.md);
  `gpu_seam_matches_cpu_gemma3` waits for the emulated gate, not for a Windows
  run against the rows.
- **Owed on the Windows box:** the `gpu_seam_tolerance_*` tests on both GPUs
  with the greedy check in them (RADV only so far), and the MoE gate: its row,
  the gate test, the own-routing check and the planted bugs are RADV only.
- **Not covered by the gate:** every real MoE model, KV formats other than f16
  and q8_0, models not cached here
  ([`vocab-cosine-tests`](vocab-cosine-tests.md)'s Qwen3.5-MoE and
  DiffusionGemma), Metal (no Apple hardware), and every device but these two.
- **`infr tune check` sees what the gate sees and no more:** a parameter acting
  only in an int8 kernel is judged by the Int8 smoke row; one acting past the
  prompts' depth, in another batch shape, in the chained sampler or at another
  chain length is not exercised. A PASS is not "safe at every shape".
  [`tolerance-rows-by-content`](tolerance-rows-by-content.md) has what the
  command itself left out.
