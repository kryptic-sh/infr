# Benches on real text where the text changes the speed

**Status:** in progress (2027-01-02): S1 and S2 are done. S3's RX 7900 XTX
figures are in `docs/models/diffusion-gemma.md`; the device page, the M3 Max run
and the sparse self-conditioning rerun are open. No slice holds up v0.13.0.

**Goal:** bench figures match real use wherever the text changes the speed:
DiffusionGemma, MoE models and MTP. Dense models keep random ids, because the
text changes nothing they compute, and so their figures still compare with
`llama-bench`.

## Decided by the owner (2027-01-02)

- **DiffusionGemma's main figure is the coding prompt.** The bench prints all
  three prompts.
- **Replies are limited to 512 tokens** and may end earlier.
- **S4 waits for a measurement.** S5 first runs today's `--workload text` on a
  model that pages its experts, and S4 is built only if that shows it is worth
  it.
- **S0 to S3 start now.**

## What exists today

- **DiffusionGemma** (`crates/infr-cli/src/cmd/bench/diffusion.rs`): with no
  `-p`, `-n` or `-d`, `infr bench` runs the three prompts
  (`infr_llama::BenchPrompt`) through the chat template and then the worst case
  ([`diffusion-gemma.md`](../models/diffusion-gemma.md#benchmarking), with the
  first figures).
  - The worst case is the repeated sentence (`MTP_SENTENCE`) at `-p 0`. Its
    recorded runs took all 48 steps, the sampler's cap, and `-n 128` keeps 128
    of the canvas's 256 tokens. On the templated prompt of `infr compare`, infr
    took 22 steps and the llama.cpp fork 23 (`3e41a73d4`).
- **`--workload text`** prefills from a fixed text and then decodes the model's
  own greedy tokens, so a kernel change that moves a token changes the work. The
  built-in text is the tolerance gate's frozen
  `crates/infr-llama/tests/fixtures/deep_context.txt`.
- **A decode that is fed its tokens runs unchained on a GPU.** On the RX 7900
  XTX the chain is worth 1.0% on Qwen3-30B-A3B, 1.6% on Qwen3-8B and 2.6% on
  Qwen3-1.7B ([`benchmarking.md`](../perf/benchmarking.md#workloads)).
- **MoE:** on Qwen3-30B-A3B with every expert in VRAM, text read 2.1% faster
  than random ids, and the routing alone accounts for 1.2% (same doc). There is
  no figure for paged experts. A larger effect is expected there, not shown.
- **MTP** starts from the same sentence on both tools. `infr compare` feeds it
  once to each; `infr bench --mtp` repeats it only for a larger `-p` or `-d`.
  The bench prints the acceptance (`alpha`), in text and in `--json`, but
  `infr compare` reads only the rate from that JSON and never shows the
  acceptance. MTP decodes its own output, so only its prompt can be fixed.

## Slices

Every slice brings its docs and a changelog entry.

1. **S0: this plan,** with links from
   [benchmark-standard](benchmark-standard.md) and
   [diffusion-gemma-beyond-vulkan](diffusion-gemma-beyond-vulkan.md).
2. **S1: the prompt set.** Three fixed prompts in the repository: a short
   question, a coding task and a long document: a part of `deep_context.txt`,
   about 4,000 tokens by the Gemma tokenizer.
   - **Verified by:** a test that pins their contents and fails on a changed
     byte.
   - **Done when:** S2 and S6 can take the prompts from one place.
3. **S2: DiffusionGemma's bench.** `infr bench` renders the three prompts with
   the model's chat template, on Vulkan, Metal and the CPU.
   - The prompt runs are what `infr bench` does on this model when none of `-p`,
     `-n` and `-d` is given. With any of them the run and its text line stay as
     they are today; `--json` only gains fields.
   - `-r N` runs each prompt with the N seeds 42, 43, 44 and so on, three by
     default, because the step count depends on the seed. The list has no end,
     so no N is too large.
   - The prompt runs ignore `sampling.seed`, so that every run uses the same
     seeds and compares.
   - Each prompt gets a line: t/s, steps, tokens kept and the rate per step.
   - The three prompts are an exception to the bench's `sampling.ignore_eos`: a
     reply ends where the model ends it, at 512 tokens at the latest.
   - Today's near-empty prompt stays as a line labelled "worst case", so that
     older figures still compare. It is exactly `-p 0 -n 128`: no template, end
     tokens ignored, no 512-token limit. Its `-r` works as today, N runs all at
     seed 42, whatever `sampling.seed` says.
   - `--json` prints one array with one object per line of output: the coding
     prompt first, as the main figure, then the other two, then the worst case.
     Each object has its prompt's name and the line's fields. A run with `-p`,
     `-n` or `-d` keeps its array of one object and gains the same fields where
     it denoises, the step count among them.
   - `infr compare` keeps its own story prompt, so its older ratios still
     compare.
   - **Verified by:** host tests of the lines and the JSON, a run of the
     synthetic model on the CPU, and the worst-case line against a build from
     before the change. That comparison needs the real model, which has to be
     downloaded again.
   - **Done when:** one command prints the four lines on each backend.
4. **S3: DiffusionGemma's figures.** The RX 7900 XTX here, and an M3 Max run
   asked of @roehnan.
   - Then run the sparse self-conditioning of
     [diffusion-gemma-beyond-vulkan](diffusion-gemma-beyond-vulkan.md) S10 on
     the same prompts and record the dropped mass and the speed there.
   - **Done when:** the device page and `docs/models/diffusion-gemma.md` carry
     the new figures, each with its step count, and S10 has figures the owner
     can decide on.
5. **S4: a fixed text in decode too** (only if S5 shows it is worth it). A new
   workload feeds the decode from a text, so that a kernel change cannot change
   the work.
   - **Worth building only if both hold** on a model that pages its experts:
     1. Real text moves the rate by clearly more than repeated runs differ.
     2. The rate of `--workload text` itself moves by clearly more than that
        when the model decodes other tokens after the same prompt length.
   - If only the first holds, today's text mode is good enough: S4 is dropped
     and the standard uses `--workload text`. If the first fails, S4 is dropped
     too and random ids serve for comparing builds. The standard keeps its
     second row, with `--workload text`. The figures are recorded either way.
   - Build [`bench-fed-decode-chain`](../backlog/bench-fed-decode-chain.md)
     first, or print on the line that the decode ran unchained.
   - **Verified by:** two builds whose greedy tokens differ decode the same ids.
   - **Done when:** `--workload` has the mode, and `docs/perf/benchmarking.md`
     and `docs/contributing/engineering-rules.md` describe it.
6. **S5: MoE models.** First the measurement that decides S4: Qwen3-30B-A3B on
   the RX 7900 XTX, with the expert cache (`paging.cache`) at `8g` and at `12g`.
   The model may have to be downloaded.
   - Decode alone (`-p 0 -n 128`) at `-d 512` and at `-d 16384`, alternated
     under `gatr perf`, with the pager's counters.
   - For the first condition: `--workload llama-bench` against
     `--workload text`.
   - For the second: three `text:FILE` files for each depth, identical up to
     shortly before it and different in the last 30 or so tokens of what the run
     feeds: the depth plus one token, counted by the model's tokenizer. Each
     runs several times, alternated. Compare the spread between the files with
     the spread between the runs of one file.
   - Record the misses of each timed rep. The untimed warm rep decodes the same
     tokens in the same process and the expert cache is not cleared after it, so
     the timed reps may find most experts cached, which would hide the effect.
     If their misses fall far below the warm rep's, repeat with a longer `-n`.
     `INFR_PAGER_STATS=1` prints running totals after every call, so the
     difference of two prints gives one rep.
   - The text arms also run with `--set spec.decode_chain=1`, so that the chain
     cannot pass for an effect of the text.
   - Then `infr compare --standard` gets a second row for MoE models, beside the
     random ids that compare with `llama-bench`: S4's mode if S4 is built,
     otherwise `--workload text`.
   - **Verified by:** host tests of the report: both rows on a MoE model, one on
     a dense model.
   - **Done when:** the measurement is in `docs/perf/benchmarking.md`, S4 is
     decided by it, and the standard's table has both rows.
7. **S6: MTP.** The S1 prompts replace the sentence, in `infr bench --mtp` and
   for both tools in `infr compare`, which also prints infr's acceptance beside
   its rate.
   - Both tools decode the same text, with the template on both or on neither: a
     code comment puts the false gap of an uneven setup at 0.05 to 0.08 of the
     ratio, with no recorded run behind it.
   - Both follow the same rule for end tokens. Today infr's MTP bench ignores
     them and `llama-cli` is not passed `--ignore-eos`.
   - `infr bench --mtp` gets a way to run one named prompt; the slice picks the
     option's name. `infr compare` uses it to run the coding prompt alone, on
     both tools, so it does not wait for the other two.
   - `infr bench --mtp` prints one line per prompt. In `--json`, `mtp_ts` and
     `alpha` are the coding prompt's. `-p` and `-d` set the length of the MTP
     prompt today; after this slice they do not affect the MTP lines.
   - The ratio on the MTP line and `mtp_ratio` divide by a plain decode rate
     measured on the same prompt, with the same seed, reply limit and end-token
     rule. Today they divide by the rate at the given `-p` and `-d`, so a run
     with `-d 4096` would compare two depths.
   - The speedup in `infr compare`'s report follows the same rule: infr's is the
     bench's `mtp_ratio`, and llama.cpp's divides by a plain `llama-cli` run on
     the same prompt.
   - Each MTP rep reloads the weights, so three prompts take three times as long
     as one. The ratio adds a plain run per prompt.
   - **Verified by:** host tests that both commands get the same prompt and the
     same end-token rule, that `alpha` reaches the report, that `infr compare`
     asks for the coding prompt alone, and that the ratio divides by the plain
     rate of the same prompt, not by the rate at `-p` and `-d`.
   - **Done when:** every MTP rate printed for infr has its acceptance beside
     it, and llama.cpp's too if its output has one to parse. Older MTP figures
     do not compare and are marked so.
8. **S7: close the plan.** What it established goes to
   `docs/perf/benchmarking.md`, and this file goes.

**Order:** S0 to S3, then S6, then S5's measurement, then S4 if it is worth it,
the rest of S5, and S7.

## Risks

- Three seeds may not settle the mean step count. The rate per step does not
  depend on it, so compare kernels on that one.
- New prompts end the comparison with older MTP and DiffusionGemma figures. The
  worst-case line keeps it for DiffusionGemma.
