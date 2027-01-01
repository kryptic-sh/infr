# EP auto-split gives an expert to a cross-driver iGPU even when the discrete cards hold the model

2027-01-02.

**Kind:** design decision · **Tag:** expert-parallel · multi-GPU

`plan_auto_ep_bands` (`crates/infr-llama/src/seam/binders/ep.rs`) fills discrete
ranks first but reserves at least one expert per integrated rank
(`max_discrete_total = n_expert - igpu_ranks.len()`), "guaranteeing every rank
owns at least 1 expert". On a world of 2× Arc A770 plus a Radeon Vega iGPU the
14 GB `gemma-4-26B-A4B-it` fits the two discrete cards, yet auto planned
`[63, 64, 1]`, and the RADV↔ANV all-reduce moved to a host bounce: `pp512`
1090.52 → 57.17 tok/s (−94.8%) for that one expert (#245, @netkid4ever). On a
32.5 GB `Q8_0` that needs the iGPU (`[49, 49, 30]`), the extra experts barely
mattered (`tg64` 6.43 → 5.75 t/s).

The EP layer requires every rank to own at least one expert
(`crates/infr-vulkan/src/ep.rs`, band validation: "must own at least 1 expert"),
so neither "give it 0 experts" nor "drop it" is free today.

## Options — the owner's call

- **Keep the slow rank out of the world**: when the discrete ranks' headroom
  covers all experts, plan EP over them alone and leave the cross-driver/iGPU
  device out of the all-reduce entirely (the world has to be decided after the
  headroom check).
- **Allow a 0-expert band**: relax the band validation for an empty band and
  skip that rank in the EP all-reduce / all-gather.

Related: #245.
