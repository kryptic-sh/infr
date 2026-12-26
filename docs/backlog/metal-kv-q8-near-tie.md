# Metal's `q8_0` KV cache flips a near tie the CPU does not

2026-12-26.

With K and V in `q8_0`, Metal's greedy reply to one prompt starts "I can
provide", where llama.cpp, infr's production CPU path (KV in f16, f32 and
`q8_0`) and Metal with f16 and f32 KV start "I can explain". llama.cpp puts 0.37
in log probability between the two words there.

**Evidence:** Llama-3.2-1B-Instruct Q8_0, the prompt of
`metal_kv_scratch_paths_are_coherent` rendered with the date 4 July 2026, at
`93adaac5` on an Apple M3 Pro, macOS 26.7.1. With the date 5 July, where the
margin is 0.21, all of them agree. The reference CPU backend was not run on it.
It is one word on one prompt and no logits were compared, so it is not known to
be a defect.

**What it would take:** score Metal's logits with `q8_0` KV against the reference
CPU backend with `q8_0` KV, on the same token ids and at several prompt lengths,
and compare the distance with that of f16 KV.
