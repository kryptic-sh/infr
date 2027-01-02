# Run the MTP head of a Bonsai file

2026-12-15, decided by the owner 2027-01-02.

**Decided:** build it, once an MTP verify batch gives plain greedy's tokens and
MTP is faster than plain decode
([`mtp-verify-bit-identity`](mtp-verify-bit-identity.md)). If that fix doesn't
work out, this waits with it.

`load_mtp_head` refuses a model whose weights are folded (`prism.hadamard`): its
embedding and weights reach the head through a transform that the head's graph
does not apply. `prism-ml` ships files with the head (read 2027-01-02):
`Ternary-Bonsai-2.5-27B-*-mtp.gguf` and `Ternary-Bonsai-2-4B` and `-9B`
`PQ2_0-MTP-Q8_0`, 0.12 to 0.26 GB larger than the plain file. The 27B's holds
`nextn.eh_proj`, `enorm`, `hnorm` and `shared_head_norm` on `qwen35`; the
others' tensors were not read.

- Judge it on the 9B on an RX 7900 XTX, against plain decode. The publisher's
  1.5 to 1.8 times is on NVIDIA cards with the 27B, and it recommends a draft
  depth of 2 for the 9B.
- **Not chosen:** the fork's separate drafters, `dspark` (older 27B, 1.37 times
  on an H100 by its publisher) and DFlash2, which the 9B's model card calls
  slower than plain decoding on general chat.
