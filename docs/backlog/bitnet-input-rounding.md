# BitNet's linear inputs are not rounded to 8 bits

2026-12-24.

**Tag:** bitnet · accuracy defect, to close · **Next:** right after the refactor
lands

The published model rounds the input of every ternary linear layer to 8 bits per
token, scaled by that token's largest absolute value (`ActQuant` in
transformers' `integrations/bitnet.py`), because it was trained that way. infr
uses float inputs.

- **Evidence.** With squared ReLU, against the published reference at 6, 64 and
  512 tokens: cosine 0.99514, 0.93350 and 0.99981, largest logit differences
  0.90, 1.47 and 0.56. The top token agrees in all three.
- **What it takes.** The rounding before each BitNet linear on CPU, Vulkan and
  Metal, measured for speed as well.
