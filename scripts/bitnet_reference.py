#!/usr/bin/env python3
"""Reference logits for microsoft/bitnet-b1.58-2B-4T from Hugging Face transformers' BitNet modules:
the oracle for infr's `bitnet-b1.58` test (crates/infr-llama/tests/cpu_backend/bitnet.rs).

A development-time tool, never run by CI, and never a dependency of infr. It calls transformers'
BitNet modules (Apache-2.0) on the packed safetensors file one layer at a time in float32, so a
machine with little memory can run it, and writes the fixture that test reads:

    python -I scripts/bitnet_reference.py --model-dir DIR \\
        --revision 04c3b9ad9361b824064a1f25ea60a8be9599b127 \\
        --out crates/infr-llama/tests/fixtures/bitnet_b158_transformers.txt

`DIR` holds the downloaded safetensors, JSON and text files of that model repo revision (nothing
else is loaded and no code the repo ships is run). The committed fixture was made with torch
2.16.0+cpu and transformers 5.27.1. The first prompt is `PROMPT`, the others the first `LENGTHS`
tokens of the text file, BOS included. Each prompt runs three ways, and the last-position logits of
each are compared with the first:

    reference          as published: every linear layer's input rounded to 8 bits
    float_inputs       without that rounding, which is what infr computes
    float_inputs_silu  also with SiLU in place of the config's activation

The fixture holds the first two, for every `ID_STRIDE`th vocabulary id and the `TOP` largest of
`reference`.
"""

import argparse
import json
import os
import sys

PROMPT = "The capital of France is"
LENGTHS = (64, 512)
ID_STRIDE = 64
TOP = 32
VARIANTS = {
    "reference": (True, None),
    "float_inputs": (False, None),
    "float_inputs_silu": (False, "silu"),
}
TEXT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "crates",
    "infr-llama",
    "tests",
    "fixtures",
    "deep_context.txt",
)


def fixture(prompts, versions, revision):
    """The fixture's text, from each prompt's `ids` and full `reference` and `float_inputs`."""
    lines = [
        "# Last-position logits of microsoft/bitnet-b1.58-2B-4T from Hugging Face transformers'",
        "# BitNet modules, float32: `reference` as published (every linear layer's input rounded to",
        "# 8 bits), `float_inputs` without that rounding, which is what infr computes.",
        f"# Model revision: {revision}",
        f"# torch {versions['torch']}, transformers {versions['transformers']}",
        "# Regenerate: python -I scripts/bitnet_reference.py --model-dir <dir> --revision <revision>"
        " --out <this file>",
        f"# Each `prompt` line's token ids are followed by `id reference float_inputs` for every"
        f" {ID_STRIDE}th",
        f"# vocabulary id and the {TOP} largest of `reference`.",
    ]
    for p in prompts:
        reference, float_inputs = p["reference"], p["float_inputs"]
        top = sorted(range(len(reference)), key=lambda i: -reference[i])[:TOP]
        lines.append("prompt " + " ".join(str(i) for i in p["ids"]))
        for i in sorted(set(range(0, len(reference), ID_STRIDE)) | set(top)):
            lines.append(f"{i} {reference[i]:.6f} {float_inputs[i]:.6f}")
    return "\n".join(lines) + "\n"


def logits(model_dir, text_file):
    """Each prompt's `ids` and its full last-position logits under every one of `VARIANTS`."""
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from transformers.integrations.bitnet import AutoBitLinear, unpack_weights
    from transformers.models.bitnet import modeling_bitnet as mb
    from transformers.models.bitnet.configuration_bitnet import BitNetConfig

    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    cfg = BitNetConfig(
        **{k: v for k, v in config.items() if k not in ("quantization_config", "auto_map")}
    )
    cfg._attn_implementation = "eager"
    weights = safe_open(os.path.join(model_dir, "model.safetensors"), "pt")

    def f32(name):
        return weights.get_tensor(name).to(torch.float32)

    tok = AutoTokenizer.from_pretrained(model_dir)
    with open(text_file, encoding="utf-8") as f:
        long = tok(f.read()).input_ids
    prompts = [tok(PROMPT).input_ids] + [long[:n] for n in LENGTHS]

    def linear(prefix, act_quant):
        packed = weights.get_tensor(prefix + ".weight")
        w = unpack_weights(packed, torch.float32) * f32(prefix + ".weight_scale")
        m = AutoBitLinear(w.shape[1], w.shape[0], bias=False, device="meta", online_quant=False)
        m.weight = torch.nn.Parameter(w, requires_grad=False)
        m.weight_scale = torch.ones(1)
        if not act_quant:
            m.forward = lambda x, w=w: torch.nn.functional.linear(x, w)
        return m

    embed = f32("model.embed_tokens.weight")
    final = mb.BitNetRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    final.weight.data = f32("model.norm.weight")
    rotary = mb.BitNetRotaryEmbedding(config=cfg)
    state = {(v, i): embed[torch.tensor(p)][None] for v in VARIANTS for i, p in enumerate(prompts)}
    linears = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ]
    norms = [
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.attn_sub_norm",
        "mlp.ffn_sub_norm",
    ]
    with torch.no_grad():
        for il in range(cfg.num_hidden_layers):
            base = f"model.layers.{il}."
            mods = {q: {n: linear(base + n, q) for n in linears} for q in (True, False)}
            with torch.device("meta"):
                layer = mb.BitNetDecoderLayer(cfg, il)
            for n in norms:
                layer.get_submodule(n).weight = torch.nn.Parameter(
                    f32(base + n + ".weight"), requires_grad=False
                )
            for v, (quant, act) in VARIANTS.items():
                for n, m in mods[quant].items():
                    parent, leaf = n.split(".")
                    setattr(layer.get_submodule(parent), leaf, m)
                layer.mlp.act_fn = mb.ACT2FN[act or cfg.hidden_act]
                for i, p in enumerate(prompts):
                    x = state[v, i]
                    n = len(p)
                    pos = torch.arange(n)[None]
                    mask = torch.full((n, n), float("-inf")).triu(1)[None, None]
                    y = layer(
                        x,
                        attention_mask=mask,
                        position_ids=pos,
                        position_embeddings=rotary(x, pos),
                    )
                    state[v, i] = y[0] if isinstance(y, tuple) else y
            print(f"layer {il + 1}/{cfg.num_hidden_layers}", file=sys.stderr, flush=True)
        out = []
        for i, p in enumerate(prompts):
            entry = {"ids": p}
            rows = {v: (embed @ final(state[v, i])[0, -1]).double() for v in VARIANTS}
            for v, row in rows.items():
                entry[v] = row.tolist()
                top = row.topk(5)
                pieces = [tok.decode([j]) for j in top.indices.tolist()]
                print(len(p), v, list(zip(pieces, (round(x, 3) for x in top.values.tolist()))))
                print(
                    "    against reference: cosine %.6f, largest difference %.3f"
                    % (
                        torch.nn.functional.cosine_similarity(rows["reference"], row, 0).item(),
                        (rows["reference"] - row).abs().max().item(),
                    )
                )
            out.append(entry)
    versions = {"torch": torch.__version__, "transformers": sys.modules["transformers"].__version__}
    return out, versions


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument(
        "--revision", required=True, help="hub commit of the files; recorded as given, not verified"
    )
    ap.add_argument("--out", required=True, help="the fixture to write")
    ap.add_argument("--text", default=TEXT, help="the text the longer prompts are cut from")
    args = ap.parse_args()
    prompts, versions = logits(args.model_dir, args.text)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(fixture(prompts, versions, args.revision))


if __name__ == "__main__":
    main()
