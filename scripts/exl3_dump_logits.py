#!/usr/bin/env python3
"""Dump an EXL3 model's last-row logits for a prompt: the oracle for plan 31's EXL3 slices.

A development-time tool, never run by CI, and never a dependency of infr. It runs ExLlamaV3 on
CUDA (or ROCm) from the pinned `ref/.venv-exl3` (docs/testing/reference-implementations.md) and
writes what `llama-debug --save-logits` writes for a GGUF, in the files the infr tests read
(`llama_cpp_last_row_against_the_reference` in crates/infr-llama/tests/cpu_act_quant.rs):

    <out>.bin          the last row's logits, little-endian f32, one per vocabulary entry
    <out>-tokens.bin   the prompt's token ids, little-endian u32
    <out>.json         metadata: what produced them and from what

    ref/.venv-exl3/bin/python -I scripts/exl3_dump_logits.py --model-dir DIR --out STEM \\
        --repo turboderp/Qwen3-0.6B-exl3 --revision 3.0bpw --commit <hub sha> \\
        --exllamav3-commit <git sha of the release> [--prompt TEXT]

`DIR` holds the downloaded files of one EXL3 repo revision (safetensors, JSON and text only; this
script loads nothing else and never sets trust_remote_code). The prompt is tokenized with
ExLlamaV3's own tokenizer, without a BOS token, and run as one forward without a KV cache.
Run it under `gatr job`; the GPU work is serial. A null `amdgpu_driver_version` means the kernel
release (`kernel_release`) identifies the in-tree amdgpu driver.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys

import torch
from exllamav3 import Config, Model, Tokenizer

TOP = 5


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def amdgpu_driver_version():
    """The amdgpu kernel module version, or None where the module exposes none (not an AMD host)."""
    try:
        with open("/sys/module/amdgpu/version", encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def nvidia_driver_version():
    """The NVIDIA driver version, or None where `nvidia-smi` is absent (a ROCm host)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    lines = out.stdout.strip().splitlines()
    return lines[0] if out.returncode == 0 and lines else None


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True, help="output stem, without extension")
    ap.add_argument("--repo", required=True, help="Hugging Face repo the files came from")
    ap.add_argument("--revision", required=True, help="branch of the repo, one per bpw")
    ap.add_argument(
        "--commit",
        required=True,
        help="hub commit sha of that revision; recorded as given, not verified",
    )
    ap.add_argument(
        "--exllamav3-commit",
        required=True,
        help="git sha of the exllamav3 release; recorded as given, not verified",
    )
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    files = {}
    for name in sorted(os.listdir(args.model_dir)):
        path = os.path.join(args.model_dir, name)
        if os.path.isfile(path):
            files[name] = sha256_file(path)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    model.load(device=args.device)
    tokenizer = Tokenizer.from_config(config)

    ids = tokenizer.encode(args.prompt, add_bos=False, encode_special_tokens=False)
    params = {"attn_mode": "flash_attn_nc"}
    logits = model.forward(ids, params=params)
    row = logits[0, -1].float().cpu()
    torch.cuda.synchronize()

    values = row.tolist()
    finite = all(math.isfinite(v) for v in values)
    token_ids = [int(t) for t in ids[0].tolist()]
    pieces = tokenizer.get_id_to_piece_list()
    top = torch.topk(row, TOP)
    top_tokens = [
        {
            "id": int(i),
            "logit": float(v),
            "piece": pieces[int(i)] if int(i) < len(pieces) else None,
        }
        for v, i in zip(top.values.tolist(), top.indices.tolist())
    ]

    stem = args.out
    row.numpy().astype("<f4").tofile(stem + ".bin")
    torch.tensor(token_ids, dtype=torch.int64).numpy().astype("<u4").tofile(stem + "-tokens.bin")

    device = torch.device(args.device)
    major, minor = torch.cuda.get_device_capability(device)
    meta = {
        "model_repo": args.repo,
        "revision": args.revision,
        "hub_commit": args.commit,
        "hub_commit_source": "(caller-supplied)",
        "file_sha256": files,
        "exllamav3_version": importlib.metadata.version("exllamav3"),
        "exllamav3_commit": args.exllamav3_commit,
        "exllamav3_commit_source": "(caller-supplied)",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "hip_version": torch.version.hip,
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_compute_capability": f"{major}.{minor}",
        "nvidia_driver_version": nvidia_driver_version(),
        "amdgpu_driver_version": amdgpu_driver_version(),
        "kernel_release": platform.release(),
        "python": sys.version.split()[0],
        "prompt": args.prompt,
        "token_ids": token_ids,
        "attn_mode": params["attn_mode"],
        "vocab_len": len(values),
        "all_finite": finite,
        "top": top_tokens,
        "logits_sha256": sha256_file(stem + ".bin"),
    }
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(json.dumps({k: meta[k] for k in ("vocab_len", "all_finite", "token_ids", "top")}, indent=2))


if __name__ == "__main__":
    main()
