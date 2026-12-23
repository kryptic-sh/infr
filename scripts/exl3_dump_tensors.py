#!/usr/bin/env python3
"""Dump single EXL3 tensors reconstructed by ExLlamaV3: the oracle for plan 31 S7b-2's dequant.

A development-time tool, never run by CI, and never a dependency of infr. It runs ExLlamaV3's CUDA
reconstruct on a few linears of one EXL3 model, from the pinned `ref/.venv-exl3`
(docs/testing/reference-implementations.md), and writes into the directory
`INFR_EXL3_TENSOR_DUMP` names for the test in crates/infr-gguf/src/exl3/exl3_tests.rs:

    tensors.json                       provenance, and per tensor what was dumped
    <label>.rotated_cuda.f16.bin       W_hat, ExLlamaV3's CUDA `reconstruct` (rotated basis)
    <label>.rotated_ref.f16.bin        W_hat, `dequant_rotated` of tests/testlib/trellis.py
    <label>.full.f16.bin               W, `get_weight_tensor` / `reconstruct_columns` (after the
                                       Hadamards and scales, each step rounded to fp16)

Every file is row-major `[in, columns]` little-endian fp16. A layer's linear is dumped whole
(`get_inner_weight_tensor`, `get_weight_tensor`); the head is cut to a few 128-column blocks
(`reconstruct_slice` via `_reconstruct_inner`, `reconstruct_columns`), concatenated in the order
`col_blocks` lists them. `tensors.json` records for each tensor whether the two rotated oracles
agree bit for bit.

    ref/.venv-exl3/bin/python -I scripts/exl3_dump_tensors.py --model-dir DIR --out DUMPDIR \\
        --repo turboderp/Qwen3-0.6B-exl3 --revision 3.0bpw --commit <hub sha> \\
        --exllamav3-commit <git sha of the release>

`DIR` holds the downloaded files of one EXL3 repo revision. This script reads only its
`model.safetensors` (through `safetensors`, tensor by tensor) and never sets trust_remote_code.
Run it under `gatr job`; the GPU work is serial. A null `amdgpu_driver_version` means the kernel
release (`kernel_release`) identifies the in-tree amdgpu driver.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys

import numpy as np
import torch
from safetensors import safe_open

from exllamav3.modules.quant.exl3 import LinearEXL3

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRELLIS_PY = os.path.join(REPO_ROOT, "ref", "exllamav3", "tests", "testlib", "trellis.py")

# One K=3 layer linear per orientation (in < out and in > out) and the K=6 head's blocks of 128
# output columns: the first, the middle and the last.
TENSORS = [
    {"label": "q_proj_l0", "stem": "model.layers.0.self_attn.q_proj",
     "weight": "blk.0.attn_q.weight", "col_blocks": None},
    {"label": "down_proj_l0", "stem": "model.layers.0.mlp.down_proj",
     "weight": "blk.0.ffn_down.weight", "col_blocks": None},
    {"label": "lm_head_blocks", "stem": "lm_head",
     "weight": "output.weight", "col_blocks": "first_middle_last"},
]
BLOCK = 128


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


def load_trellis_py():
    spec = importlib.util.spec_from_file_location("exl3_trellis_testlib", TRELLIS_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_f16(path, t):
    """`t` (a torch half tensor, any device) as little-endian fp16 bytes; returns its sha256."""
    arr = t.detach().cpu().contiguous().view(torch.int16).numpy().astype("<i2")
    arr.tofile(path)
    return sha256_file(path)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True, help="output directory (INFR_EXL3_TENSOR_DUMP)")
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
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    files = {}
    for name in sorted(os.listdir(args.model_dir)):
        path = os.path.join(args.model_dir, name)
        if os.path.isfile(path):
            files[name] = sha256_file(path)

    # The Hadamard matmuls must run in true f32: the test's bound assumes it, and the default
    # is only the default.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    trellis_ref = load_trellis_py()
    entries = []

    with safe_open(os.path.join(args.model_dir, "model.safetensors"), framework="pt", device="cpu") as st:
        for spec in TENSORS:
            stem, label = spec["stem"], spec["label"]
            trellis = st.get_tensor(f"{stem}.trellis")
            suh = st.get_tensor(f"{stem}.suh")
            svh = st.get_tensor(f"{stem}.svh")
            tk, tn, words = trellis.shape
            k_bits = words // 16
            in_features, out_features = tk * 16, tn * 16
            lin = LinearEXL3(
                None, in_features, out_features,
                suh=suh.to(device), svh=svh.to(device), trellis=trellis.to(device), key=stem,
            )
            assert lin.K == k_bits and not lin.mcg and not lin.mul1

            blocks = spec["col_blocks"]
            if blocks == "first_middle_last":
                n_blocks = out_features // BLOCK
                blocks = [0, n_blocks // 2, n_blocks - 1]
            if blocks is None:
                cuda_rot = lin.get_inner_weight_tensor()
                ref_rot = torch.from_numpy(
                    trellis_ref.dequant_rotated(trellis, k_bits, "3inst").view(np.int16)
                ).view(torch.half)
                full = lin.get_weight_tensor()
                col_blocks = list(range(out_features // BLOCK))
            else:
                col_blocks = blocks
                cols = torch.cat([torch.arange(b * BLOCK, (b + 1) * BLOCK) for b in blocks]).to(device)
                slabs = []
                for b in blocks:
                    w = torch.empty((in_features, BLOCK), dtype=torch.half, device=device)
                    lin._reconstruct_inner(w, b * BLOCK)
                    slabs.append(w)
                cuda_rot = torch.cat(slabs, dim=1)
                tiles = [trellis[:, b * BLOCK // 16:(b + 1) * BLOCK // 16] for b in blocks]
                ref_rot = torch.cat([
                    torch.from_numpy(
                        trellis_ref.dequant_rotated(t.contiguous(), k_bits, "3inst").view(np.int16)
                    ).view(torch.half)
                    for t in tiles
                ], dim=1)
                full = torch.empty((in_features, cols.numel()), dtype=torch.half, device=device)
                lin.reconstruct_columns(cols, full)
            torch.cuda.synchronize()

            cuda_bits = cuda_rot.cpu().view(torch.int16)
            ref_bits = ref_rot.cpu().view(torch.int16)
            mismatches = int((cuda_bits != ref_bits).sum().item())
            finite = bool(torch.isfinite(full.float()).all().item())
            entries.append({
                "label": label,
                "stem": stem,
                "weight": spec["weight"],
                "bits": k_bits,
                "in_features": in_features,
                "out_features": out_features,
                "col_blocks": col_blocks,
                "block": BLOCK,
                "shape": list(full.shape),
                "rotated_cuda_equals_ref": mismatches == 0,
                "rotated_mismatching_elements": mismatches,
                "full_all_finite": finite,
                "rotated_cuda_sha256": write_f16(os.path.join(args.out, f"{label}.rotated_cuda.f16.bin"), cuda_rot),
                "rotated_ref_sha256": write_f16(os.path.join(args.out, f"{label}.rotated_ref.f16.bin"), ref_rot),
                "full_sha256": write_f16(os.path.join(args.out, f"{label}.full.f16.bin"), full),
            })
            del lin, cuda_rot, ref_rot, full
            torch.cuda.empty_cache()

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
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "tensors": entries,
    }
    with open(os.path.join(args.out, "tensors.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(json.dumps(
        [{k: e[k] for k in ("label", "bits", "shape", "rotated_cuda_equals_ref",
                            "rotated_mismatching_elements", "full_all_finite")} for e in entries],
        indent=2,
    ))


if __name__ == "__main__":
    main()
