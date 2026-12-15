#!/usr/bin/bash
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
M17=/c/Users/xy/.cache/huggingface/hub/models--unsloth--Qwen3-1.7B-GGUF/snapshots/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf
export INFR_DEV=Vulkan0 INFR_PROF_OPS=1
for p in 2 4 8 16; do
  "$D/infr.exe" --config "$D/empty.toml" bench "$M17" -p $p -n 0 -d 32768 -r 1 > "$D/prof-p$p.out" 2> "$D/prof-p$p.err"
  echo "p$p exit $?"
done
