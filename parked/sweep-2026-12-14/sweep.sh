#!/usr/bin/bash
# AMD Windows sweep on Vulkan0: infr (release, main 633b548e) vs llama-bench b3dceab.
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
LB=/c/Users/xy/Projects/infr/ref/llama.cpp/build/bin/Release/llama-bench.exe
H=/c/Users/xy/.cache/huggingface/hub
M06=$H/models--unsloth--Qwen3-0.6B-GGUF/snapshots/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf
M17=$H/models--unsloth--Qwen3-1.7B-GGUF/snapshots/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf
M8=$H/models--unsloth--Qwen3-8B-GGUF/snapshots/a6adef130ffb23ddaf1a62fec9dced968c9bc482/Qwen3-8B-Q4_K_M.gguf
cd "$D" || exit 1
echo "== start $(date -u +%FT%TZ)"
"$D/infr.exe" --config "$D/empty.toml" compare --sweep --dev Vulkan0 -r 3 --llama-bench "$LB" "$M06" "$M17" "$M8" > sweep.txt 2> sweep.err
echo "== sweep exit $? $(date -u +%FT%TZ)"
for m in M06 M17 M8; do
  "$D/infr.exe" --config "$D/empty.toml" compare --dev Vulkan0 -r 3 --ctx 16384,32768 --llama-bench "$LB" "${!m}" > "depth-$m.txt" 2> "depth-$m.err"
  echo "== depth $m exit $? $(date -u +%FT%TZ)"
done
