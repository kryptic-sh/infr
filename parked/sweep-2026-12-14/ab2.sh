#!/usr/bin/bash
# Pass 2. (A) pp3 at 16k/32k: min_rows 12 vs 3, llama-bench bookends.
# (B) d4096 min_kv 8192/4096/2048 at min_rows=3 for pp3/pp4, llama-bench bookends;
#     8B d4096 pp2 at min_rows=2 over the same min_kv arms. Vulkan0, infr 633b548e, llama b3dceab.
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
LB=/c/Users/xy/Projects/infr/ref/llama.cpp/build/bin/Release/llama-bench.exe
H=/c/Users/xy/.cache/huggingface/hub
M06=$H/models--unsloth--Qwen3-0.6B-GGUF/snapshots/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf
M17=$H/models--unsloth--Qwen3-1.7B-GGUF/snapshots/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf
M8=$H/models--unsloth--Qwen3-8B-GGUF/snapshots/a6adef130ffb23ddaf1a62fec9dced968c9bc482/Qwen3-8B-Q4_K_M.gguf
export INFR_DEV=Vulkan0
ts() { sed -n 's/.*"avg_ts": *\([0-9.]*\).*/\1/p' | head -1; }
inf() { INFR_TUNE=$1 "$D/infr.exe" --config "$D/empty.toml" bench "$2" -p $3 -n 0 -d $4 -r $5 --json 2>>"$D/ab2.err" | ts; }
lb() { "$LB" -m "$1" -ngl 99 -dev Vulkan0 -fa auto -r $4 -o json -p $2 -n 0 -d $3 2>>"$D/ab2.err" | ts; }
for m in M06 M17 M8; do
  for d in 16384 32768; do
    line="A $m d$d p3 r2 L=$(lb ${!m} 3 $d 2)"
    for a in 12 3 3 12; do line="$line mr$a=$(inf attn_mrows.min_rows=$a ${!m} 3 $d 2)"; done
    echo "$(date -u +%H:%M:%S) $line L=$(lb ${!m} 3 $d 2)"
  done
done
for m in M06 M17 M8; do
  for p in 3 4; do
    line="B $m d4096 p$p r3 L=$(lb ${!m} $p 4096 3)"
    for k in 8192 4096 2048 2048 4096 8192; do line="$line kv$k=$(inf attn_mrows.min_rows=3,attn_mrows.min_kv=$k ${!m} $p 4096 3)"; done
    echo "$(date -u +%H:%M:%S) $line L=$(lb ${!m} $p 4096 3)"
  done
done
line="B M8 d4096 p2 r3 L=$(lb $M8 2 4096 3)"
for k in 8192 4096 2048 2048 4096 8192; do line="$line kv$k=$(inf attn_mrows.min_rows=2,attn_mrows.min_kv=$k $M8 2 4096 3)"; done
echo "$(date -u +%H:%M:%S) $line L=$(lb $M8 2 4096 3)"
