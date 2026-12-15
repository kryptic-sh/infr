#!/usr/bin/bash
# Pass 3: candidate row (min_rows=3, min_kv=4096) vs default (12, 8192) on the shapes
# min_kv=4096 newly reaches: pp8/pp16/pp32 at d4096 and d8192, plus pp512 at d4096.
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
H=/c/Users/xy/.cache/huggingface/hub
M06=$H/models--unsloth--Qwen3-0.6B-GGUF/snapshots/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf
M17=$H/models--unsloth--Qwen3-1.7B-GGUF/snapshots/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf
M8=$H/models--unsloth--Qwen3-8B-GGUF/snapshots/a6adef130ffb23ddaf1a62fec9dced968c9bc482/Qwen3-8B-Q4_K_M.gguf
export INFR_DEV=Vulkan0
DEF=attn_mrows.min_rows=12,attn_mrows.min_kv=8192
ROW=attn_mrows.min_rows=3,attn_mrows.min_kv=4096
ts() { sed -n 's/.*"avg_ts": *\([0-9.]*\).*/\1/p' | head -1; }
inf() { INFR_TUNE=$1 "$D/infr.exe" --config "$D/empty.toml" bench "$2" -p $3 -n 0 -d $4 -r 3 --json 2>>"$D/ab3.err" | ts; }
for m in M06 M17 M8; do
  for c in "4096 8" "4096 16" "4096 32" "4096 512" "8192 8" "8192 16" "8192 32"; do
    set -- $c
    echo "$(date -u +%H:%M:%S) $m d$1 p$2 r3 def=$(inf $DEF ${!m} $2 $1) row=$(inf $ROW ${!m} $2 $1) row=$(inf $ROW ${!m} $2 $1) def=$(inf $DEF ${!m} $2 $1)"
  done
done
