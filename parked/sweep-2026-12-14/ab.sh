#!/usr/bin/bash
# attn_mrows.min_rows A/B on Vulkan0, arms 12 4 3 2 2 3 4 12 per cell; llama-bench
# alternated at both ends for pp2/pp4 at 16k/32k. infr release 633b548e, llama-bench b3dceab.
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
LB=/c/Users/xy/Projects/infr/ref/llama.cpp/build/bin/Release/llama-bench.exe
H=/c/Users/xy/.cache/huggingface/hub
M06=$H/models--unsloth--Qwen3-0.6B-GGUF/snapshots/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf
M17=$H/models--unsloth--Qwen3-1.7B-GGUF/snapshots/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf
M8=$H/models--unsloth--Qwen3-8B-GGUF/snapshots/a6adef130ffb23ddaf1a62fec9dced968c9bc482/Qwen3-8B-Q4_K_M.gguf
export INFR_DEV=Vulkan0
ts() { sed -n 's/.*"avg_ts": *\([0-9.]*\).*/\1/p' | head -1; }
inf() { INFR_TUNE=attn_mrows.min_rows=$1 "$D/infr.exe" --config "$D/empty.toml" bench "$2" -p $3 -n 0 -d $4 -r $5 --json 2>>"$D/ab.err" | ts; }
lb() { "$LB" -m "$1" -ngl 99 -dev Vulkan0 -fa auto -r $4 -o json -p $2 -n 0 -d $3 2>>"$D/ab.err" | ts; }
for m in M06 M17 M8; do
  for d in 0 4096 16384 32768; do
    r=3; [ $d -ge 16384 ] && r=2
    for p in 2 4 8; do
      llama=0; [ $d -ge 16384 ] && [ $p -le 4 ] && llama=1
      line="$m d$d p$p r$r"
      [ $llama = 1 ] && line="$line L=$(lb ${!m} $p $d $r)"
      for a in 12 4 3 2 2 3 4 12; do line="$line $a=$(inf $a ${!m} $p $d $r)"; done
      [ $llama = 1 ] && line="$line L=$(lb ${!m} $p $d $r)"
      echo "$(date -u +%H:%M:%S) $line"
    done
  done
done
