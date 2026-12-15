#!/usr/bin/bash
# Route A/B for 2-4 query rows at depth: default vs mrows row vs flash+GQA fold, llama-bench bookends.
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
LB=/c/Users/xy/Projects/infr/ref/llama.cpp/build/bin/Release/llama-bench.exe
H=/c/Users/xy/.cache/huggingface/hub
M06=$H/models--unsloth--Qwen3-0.6B-GGUF/snapshots/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf
M17=$H/models--unsloth--Qwen3-1.7B-GGUF/snapshots/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf
M8=$H/models--unsloth--Qwen3-8B-GGUF/snapshots/a6adef130ffb23ddaf1a62fec9dced968c9bc482/Qwen3-8B-Q4_K_M.gguf
export INFR_DEV=Vulkan0
DEF=attn_mrows.min_rows=12
MR=attn_mrows.min_rows=3,attn_mrows.min_kv=4096
FL=attn_flash.gqa_fold=true,attn_flash.sg_rows=true,attn_flash.min_rows=2,attn_flash.min_head_rows=16,attn_flash.min_kv_deep=4096
ts() { sed -n 's/.*"avg_ts": *\([0-9.]*\).*/\1/p' | head -1; }
inf() { INFR_TUNE=$1 "$D/infr.exe" --config "$D/empty.toml" bench "$2" -p $3 -n 0 -d $4 -r $5 --json 2>>"$D/ab4.err" | ts; }
lb() { "$LB" -m "$1" -ngl 99 -dev Vulkan0 -fa auto -r $4 -o json -p $2 -n 0 -d $3 2>>"$D/ab4.err" | ts; }
for m in M06 M17 M8; do
  for d in 4096 16384 32768; do
    r=3; [ $d -ge 16384 ] && r=2
    for p in 2 3 4; do
      line="$m d$d p$p r$r L=$(lb ${!m} $p $d $r)"
      for a in DEF MR FL FL MR DEF; do line="$line $a=$(inf ${!a} ${!m} $p $d $r)"; done
      echo "$(date -u +%H:%M:%S) $line L=$(lb ${!m} $p $d $r)"
    done
  done
done
# Controls for the flash arm: gqa_fold moves 8-63-row GQA prefill at depth to the fold build.
for m in M06 M17 M8; do
  for d in 4096 16384 32768; do
    r=3; [ $d -ge 16384 ] && r=2
    for p in 8 16 32; do
      line="C $m d$d p$p r$r"
      for a in DEF FL FL DEF; do line="$line $a=$(inf ${!a} ${!m} $p $d $r)"; done
      echo "$(date -u +%H:%M:%S) $line"
    done
  done
done
