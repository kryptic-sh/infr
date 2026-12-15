#!/usr/bin/bash
# attn_flash.gqa_fold A/B on Vulkan0 (RX 9060 XT, AMD Windows), main build, one binary, the parameter alternated ABBA per cell.
# Cells: pp8 and pp16 at d16384 and d32768, pp512 at d0 and d16384. Models Qwen3 0.6B, 1.7B, 8B Q4_K_M. -r 3 after bench's untimed warm-up.
G=$(dirname "$0"); B=$G/infr-main.exe; E=$G/empty.toml; : > $E
cpu() { typeperf "\Processor(_Total)\% Processor Time" -si 1 -sc 3 2>/dev/null | grep -E '^"[0-9]' | tail -2 | sed -E 's/.*","([0-9.]+)"/\1/' | awk '{s+=$1} END {printf "%.1f", s/NR}'; }
cell() { # model label p d
  local m=$1 lab=$2 p=$3 d=$4 res="" ctx=$(( $4 + $3 + 256 ))
  res="cpu-before=$(cpu)%"
  for v in false true true false; do
    local t
    t=$(INFR_DEV=Vulkan0 timeout 2400 "$B" bench --config "$E" unsloth/Qwen3-$m-GGUF:Q4_K_M -p $p -n 0 -d $d -r 3 --ctx $ctx --json --set kernels.vulkan.tune.attn_flash.gqa_fold=$v 2>>"$G/$m-$lab.err" | grep -oE '"avg_ts": *[0-9.]+' | grep -oE '[0-9.]+$')
    [ -z "$t" ] && t="not-run"
    res="$res fold=$v:$t"
  done
  echo "$m $lab: $res"
}
"$B" --version 2>&1 | head -1
INFR_DEV=Vulkan0 "$B" tune show --dev Vulkan0 2>/dev/null | grep -E 'attn_flash\.(gqa_fold|min_kv_deep|min_head_rows|warp|fold_max_splits|fold_kv_per_split)' 
for m in 0.6B 1.7B 8B; do
  for d in 16384 32768; do cell $m pp8@d$d 8 $d; cell $m pp16@d$d 16 $d; done
  cell $m pp512@d0 512 0
  cell $m pp512@d16384 512 16384
done
echo "gqa_fold ab done $(date -u +%H:%M:%S)"
