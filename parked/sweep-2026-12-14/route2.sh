#!/usr/bin/bash
# Which attention kernel the flash arm takes (profiled, no t/s kept).
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
M17=/c/Users/xy/.cache/huggingface/hub/models--unsloth--Qwen3-1.7B-GGUF/snapshots/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf
export INFR_DEV=Vulkan0 INFR_PROF_OPS=1
FL=attn_flash.gqa_fold=true,attn_flash.sg_rows=true,attn_flash.min_rows=2,attn_flash.min_head_rows=16,attn_flash.min_kv_deep=4096
for c in "2 4096" "3 4096" "4 4096" "2 16384" "3 16384" "4 16384"; do
  set -- $c
  echo "== flash p$1 d$2"
  INFR_TUNE=$FL "$D/infr.exe" --config "$D/empty.toml" bench "$M17" -p $1 -n 0 -d $2 -r 1 2>&1 >/dev/null | grep "prof:vulkan" | grep -E "attn_(flash|partial|nc|combine)" | head -3
done
