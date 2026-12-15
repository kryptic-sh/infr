#!/usr/bin/bash
# Deep-gate option (c) spread for the AMD Windows mrows row: measure_gpu_tolerance on qwen3-0.6b, gated runs only,
# ubatch 2..7 plus the default (unset), default vs row arms, one build (worktree at caa5c9be). d4096 first, then d16384.
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
# Hold until the flash bias test on Vulkan0 has finished, so the GPU runs one job at a time.
until [ -f "$D/bias.done" ]; do sleep 60; done
cd /c/Users/xy/.cache/infr-ncfa-qw4xyV/wt || exit 1
# B-INT8-ORDER-FLOOR re-judge first (orchestrator), on main fde40810: Vulkan0 ernie (RDNA4 win entries), Vulkan1 gemma3 + qwen3-1.7b (RDNA2 win).
B=/c/Users/xy/.cache/infr-ncfa-qw4xyV
git checkout -q --detach fde40810 && echo "int8 floor rejudge at $(git rev-parse --short HEAD)" || exit 1
rj() { INFR_DEV=$2 INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E "$3" > "$B/$1.log" 2>&1; echo "$1 exit $? $(grep -E Summary "$B/$1.log" | tail -1)"; }
rj int8-rdna4 Vulkan0 'test(=gpu_seam_tolerance_ernie)'
rj int8-rdna2 Vulkan1 'test(=gpu_seam_tolerance_gemma3) | test(=gpu_seam_tolerance_qwen3_1_7b)'
echo "int8 rejudge done $(date -u +%H:%M:%S)"
# Flash fresh_acc gate (orchestrator): infr-vulkan few-rows / fresh_acc / route tests on main 9f42c778 (>= eed35244), Vulkan0, no fail-fast.
git checkout -q --detach 9f42c778 && echo "fresh_acc at $(git rev-parse --short HEAD)"
INFR_DEV=Vulkan0 cargo nextest run -p infr-vulkan --release --locked --no-fail-fast --run-ignored only --test-threads 1 --no-capture -E 'test(/attn_flash_few_rows_tests|fresh_acc|flash_kernel_routes/)' > /c/Users/xy/.cache/infr-ncfa-qw4xyV/fresh-acc.log 2>&1
echo "fresh-acc exit $? $(grep -E Summary /c/Users/xy/.cache/infr-ncfa-qw4xyV/fresh-acc.log | tail -1)"
# Raphael (Vulkan1): the nc_fa fix arm (79e645a9) tests its fail-fast seam run never reached; no fail-fast (worktree nextest.toml).
git checkout -q --detach 79e645a9 && echo "seam-fix-rest at $(git rev-parse --short HEAD)"
INFR_DEV=Vulkan1 INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_seam_tolerance) - test(=gpu_seam_tolerance_bonsai_q1_0) - test(=gpu_seam_tolerance_ernie) - test(=gpu_seam_tolerance_gemma3)' > /c/Users/xy/.cache/infr-ncfa-qw4xyV/seam-fix-rest.log 2>&1
echo "seam-fix-rest exit $? $(grep -E Summary /c/Users/xy/.cache/infr-ncfa-qw4xyV/seam-fix-rest.log | tail -1)"
# Orchestrator check: qwen35 deep tolerance on main 9f42c778, Vulkan0 (XTX RADV fails gpu-float prompt 0 prefill logit dev).
git checkout -q --detach 9f42c778 && echo "deep-qwen35-main at $(git rev-parse --short HEAD)"
INFR_DEV=Vulkan0 INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --locked --no-fail-fast --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(=gpu_deep_tolerance_qwen35)' > /c/Users/xy/.cache/infr-ncfa-qw4xyV/deep-qwen35-main.log 2>&1
echo "deep-qwen35-main exit $? $(grep -E Summary /c/Users/xy/.cache/infr-ncfa-qw4xyV/deep-qwen35-main.log | tail -1)"
git checkout -q --detach caa5c9be || exit 1
export INFR_DEV=Vulkan0 INFR_TOL_MODELS=qwen3-0.6b INFR_TOL_REFCACHE=on INFR_TOL_ONLY=gpu,gpu-float,gpu-float-ub32,gpu-kv-q8-float
echo "build $(git rev-parse --short HEAD)"
for d in 4096 16384; do
  for ub in def 2 3 4 5 6 7; do
    for arm in def row; do
      if [ $arm = row ]; then export INFR_TUNE=attn_mrows.min_rows=3,attn_mrows.min_kv=4096; else unset INFR_TUNE; fi
      if [ $ub = def ]; then unset INFR_TOL_UBATCH; else export INFR_TOL_UBATCH=$ub; fi
      echo "=== d$d ub$ub $arm $(date -u +%H:%M:%S)"
      INFR_TOL_DEPTH=$d cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(=measure_gpu_tolerance)' > "$D/spread-d$d-ub$ub-$arm.log" 2>&1
      echo "exit $? $(grep -E 'Summary' "$D/spread-d$d-ub$ub-$arm.log" | tail -1)"
    done
  done
done
