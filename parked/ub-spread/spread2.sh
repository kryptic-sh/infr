#!/usr/bin/bash
# Resume of the (c) spread at d16384 ub2 def, same binary (sha256 4864e80d...2005), one gatr job per cell.
# Between cells, a file $D/pause holds the queue (remove it to continue). $D/stop ends it.
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
B=/c/Users/xy/.cache/infr-ncfa-qw4xyV/wt/target/release/build/infr-llama/2d911f9fee92e449/out/gpu_tolerance-2d911f9fee92e449.exe
cd /c/Users/xy/.cache/infr-ncfa-qw4xyV/wt || exit 1
[ "$(git rev-parse --short HEAD)" = caa5c9be ] || { echo "worktree not at caa5c9be"; exit 1; }
export INFR_DEV=Vulkan0 INFR_TOL_MODELS=qwen3-0.6b INFR_TOL_REFCACHE=on INFR_TOL_ONLY=gpu,gpu-float,gpu-float-ub32,gpu-kv-q8-float
d=16384
for ub in 2 3 4 5 6 7; do
  for arm in def row; do
    while [ -f "$D/pause" ]; do sleep 30; done
    [ -f "$D/stop" ] && { echo "=== STOPPED $(date -u +%H:%M:%S)"; exit 0; }
    [ -f "$D/spread-d$d-ub$ub-$arm.log" ] && grep -q 'Summary.*1 passed' "$D/spread-d$d-ub$ub-$arm.log" && { echo "skip d$d ub$ub $arm (done)"; continue; }
    h=$(sha256sum "$B" | cut -c1-64)
    [ "$h" = 4864e80dc211709fd9ae32bdf66444365b887d3dcffd5ebf5638dcb3c7522005 ] || { echo "binary hash changed: $h"; exit 1; }
    if [ $arm = row ]; then export INFR_TUNE=attn_mrows.min_rows=3,attn_mrows.min_kv=4096; else unset INFR_TUNE; fi
    export INFR_TOL_UBATCH=$ub
    echo "=== d$d ub$ub $arm $(date -u +%H:%M:%S) (resumed run, hash ok)"
    INFR_TOL_DEPTH=$d gatr job --what "spread d$d ub$ub $arm, Vulkan0" -- cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(=measure_gpu_tolerance)' > "$D/spread-d$d-ub$ub-$arm.log" 2>&1
    echo "exit $? $(grep -E 'Summary' "$D/spread-d$d-ub$ub-$arm.log" | tail -1)"
  done
done
echo "spread done $(date -u +%H:%M:%S)"
