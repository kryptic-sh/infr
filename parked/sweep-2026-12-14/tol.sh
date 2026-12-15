#!/usr/bin/bash
# measure_gpu_tolerance, qwen3-0.6b, ubatch 4, depths 16384 and 4096, default vs candidate row.
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
cd /c/Users/xy/Projects/infr || exit 1
export INFR_DEV=Vulkan0 INFR_TOL_MODELS=qwen3-0.6b INFR_TOL_UBATCH=4 INFR_TOL_REFCACHE=on
cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --no-run > "$D/tol-build.log" 2>&1 || { echo BUILD FAILED; exit 1; }
for d in 16384 4096; do
  for arm in def row; do
    if [ $arm = row ]; then export INFR_TUNE=attn_mrows.min_rows=3,attn_mrows.min_kv=4096; else unset INFR_TUNE; fi
    echo "=== d$d $arm $(date -u +%H:%M:%S)"
    INFR_TOL_DEPTH=$d cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(=measure_gpu_tolerance)' > "$D/tol-d$d-$arm.log" 2>&1
    echo "exit $? $(grep -E 'tests? run|Summary' "$D/tol-d$d-$arm.log" | tail -1)"
  done
done
