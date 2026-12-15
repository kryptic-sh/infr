#!/usr/bin/bash
# GPU queue, one job at a time: (1) office nc_fa fix tolerance on the Raphael iGPU, both arms, plus
# deep gemma3/qwen35 on the fix; (2) then the mrows ubatch spread on Vulkan0 in the main checkout.
B=/c/Users/xy/.cache/infr-ncfa-qw4xyV
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
run() { # $1 label, $2 filter
  ( cd "$B/wt" && INFR_DEV=Vulkan1 INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E "$2" > "$B/$1.log" 2>&1; echo "$1 exit $? $(grep -E 'Summary' "$B/$1.log" | tail -1)" )
}
cd "$B/wt" && git checkout -q --detach 79e645a9 && echo "at $(git rev-parse --short HEAD)"
gatr job --what "nc_fa fix tolerance, Raphael, 79e645a9" -- /usr/bin/bash -c "$(declare -f run); B=$B; run seam-fix 'test(gpu_seam_tolerance)'; run deep-fix 'test(gpu_deep_tolerance_gemma3) | test(gpu_deep_tolerance_qwen35)'"
cd "$B/wt" && git checkout -q --detach caa5c9be && echo "at $(git rev-parse --short HEAD)"
gatr job --what "nc_fa fix tolerance, Raphael, main caa5c9be" -- /usr/bin/bash -c "$(declare -f run); B=$B; run seam-main 'test(gpu_seam_tolerance)'"
echo "ncfa tol done $(date -u +%H:%M:%S)"
gatr job --what "tolerance spread: qwen3-0.6b mrows row vs default, Vulkan0" -- /usr/bin/bash "$D/tol2.sh" > "$D/tol2.out" 2>&1
echo "tol2 done $(date -u +%H:%M:%S)"
