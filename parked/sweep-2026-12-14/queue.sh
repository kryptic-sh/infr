#!/usr/bin/bash
# Waits for tol.sh's four arms to finish (by its log), then runs the GPU queue serially.
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
B=/c/Users/xy/.cache/infr-ncfa-qw4xyV
until [ "$(grep -c '^exit' "$D/tol.out")" -ge 4 ] || grep -q "BUILD FAILED" "$D/tol.out"; do sleep 60; done
echo "tol done $(date -u +%H:%M:%S)"
gatr job --what "nc_fa fix bit check on Raphael iGPU (office/nc-fa-nonfinite)" -- /usr/bin/bash "$B/ncfa.sh" > "$B/ncfa.out" 2>&1
echo "ncfa done $(date -u +%H:%M:%S)"
gatr job --what "flash route check, 1.7B, Vulkan0" -- /usr/bin/bash "$D/route2.sh" > "$D/route2.out" 2>&1
echo "route done $(date -u +%H:%M:%S)"
