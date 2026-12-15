#!/usr/bin/bash
# Waits for queue.sh's route check to finish (by its log), then runs the ubatch spread.
D=/c/Users/xy/.cache/infr-sweep-amdwin-rqkTF1
until grep -q "route done" "$D/queue.out"; do sleep 60; done
gatr job --what "tolerance spread: qwen3-0.6b d16k ub3/5/6/7, d4k ub16, mrows row vs default" -- /usr/bin/bash "$D/tol2.sh" > "$D/tol2.out" 2>&1
echo "tol2 done $(date -u +%H:%M:%S)"
