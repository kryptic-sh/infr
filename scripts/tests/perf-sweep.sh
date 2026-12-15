#!/usr/bin/env bash
# Run from the checkout with: bash scripts/tests/perf-sweep.sh
set -euo pipefail

script="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/perf-sweep.sh"
temp_root="$(cd -- "${TMPDIR:-/tmp}" && pwd -P)"
fixture=$(mktemp -d "$temp_root/infr-perf-sweep.XXXXXX")
case "$fixture" in
  "$temp_root"/infr-perf-sweep.*) ;;
  *) echo "unexpected fixture directory: $fixture" >&2; exit 1 ;;
esac
trap 'rm -rf -- "$fixture"' EXIT
cd -- "$fixture"
mkdir -p bin target/release

cat > bin/cargo <<'EOF'
#!/usr/bin/env bash
set -eu
[[ "$*" == "build --release -p infr-cli" ]]
EOF
cat > bin/git <<'EOF'
#!/usr/bin/env bash
if [[ "$*" == "rev-parse --short HEAD" ]]; then echo abc1234; else exit 0; fi
EOF
cat > bin/date <<'EOF'
#!/usr/bin/env bash
echo 20261215T000000Z
EOF
cat > target/release/infr <<'EOF'
#!/usr/bin/env bash
set -eu
case "$*" in
  "compare --dev Vulkan0 --json --standard model with spaces.gguf other.gguf")
    [[ $# == 7 && ${6} == "model with spaces.gguf" && ${7} == "other.gguf" ]]
    if [[ "${FAIL_COMPARE:-}" == "1" ]]; then
      echo '{"models":['
      echo 'compare failed' >&2
      exit 42
    fi
    echo 'notice on stderr' >&2
    echo '{"models":[{"status":"not run: context","cells":[]}]}'
    ;;
  "compare --sweep --dev Vulkan0 other.gguf") echo 'text sweep' ;;
  *) echo "unexpected arguments: $*" >&2; exit 99 ;;
esac
EOF
chmod +x bin/* target/release/infr
export PATH="$fixture/bin:$PATH"

if bash "$script" --standard-json > usage 2>&1; then exit 1; fi
grep -q 'usage:' usage
bash "$script" other.gguf > legacy
grep -q '^text sweep$' target/perf/20261215T000000Z-abc1234.txt

shopt -s nullglob dotglob
for pass in 1 2; do
  bash "$script" --standard-json 'model with spaces.gguf' other.gguf > summary 2> diagnostics
  grep -q '^notice on stderr$' diagnostics
  results=(target/perf/*.json)
  [[ "${#results[@]}" == "$pass" ]]
  for result in "${results[@]}"; do
    diff -u <(echo '{"models":[{"status":"not run: context","cells":[]}]}') "$result"
  done
done

status=0
FAIL_COMPARE=1 bash "$script" --standard-json 'model with spaces.gguf' other.gguf > summary 2> diagnostics || status=$?
[[ "$status" == 42 ]]
grep -q '^compare failed$' diagnostics
[[ ! -s summary ]]
files=(target/perf/*)
[[ "${#files[@]}" == 3 ]]
echo "perf-sweep archive checks passed"
