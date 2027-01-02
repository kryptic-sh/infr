#!/usr/bin/env bash
# Classify changed files for `.github/workflows/ci.yml`'s `changes` job and
# emit job selection booleans plus `allow-skipped` for `ci-verdict`.

set -euo pipefail

event="${GITHUB_EVENT_NAME:-push}"
ref="${GITHUB_REF:-}"
base_sha=""
files_path=""
github_output=""
summary_path=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --event)
      event="${2:?missing value for --event}"
      shift 2
      ;;
    --ref)
      ref="${2:?missing value for --ref}"
      shift 2
      ;;
    --base)
      base_sha="${2:-}"
      shift 2
      ;;
    --files)
      files_path="${2:?missing value for --files}"
      shift 2
      ;;
    --github-output)
      github_output="${2:-}"
      shift 2
      ;;
    --summary)
      summary_path="${2:-}"
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
Usage: scripts/ci-scope.sh [--event NAME] [--ref REF] [--base SHA]
                           [--files PATH] [--github-output PATH] [--summary PATH]
EOF
      exit 0
      ;;
    *)
      echo "ci-scope.sh: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

# All check job IDs listed in `ci-verdict`'s `needs` (excluding `changes`).
ALL_JOBS=(
  docs-check
  linux
  windows
  windows-gnu
  cpu-goldens
  build
  metal-check
  linux-arm-check
  macos
  windows-smoke
  dist
)

declare -A selected=()
declare -A reason=()
for job in "${ALL_JOBS[@]}"; do
  selected["$job"]="false"
  reason["$job"]=""
done
docs_backlog="false"

changed_files=()
scope_headline=""

if [ "$event" != "pull_request" ]; then
  scope_headline="Non-PR event (\`${event}\` on \`${ref:-unknown}\`): selecting all applicable jobs."
  for job in linux windows windows-gnu cpu-goldens build metal-check macos windows-smoke dist; do
    selected["$job"]="true"
    reason["$job"]="non-PR event (${event})"
  done
  selected["docs-check"]="false"
  reason["docs-check"]="covered by linux on non-PR runs"
  if [[ "$ref" == refs/tags/* ]]; then
    selected["linux-arm-check"]="false"
    reason["linux-arm-check"]="skipped on release tags (dist builds aarch64 Linux)"
  else
    selected["linux-arm-check"]="true"
    reason["linux-arm-check"]="non-PR event (${event})"
  fi
else
  fallback_reason=""
  if [ -n "$files_path" ]; then
    if [ "$files_path" = "-" ]; then
      while IFS= read -r line || [ -n "$line" ]; do
        [ -n "$line" ] && changed_files+=("$line")
      done
    else
      while IFS= read -r line || [ -n "$line" ]; do
        [ -n "$line" ] && changed_files+=("$line")
      done < "$files_path"
    fi
  else
    # GitHub checks out `refs/pull/<n>/merge` with `HEAD^1` as the base commit;
    # fall back to `--base` when running on a non-merge checkout.
    diff_output=""
    if git rev-parse --verify -q HEAD^2 >/dev/null 2>&1; then
      if diff_output=$(git -c core.quotepath=false diff --name-only --no-renames HEAD^1 HEAD); then
        while IFS= read -r line; do
          [ -n "$line" ] && changed_files+=("$line")
        done <<< "$diff_output"
      else
        fallback_reason="git diff against HEAD^1 failed"
      fi
    elif [ -n "$base_sha" ] && git cat-file -e "${base_sha}^{commit}" 2>/dev/null; then
      if diff_output=$(git -c core.quotepath=false diff --name-only --no-renames "$base_sha" HEAD); then
        while IFS= read -r line; do
          [ -n "$line" ] && changed_files+=("$line")
        done <<< "$diff_output"
      else
        fallback_reason="git diff against ${base_sha} failed"
      fi
    else
      fallback_reason="no PR merge parent or base commit available locally"
    fi
  fi

  select_all="false"
  select_all_reason=""
  saw_docs="false"
  saw_code="false"
  saw_vulkan="false"
  saw_metal="false"
  saw_shared="false"
  shared_example=""

  if [ -n "$fallback_reason" ]; then
    select_all="true"
    select_all_reason="$fallback_reason"
  elif [ "${#changed_files[@]}" -eq 0 ]; then
    select_all="true"
    select_all_reason="empty diff; defaulting to all PR jobs"
  else
    for path in "${changed_files[@]}"; do
      case "$path" in
        .github/*|Cargo.lock|Cargo.toml|*/Cargo.toml|rust-toolchain.toml|deny.toml|.cargo/*|.config/*|scripts/*)
          select_all="true"
          if [ -z "$select_all_reason" ]; then
            select_all_reason="global/build/CI file changed (${path})"
          fi
          ;;
        docs/*|README.md|AGENTS.md|CHANGELOG.md)
          saw_docs="true"
          if [[ "$path" == docs/backlog/* ]]; then
            docs_backlog="true"
          fi
          ;;
        crates/*)
          saw_code="true"
          case "$path" in
            crates/infr-vulkan/*)
              saw_vulkan="true"
              ;;
            crates/infr-metal/*)
              saw_metal="true"
              ;;
            *)
              saw_shared="true"
              if [ -z "$shared_example" ]; then
                shared_example="$path"
              fi
              ;;
          esac
          ;;
        *.md)
          # Markdown outside `crates/` (already handled `crates/*` above).
          saw_docs="true"
          ;;
        *)
          select_all="true"
          if [ -z "$select_all_reason" ]; then
            select_all_reason="unscoped root/packaging file changed (${path})"
          fi
          ;;
      esac
    done
  fi

  selected["dist"]="false"
  reason["dist"]="packaging dry run is skipped on pull requests"

  if [ "$select_all" = "true" ] || [ "$saw_shared" = "true" ]; then
    if [ "$select_all" = "true" ]; then
      why="$select_all_reason"
    else
      why="shared/cross-platform crate changed (${shared_example})"
    fi
    scope_headline="Pull request: ${why} -> selecting all PR check jobs."
    for job in linux windows windows-gnu cpu-goldens build metal-check linux-arm-check macos windows-smoke; do
      selected["$job"]="true"
      reason["$job"]="$why"
    done
    selected["docs-check"]="false"
    docs_backlog="false"
    reason["docs-check"]="covered by linux"
  elif [ "$saw_code" = "true" ]; then
    if [ "$saw_vulkan" = "true" ] && [ "$saw_metal" = "true" ]; then
      why="only crates/infr-vulkan/ and crates/infr-metal/ changed"
      scope_headline="Pull request: ${why} -> running Linux, Windows, release build, aarch64 check, and Apple/Metal jobs; skipping CPU real-model jobs."
      for job in linux windows windows-gnu build metal-check linux-arm-check macos; do
        selected["$job"]="true"
        reason["$job"]="$why"
      done
    elif [ "$saw_metal" = "true" ]; then
      why="only crates/infr-metal/ changed"
      scope_headline="Pull request: ${why} -> running Linux, Windows, release build, aarch64 check, and Apple/Metal jobs; skipping CPU real-model jobs."
      for job in linux windows windows-gnu build metal-check linux-arm-check macos; do
        selected["$job"]="true"
        reason["$job"]="$why"
      done
    else
      why="only crates/infr-vulkan/ changed (compiled out on macOS)"
      scope_headline="Pull request: ${why} -> running Linux, Windows, release build, and aarch64 check; skipping macOS/Metal and CPU real-model jobs."
      for job in linux windows windows-gnu build linux-arm-check; do
        selected["$job"]="true"
        reason["$job"]="$why"
      done
      selected["metal-check"]="false"
      reason["metal-check"]="infr-vulkan is compiled out on macOS"
      selected["macos"]="false"
      reason["macos"]="infr-vulkan is compiled out on macOS"
    fi
    selected["docs-check"]="false"
    docs_backlog="false"
    reason["docs-check"]="covered by linux"
    selected["cpu-goldens"]="false"
    reason["cpu-goldens"]="CPU real-model goldens unaffected by backend-only changes"
    selected["windows-smoke"]="false"
    reason["windows-smoke"]="CPU Windows smoke run unaffected by backend-only changes"
  elif [ "$saw_docs" = "true" ]; then
    why="docs-only change"
    scope_headline="Pull request: ${why} -> running lightweight docs-check only."
    selected["docs-check"]="true"
    if [ "$docs_backlog" = "true" ]; then
      reason["docs-check"]="docs-only change touching docs/backlog/ (citations + manifests + known_defects)"
    else
      reason["docs-check"]="docs-only change (citations + manifests)"
    fi
    for job in linux windows windows-gnu cpu-goldens build metal-check linux-arm-check macos windows-smoke; do
      selected["$job"]="false"
      reason["$job"]="docs-only change; covered by docs-check"
    done
  else
    # Unreachable defensive fallback.
    scope_headline="Pull request: fallback -> selecting all PR check jobs."
    for job in linux windows windows-gnu cpu-goldens build metal-check linux-arm-check macos windows-smoke; do
      selected["$job"]="true"
      reason["$job"]="defensive fallback"
    done
    selected["docs-check"]="false"
    docs_backlog="false"
    reason["docs-check"]="covered by linux"
  fi
fi

allow_skipped_list=()
for job in "${ALL_JOBS[@]}"; do
  if [ "${selected[$job]}" != "true" ]; then
    allow_skipped_list+=("$job")
  fi
done
allow_skipped="${allow_skipped_list[*]}"

if [ -n "$github_output" ]; then
  {
    for job in "${ALL_JOBS[@]}"; do
      printf '%s=%s\n' "$job" "${selected[$job]}"
    done
    printf 'docs-backlog=%s\n' "$docs_backlog"
    printf 'allow-skipped=%s\n' "$allow_skipped"
  } >> "$github_output"
fi

summary_text=$(
  {
    printf '## CI Scope Selection\n\n'
    printf '%s\n\n' "$scope_headline"
    printf '| Job | Decision | Reason |\n'
    printf '| --- | --- | --- |\n'
    for job in "${ALL_JOBS[@]}"; do
      if [ "${selected[$job]}" = "true" ]; then
        decision="Selected"
      else
        decision="Skipped"
      fi
      printf '| `%s` | %s | %s |\n' "$job" "$decision" "${reason[$job]}"
    done
    printf '\n- `docs-backlog`: `%s`\n' "$docs_backlog"
    printf -- '- `allow-skipped`: `%s`\n' "${allow_skipped:-none}"
    if [ "$event" = "pull_request" ]; then
      printf '\n### Changed files (%d)\n\n' "${#changed_files[@]}"
      count=0
      for path in "${changed_files[@]}"; do
        if [ "$count" -lt 50 ]; then
          printf -- '- `%s`\n' "$path"
        fi
        count=$((count + 1))
      done
      if [ "$count" -gt 50 ]; then
        printf -- '- ... and %d more\n' "$((count - 50))"
      fi
    fi
  }
)

if [ -n "$summary_path" ]; then
  printf '%s\n' "$summary_text" >> "$summary_path"
fi
printf '%s\n' "$summary_text"
