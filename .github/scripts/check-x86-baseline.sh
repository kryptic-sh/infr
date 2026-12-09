#!/usr/bin/env bash
# Verify that an x86_64 binary was built for the baseline x86_64 CPU rather than
# `-C target-cpu=native` (or another global AVX/AVX-512 target).
#
# Runtime-dispatched AVX2/AVX-512 kernels legitimately contribute a small share
# of VEX/EVEX instructions (~3% on release builds), whereas a global
# `target-cpu=native` build on an AVX2/AVX-512 host replaces legacy-SSE moves
# with VEX/EVEX across the whole binary (ratio >> 100%).
#
# Usage: check-x86-baseline.sh <binary> [max_vex_pct]

set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 <binary> [max_vex_pct]" >&2
  exit 2
fi

BINARY=$1
MAX_VEX_PCT=${2:-25}

if [ ! -f "$BINARY" ] || [ ! -r "$BINARY" ]; then
  echo "error: binary not found or not readable: $BINARY" >&2
  exit 2
fi

if ! [[ "$MAX_VEX_PCT" =~ ^[0-9]+$ ]]; then
  echo "error: max_vex_pct must be a non-negative integer, got: $MAX_VEX_PCT" >&2
  exit 2
fi

resolve_objdump() {
  local sysroot host dir
  if command -v rustc >/dev/null 2>&1; then
    sysroot=$(rustc --print sysroot | tr -d '\r')
    host=$(rustc -vV | tr -d '\r' | awk '/^host:/ { print $2; exit }')
    if [ -n "$sysroot" ] && [ -n "$host" ]; then
      dir="$sysroot/lib/rustlib/$host/bin"
      if [ -x "$dir/llvm-objdump" ]; then
        printf '%s\n' "$dir/llvm-objdump"
        return 0
      fi
      if [ -x "$dir/llvm-objdump.exe" ]; then
        printf '%s\n' "$dir/llvm-objdump.exe"
        return 0
      fi
    fi
  fi
  if command -v llvm-objdump >/dev/null 2>&1; then
    command -v llvm-objdump
    return 0
  fi
  return 1
}

if ! OBJDUMP=$(resolve_objdump); then
  echo "error: llvm-objdump not found; install rustup's llvm-tools component (rustup component add llvm-tools)" >&2
  exit 1
fi

# Stream disassembly line by line without buffering the output in memory.
# Match exact instruction mnemonics only (indented lines; never symbols or comments).
if ! counts=$("$OBJDUMP" -d --no-show-raw-insn --no-leading-addr "$BINARY" | awk '
BEGIN {
  legacy_ops["movaps"] = 1
  legacy_ops["movups"] = 1
  legacy_ops["movss"]  = 1
  legacy_ops["movsd"]  = 1
  legacy_ops["movdqa"] = 1
  legacy_ops["movdqu"] = 1

  vex_ops["vmovaps"]   = 1
  vex_ops["vmovups"]   = 1
  vex_ops["vmovss"]    = 1
  vex_ops["vmovsd"]    = 1
  vex_ops["vmovdqa"]   = 1
  vex_ops["vmovdqu"]   = 1
  vex_ops["vmovdqa32"] = 1
  vex_ops["vmovdqa64"] = 1
  vex_ops["vmovdqu8"]  = 1
  vex_ops["vmovdqu16"] = 1
  vex_ops["vmovdqu32"] = 1
  vex_ops["vmovdqu64"] = 1

  legacy = 0
  vex = 0
}
{
  sub(/\r$/, "")
  if ($0 ~ /^[ \t]+/) {
    m = tolower($1)
    if (m in legacy_ops) {
      legacy++
    } else if (m in vex_ops) {
      vex++
    }
  }
}
END {
  print legacy, vex
}
'); then
  echo "error: failed to disassemble $BINARY with $OBJDUMP" >&2
  exit 1
fi

read -r legacy vex <<< "$counts"
if ! [[ "$legacy" =~ ^[0-9]+$ && "$vex" =~ ^[0-9]+$ ]]; then
  echo "error: unexpected mnemonic count output: $counts" >&2
  exit 1
fi

if [ "$legacy" -eq 0 ]; then
  echo "check-x86-baseline: $BINARY: legacy=0 vex=$vex ratio=n/a (max=${MAX_VEX_PCT}%)"
  echo "error: no legacy-SSE move instructions found in $BINARY (vex=$vex); disassembly may have failed or legacy SSE was completely replaced by VEX/EVEX" >&2
  exit 1
fi

ratio=$(awk -v l="$legacy" -v v="$vex" 'BEGIN { printf "%.2f%%", (v * 100.0) / l }')
echo "check-x86-baseline: $BINARY: legacy=$legacy vex=$vex ratio=$ratio (max=${MAX_VEX_PCT}%)"

if (( 10#$vex * 100 > 10#$legacy * 10#$MAX_VEX_PCT )); then
  echo "error: VEX/EVEX-to-legacy-SSE ratio $ratio exceeds ${MAX_VEX_PCT}% limit (legacy=$legacy vex=$vex) in $BINARY; binary may have been built with -C target-cpu=native" >&2
  exit 1
fi
