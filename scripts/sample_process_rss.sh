#!/usr/bin/env bash
set -euo pipefail

PID=""
OUTPUT=""
INTERVAL=2
while [[ $# -gt 0 ]]; do
    case "$1" in
        --pid) PID="$2"; shift 2 ;;
        --output) OUTPUT="$2"; shift 2 ;;
        --interval) INTERVAL="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 64 ;;
    esac
done

[[ "$PID" =~ ^[0-9]+$ && -n "$OUTPUT" ]] || {
    echo "--pid and --output are required" >&2
    exit 64
}

mkdir -p "$(dirname "$OUTPUT")"
printf 'timestamp_epoch,elapsed_seconds,pid,vmrss_kib,vmsize_kib\n' > "$OUTPUT"
START="$(date +%s.%N)"
while kill -0 "$PID" 2>/dev/null; do
    NOW="$(date +%s.%N)"
    STATUS="/proc/$PID/status"
    if [[ -r "$STATUS" ]]; then
        RSS="$(awk '$1=="VmRSS:" {print $2}' "$STATUS")"
        VSIZE="$(awk '$1=="VmSize:" {print $2}' "$STATUS")"
        if [[ "$RSS" =~ ^[0-9]+$ && "$VSIZE" =~ ^[0-9]+$ ]]; then
            ELAPSED="$(awk -v now="$NOW" -v start="$START" 'BEGIN {printf "%.6f", now-start}')"
            printf '%s,%s,%s,%s,%s\n' "$NOW" "$ELAPSED" "$PID" "$RSS" "$VSIZE" >> "$OUTPUT"
        fi
    fi
    sleep "$INTERVAL"
done
