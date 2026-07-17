#!/usr/bin/env bash
set -euo pipefail
log="${1:?usage: extract_summary.sh LOG [OUT]}"
out="${2:-/dev/stdout}"
grep -E '^source_tokens=|^\[PATH |^kv_unified=|^positions |^seq_copy |^seq_remove |^source_node_|^repeated_remove|^state_export|^query_start_pos=|^top[12] |^top1_top2_margin=|^first_generated_token=|^generated_token_ids=|^\[COMPARE |^generated_tokens_match=|^diagnosis=|^S1_|^\[error\]' "${log}" > "${out}"
