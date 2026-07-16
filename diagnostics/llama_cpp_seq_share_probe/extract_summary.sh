#!/usr/bin/env bash

set -euo pipefail

PROBE_ROOT="$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)"

LOG_FILE="${1:-${PROBE_ROOT}/outputs/seq_share_probe.log}"

if [[ ! -f "${LOG_FILE}" ]]; then
    echo "[error] log file not found: ${LOG_FILE}" >&2
    exit 1
fi

grep -E \
'^\[U[01]_|^\[R0_|^\[R1_|^\[R2A_|^\[R2_|^\[R3_|^\[comparison |^kv_unified|^top1_token_id|^top1_token_piece|^top1_logit|^top2_token_id|^top2_token_piece|^top2_logit|^top1_top2_margin|^first_generated_id|^first_generated_piece|^generated_token_ids|^tokens_match|^lhs_top1_token|^rhs_top1_token|^max_abs_logit_diff|^mean_abs_logit_diff|^max_diff_token|^U0_vs_U1_tokens_match|^R0_vs_R1_tokens_match|^R1_vs_R2A_tokens_match|^R2A_vs_R2_tokens_match|^R2_vs_R3_tokens_match|^all_expected_matches|^diagnosis|^\[error\]|^\[raw probe exit status\]|^\[probe result\]|^\[probe error\]' \
    "${LOG_FILE}"
