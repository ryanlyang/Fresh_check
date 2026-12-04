#!/usr/bin/env bash
set -euo pipefail
evrts_retry_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
exec python3 -B "${evrts_retry_repo}/scripts/submit_part_ev_rts_eval_recovery.py" "$@"
