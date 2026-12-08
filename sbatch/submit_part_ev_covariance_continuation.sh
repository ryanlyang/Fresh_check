#!/usr/bin/env bash
set -euo pipefail
evcov_continue_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
exec python3 -B "${evcov_continue_repo}/scripts/submit_part_ev_covariance_continuation.py" "$@"
