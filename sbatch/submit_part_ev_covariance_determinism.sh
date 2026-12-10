#!/usr/bin/env bash
set -euo pipefail
evcov_determinism_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
exec python3 -B "$evcov_determinism_repo/scripts/submit_part_ev_covariance_determinism.py" "$@"
