#!/usr/bin/env bash
set -euo pipefail
evcovariance_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evcovariance_repo}/scripts/submit_part_ev_covariance.py" "$@"
