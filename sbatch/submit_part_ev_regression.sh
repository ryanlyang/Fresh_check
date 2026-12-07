#!/usr/bin/env bash
set -euo pipefail
evreg_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evreg_repo}/scripts/submit_part_ev_regression.py" "$@"
