#!/usr/bin/env bash
set -euo pipefail
evorigin_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evorigin_repo}/scripts/submit_part_ev_origin_tracking.py" "$@"

