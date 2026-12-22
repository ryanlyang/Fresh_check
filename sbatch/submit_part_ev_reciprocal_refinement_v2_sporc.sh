#!/usr/bin/env bash
set -euo pipefail
evsv_sporc_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "$evsv_sporc_repo/scripts/submit_part_ev_reciprocal_refinement_v2_sporc.py" "$@"
