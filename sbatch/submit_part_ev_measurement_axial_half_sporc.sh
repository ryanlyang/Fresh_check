#!/usr/bin/env bash
set -euo pipefail
axial_half_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "$axial_half_repo/scripts/submit_part_ev_measurement_axial_half_sporc.py" "$@"
