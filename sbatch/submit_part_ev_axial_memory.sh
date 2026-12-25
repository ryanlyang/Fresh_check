#!/usr/bin/env bash
set -euo pipefail
axial_speed_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
exec /home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  "$axial_speed_repo/scripts/submit_part_ev_axial_memory.py" "$@"
