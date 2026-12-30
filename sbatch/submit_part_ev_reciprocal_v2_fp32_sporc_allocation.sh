#!/usr/bin/env bash
set -euo pipefail
allocation_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
exec /home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  "$allocation_repo/scripts/submit_part_ev_reciprocal_v2_fp32_sporc_allocation.py" "$@"
