#!/usr/bin/env bash
set -euo pipefail
recip_fp32_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "$recip_fp32_repo/scripts/submit_part_ev_reciprocal_v2_fp32_sporc.py" "$@"
