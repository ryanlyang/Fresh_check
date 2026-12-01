#!/usr/bin/env bash
set -euo pipefail
evdri_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "$evdri_repo/scripts/submit_part_ev_depth_identity.py" "$@"
