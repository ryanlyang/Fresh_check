#!/usr/bin/env bash
set -euo pipefail
evrf_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evrf_repo}/scripts/submit_part_ev_reference_frames.py" "$@"
