#!/usr/bin/env bash
set -euo pipefail
evmm_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evmm_repo}/scripts/submit_part_ev_modes.py" "$@"
