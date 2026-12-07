#!/usr/bin/env bash
set -euo pipefail
evmb_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evmb_repo}/scripts/submit_part_ev_manybody.py" "$@"
