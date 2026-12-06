#!/usr/bin/env bash
set -euo pipefail
evmmiso_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evmmiso_repo}/scripts/submit_part_ev_modes_isolation.py" "$@"
