#!/usr/bin/env bash
set -euo pipefail
evideas_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
exec python3 -B "${evideas_repo}/scripts/submit_part_ev_ideas_sporc.py" "$@"
