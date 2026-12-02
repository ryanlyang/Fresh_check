#!/usr/bin/env bash
set -euo pipefail
evideasgh_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
exec python3 -B "${evideasgh_repo}/scripts/submit_part_ev_ideas_tigris.py" "$@"
