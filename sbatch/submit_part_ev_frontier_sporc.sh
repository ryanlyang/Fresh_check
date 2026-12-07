#!/usr/bin/env bash
set -euo pipefail
evfront_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
exec python3 -B "${evfront_repo}/scripts/submit_part_ev_frontier_sporc.py" "$@"
