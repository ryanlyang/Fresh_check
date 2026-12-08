#!/usr/bin/env bash
set -euo pipefail
evreadouts_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
exec python3 -B "${evreadouts_repo}/scripts/submit_part_ev_readouts_sporc.py" "$@"
