#!/usr/bin/env bash
set -euo pipefail
evdrc_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
exec python3 -B "${evdrc_repo}/scripts/submit_part_ev_routing_candidate.py" "$@"
