#!/usr/bin/env bash
set -euo pipefail
evradiation_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evradiation_repo}/scripts/submit_part_ev_radiation.py" "$@"


