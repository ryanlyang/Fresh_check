#!/usr/bin/env bash
set -euo pipefail
evdhc_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
exec python3 -B "${evdhc_repo}/scripts/submit_part_ev_decay_candidate.py" "$@"
