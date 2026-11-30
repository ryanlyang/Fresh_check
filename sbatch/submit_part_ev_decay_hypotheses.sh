#!/usr/bin/env bash
set -euo pipefail
evdh_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evdh_repo}/scripts/submit_part_ev_decay_hypotheses.py" "$@"


