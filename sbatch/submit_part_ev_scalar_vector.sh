#!/usr/bin/env bash
set -euo pipefail
evscalarvector_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evscalarvector_repo}/scripts/submit_part_ev_scalar_vector.py" "$@"
