#!/usr/bin/env bash
set -euo pipefail
evreciprocalrefinement_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evreciprocalrefinement_repo}/scripts/submit_part_ev_reciprocal_refinement.py" "$@"
