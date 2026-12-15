#!/usr/bin/env bash
set -euo pipefail
evlatentforest_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evlatentforest_repo}/scripts/submit_part_ev_latent_forest.py" "$@"
