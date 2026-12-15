#!/usr/bin/env bash
set -euo pipefail
evlf_sporc_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "$evlf_sporc_repo/scripts/submit_part_ev_latent_forest_sporc.py" "$@"
