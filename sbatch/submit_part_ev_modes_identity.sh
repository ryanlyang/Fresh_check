#!/usr/bin/env bash
set -euo pipefail
evmmi_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evmmi_repo}/scripts/submit_part_ev_modes_identity.py" "$@"
