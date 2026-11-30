#!/usr/bin/env bash
set -euo pipefail
evtr_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evtr_repo}/scripts/submit_part_ev_transport.py" "$@"

