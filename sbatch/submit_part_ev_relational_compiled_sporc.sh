#!/usr/bin/env bash
set -euo pipefail
evrc_sporc_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "$evrc_sporc_repo/scripts/submit_part_ev_relational_compiled_sporc.py" "$@"
