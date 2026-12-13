#!/usr/bin/env bash
set -euo pipefail
evrg_sporc_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "$evrg_sporc_repo/scripts/submit_part_ev_relational_template_sporc.py" "$@"
