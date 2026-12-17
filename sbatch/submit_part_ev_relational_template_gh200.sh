#!/usr/bin/env bash
set -euo pipefail
evrelgh_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "$evrelgh_repo/scripts/submit_part_ev_relational_template_gh200.py" "$@"
