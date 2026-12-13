#!/usr/bin/env bash
set -euo pipefail
evreltemplate_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evreltemplate_repo}/scripts/submit_part_ev_relational_template.py" "$@"
