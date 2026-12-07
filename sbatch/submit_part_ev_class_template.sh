#!/usr/bin/env bash
set -euo pipefail
evtemplate_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evtemplate_repo}/scripts/submit_part_ev_class_template.py" "$@"
