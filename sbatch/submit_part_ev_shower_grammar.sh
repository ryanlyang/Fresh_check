#!/usr/bin/env bash
set -euo pipefail
evsg_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evsg_repo}/scripts/submit_part_ev_shower_grammar.py" "$@"
