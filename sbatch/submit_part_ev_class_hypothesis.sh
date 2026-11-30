#!/usr/bin/env bash
set -euo pipefail
evch_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evch_repo}/scripts/submit_part_ev_class_hypothesis.py" "$@"
