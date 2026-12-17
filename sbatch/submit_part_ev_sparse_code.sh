#!/usr/bin/env bash
set -euo pipefail
evsparsecode_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evsparsecode_repo}/scripts/submit_part_ev_sparse_code.py" "$@"
