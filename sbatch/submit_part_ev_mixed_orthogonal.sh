#!/usr/bin/env bash
set -euo pipefail
evmixedorthogonal_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evmixedorthogonal_repo}/scripts/submit_part_ev_mixed_orthogonal.py" "$@"
