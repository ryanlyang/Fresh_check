#!/usr/bin/env bash
set -euo pipefail
evmeasurementaxial_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evmeasurementaxial_repo}/scripts/submit_part_ev_measurement_axial.py" "$@"
