#!/usr/bin/env bash
set -euo pipefail
evparticlefield_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -B "${evparticlefield_repo}/scripts/submit_part_ev_particle_field_stem_classifier.py" "$@"
