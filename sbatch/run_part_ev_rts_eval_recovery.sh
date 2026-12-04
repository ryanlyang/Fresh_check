#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* && "$(uname -m)" == aarch64 ]] || exit 2
evrts_retry_output="$(realpath -e -- "$1")"
case "$2" in evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evrts_retry_output}"
sha256sum --quiet -c snapshot.sha256
evrts_retry_python="$(python3 -B -c 'import json; print(json.load(open("launch.json"))["python"])')"
exec "${evrts_retry_python}" -B "${evrts_retry_output}/source/scripts/run_part_ev_rts_eval_recovery.py" \
  --phase "$2" --output "${evrts_retry_output}"
