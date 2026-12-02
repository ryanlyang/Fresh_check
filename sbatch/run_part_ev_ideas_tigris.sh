#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 && $# -le 3 && "$1" == /* ]] || exit 2
evideasgh_output="$(realpath -e -- "$1")"
evideasgh_phase="$2"
evideasgh_arm="${3:-}"
[[ -z "${evideasgh_arm}" || "${evideasgh_arm}" == candidate ]] || exit 2
case "${evideasgh_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evideasgh_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evideasgh_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"]); print(r["resources"]["gpus"]); print(r["resources"]["threads"])')
[[ "$(uname -m)" == "${evideasgh_fields[1]}" ]] || exit 2
evideasgh_python="${evideasgh_fields[0]}"
evideasgh_bin="$(dirname -- "${evideasgh_python}")"
export PATH="${evideasgh_bin}:$PATH" LD_LIBRARY_PATH="${evideasgh_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evideasgh_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${evideasgh_fields[3]}" MKL_NUM_THREADS="${evideasgh_fields[3]}" OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
for evideasgh_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evideasgh_name}"; done
# Preserve Slurm's CUDA_VISIBLE_DEVICES; the marker reaches the single worker.
export EVIDEAS_GH_STOP_FILE="${evideasgh_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evideasgh_stop() { : > "${EVIDEAS_GH_STOP_FILE}"; }
trap evideasgh_stop USR1 TERM
evideasgh_args=(-B -u "${evideasgh_output}/source/scripts/run_part_ev_ideas_tigris.py" --output "${evideasgh_output}" --phase "${evideasgh_phase}")
[[ -z "${evideasgh_arm}" ]] || evideasgh_args+=(--arm "${evideasgh_arm}")
[[ "${evideasgh_fields[2]}" == 1 ]] || exit 2
"${evideasgh_python}" "${evideasgh_args[@]}" &
evideasgh_child=$!
set +e
while true; do
  wait "${evideasgh_child}"
  evideasgh_code=$?
  kill -0 "${evideasgh_child}" 2>/dev/null || break
done
exit "${evideasgh_code}"
