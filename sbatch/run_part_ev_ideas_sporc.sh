#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 && $# -le 3 && "$1" == /* ]] || exit 2
evideas_output="$(realpath -e -- "$1")"
evideas_phase="$2"
evideas_arm="${3:-}"
[[ -z "${evideas_arm}" || "${evideas_arm}" == candidate ]] || exit 2
case "${evideas_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evideas_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evideas_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"]); print(r["resources"]["gpus"]); print(r["resources"]["threads"])')
[[ "$(uname -m)" == "${evideas_fields[1]}" ]] || exit 2
evideas_python="${evideas_fields[0]}"
evideas_bin="$(dirname -- "${evideas_python}")"
export PATH="${evideas_bin}:$PATH" LD_LIBRARY_PATH="${evideas_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evideas_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${evideas_fields[3]}" MKL_NUM_THREADS="${evideas_fields[3]}" OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
for evideas_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evideas_name}"; done
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# Preserve Slurm's CUDA_VISIBLE_DEVICES; a marker safely reaches both workers.
export EVIDEAS_STOP_FILE="${evideas_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evideas_stop() { : > "${EVIDEAS_STOP_FILE}"; }
trap evideas_stop USR1 TERM
evideas_args=(-B -u "${evideas_output}/source/scripts/run_part_ev_ideas_sporc.py" --output "${evideas_output}" --phase "${evideas_phase}")
evideas_worker_args=(--output "${evideas_output}" --phase "${evideas_phase}")
[[ -z "${evideas_arm}" ]] || evideas_args+=(--arm "${evideas_arm}")
[[ -z "${evideas_arm}" ]] || evideas_worker_args+=(--arm "${evideas_arm}")
if [[ "${evideas_fields[2]}" == 2 && ( "${evideas_phase}" == benchmark || "${evideas_phase}" == train ) ]]; then
  "${evideas_python}" -B -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 \
    "${evideas_output}/source/scripts/run_part_ev_ideas_sporc.py" "${evideas_worker_args[@]}" &
else
  "${evideas_python}" "${evideas_args[@]}" &
fi
evideas_child=$!
set +e
while true; do
  wait "${evideas_child}"
  evideas_code=$?
  kill -0 "${evideas_child}" 2>/dev/null || break
done
exit "${evideas_code}"


