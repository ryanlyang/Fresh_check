#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 && $# -le 3 && "$1" == /* ]] || exit 2
evdr_output="$(realpath -e -- "$1")"
evdr_phase="$2"
evdr_arm="${3:-}"
[[ -z "${evdr_arm}" || "${evdr_arm}" == control || "${evdr_arm}" == routing ]] || exit 2
case "${evdr_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evdr_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evdr_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"]); print(r["resources"]["gpus"]); print(r["resources"]["threads"])')
[[ "$(uname -m)" == "${evdr_fields[1]}" ]] || exit 2
evdr_python="${evdr_fields[0]}"
evdr_bin="$(dirname -- "${evdr_python}")"
export PATH="${evdr_bin}:$PATH" LD_LIBRARY_PATH="${evdr_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evdr_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${evdr_fields[3]}" MKL_NUM_THREADS="${evdr_fields[3]}" OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
for evdr_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evdr_name}"; done
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# Preserve Slurm's CUDA_VISIBLE_DEVICES; a marker safely reaches both workers.
export EVDR_STOP_FILE="${evdr_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evdr_stop() { : > "${EVDR_STOP_FILE}"; }
trap evdr_stop USR1 TERM
evdr_args=(-B -u "${evdr_output}/source/scripts/run_part_ev_depth_routing.py" --output "${evdr_output}" --phase "${evdr_phase}")
evdr_worker_args=(--output "${evdr_output}" --phase "${evdr_phase}")
[[ -z "${evdr_arm}" ]] || evdr_args+=(--arm "${evdr_arm}")
[[ -z "${evdr_arm}" ]] || evdr_worker_args+=(--arm "${evdr_arm}")
if [[ "${evdr_fields[2]}" == 2 && ( "${evdr_phase}" == benchmark || "${evdr_phase}" == train ) ]]; then
  "${evdr_python}" -B -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 \
    "${evdr_output}/source/scripts/run_part_ev_depth_routing.py" "${evdr_worker_args[@]}" &
else
  "${evdr_python}" "${evdr_args[@]}" &
fi
evdr_child=$!
set +e
while true; do
  wait "${evdr_child}"
  evdr_code=$?
  kill -0 "${evdr_child}" 2>/dev/null || break
done
exit "${evdr_code}"
