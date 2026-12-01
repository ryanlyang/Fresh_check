#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 && $# -le 3 && "$1" == /* ]] || exit 2
evmm_output="$(realpath -e -- "$1")"
evmm_phase="$2"
evmm_arm="${3:-}"
[[ -z "${evmm_arm}" || "${evmm_arm}" == control || "${evmm_arm}" == modes ]] || exit 2
case "${evmm_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evmm_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evmm_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"]); print(r["resources"]["gpus"]); print(r["resources"]["threads"])')
[[ "$(uname -m)" == "${evmm_fields[1]}" ]] || exit 2
evmm_python="${evmm_fields[0]}"
evmm_bin="$(dirname -- "${evmm_python}")"
export PATH="${evmm_bin}:$PATH" LD_LIBRARY_PATH="${evmm_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evmm_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${evmm_fields[3]}" MKL_NUM_THREADS="${evmm_fields[3]}" OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
for evmm_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evmm_name}"; done
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# Preserve Slurm's CUDA_VISIBLE_DEVICES; a marker safely reaches both workers.
export EVMM_STOP_FILE="${evmm_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evmm_stop() { : > "${EVMM_STOP_FILE}"; }
trap evmm_stop USR1 TERM
evmm_args=(-B -u "${evmm_output}/source/scripts/run_part_ev_modes.py" --output "${evmm_output}" --phase "${evmm_phase}")
evmm_worker_args=(--output "${evmm_output}" --phase "${evmm_phase}")
[[ -z "${evmm_arm}" ]] || evmm_args+=(--arm "${evmm_arm}")
[[ -z "${evmm_arm}" ]] || evmm_worker_args+=(--arm "${evmm_arm}")
if [[ "${evmm_fields[2]}" == 2 && ( "${evmm_phase}" == benchmark || "${evmm_phase}" == train ) ]]; then
  "${evmm_python}" -B -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 \
    "${evmm_output}/source/scripts/run_part_ev_modes.py" "${evmm_worker_args[@]}" &
else
  "${evmm_python}" "${evmm_args[@]}" &
fi
evmm_child=$!
set +e
while true; do
  wait "${evmm_child}"
  evmm_code=$?
  kill -0 "${evmm_child}" 2>/dev/null || break
done
exit "${evmm_code}"
