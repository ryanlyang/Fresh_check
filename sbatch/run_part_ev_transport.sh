#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 && $# -le 3 && "$1" == /* ]] || exit 2
evtr_output="$(realpath -e -- "$1")"
evtr_phase="$2"
evtr_arm="${3:-}"
[[ -z "${evtr_arm}" || "${evtr_arm}" == control || "${evtr_arm}" == transport ]] || exit 2
case "${evtr_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evtr_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evtr_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"]); print(r["resources"]["gpus"]); print(r["resources"]["threads"])')
[[ "$(uname -m)" == "${evtr_fields[1]}" ]] || exit 2
evtr_python="${evtr_fields[0]}"
evtr_bin="$(dirname -- "${evtr_python}")"
export PATH="${evtr_bin}:$PATH" LD_LIBRARY_PATH="${evtr_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evtr_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${evtr_fields[3]}" MKL_NUM_THREADS="${evtr_fields[3]}" OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for evtr_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evtr_name}"; done
# Preserve Slurm's CUDA_VISIBLE_DEVICES; a marker safely reaches both workers.
export EVTR_STOP_FILE="${evtr_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evtr_stop() { : > "${EVTR_STOP_FILE}"; }
trap evtr_stop USR1 TERM
evtr_args=(-B -u "${evtr_output}/source/scripts/run_part_ev_transport.py" --output "${evtr_output}" --phase "${evtr_phase}")
evtr_worker_args=(--output "${evtr_output}" --phase "${evtr_phase}")
[[ -z "${evtr_arm}" ]] || evtr_args+=(--arm "${evtr_arm}")
[[ -z "${evtr_arm}" ]] || evtr_worker_args+=(--arm "${evtr_arm}")
[[ "${evtr_fields[1]}" == aarch64 && "${evtr_fields[2]}" == 1 ]] || exit 2
"${evtr_python}" "${evtr_args[@]}" &
evtr_child=$!
set +e
while true; do
  wait "${evtr_child}"
  evtr_code=$?
  kill -0 "${evtr_child}" 2>/dev/null || break
done
exit "${evtr_code}"

