#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 && $# -le 3 && "$1" == /* ]] || exit 2
evch_output="$(realpath -e -- "$1")"
evch_phase="$2"
evch_arm="${3:-}"
[[ -z "${evch_arm}" || "${evch_arm}" == control || "${evch_arm}" == hypothesis ]] || exit 2
case "${evch_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evch_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evch_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"]); print(r["resources"]["gpus"]); print(r["resources"]["threads"])')
[[ "$(uname -m)" == "${evch_fields[1]}" ]] || exit 2
evch_python="${evch_fields[0]}"
evch_bin="$(dirname -- "${evch_python}")"
export PATH="${evch_bin}:$PATH" LD_LIBRARY_PATH="${evch_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evch_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${evch_fields[3]}" MKL_NUM_THREADS="${evch_fields[3]}" OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for evch_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evch_name}"; done
# Preserve Slurm's CUDA_VISIBLE_DEVICES; a marker safely reaches both workers.
export EVCH_STOP_FILE="${evch_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evch_stop() { : > "${EVCH_STOP_FILE}"; }
trap evch_stop USR1 TERM
evch_args=(-B -u "${evch_output}/source/scripts/run_part_ev_class_hypothesis.py" --output "${evch_output}" --phase "${evch_phase}")
evch_worker_args=(--output "${evch_output}" --phase "${evch_phase}")
[[ -z "${evch_arm}" ]] || evch_args+=(--arm "${evch_arm}")
[[ -z "${evch_arm}" ]] || evch_worker_args+=(--arm "${evch_arm}")
[[ "${evch_fields[1]}" == aarch64 && "${evch_fields[2]}" == 1 ]] || exit 2
"${evch_python}" "${evch_args[@]}" &
evch_child=$!
set +e
while true; do
  wait "${evch_child}"
  evch_code=$?
  kill -0 "${evch_child}" 2>/dev/null || break
done
exit "${evch_code}"
