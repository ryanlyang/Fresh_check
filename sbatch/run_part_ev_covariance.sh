#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evcovariance_output="$(realpath -e -- "$1")"
evcovariance_phase="$2"
case "${evcovariance_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evcovariance_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evcovariance_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evcovariance_fields[1]}" == aarch64 ]] || exit 2
evcovariance_python="${evcovariance_fields[0]}"
evcovariance_bin="$(dirname -- "${evcovariance_python}")"
export PATH="${evcovariance_bin}:$PATH" LD_LIBRARY_PATH="${evcovariance_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evcovariance_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evcovariance_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evcovariance_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evcovariance_phase}" in benchmark|train|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVCOVARIANCE_STOP_FILE="${evcovariance_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evcovariance_stop() { : > "${EVCOVARIANCE_STOP_FILE}"; }
trap evcovariance_stop TERM USR1
"${evcovariance_python}" -B -u "${evcovariance_output}/source/scripts/run_part_ev_covariance.py" \
    --output "${evcovariance_output}" --phase "${evcovariance_phase}" &
evcovariance_child=$!
set +e
while true; do
  wait "${evcovariance_child}"
  evcovariance_code=$?
  kill -0 "${evcovariance_child}" 2>/dev/null || break
done
exit "${evcovariance_code}"
