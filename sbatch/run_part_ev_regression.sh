#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evreg_output="$(realpath -e -- "$1")"
evreg_phase="$2"
case "${evreg_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evreg_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evreg_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evreg_fields[1]}" == aarch64 ]] || exit 2
evreg_python="${evreg_fields[0]}"
evreg_bin="$(dirname -- "${evreg_python}")"
export PATH="${evreg_bin}:$PATH" LD_LIBRARY_PATH="${evreg_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evreg_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evreg_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evreg_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evreg_phase}" in benchmark|train|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVREG_STOP_FILE="${evreg_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evreg_stop() { : > "${EVREG_STOP_FILE}"; }
trap evreg_stop TERM USR1
"${evreg_python}" -B -u "${evreg_output}/source/scripts/run_part_ev_regression.py" \
    --output "${evreg_output}" --phase "${evreg_phase}" &
evreg_child=$!
set +e
while true; do
  wait "${evreg_child}"
  evreg_code=$?
  kill -0 "${evreg_child}" 2>/dev/null || break
done
exit "${evreg_code}"
