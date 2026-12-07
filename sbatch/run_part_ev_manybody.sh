#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evmb_output="$(realpath -e -- "$1")"
evmb_phase="$2"
case "${evmb_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evmb_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evmb_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evmb_fields[1]}" == aarch64 ]] || exit 2
evmb_python="${evmb_fields[0]}"
evmb_bin="$(dirname -- "${evmb_python}")"
export PATH="${evmb_bin}:$PATH" LD_LIBRARY_PATH="${evmb_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evmb_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evmb_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evmb_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evmb_phase}" in benchmark|train|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVMB_STOP_FILE="${evmb_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evmb_stop() { : > "${EVMB_STOP_FILE}"; }
trap evmb_stop TERM USR1
"${evmb_python}" -B -u "${evmb_output}/source/scripts/run_part_ev_manybody.py" \
    --output "${evmb_output}" --phase "${evmb_phase}" &
evmb_child=$!
set +e
while true; do
  wait "${evmb_child}"
  evmb_code=$?
  kill -0 "${evmb_child}" 2>/dev/null || break
done
exit "${evmb_code}"
