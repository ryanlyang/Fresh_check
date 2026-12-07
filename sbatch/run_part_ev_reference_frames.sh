#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evrf_output="$(realpath -e -- "$1")"
evrf_phase="$2"
case "${evrf_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evrf_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evrf_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evrf_fields[1]}" == aarch64 ]] || exit 2
evrf_python="${evrf_fields[0]}"
evrf_bin="$(dirname -- "${evrf_python}")"
export PATH="${evrf_bin}:$PATH" LD_LIBRARY_PATH="${evrf_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evrf_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evrf_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evrf_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evrf_phase}" in benchmark|train|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVRF_STOP_FILE="${evrf_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evrf_stop() { : > "${EVRF_STOP_FILE}"; }
trap evrf_stop TERM USR1
"${evrf_python}" -B -u "${evrf_output}/source/scripts/run_part_ev_reference_frames.py" \
    --output "${evrf_output}" --phase "${evrf_phase}" &
evrf_child=$!
set +e
while true; do
  wait "${evrf_child}"
  evrf_code=$?
  kill -0 "${evrf_child}" 2>/dev/null || break
done
exit "${evrf_code}"
