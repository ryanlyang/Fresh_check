#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evorigin_output="$(realpath -e -- "$1")"
evorigin_phase="$2"
case "${evorigin_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evorigin_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evorigin_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evorigin_fields[1]}" == aarch64 ]] || exit 2
evorigin_python="${evorigin_fields[0]}"
evorigin_bin="$(dirname -- "${evorigin_python}")"
export PATH="${evorigin_bin}:$PATH" LD_LIBRARY_PATH="${evorigin_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evorigin_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evorigin_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evorigin_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evorigin_phase}" in benchmark|train|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVORIGIN_STOP_FILE="${evorigin_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evorigin_stop() { : > "${EVORIGIN_STOP_FILE}"; }
trap evorigin_stop TERM USR1
"${evorigin_python}" -B -u "${evorigin_output}/source/scripts/run_part_ev_origin_tracking.py" \
    --output "${evorigin_output}" --phase "${evorigin_phase}" &
evorigin_child=$!
set +e
while true; do
  wait "${evorigin_child}"
  evorigin_code=$?
  kill -0 "${evorigin_child}" 2>/dev/null || break
done
exit "${evorigin_code}"

