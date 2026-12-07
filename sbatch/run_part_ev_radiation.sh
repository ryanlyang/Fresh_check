#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evradiation_output="$(realpath -e -- "$1")"
evradiation_phase="$2"
case "${evradiation_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evradiation_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evradiation_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evradiation_fields[1]}" == aarch64 ]] || exit 2
evradiation_python="${evradiation_fields[0]}"
evradiation_bin="$(dirname -- "${evradiation_python}")"
export PATH="${evradiation_bin}:$PATH" LD_LIBRARY_PATH="${evradiation_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evradiation_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evradiation_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evradiation_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evradiation_phase}" in benchmark|train|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVRADIATION_STOP_FILE="${evradiation_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evradiation_stop() { : > "${EVRADIATION_STOP_FILE}"; }
trap evradiation_stop TERM USR1
"${evradiation_python}" -B -u "${evradiation_output}/source/scripts/run_part_ev_radiation.py" \
    --output "${evradiation_output}" --phase "${evradiation_phase}" &
evradiation_child=$!
set +e
while true; do
  wait "${evradiation_child}"
  evradiation_code=$?
  kill -0 "${evradiation_child}" 2>/dev/null || break
done
exit "${evradiation_code}"


