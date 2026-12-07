#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evsg_output="$(realpath -e -- "$1")"
evsg_phase="$2"
case "${evsg_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evsg_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evsg_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evsg_fields[1]}" == aarch64 ]] || exit 2
evsg_python="${evsg_fields[0]}"
evsg_bin="$(dirname -- "${evsg_python}")"
export PATH="${evsg_bin}:$PATH" LD_LIBRARY_PATH="${evsg_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evsg_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evsg_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evsg_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evsg_phase}" in benchmark|train|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVSG_STOP_FILE="${evsg_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evsg_stop() { : > "${EVSG_STOP_FILE}"; }
trap evsg_stop TERM USR1
"${evsg_python}" -B -u "${evsg_output}/source/scripts/run_part_ev_shower_grammar.py" \
    --output "${evsg_output}" --phase "${evsg_phase}" &
evsg_child=$!
set +e
while true; do
  wait "${evsg_child}"
  evsg_code=$?
  kill -0 "${evsg_child}" 2>/dev/null || break
done
exit "${evsg_code}"
