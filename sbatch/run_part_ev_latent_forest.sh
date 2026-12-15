#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evlatentforest_output="$(realpath -e -- "$1")"
evlatentforest_phase="$2"
case "${evlatentforest_phase}" in prepare|benchmark|summary|dispatch|train|train_00[0-8]|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evlatentforest_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evlatentforest_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evlatentforest_fields[1]}" == aarch64 ]] || exit 2
evlatentforest_python="${evlatentforest_fields[0]}"
evlatentforest_bin="$(dirname -- "${evlatentforest_python}")"
export PATH="${evlatentforest_bin}:$PATH" LD_LIBRARY_PATH="${evlatentforest_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evlatentforest_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evlatentforest_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evlatentforest_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evlatentforest_phase}" in benchmark|train|train_00[0-8]|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVLATENTFOREST_STOP_FILE="${evlatentforest_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evlatentforest_stop() { : > "${EVLATENTFOREST_STOP_FILE}"; }
trap evlatentforest_stop TERM USR1
"${evlatentforest_python}" -B -u "${evlatentforest_output}/source/scripts/run_part_ev_latent_forest.py" \
    --output "${evlatentforest_output}" --phase "${evlatentforest_phase}" &
evlatentforest_child=$!
set +e
while true; do
  wait "${evlatentforest_child}"
  evlatentforest_code=$?
  kill -0 "${evlatentforest_child}" 2>/dev/null || break
done
exit "${evlatentforest_code}"
