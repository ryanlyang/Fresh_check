#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evscalarvector_output="$(realpath -e -- "$1")"
evscalarvector_phase="$2"
case "${evscalarvector_phase}" in prepare|benchmark|summary|dispatch|train|train_00[0-8]|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evscalarvector_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evscalarvector_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evscalarvector_fields[1]}" == aarch64 ]] || exit 2
evscalarvector_python="${evscalarvector_fields[0]}"
evscalarvector_bin="$(dirname -- "${evscalarvector_python}")"
export PATH="${evscalarvector_bin}:$PATH" LD_LIBRARY_PATH="${evscalarvector_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evscalarvector_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evscalarvector_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evscalarvector_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evscalarvector_phase}" in benchmark|train|train_00[0-8]|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVSCALARVECTOR_STOP_FILE="${evscalarvector_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evscalarvector_stop() { : > "${EVSCALARVECTOR_STOP_FILE}"; }
trap evscalarvector_stop TERM USR1
"${evscalarvector_python}" -B -u "${evscalarvector_output}/source/scripts/run_part_ev_scalar_vector.py" \
    --output "${evscalarvector_output}" --phase "${evscalarvector_phase}" &
evscalarvector_child=$!
set +e
while true; do
  wait "${evscalarvector_child}"
  evscalarvector_code=$?
  kill -0 "${evscalarvector_child}" 2>/dev/null || break
done
exit "${evscalarvector_code}"
