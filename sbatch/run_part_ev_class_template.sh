#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evtemplate_output="$(realpath -e -- "$1")"
evtemplate_phase="$2"
case "${evtemplate_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evtemplate_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evtemplate_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evtemplate_fields[1]}" == aarch64 ]] || exit 2
evtemplate_python="${evtemplate_fields[0]}"
evtemplate_bin="$(dirname -- "${evtemplate_python}")"
export PATH="${evtemplate_bin}:$PATH" LD_LIBRARY_PATH="${evtemplate_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evtemplate_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evtemplate_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evtemplate_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evtemplate_phase}" in benchmark|train|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVTEMPLATE_STOP_FILE="${evtemplate_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evtemplate_stop() { : > "${EVTEMPLATE_STOP_FILE}"; }
trap evtemplate_stop TERM USR1
"${evtemplate_python}" -B -u "${evtemplate_output}/source/scripts/run_part_ev_class_template.py" \
    --output "${evtemplate_output}" --phase "${evtemplate_phase}" &
evtemplate_child=$!
set +e
while true; do
  wait "${evtemplate_child}"
  evtemplate_code=$?
  kill -0 "${evtemplate_child}" 2>/dev/null || break
done
exit "${evtemplate_code}"
