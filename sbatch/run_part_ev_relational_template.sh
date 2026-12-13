#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evreltemplate_output="$(realpath -e -- "$1")"
evreltemplate_phase="$2"
case "${evreltemplate_phase}" in prepare|benchmark|summary|dispatch|train|train_00[0-8]|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evreltemplate_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evreltemplate_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evreltemplate_fields[1]}" == aarch64 ]] || exit 2
evreltemplate_python="${evreltemplate_fields[0]}"
evreltemplate_bin="$(dirname -- "${evreltemplate_python}")"
export PATH="${evreltemplate_bin}:$PATH" LD_LIBRARY_PATH="${evreltemplate_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evreltemplate_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evreltemplate_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evreltemplate_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evreltemplate_phase}" in benchmark|train|train_00[0-8]|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVRELATIONALTEMPLATE_STOP_FILE="${evreltemplate_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evreltemplate_stop() { : > "${EVRELATIONALTEMPLATE_STOP_FILE}"; }
trap evreltemplate_stop TERM USR1
"${evreltemplate_python}" -B -u "${evreltemplate_output}/source/scripts/run_part_ev_relational_template.py" \
    --output "${evreltemplate_output}" --phase "${evreltemplate_phase}" &
evreltemplate_child=$!
set +e
while true; do
  wait "${evreltemplate_child}"
  evreltemplate_code=$?
  kill -0 "${evreltemplate_child}" 2>/dev/null || break
done
exit "${evreltemplate_code}"
