#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evparticlefield_output="$(realpath -e -- "$1")"
evparticlefield_phase="$2"
case "${evparticlefield_phase}" in prepare|benchmark|summary|dispatch|train|train_00[0-8]|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evparticlefield_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evparticlefield_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evparticlefield_fields[1]}" == aarch64 ]] || exit 2
evparticlefield_python="${evparticlefield_fields[0]}"
evparticlefield_bin="$(dirname -- "${evparticlefield_python}")"
export PATH="${evparticlefield_bin}:$PATH" LD_LIBRARY_PATH="${evparticlefield_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evparticlefield_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evparticlefield_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evparticlefield_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evparticlefield_phase}" in benchmark|train|train_00[0-8]|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVPARTICLEFIELDSC_STOP_FILE="${evparticlefield_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evparticlefield_stop() { : > "${EVPARTICLEFIELDSC_STOP_FILE}"; }
trap evparticlefield_stop TERM USR1
"${evparticlefield_python}" -B -u "${evparticlefield_output}/source/scripts/run_part_ev_particle_field_stem_classifier.py" \
    --output "${evparticlefield_output}" --phase "${evparticlefield_phase}" &
evparticlefield_child=$!
set +e
while true; do
  wait "${evparticlefield_child}"
  evparticlefield_code=$?
  kill -0 "${evparticlefield_child}" 2>/dev/null || break
done
exit "${evparticlefield_code}"
