#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 && $# -le 3 && "$1" == /* ]] || exit 2
evdh_output="$(realpath -e -- "$1")"
evdh_phase="$2"
evdh_arm="${3:-}"
[[ -z "${evdh_arm}" || "${evdh_arm}" == control || "${evdh_arm}" == decay ]] || exit 2
case "${evdh_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evdh_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evdh_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"]); print(r["resources"]["gpus"]); print(r["resources"]["threads"])')
[[ "$(uname -m)" == "${evdh_fields[1]}" ]] || exit 2
evdh_python="${evdh_fields[0]}"
evdh_bin="$(dirname -- "${evdh_python}")"
export PATH="${evdh_bin}:$PATH" LD_LIBRARY_PATH="${evdh_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evdh_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${evdh_fields[3]}" MKL_NUM_THREADS="${evdh_fields[3]}" OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for evdh_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evdh_name}"; done
# Preserve Slurm's CUDA_VISIBLE_DEVICES; a marker safely reaches both workers.
export EVDH_STOP_FILE="${evdh_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evdh_stop() { : > "${EVDH_STOP_FILE}"; }
trap evdh_stop USR1 TERM
evdh_args=(-B -u "${evdh_output}/source/scripts/run_part_ev_decay_hypotheses.py" --output "${evdh_output}" --phase "${evdh_phase}")
evdh_worker_args=(--output "${evdh_output}" --phase "${evdh_phase}")
[[ -z "${evdh_arm}" ]] || evdh_args+=(--arm "${evdh_arm}")
[[ -z "${evdh_arm}" ]] || evdh_worker_args+=(--arm "${evdh_arm}")
[[ "${evdh_fields[1]}" == aarch64 && "${evdh_fields[2]}" == 1 ]] || exit 2
"${evdh_python}" "${evdh_args[@]}" &
evdh_child=$!
set +e
while true; do
  wait "${evdh_child}"
  evdh_code=$?
  kill -0 "${evdh_child}" 2>/dev/null || break
done
exit "${evdh_code}"


