#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evdhc_output="$(realpath -e -- "$1")"
evdhc_phase="$2"
case "${evdhc_phase}" in dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evdhc_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evdhc_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["benchmark"])')
[[ "$(uname -m)" == aarch64 ]] || exit 2
evdhc_python="${evdhc_fields[0]}"
evdhc_bin="$(dirname -- "${evdhc_python}")"
export PATH="${evdhc_bin}:$PATH" LD_LIBRARY_PATH="${evdhc_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evdhc_fields[1]}/source:${evdhc_output}/source"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for evdhc_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evdhc_name}"; done
export EVDH_STOP_FILE="${evdhc_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evdhc_stop() { : > "${EVDH_STOP_FILE}"; }
trap evdhc_stop USR1 TERM
evdhc_worker="${evdhc_output}/source/scripts/run_part_ev_decay_candidate.py"
"${evdhc_python}" -B -u "${evdhc_worker}" --phase "${evdhc_phase}" --output "${evdhc_output}" &
evdhc_child=$!
set +e
while true; do
  wait "${evdhc_child}"
  evdhc_code=$?
  kill -0 "${evdhc_child}" 2>/dev/null || break
done
exit "${evdhc_code}"
