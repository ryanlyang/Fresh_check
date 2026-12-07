#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evfront_output="$(realpath -e -- "$1")"
evfront_phase="$2"
case "${evfront_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evfront_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evfront_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"]); print(r["resources"]["gpus"]); print(r["resources"]["threads"])')
[[ ${#evfront_fields[@]} == 4 && "$(uname -m)" == "${evfront_fields[1]}" ]] || exit 2
evfront_python="${evfront_fields[0]}"
evfront_bin="$(dirname -- "${evfront_python}")"
export PATH="${evfront_bin}:$PATH" LD_LIBRARY_PATH="${evfront_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evfront_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${evfront_fields[3]}" MKL_NUM_THREADS="${evfront_fields[3]}" OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE CUBLAS_WORKSPACE_CONFIG
unset PYTHONHOME PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
unset EVIDEAS_STOP_FILE EVSG_STOP_FILE EVRF_STOP_FILE EVMB_STOP_FILE EVTEMPLATE_STOP_FILE
for evfront_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evfront_name}"; done
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# Keep Slurm's CUDA_VISIBLE_DEVICES. The early batch-only warning requests a
# coordinated checkpoint; torchrun itself must NOT receive TERM at that point.
export EVFRONT_STOP_FILE="${evfront_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evfront_stop() { touch -- "${EVFRONT_STOP_FILE}"; }
trap evfront_stop USR1 TERM
evfront_args=(--output "${evfront_output}" --phase "${evfront_phase}")
if [[ "${evfront_fields[2]}" == 2 && ( "${evfront_phase}" == benchmark || "${evfront_phase}" == train ) ]]; then
  "${evfront_python}" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 --max_restarts=0 \
    "${evfront_output}/source/scripts/run_part_ev_frontier_sporc.py" "${evfront_args[@]}" &
else
  "${evfront_python}" -B -u "${evfront_output}/source/scripts/run_part_ev_frontier_sporc.py" "${evfront_args[@]}" &
fi
evfront_child=$!
set +e
while true; do
  wait "${evfront_child}"
  evfront_code=$?
  kill -0 "${evfront_child}" 2>/dev/null || break
done
exit "${evfront_code}"
