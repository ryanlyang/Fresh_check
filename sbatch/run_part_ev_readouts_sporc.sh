#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evreadouts_output="$(realpath -e -- "$1")"
evreadouts_phase="$2"
case "${evreadouts_phase}" in prepare|benchmark|summary|dispatch|train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evreadouts_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evreadouts_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"]); print(r["resources"]["gpus"]); print(r["resources"]["threads"])')
[[ ${#evreadouts_fields[@]} == 4 && "$(uname -m)" == "${evreadouts_fields[1]}" ]] || exit 2
evreadouts_python="${evreadouts_fields[0]}"
evreadouts_bin="$(dirname -- "${evreadouts_python}")"
export PATH="${evreadouts_bin}:$PATH" LD_LIBRARY_PATH="${evreadouts_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evreadouts_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${evreadouts_fields[3]}" MKL_NUM_THREADS="${evreadouts_fields[3]}" OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE CUBLAS_WORKSPACE_CONFIG
unset PYTHONHOME PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
unset EVIDEAS_STOP_FILE EVSG_STOP_FILE EVRF_STOP_FILE EVMB_STOP_FILE EVTEMPLATE_STOP_FILE
unset EVFRONT_STOP_FILE EVORIGIN_STOP_FILE EVRADIATION_STOP_FILE EVCOVARIANCE_STOP_FILE
for evreadouts_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evreadouts_name}"; done
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# Keep Slurm's CUDA_VISIBLE_DEVICES. The early batch-only warning requests a
# coordinated checkpoint; torchrun itself must NOT receive TERM at that point.
export EVREADOUTS_STOP_FILE="${evreadouts_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evreadouts_stop() { touch -- "${EVREADOUTS_STOP_FILE}"; }
trap evreadouts_stop USR1 TERM
evreadouts_args=(--output "${evreadouts_output}" --phase "${evreadouts_phase}")
if [[ "${evreadouts_fields[2]}" == 2 && ( "${evreadouts_phase}" == benchmark || "${evreadouts_phase}" == train ) ]]; then
  "${evreadouts_python}" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 --max_restarts=0 \
    "${evreadouts_output}/source/scripts/run_part_ev_readouts_sporc.py" "${evreadouts_args[@]}" &
else
  "${evreadouts_python}" -B -u "${evreadouts_output}/source/scripts/run_part_ev_readouts_sporc.py" "${evreadouts_args[@]}" &
fi
evreadouts_child=$!
set +e
while true; do
  wait "${evreadouts_child}"
  evreadouts_code=$?
  kill -0 "${evreadouts_child}" 2>/dev/null || break
done
exit "${evreadouts_code}"
