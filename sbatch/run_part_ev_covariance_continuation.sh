#!/usr/bin/env bash
set -euo pipefail
evcov_continue_output=${1:?Missing diagnostic output}
[[ "$evcov_continue_output" == /* && "$(uname -m)" == x86_64 ]] || exit 2
cd -- "$evcov_continue_output"
sha256sum --quiet -c diagnostic.sha256
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH PYTHONHOME
evcov_continue_python="$(python3 -S -B -c 'import json; print(json.load(open("plan.json"))["python"])')"
evcov_continue_bin="$(dirname -- "$evcov_continue_python")"
export PATH="$evcov_continue_bin:$PATH" LD_LIBRARY_PATH="$evcov_continue_bin/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$evcov_continue_output/source" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for evcov_continue_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$evcov_continue_name"; done
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
unset EVDR_STOP_FILE EVMM_STOP_FILE EVREADOUTS_STOP_FILE
unset EVIDEAS_STOP_FILE EVSG_STOP_FILE EVRF_STOP_FILE EVMB_STOP_FILE EVTEMPLATE_STOP_FILE
unset EVFRONT_STOP_FILE EVORIGIN_STOP_FILE EVRADIATION_STOP_FILE EVCOVARIANCE_STOP_FILE
export EVCOV_CONTINUE_STOP_FILE="$evcov_continue_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
export EVREADOUTS_STOP_FILE="$EVCOV_CONTINUE_STOP_FILE"
evcov_continue_stop() { : > "$EVCOV_CONTINUE_STOP_FILE"; }
trap evcov_continue_stop USR1 TERM
"$evcov_continue_python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0 \
  "$evcov_continue_output/source/scripts/diagnose_part_ev_covariance_continuation.py" --output "$evcov_continue_output" &
evcov_continue_child=$!
set +e
while true; do
  wait "$evcov_continue_child"
  evcov_continue_code=$?
  kill -0 "$evcov_continue_child" 2>/dev/null || break
done
exit "$evcov_continue_code"
