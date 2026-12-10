#!/usr/bin/env bash
set -euo pipefail
evcov_determinism_output=${1:?Missing diagnostic output}
[[ "$evcov_determinism_output" == /* && "$(uname -m)" == x86_64 ]] || exit 2
cd -- "$evcov_determinism_output"
sha256sum --quiet -c diagnostic.sha256
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH PYTHONHOME
evcov_determinism_python="$(python3 -S -B -c 'import json; print(json.load(open("plan.json"))["python"])')"
evcov_determinism_bin="$(dirname -- "$evcov_determinism_python")"
export PATH="$evcov_determinism_bin:$PATH" LD_LIBRARY_PATH="$evcov_determinism_bin/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$evcov_determinism_output/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for evcov_determinism_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$evcov_determinism_name"; done
unset EVDR_STOP_FILE EVMM_STOP_FILE EVREADOUTS_STOP_FILE EVCOV_CONTINUE_STOP_FILE
unset EVIDEAS_STOP_FILE EVSG_STOP_FILE EVRF_STOP_FILE EVMB_STOP_FILE EVTEMPLATE_STOP_FILE
unset EVFRONT_STOP_FILE EVORIGIN_STOP_FILE EVRADIATION_STOP_FILE EVCOVARIANCE_STOP_FILE
export EVREADOUTS_STOP_FILE="$evcov_determinism_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
evcov_determinism_stop() { : > "$EVREADOUTS_STOP_FILE"; }
trap evcov_determinism_stop USR1 TERM
"$evcov_determinism_python" -B "$evcov_determinism_output/source/scripts/diagnose_part_ev_covariance_determinism.py" \
  --output "$evcov_determinism_output" &
evcov_determinism_child=$!
set +e
while true; do
  wait "$evcov_determinism_child"
  evcov_determinism_code=$?
  kill -0 "$evcov_determinism_child" 2>/dev/null || break
done
exit "$evcov_determinism_code"
