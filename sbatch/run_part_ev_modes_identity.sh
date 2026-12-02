#!/usr/bin/env bash
set -euo pipefail
evmmi_output=${1:?Missing diagnostic output}
[[ "$evmmi_output" == /* && "$(uname -m)" == x86_64 ]] || exit 2
cd -- "$evmmi_output"
sha256sum --quiet -c diagnostic.sha256
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH PYTHONHOME
evmmi_python="$(python3 -S -B -c 'import json; print(json.load(open("plan.json"))["python"])')"
evmmi_bin="$(dirname -- "$evmmi_python")"
export PATH="$evmmi_bin:$PATH" LD_LIBRARY_PATH="$evmmi_bin/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$evmmi_output/source" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for evmmi_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$evmmi_name"; done
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export EVMM_STOP_FILE="$evmmi_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
evmmi_stop() { : > "$EVMM_STOP_FILE"; }
trap evmmi_stop USR1 TERM
"$evmmi_python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0 \
  "$evmmi_output/source/scripts/diagnose_part_ev_modes_identity.py" --output "$evmmi_output" &
evmmi_child=$!
set +e
while true; do
  wait "$evmmi_child"
  evmmi_code=$?
  kill -0 "$evmmi_child" 2>/dev/null || break
done
exit "$evmmi_code"
