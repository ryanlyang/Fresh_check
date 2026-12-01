#!/usr/bin/env bash
set -euo pipefail
evdri_output=${1:?Missing diagnostic output}
[[ "$evdri_output" == /* && "$(uname -m)" == x86_64 ]] || exit 2
cd -- "$evdri_output"
sha256sum --quiet -c diagnostic.sha256
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH PYTHONHOME
evdri_python="$(python3 -S -B -c 'import json; print(json.load(open("plan.json"))["python"])')"
evdri_bin="$(dirname -- "$evdri_python")"
export PATH="$evdri_bin:$PATH" LD_LIBRARY_PATH="$evdri_bin/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$evdri_output/source" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for evdri_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$evdri_name"; done
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export EVDR_STOP_FILE="$evdri_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
evdri_stop() { : > "$EVDR_STOP_FILE"; }
trap evdri_stop USR1 TERM
"$evdri_python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0 \
  "$evdri_output/source/scripts/diagnose_part_ev_depth_identity.py" --output "$evdri_output" &
evdri_child=$!
set +e
while true; do
  wait "$evdri_child"
  evdri_code=$?
  kill -0 "$evdri_child" 2>/dev/null || break
done
exit "$evdri_code"
