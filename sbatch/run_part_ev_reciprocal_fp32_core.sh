#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 && "$1" == /* ]] || exit 2
rr_fp32_output="$(realpath -e -- "$1")"
cd -- "$rr_fp32_output"
rr_fp32_python="$(python3 -B -c 'import json; print(json.load(open("request.json"))["python"])')"
export PYTHONPATH="$rr_fp32_output/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for rr_fp32_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$rr_fp32_name"; done
trap ': > "$rr_fp32_output/.stop"' TERM USR1
"$rr_fp32_python" -B "$rr_fp32_output/source/scripts/manage_part_ev_reciprocal_fp32_core.py" --mode run --output "$rr_fp32_output" &
rr_fp32_child=$!
set +e
while true; do
  wait "$rr_fp32_child"
  rr_fp32_code=$?
  kill -0 "$rr_fp32_child" 2>/dev/null || break
done
exit "$rr_fp32_code"
