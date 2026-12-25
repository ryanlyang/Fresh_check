#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 && "$1" == /* ]] || exit 2
rr_core_output="$(realpath -e -- "$1")"
cd -- "$rr_core_output"
rr_core_python="$(python3 -B -c 'import json; print(json.load(open("request.json"))["python"])')"
export PYTHONPATH="$rr_core_output/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for rr_core_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$rr_core_name"; done
trap ': > "$rr_core_output/.stop"' TERM USR1
"$rr_core_python" -B "$rr_core_output/source/scripts/manage_part_ev_reciprocal_core_precision.py" --mode run --output "$rr_core_output" &
rr_core_child=$!
set +e
while true; do
  wait "$rr_core_child"
  rr_core_code=$?
  kill -0 "$rr_core_child" 2>/dev/null || break
done
exit "$rr_core_code"
