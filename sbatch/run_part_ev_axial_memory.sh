#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 && "$1" == /* ]] || exit 2
axial_memory_output="$(realpath -e -- "$1")"
cd -- "$axial_memory_output"
sha256sum --quiet -c snapshot.sha256
axial_memory_python="$(python3 -B -c 'import json; print(json.load(open("request.json"))["python"])')"
export PYTHONPATH="$axial_memory_output/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for axial_memory_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$axial_memory_name"; done
export EVTRANSFORMER_SPORC_STOP_FILE="$axial_memory_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
trap ': > "$EVTRANSFORMER_SPORC_STOP_FILE"' TERM USR1
"$axial_memory_python" -B "$axial_memory_output/source/scripts/run_part_ev_axial_memory.py" --output "$axial_memory_output" &
axial_memory_child=$!
set +e
while true; do
  wait "$axial_memory_child"
  axial_memory_code=$?
  kill -0 "$axial_memory_child" 2>/dev/null || break
done
exit "$axial_memory_code"
