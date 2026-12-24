#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 && "$1" == /* ]] || exit 2
axial_speed_output="$(realpath -e -- "$1")"
cd -- "$axial_speed_output"
sha256sum --quiet -c snapshot.sha256
axial_speed_python="$(python3 -B -c 'import json; print(json.load(open("request.json"))["python"])')"
export PYTHONPATH="$axial_speed_output/source"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
for axial_speed_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$axial_speed_name"; done
export EVTRANSFORMER_SPORC_STOP_FILE="$axial_speed_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
trap ': > "$EVTRANSFORMER_SPORC_STOP_FILE"' TERM USR1
"$axial_speed_python" -B -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 \
  "$axial_speed_output/source/scripts/run_part_ev_axial_speed.py" --output "$axial_speed_output" &
axial_speed_child=$!
set +e
while true; do
  wait "$axial_speed_child"
  axial_speed_code=$?
  kill -0 "$axial_speed_child" 2>/dev/null || break
done
exit "$axial_speed_code"
