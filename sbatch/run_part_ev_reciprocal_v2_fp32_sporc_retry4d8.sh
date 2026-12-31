#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
allocation_output="$(realpath -e -- "$1")"
allocation_phase="$2"
case "$allocation_phase" in train|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "$allocation_output/manual_allocation_retry4d8"
sha256sum --quiet -c snapshot.sha256
cd -- "$allocation_output/manual_allocation_retry5d"
sha256sum --quiet -c snapshot.sha256
cd -- "$allocation_output/manual_allocation_114h"
sha256sum --quiet -c snapshot.sha256
cd -- "$allocation_output"
sha256sum --quiet -c snapshot.sha256
allocation_python="$(python3 -B -c 'import json; print(json.load(open("launch.json"))["python"])')"
[[ "$(uname -m)" == x86_64 ]] || exit 2
export PYTHONPATH="$allocation_output/manual_allocation_retry4d8/source:$allocation_output/source"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
unset EVTRANSFORMER_SPORC_STOP_FILE
for allocation_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$allocation_name"; done
export EVTRANSFORMER_SPORC_STOP_FILE="$allocation_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
export EVTRANSFORMER_SPORC_STARTED_AT="$(date +%s.%N)"
trap ': > "$EVTRANSFORMER_SPORC_STOP_FILE"' TERM USR1
allocation_runner="$allocation_output/manual_allocation_retry4d8/source/scripts/run_part_ev_reciprocal_v2_fp32_sporc_retry4d8.py"
case "$allocation_phase" in
  train) "$allocation_python" -B -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 \
    "$allocation_runner" --output "$allocation_output" --phase train & ;;
  *) [[ "$allocation_phase" == evaluate ]] || export CUDA_VISIBLE_DEVICES=""
    "$allocation_python" -B "$allocation_runner" --output "$allocation_output" --phase "$allocation_phase" & ;;
esac
allocation_child=$!
set +e
while true; do
  wait "$allocation_child"
  allocation_code=$?
  kill -0 "$allocation_child" 2>/dev/null || break
done
if [[ "$allocation_phase" == train && "$allocation_code" != 0 ]]; then
  CUDA_VISIBLE_DEVICES="" "$allocation_python" -B "$allocation_runner" --output "$allocation_output" --phase stop-check
  [[ $? == 0 ]] && allocation_code=75
fi
exit "$allocation_code"
