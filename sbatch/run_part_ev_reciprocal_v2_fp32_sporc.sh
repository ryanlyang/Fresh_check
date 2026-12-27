#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
recip_fp32_output="$(realpath -e -- "$1")"
recip_fp32_phase="$2"
case "$recip_fp32_phase" in prepare|benchmark|summary) ;; *) exit 2 ;; esac
cd -- "$recip_fp32_output"
sha256sum --quiet -c snapshot.sha256
recip_fp32_python="$(python3 -B -c 'import json; print(json.load(open("launch.json"))["python"])')"
[[ "$(uname -m)" == x86_64 ]] || exit 2
export PYTHONPATH="$recip_fp32_output/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
unset EVTRANSFORMER_SPORC_STOP_FILE
for recip_fp32_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$recip_fp32_name"; done
export EVTRANSFORMER_SPORC_STOP_FILE="$recip_fp32_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
export EVTRANSFORMER_SPORC_STARTED_AT="$(date +%s.%N)"
trap ': > "$EVTRANSFORMER_SPORC_STOP_FILE"' TERM USR1
recip_fp32_args=(-B -u "$recip_fp32_output/source/scripts/run_part_ev_reciprocal_v2_fp32_sporc.py" --output "$recip_fp32_output" --phase "$recip_fp32_phase")
case "$recip_fp32_phase" in
  benchmark) "$recip_fp32_python" -B -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 "${recip_fp32_args[@]:2}" & ;;
  *) export CUDA_VISIBLE_DEVICES=""; "$recip_fp32_python" "${recip_fp32_args[@]}" & ;;
esac
recip_fp32_child=$!
set +e
while true; do
  wait "$recip_fp32_child"
  recip_fp32_code=$?
  kill -0 "$recip_fp32_child" 2>/dev/null || break
done
exit "$recip_fp32_code"
