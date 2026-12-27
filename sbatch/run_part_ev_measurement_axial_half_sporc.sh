#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
axial_half_output="$(realpath -e -- "$1")"
axial_half_phase="$2"
case "$axial_half_phase" in prepare|benchmark|summary) ;; *) exit 2 ;; esac
cd -- "$axial_half_output"
sha256sum --quiet -c snapshot.sha256
axial_half_python="$(python3 -B -c 'import json; print(json.load(open("launch.json"))["python"])')"
[[ "$(uname -m)" == x86_64 ]] || exit 2
export PYTHONPATH="$axial_half_output/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
unset EVTRANSFORMER_SPORC_STOP_FILE
for axial_half_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$axial_half_name"; done
export EVTRANSFORMER_SPORC_STOP_FILE="$axial_half_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
export EVTRANSFORMER_SPORC_STARTED_AT="$(date +%s.%N)"
trap ': > "$EVTRANSFORMER_SPORC_STOP_FILE"' TERM USR1
axial_half_args=(-B -u "$axial_half_output/source/scripts/run_part_ev_measurement_axial_half_sporc.py" --output "$axial_half_output" --phase "$axial_half_phase")
case "$axial_half_phase" in
  benchmark) "$axial_half_python" -B -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 "${axial_half_args[@]:2}" & ;;
  *) export CUDA_VISIBLE_DEVICES=""; "$axial_half_python" "${axial_half_args[@]}" & ;;
esac
axial_half_child=$!
set +e
while true; do
  wait "$axial_half_child"
  axial_half_code=$?
  kill -0 "$axial_half_child" 2>/dev/null || break
done
exit "$axial_half_code"
