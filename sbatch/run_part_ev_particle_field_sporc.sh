#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evsv_sporc_output="$(realpath -e -- "$1")"
evsv_sporc_phase="$2"
case "$evsv_sporc_phase" in prepare|benchmark|summary|dispatch|train|train_00[0-8]|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "$evsv_sporc_output"
sha256sum --quiet -c snapshot.sha256
evsv_sporc_python="$(python3 -B -c 'import json; print(json.load(open("launch.json"))["python"])')"
[[ "$(uname -m)" == x86_64 ]] || exit 2
export PYTHONPATH="$evsv_sporc_output/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
unset EVPARTICLEFIELD_STOP_FILE
for evsv_sporc_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "$evsv_sporc_name"; done
export EVPARTICLEFIELD_SPORC_STOP_FILE="$evsv_sporc_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
export EVPARTICLEFIELD_SPORC_STARTED_AT="$(date +%s.%N)"
trap ': > "$EVPARTICLEFIELD_SPORC_STOP_FILE"' TERM USR1
evsv_sporc_args=(-B -u "$evsv_sporc_output/source/scripts/run_part_ev_particle_field_sporc.py" --output "$evsv_sporc_output" --phase "$evsv_sporc_phase")
case "$evsv_sporc_phase" in
  benchmark|train|train_00[0-8])
    "$evsv_sporc_python" -B -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 "${evsv_sporc_args[@]:2}" & ;;
  evaluate) "$evsv_sporc_python" "${evsv_sporc_args[@]}" & ;;
  *) export CUDA_VISIBLE_DEVICES=""; "$evsv_sporc_python" "${evsv_sporc_args[@]}" & ;;
esac
evsv_sporc_child=$!
set +e
while true; do
  wait "$evsv_sporc_child"
  evsv_sporc_code=$?
  kill -0 "$evsv_sporc_child" 2>/dev/null || break
done
# torchrun maps a worker's deliberate 75 to its own error exit. Only an
# authenticated current-job checkpointed stop may recover that exit status.
case "$evsv_sporc_phase" in
  train|train_00[0-8])
    if [[ "$evsv_sporc_code" != 0 ]]; then
      "$evsv_sporc_python" -B -c 'import os,sys; from pathlib import Path; from part_ev_particle_field_sporc import protocol as P,submission as S; o=Path(sys.argv[1]); S.authenticate_stop(o,P.checked(o/"production.json"),sys.argv[2],os.environ["SLURM_JOB_ID"])' "$evsv_sporc_output" "$evsv_sporc_phase"
      [[ $? == 0 ]] && evsv_sporc_code=75
    fi ;;
esac
exit "$evsv_sporc_code"
