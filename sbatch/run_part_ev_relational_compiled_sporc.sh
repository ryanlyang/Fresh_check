#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evrc_sporc_output="$(realpath -e -- "$1")"
evrc_sporc_phase="$2"
case "$evrc_sporc_phase" in prepare|benchmark|summary|dispatch|train|train_00[0-8]|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "$evrc_sporc_output"
sha256sum --quiet -c snapshot.sha256
evrc_sporc_python="$(python3 -B -c 'import json; print(json.load(open("launch.json"))["python"])')"
[[ "$(uname -m)" == x86_64 ]] || exit 2
export PYTHONPATH="$evrc_sporc_output/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
unset EVRELATIONAL_STOP_FILE EVRELATIONALTEMPLATE_STOP_FILE
for evrc_sporc_name in ${!NCCL_@} ${!TORCH_NCCL_@} ${!TORCHINDUCTOR_@} ${!TORCHDYNAMO_@} ${!TRITON_@}; do unset "$evrc_sporc_name"; done
export CC=/.autofs/tools/spack/opt/spack/linux-rhel9-skylake_avx512/gcc-11.4.1/gcc-13.2.0-ujqlkatfrjuwgq7wieom4p3bmn5w4atv/bin/gcc CXX=/.autofs/tools/spack/opt/spack/linux-rhel9-skylake_avx512/gcc-11.4.1/gcc-13.2.0-ujqlkatfrjuwgq7wieom4p3bmn5w4atv/bin/g++ TORCHINDUCTOR_COMPILE_THREADS=1
export EVRELCOMPILED_SPORC_STOP_FILE="$evrc_sporc_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
export EVRELCOMPILED_SPORC_STARTED_AT="$(date +%s.%N)"
trap ': > "$EVRELCOMPILED_SPORC_STOP_FILE"' TERM USR1
evrc_sporc_args=(-B -u "$evrc_sporc_output/source/scripts/run_part_ev_relational_compiled_sporc.py" --output "$evrc_sporc_output" --phase "$evrc_sporc_phase")
case "$evrc_sporc_phase" in
  benchmark|train|train_00[0-8])
    "$evrc_sporc_python" -B -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 "${evrc_sporc_args[@]:2}" & ;;
  evaluate) "$evrc_sporc_python" "${evrc_sporc_args[@]}" & ;;
  *) export CUDA_VISIBLE_DEVICES=""; "$evrc_sporc_python" "${evrc_sporc_args[@]}" & ;;
esac
evrc_sporc_child=$!
set +e
while true; do
  wait "$evrc_sporc_child"
  evrc_sporc_code=$?
  kill -0 "$evrc_sporc_child" 2>/dev/null || break
done
# torchrun maps a worker's deliberate 75 to its own error exit. Only an
# authenticated current-job checkpointed stop may recover that exit status.
case "$evrc_sporc_phase" in
  train|train_00[0-8])
    if [[ "$evrc_sporc_code" != 0 ]]; then
      "$evrc_sporc_python" -B -c 'import os,sys; from pathlib import Path; from part_ev_relational_compiled_sporc import protocol as P,submission as S; o=Path(sys.argv[1]); S.authenticate_stop(o,P.checked(o/"production.json"),sys.argv[2],os.environ["SLURM_JOB_ID"])' "$evrc_sporc_output" "$evrc_sporc_phase"
      [[ $? == 0 ]] && evrc_sporc_code=75
    fi ;;
esac
exit "$evrc_sporc_code"
