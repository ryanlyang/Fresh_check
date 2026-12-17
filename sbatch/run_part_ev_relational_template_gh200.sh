#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evrelgh_output="$(realpath -e -- "$1")"
evrelgh_phase="$2"
case "$evrelgh_phase" in prepare|benchmark|summary|dispatch|train|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "$evrelgh_output"
sha256sum --quiet -c snapshot.sha256
evrelgh_python="$(python3 -B -c 'import json; print(json.load(open("launch.json"))["python"])')"
[[ "$(uname -m)" == aarch64 ]] || exit 2
evrelgh_bin="$(dirname -- "$evrelgh_python")"
export PATH="$evrelgh_bin:$PATH" LD_LIBRARY_PATH="$evrelgh_bin/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$evrelgh_output/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONHOME
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG
unset EVRELATIONAL_STOP_FILE EVRELATIONALTEMPLATE_STOP_FILE EVRELATIONAL_SPORC_STOP_FILE
for evrelgh_name in ${!NCCL_@} ${!TORCH_NCCL_@} ${!TORCHINDUCTOR_@} ${!TORCHDYNAMO_@} ${!TRITON_@}; do unset "$evrelgh_name"; done
mapfile -t evrelgh_compilers < <("$evrelgh_python" -B -c 'from scripts.part_ev_relational_compiler_toolchain import paths; p=paths(); print(p["CC"]); print(p["CXX"])')
export CC="${evrelgh_compilers[0]}" CXX="${evrelgh_compilers[1]}"
export EVRELATIONAL_GH200_STOP_FILE="$evrelgh_output/logs/.stop_${SLURM_JOB_ID:-manual}_$$"
export EVRELATIONAL_GH200_STARTED_AT="$(date +%s.%N)"
trap ': > "$EVRELATIONAL_GH200_STOP_FILE"' TERM USR1
evrelgh_args=(-B -u "$evrelgh_output/source/scripts/run_part_ev_relational_template_gh200.py" --output "$evrelgh_output" --phase "$evrelgh_phase")
case "$evrelgh_phase" in
  benchmark|train|evaluate)
    export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
    export MASTER_PORT="$((20000 + SLURM_JOB_ID % 30000))"
    evrelgh_tasks=2; [[ "$evrelgh_phase" == evaluate ]] && evrelgh_tasks=1
    srun --kill-on-bad-exit=1 --ntasks="$evrelgh_tasks" --ntasks-per-node=1 --cpu-bind=cores "$evrelgh_python" "${evrelgh_args[@]}" & ;;
  *) export CUDA_VISIBLE_DEVICES=""; "$evrelgh_python" "${evrelgh_args[@]}" & ;;
esac
evrelgh_child=$!
set +e
while true; do
  wait "$evrelgh_child"; evrelgh_code=$?
  kill -0 "$evrelgh_child" 2>/dev/null || break
done
if [[ "$evrelgh_phase" == train && "$evrelgh_code" != 0 ]]; then
  "$evrelgh_python" -B -c 'import os,sys; from pathlib import Path; from part_ev_relational_template_gh200 import protocol as P,submission as S; o=Path(sys.argv[1]); S.authenticate_stop(o,P.checked(o/"production.json"),"train",os.environ["SLURM_JOB_ID"])' "$evrelgh_output"
  [[ $? == 0 ]] && evrelgh_code=75
fi
exit "$evrelgh_code"
