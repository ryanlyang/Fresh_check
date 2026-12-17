#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evreciprocalrefinement_output="$(realpath -e -- "$1")"
evreciprocalrefinement_phase="$2"
case "${evreciprocalrefinement_phase}" in prepare|benchmark|summary|dispatch|train|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evreciprocalrefinement_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evreciprocalrefinement_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evreciprocalrefinement_fields[1]}" == aarch64 ]] || exit 2
evreciprocalrefinement_python="${evreciprocalrefinement_fields[0]}"
evreciprocalrefinement_bin="$(dirname -- "${evreciprocalrefinement_python}")"
export PATH="${evreciprocalrefinement_bin}:$PATH" LD_LIBRARY_PATH="${evreciprocalrefinement_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evreciprocalrefinement_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evreciprocalrefinement_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evreciprocalrefinement_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evreciprocalrefinement_phase}" in benchmark|train|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVRECIPROCALREFINEMENT_STOP_FILE="${evreciprocalrefinement_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evreciprocalrefinement_stop() {
  : > "${EVRECIPROCALREFINEMENT_STOP_FILE}"
  if [[ -n "${evreciprocalrefinement_child:-}" ]]; then kill -s "$1" "${evreciprocalrefinement_child}" 2>/dev/null || true; fi
}
trap 'evreciprocalrefinement_stop TERM' TERM
trap 'evreciprocalrefinement_stop USR1' USR1
"${evreciprocalrefinement_python}" -B -u "${evreciprocalrefinement_output}/source/scripts/run_part_ev_reciprocal_refinement.py" \
    --output "${evreciprocalrefinement_output}" --phase "${evreciprocalrefinement_phase}" &
evreciprocalrefinement_child=$!
set +e
while true; do
  wait "${evreciprocalrefinement_child}"
  evreciprocalrefinement_code=$?
  kill -0 "${evreciprocalrefinement_child}" 2>/dev/null || break
done
exit "${evreciprocalrefinement_code}"
