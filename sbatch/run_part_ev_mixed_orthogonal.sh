#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evmixedorthogonal_output="$(realpath -e -- "$1")"
evmixedorthogonal_phase="$2"
case "${evmixedorthogonal_phase}" in prepare|benchmark|summary|dispatch|train|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evmixedorthogonal_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evmixedorthogonal_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evmixedorthogonal_fields[1]}" == aarch64 ]] || exit 2
evmixedorthogonal_python="${evmixedorthogonal_fields[0]}"
evmixedorthogonal_bin="$(dirname -- "${evmixedorthogonal_python}")"
export PATH="${evmixedorthogonal_bin}:$PATH" LD_LIBRARY_PATH="${evmixedorthogonal_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evmixedorthogonal_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evmixedorthogonal_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evmixedorthogonal_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evmixedorthogonal_phase}" in benchmark|train|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVMEASUREMENTAXIAL_STOP_FILE="${evmixedorthogonal_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evmixedorthogonal_stop() {
  : > "${EVMEASUREMENTAXIAL_STOP_FILE}"
  if [[ -n "${evmixedorthogonal_child:-}" ]]; then kill -s "$1" "${evmixedorthogonal_child}" 2>/dev/null || true; fi
}
trap 'evmixedorthogonal_stop TERM' TERM
trap 'evmixedorthogonal_stop USR1' USR1
"${evmixedorthogonal_python}" -B -u "${evmixedorthogonal_output}/source/scripts/run_part_ev_mixed_orthogonal.py" \
    --output "${evmixedorthogonal_output}" --phase "${evmixedorthogonal_phase}" &
evmixedorthogonal_child=$!
set +e
while true; do
  wait "${evmixedorthogonal_child}"
  evmixedorthogonal_code=$?
  kill -0 "${evmixedorthogonal_child}" 2>/dev/null || break
done
exit "${evmixedorthogonal_code}"
