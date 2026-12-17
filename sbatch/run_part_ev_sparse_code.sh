#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evsparsecode_output="$(realpath -e -- "$1")"
evsparsecode_phase="$2"
case "${evsparsecode_phase}" in prepare|benchmark|summary|dispatch|train|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evsparsecode_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evsparsecode_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evsparsecode_fields[1]}" == aarch64 ]] || exit 2
evsparsecode_python="${evsparsecode_fields[0]}"
evsparsecode_bin="$(dirname -- "${evsparsecode_python}")"
export PATH="${evsparsecode_bin}:$PATH" LD_LIBRARY_PATH="${evsparsecode_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evsparsecode_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evsparsecode_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evsparsecode_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evsparsecode_phase}" in benchmark|train|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVMEASUREMENTAXIAL_STOP_FILE="${evsparsecode_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evsparsecode_stop() {
  : > "${EVMEASUREMENTAXIAL_STOP_FILE}"
  if [[ -n "${evsparsecode_child:-}" ]]; then kill -s "$1" "${evsparsecode_child}" 2>/dev/null || true; fi
}
trap 'evsparsecode_stop TERM' TERM
trap 'evsparsecode_stop USR1' USR1
"${evsparsecode_python}" -B -u "${evsparsecode_output}/source/scripts/run_part_ev_sparse_code.py" \
    --output "${evsparsecode_output}" --phase "${evsparsecode_phase}" &
evsparsecode_child=$!
set +e
while true; do
  wait "${evsparsecode_child}"
  evsparsecode_code=$?
  kill -0 "${evsparsecode_child}" 2>/dev/null || break
done
exit "${evsparsecode_code}"
