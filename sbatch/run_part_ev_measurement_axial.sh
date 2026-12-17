#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evmeasurementaxial_output="$(realpath -e -- "$1")"
evmeasurementaxial_phase="$2"
case "${evmeasurementaxial_phase}" in prepare|benchmark|summary|dispatch|train|train_00[0-8]|complete|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evmeasurementaxial_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evmeasurementaxial_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["resources"]["machine"])')
[[ "$(uname -m)" == aarch64 && "${evmeasurementaxial_fields[1]}" == aarch64 ]] || exit 2
evmeasurementaxial_python="${evmeasurementaxial_fields[0]}"
evmeasurementaxial_bin="$(dirname -- "${evmeasurementaxial_python}")"
export PATH="${evmeasurementaxial_bin}:$PATH" LD_LIBRARY_PATH="${evmeasurementaxial_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evmeasurementaxial_output}/source" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset CUDA_LAUNCH_BLOCKING NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG PYTHONHOME
for evmeasurementaxial_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evmeasurementaxial_name}"; done
# Keep the allocated CUDA_VISIBLE_DEVICES. Never inherit one from submission.
case "${evmeasurementaxial_phase}" in benchmark|train|train_00[0-8]|evaluate) ;; *) export CUDA_VISIBLE_DEVICES="" ;; esac
export EVMEASUREMENTAXIAL_STOP_FILE="${evmeasurementaxial_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evmeasurementaxial_stop() {
  : > "${EVMEASUREMENTAXIAL_STOP_FILE}"
  if [[ -n "${evmeasurementaxial_child:-}" ]]; then kill -s "$1" "${evmeasurementaxial_child}" 2>/dev/null || true; fi
}
trap 'evmeasurementaxial_stop TERM' TERM
trap 'evmeasurementaxial_stop USR1' USR1
"${evmeasurementaxial_python}" -B -u "${evmeasurementaxial_output}/source/scripts/run_part_ev_measurement_axial.py" \
    --output "${evmeasurementaxial_output}" --phase "${evmeasurementaxial_phase}" &
evmeasurementaxial_child=$!
set +e
while true; do
  wait "${evmeasurementaxial_child}"
  evmeasurementaxial_code=$?
  kill -0 "${evmeasurementaxial_child}" 2>/dev/null || break
done
exit "${evmeasurementaxial_code}"
