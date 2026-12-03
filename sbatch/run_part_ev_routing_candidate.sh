#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && "$1" == /* ]] || exit 2
evdrc_output="$(realpath -e -- "$1")"
evdrc_phase="$2"
case "${evdrc_phase}" in train|evaluate|report) ;; *) exit 2 ;; esac
cd -- "${evdrc_output}"
sha256sum --quiet -c snapshot.sha256
mapfile -t evdrc_fields < <(python3 -B -c 'import json; r=json.load(open("launch.json")); print(r["python"]); print(r["benchmark"])')
[[ "$(uname -m)" == x86_64 ]] || exit 2
evdrc_python="${evdrc_fields[0]}"
evdrc_bin="$(dirname -- "${evdrc_python}")"
export PATH="${evdrc_bin}:$PATH" LD_LIBRARY_PATH="${evdrc_bin}/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${evdrc_fields[1]}/source:${evdrc_output}/source"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
for evdrc_name in ${!NCCL_@} ${!TORCH_NCCL_@}; do unset "${evdrc_name}"; done
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export EVDR_STOP_FILE="${evdrc_output}/logs/.stop_${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}_$$"
evdrc_stop() { : > "${EVDR_STOP_FILE}"; }
trap evdrc_stop USR1 TERM
evdrc_worker="${evdrc_output}/source/scripts/run_part_ev_routing_candidate.py"
if [[ "${evdrc_phase}" == train ]]; then
  "${evdrc_python}" -B -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 \
    "${evdrc_worker}" --phase train --output "${evdrc_output}" &
else
  "${evdrc_python}" -B -u "${evdrc_worker}" --phase "${evdrc_phase}" --output "${evdrc_output}" &
fi
evdrc_child=$!
set +e
while true; do
  wait "${evdrc_child}"
  evdrc_code=$?
  kill -0 "${evdrc_child}" 2>/dev/null || break
done
exit "${evdrc_code}"
