#!/bin/bash
set -euo pipefail
umask 077
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
unset PYTHONHOME PYTHONPATH RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
unset NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
unset CUDA_LAUNCH_BLOCKING CUBLAS_WORKSPACE_CONFIG
root="$1"
shift
cd "$root/source"
python_bin=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
export PATH="$(dirname "$python_bin"):$PATH"
export LD_LIBRARY_PATH="$(dirname "$python_bin")/../lib:${LD_LIBRARY_PATH:-}"
exec "$python_bin" -B -m jetclass_embedding_distillation driver --output "$root" "$@"
