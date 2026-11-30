#!/bin/bash
# Cold-start resolution ladders (cold_ladder.py, paper 1 Sec. 5) on NCSA Delta, one A100 per case.
# One array task = one (rms, seed) case, taken up the whole ladder; every rung's state is saved, and a
# resubmitted task resumes from the rungs already on disk.  Submit from the repo root:
#
#   first test (one case to 384^3: checks numbers against the laptop and prints the GPU memory per rung)
#     RMS="0.4" KEYS="7" RUNGS="64 96 128 192 256 384" sbatch --array=0 --time=00:30:00 slurms/delta_cold_ladder.sh
#   a scan (array size = number of rms values x number of seeds)
#     RMS="0.35 0.4" KEYS="7 11 23 42" RUNGS="64 96 128 192 256 384 512" sbatch --array=0-7 slurms/delta_cold_ladder.sh
#
# Environment: the taranis jax_gpu env (docs/DELTA_GPU_SETUP.md in the taranis repo, verified block);
# this code needs only jax, numpy and scipy from it.  Cost: 1 SU per GPU-hour on gpuA100x4.
# STATUS 2026-11-30: written, not yet run.
#
#SBATCH --job-name=cold_ladder
#SBATCH --account=bihz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --time=02:00:00
#SBATCH --output=cold_ladder_%A_%a.out

set -uo pipefail
module reset
module load nvhpc-hpcx-cuda12-openmpi4/26.5 miniforge3-python
JAX_ENV=${JAX_ENV:-/projects/bihz/$USER/jax_gpu}; PY=$JAX_ENV/bin/python
unset PYTHONPATH; export PYTHONNOUSERSITE=1
NVLIBS=$("$PY" -c "import nvidia,os;print(':'.join(os.path.join(p,d,'lib') for p in nvidia.__path__ for d in sorted(os.listdir(p)) if os.path.isdir(os.path.join(p,d,'lib'))))" 2>/dev/null || true)
[ -n "$NVLIBS" ] && export LD_LIBRARY_PATH="$NVLIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95      # default 0.75 = 30 GB is too tight for 512^3 (about 27 GB on CPU)

RMS_LIST=(${RMS:-0.4}); KEY_LIST=(${KEYS:-7}); nk=${#KEY_LIST[@]}; i=${SLURM_ARRAY_TASK_ID:-0}
rms=${RMS_LIST[$((i / nk))]}; key=${KEY_LIST[$((i % nk))]}
OUT=${OUT:-/work/hdd/bihz/$USER/coldstart}; mkdir -p "$OUT"
cd "$SLURM_SUBMIT_DIR"
echo "case rms=$rms key=$key rungs=${RUNGS:-default} out=$OUT commit=$(git rev-parse --short HEAD) host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import jax; print('jax', jax.__version__, jax.devices())"
"$PY" cold_ladder.py --out "$OUT" --rms "$rms" --key "$key" ${RUNGS:+--rungs $RUNGS}
