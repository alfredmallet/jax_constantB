#!/bin/bash
# Polish grown states up an ascending resolution ladder (polish_ladder.py, paper 1 Sec. 6) on NCSA Delta,
# one A100 per state.  One array task = one state file in $IN (sorted by name); every rung is saved and a
# resubmitted task resumes from the rungs on disk.  Submit from the repo root, after copying the state
# files (isoS0_p96.npz, isoS1_p96.npz, isoS2_p96.npz, isoS1_deep.npz, isoS2_deep.npz) into $IN:
#
#     sbatch --array=0-4 slurms/delta_polish.sh
#
# Environment as slurms/delta_cold_ladder.sh.  STATUS 2026-11-30: written, not yet run.
#
#SBATCH --job-name=polish
#SBATCH --account=bihz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --time=01:00:00
#SBATCH --output=polish_%A_%a.out

set -uo pipefail
module reset
module load nvhpc-hpcx-cuda12-openmpi4/26.5 miniforge3-python
JAX_ENV=${JAX_ENV:-/projects/bihz/$USER/jax_gpu}; PY=$JAX_ENV/bin/python
unset PYTHONPATH; export PYTHONNOUSERSITE=1
NVLIBS=$("$PY" -c "import nvidia,os;print(':'.join(os.path.join(p,d,'lib') for p in nvidia.__path__ for d in sorted(os.listdir(p)) if os.path.isdir(os.path.join(p,d,'lib'))))" 2>/dev/null || true)
[ -n "$NVLIBS" ] && export LD_LIBRARY_PATH="$NVLIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95

IN=${IN:-/work/hdd/bihz/$USER/grown/in}; OUT=${OUT:-/work/hdd/bihz/$USER/grown}; mkdir -p "$OUT"
FILES=($(ls "$IN"/*.npz | sort)); f=${FILES[${SLURM_ARRAY_TASK_ID:-0}]}
cd "$SLURM_SUBMIT_DIR"
echo "state=$f rungs=${RUNGS:-default} out=$OUT commit=$(git rev-parse --short HEAD) host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" polish_ladder.py --state "$f" --out "$OUT" ${RUNGS:+--rungs $RUNGS}
