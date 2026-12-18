#!/bin/bash
# Peak GPU memory and speed against mesh size on one V100: runs each CASE (space-separated,
# coarse to fine) with --benchmark-steps, sampling nvidia-smi every 2 s. Stops at the first case
# that fails (out of memory). Prints MESHBENCH lines: case, status, peak MiB, wall s.
#SBATCH --partition=v100-32g
#SBATCH --job-name=LSW-meshbench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/home/r14521220/PMMA-LSW-GPU/logs/%x-%j.out
#SBATCH --error=/home/r14521220/PMMA-LSW-GPU/logs/%x-%j.err

set -uo pipefail
ROOT=${ROOT:-$HOME/PMMA-LSW-GPU}
PYTHON=$HOME/miniconda3/envs/tatva-gpu/bin/python
CASES=${CASES:?Set CASES (space-separated case TOMLs, coarse to fine)}
STEPS=${STEPS:-20000}
module purge
/opt/bin/sbatch_pre.sh || true
source "$HOME/SCEC-LSW/cuda_env.sh"
export PYTHONPATH="$ROOT" PYTHONUNBUFFERED=1 JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
out=$ROOT/runs/bench/mesh-$SLURM_JOB_ID
mkdir -p "$out"
for c in $CASES; do
  [[ "$c" = /* ]] || c="$ROOT/$c"
  tag=$(basename "$c" .toml)
  csv=$out/$tag-gpu.csv
  ( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$csv"; done ) &
  mon=$!
  t0=$(date +%s)
  "$PYTHON" "$ROOT/scripts/run_lsw_case.py" "$c" --run-dir "$out/$tag" --benchmark-steps "$STEPS" \
    > "$out/$tag.log" 2>&1
  rc=$?
  kill $mon 2>/dev/null; wait $mon 2>/dev/null
  peak=$(sort -n "$csv" | tail -1)
  echo "MESHBENCH $tag rc=$rc peak_MiB=$peak wall_s=$(( $(date +%s) - t0 ))"
  rm -f "$out/$tag/data/simulation.h5"
  (( rc == 0 )) || { tail -5 "$out/$tag.log"; break; }
done
