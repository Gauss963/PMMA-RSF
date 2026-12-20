#!/bin/bash
# Peak GPU memory and speed against mesh size on one V100: runs each CASE (space-separated,
# coarse to fine) with --benchmark-steps, sampling nvidia-smi every 2 s. Stops at the first case
# that fails (out of memory). Prints MESHBENCH lines: case, status, peak GPU and host MiB, wall s.
# With LIMIT_SECONDS set, each case instead runs with its own output settings until that limit
# (checkpoint and stop), which gives the production memory and speed.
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
export PMMA_STATIC_LINEAR_SOLVER=${PMMA_STATIC_LINEAR_SOLVER:-cholmod}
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
  if [[ -n "${LIMIT_SECONDS:-}" ]]; then mode=(--time-limit-seconds "$LIMIT_SECONDS")
  else mode=(--benchmark-steps "$STEPS"); fi
  t0=$(date +%s)
  "$PYTHON" "$ROOT/scripts/run_lsw_case.py" "$c" --run-dir "$out/$tag" "${mode[@]}" \
    > "$out/$tag.log" 2>&1 &
  pid=$!
  host=0
  while kill -0 $pid 2>/dev/null; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$csv"
    now=$(awk '/VmHWM/ {print int($2/1024)}' /proc/$pid/status 2>/dev/null)
    host=${now:-$host}
    sleep 2
  done
  wait $pid
  rc=$?
  peak=$(sort -n "$csv" | tail -1)
  echo "MESHBENCH $tag rc=$rc peak_MiB=$peak host_MiB=$host wall_s=$(( $(date +%s) - t0 ))"
  grep '^\[progress\]' "$out/$tag.log" | tail -2
  "$PYTHON" - "$out/$tag/data/simulation.h5" <<'PY' || true
import sys, h5py
with h5py.File(sys.argv[1], "r") as h5:
    print({k: v for k, v in h5.attrs.items() if k.startswith("static_normal") or k == "dt"})
PY
  rm -f "$out/$tag/data/simulation.h5" "$out/$tag/data/checkpoint.npz"
  (( rc == 0 )) || { tail -5 "$out/$tag.log"; break; }
done
