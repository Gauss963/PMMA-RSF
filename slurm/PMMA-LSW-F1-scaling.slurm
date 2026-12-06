#!/bin/bash
# Thread/rank scaling of one production case: each layout runs the real case for SECONDS
# of wall time (no frame or dt overrides), and the step rate is taken from timestamped
# [progress] lines after a warm-up. Summary lines start with "SCALE".
#SBATCH --account=MST113389
#SBATCH --partition=hm112
#SBATCH --job-name=LSW-scale
#SBATCH --output=/work1/gauss112/lsw-scale-%j.out
#SBATCH --error=/work1/gauss112/lsw-scale-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=56
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00

set -uo pipefail
module load gcc/11.2.0 openmpi/5.0.2
ROOT=${ROOT:-/work1/gauss112/PMMA-LSW-MPI}
PYTHON=/home/gauss112/.venvs/tatva-lsw-mpi/bin/python
CASE=${CASE:?Set the case TOML}
[[ "$CASE" = /* ]] || CASE="$ROOT/$CASE"
LAYOUTS=${LAYOUTS:-"1x8 1x16 1x28 1x56 2x28 4x14"}   # ranks x threads
SECONDS_EACH=${SECONDS_EACH:-900}
WARMUP=${WARMUP:-300}
OUT=$ROOT/runs/benchmarks/scale-$SLURM_JOB_ID
export PYTHONPATH="$ROOT" JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
export TF_NUM_INTEROP_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$OUT"
# NORMAL_HOLD (s) shortens the post-static normal hold so the timed window is the shear
# phase with its full high-rate output.
if [[ -n "${NORMAL_HOLD:-}" ]]; then
  sed "s/^normal_phase_time = .*/normal_phase_time = $NORMAL_HOLD/" "$CASE" > "$OUT/case.toml"
  CASE=$OUT/case.toml
fi
for layout in $LAYOUTS; do
  ranks=${layout%x*} threads=${layout#*x}
  export OMP_NUM_THREADS=$threads TF_NUM_INTRAOP_THREADS=$threads
  export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$threads"
  log=$OUT/$layout.log
  timeout --signal=KILL $((SECONDS_EACH + 60)) \
    mpirun -np "$ranks" --oversubscribe --map-by slot --bind-to none \
      -x OMP_NUM_THREADS -x TF_NUM_INTRAOP_THREADS -x XLA_FLAGS \
      "$PYTHON" "$ROOT/scripts/run_lsw_case.py" "$CASE" \
      --run-dir "$OUT/$layout" --time-limit-seconds "$SECONDS_EACH" 2>&1 \
    | while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%N)" "$line"; done > "$log"
  awk -v w="$WARMUP" -v L="$layout" '
    $2 == "[progress]" { if (!t0) t0 = $1; if ($1 - t0 < w) next
      match($0, /steps=[0-9]+/); s = substr($0, RSTART + 6, RLENGTH - 6) + 0
      if (!ta) { ta = $1; sa = s } tb = $1; sb = s }
    END { if (tb > ta) printf "SCALE %s steps_per_s=%.1f window_s=%.0f\n", L, (sb - sa) / (tb - ta), tb - ta
          else printf "SCALE %s no_rate\n", L }' "$log"
done
