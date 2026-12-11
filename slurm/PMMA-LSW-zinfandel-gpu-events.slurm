#!/bin/bash
# Repeated events on one zinfandel V100 (serial JAX on CUDA), same event chaining as
# slurm/PMMA-LSW-F1-events.slurm: event 1 runs CASE, later events restart from the
# previous event's final state with RESTART_CASE. Resubmitting skips completed events.
# Run scripts/zinfandel_sync.sh locally to pull finished events and free home space.
#SBATCH --partition=v100-32g
#SBATCH --job-name=LSW-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --output=/home/r14521220/PMMA-LSW-GPU/logs/%x-%j.out
#SBATCH --error=/home/r14521220/PMMA-LSW-GPU/logs/%x-%j.err

set -euo pipefail
ROOT=${ROOT:-$HOME/PMMA-LSW-GPU}
PYTHON=$HOME/miniconda3/envs/tatva-gpu/bin/python
RUN_DIR=${RUN_DIR:?Set the run directory}
EVENTS=${EVENTS:?Set the number of events}
CASE=${CASE:?Set the event-1 case TOML}
RESTART_CASE=${RESTART_CASE:?Set the restart case TOML for events 2+}
[[ "$CASE" = /* ]] || CASE="$ROOT/$CASE"
[[ "$RESTART_CASE" = /* ]] || RESTART_CASE="$ROOT/$RESTART_CASE"
[[ -f "$CASE" && -f "$RESTART_CASE" ]] || { echo "Missing case file" >&2; exit 1; }
grep -q '^restart_from_file = "PREVIOUS_EVENT"$' "$RESTART_CASE" \
  || { echo "RESTART_CASE needs restart_from_file = \"PREVIOUS_EVENT\"" >&2; exit 1; }
module purge
/opt/bin/sbatch_pre.sh || true
source "$HOME/SCEC-LSW/cuda_env.sh"
export PYTHONPATH="$ROOT" PYTHONUNBUFFERED=1 JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
echo "host=$(hostname) start=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PYTHON" -c "import jax; print(jax.__version__, jax.devices())"
( while sleep 300; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader \
    >> "$ROOT/logs/gpu-$SLURM_JOB_ID.csv"; done ) &
end=${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)}
mkdir -p "$RUN_DIR"
for ((e = 1; e <= EVENTS; e++)); do
  dir="$RUN_DIR/ev$e"
  if grep -qs '"completed"' "$dir/status.json"; then
    echo "ev$e already completed"; continue
  fi
  case_file="$RUN_DIR/ev$e.toml"
  if ((e == 1)); then
    cp "$CASE" "$case_file"
  else
    sed "s#^restart_from_file = \"PREVIOUS_EVENT\"\$#restart_from_file = \"$RUN_DIR/ev$((e - 1))/data/simulation.h5\"#" \
      "$RESTART_CASE" > "$case_file"
  fi
  # Home holds only 100 GB; scripts/zinfandel_sync.sh pulls finished events away.
  # Wait for MIN_FREE_GB before starting an event rather than fail half-way.
  waited=0
  while (( $(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9) < ${MIN_FREE_GB:-12} )); do
    (( waited == 0 )) && echo "ev$e waiting for space $(date)"
    (( waited >= ${MAX_SPACE_WAIT:-86400} )) && { echo "ev$e: no space after waiting; stopping"; exit 0; }
    sleep 600; waited=$((waited + 600))
  done
  args=()
  [[ -f "$dir/data/checkpoint.npz" ]] && args+=(--resume)
  limit=$((end - $(date +%s) - 600))
  [[ $limit -gt 0 ]]
  echo "ev$e starting $(date)"
  "$PYTHON" "$ROOT/scripts/run_lsw_case.py" "$case_file" \
    --run-dir "$dir" --time-limit-seconds "$limit" "${args[@]+"${args[@]}"}"
  grep -qs '"completed"' "$dir/status.json" || { echo "ev$e stopped before completing"; exit 0; }
done
touch "$RUN_DIR/complete"   # lets the sync script release the last event
echo "end=$(date -u +%FT%TZ)"
