#!/bin/bash -l
# ============================================================================
#  Woody (NHR@FAU CPU throughput): 12 pure-Al tips -> DiffAPTsim "= modified
#  TAPSim" (--mode tapsim --deform), CPU (--precond amg), run to exhaustion,
#  checkpoint every 5k + auto-resubmit ONLY on a real timeout. Pre-built meshes.
#    submit:  cd ~/al_campaign/logs && sbatch ~/al_campaign/jobs/al_diffaptsim_woody.slurm
# ============================================================================
#SBATCH --job-name=al_diffapt
#SBATCH --array=0-11
#SBATCH --partition=work
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@240              # USR1 to the batch script 240s before walltime -> self-requeue
#SBATCH --output=%x_tip%a_%j.out
#SBATCH --error=%x_tip%a_%j.err
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
set -euo pipefail

TIPS=(
  Al_pure_20x20x70_normal  Al_pure_20x20x70_rotz11.0_3  Al_pure_20x20x70_rotz19.3_1  Al_pure_20x20x70_rotz29.6_2
  Al_pure_25x25x50_normal  Al_pure_25x25x50_rotz08.4_1  Al_pure_25x25x50_rotz23.7_3  Al_pure_25x25x50_rotz24.2_2
  Al_pure_30x30x50_normal  Al_pure_30x30x50_rotz09.6_2  Al_pure_30x30x50_rotz20.7_1  Al_pure_30x30x50_rotz25.6_3
)
TIP="${TIPS[$SLURM_ARRAY_TASK_ID]}"
MAX_RESUBMIT=12
RESUB="${RESUB:-0}"

ROOT="$HOME/al_campaign"
CODE="$ROOT/code/diffaptsim"
DATA="$ROOT/data/al"
OUT="$ROOT/results/al/$TIP"
mkdir -p "$OUT" "$ROOT/logs"

PY="$ROOT/env/bin/python"                       # venv python directly (verified working; no module needed)
export PYTHONPATH="$CODE/src:${PYTHONPATH:-}"
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "=== tip $SLURM_ARRAY_TASK_ID : $TIP | resubmit $RESUB | node $(hostname) | avx2:$(grep -om1 avx2 /proc/cpuinfo || echo NO) | $(date) ==="
test -f "$OUT/sampleMesh.bin" || { echo "ERROR: missing mesh $OUT/sampleMesh.bin"; exit 1; }
"$PY" -c "import numpy,scipy,jax,numba,pyamg,tetgenpy" && echo "imports OK" || { echo "IMPORT FAILED on $(hostname)"; exit 1; }

cd "$CODE"
export DIFFTAPSIM_RESULTS="$OUT"                # output CSV + resume checkpoint land in the tip dir

# Slurm HARD-KILLS at walltime before the post-run block can resubmit. So catch the early
# USR1 (--signal=B:USR1@240 above) and resubmit ourselves -- the run resumes from the last
# 5k checkpoint. Python runs in the background so the trap can fire mid-run.
_requeue() {
  echo "=== $TIP walltime approaching -> self-requeue (resume from ckpt) at $(date) ==="
  if [ "$RESUB" -lt "$MAX_RESUBMIT" ]; then
    cd "$ROOT/logs"
    sbatch --export=ALL,RESUB=$((RESUB+1)) --array="$SLURM_ARRAY_TASK_ID" "$ROOT/jobs/al_diffaptsim_woody.slurm" || true
  fi
  kill "$PYPID" 2>/dev/null || true
  exit 0
}
trap _requeue USR1

set +e
# sample_dir "_sd" does not exist -> find_inputs() takes the file-path branch (no auto .txt search);
# --node/--cfg supply the mesh + material config explicitly.
"$PY" examples/full_tip_run.py "$OUT/_sd" \
  --node "$OUT/sampleMesh.bin" --mesh input \
  --cfg "$DATA/Al.cfg" --mode tapsim --deform --precond amg \
  --name "$TIP" --chunk 5000 --max-events 2000000 &
PYPID=$!
wait "$PYPID"
RC=$?
set -e

DONE_EV="$(tail -1 "$OUT/${TIP}_fulltip.csv" 2>/dev/null | cut -d, -f1 || echo 0)"
if [ "$RC" -eq 0 ]; then
  echo "=== $TIP COMPLETE (surface exhausted) at $DONE_EV events ==="
elif [ "${DONE_EV:-0}" -gt 0 ] && [ "$RESUB" -lt "$MAX_RESUBMIT" ]; then
  echo "=== $TIP exited RC=$RC at $DONE_EV ev -> resubmit chain $((RESUB+1)) ==="
  cd "$ROOT/logs"
  sbatch --export=ALL,RESUB=$((RESUB+1)) --array="$SLURM_ARRAY_TASK_ID" "$ROOT/jobs/al_diffaptsim_woody.slurm"
else
  echo "=== $TIP FAILED at $DONE_EV ev (RC=$RC) -- NOT resubmitting (crash, not timeout) ==="
fi
