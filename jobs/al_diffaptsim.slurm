#!/bin/bash -l
# ============================================================================
#  12 pure-Al tips -> DiffAPTsim "= modified TAPSim" (--mode tapsim --deform),
#  on CPU, full-tip-to-exhaustion with checkpoint + auto-resubmit.
#
#  Per array task (one Al tip):
#    1. meshgen <tip>.txt -> sampleMesh.bin           (TAPSim C++ mesh; once)
#    2. full_tip_run.py --mesh input --mode tapsim --deform --precond amg
#       (DiffAPTsim on the meshgen nodes; this is the validated "= modified
#        TAPSim" path -- voltage 1370 V vs TAPSim 1434 V, ~0.99; FDM matches.)
#       Runs to --max-events (the tip's atom count) with a checkpoint every
#       5000 events -> auto-resumes if relaunched.
#    3. If the walltime cap is hit before exhaustion, the script resubmits
#       itself (bounded chain) and DiffAPTsim resumes from the checkpoint.
#
#  Submit:   sbatch jobs/al_diffaptsim.slurm
#  (or via the driver:  scripts/hpc_run.sh diffsim   after wiring config.env)
#
#  >>> VERIFY/EDIT the cluster-specific lines marked  ## CHECK  <<<
# ============================================================================
#SBATCH --job-name=al_diffapt
#SBATCH --array=0-11                 # 12 Al tips
#SBATCH --cpus-per-task=16           ## CHECK Fritz has 72 cores/node; 16 is a sensible per-tip share
#SBATCH --time=24:00:00              ## CHECK set to the cluster max (e.g. 60:00:00 if your partition allows it)
#SBATCH --output=../logs/%x_tip%a_%j.out
#SBATCH --error=../logs/%x_tip%a_%j.err
#SBATCH --export=NONE
##SBATCH --partition=singlenode      ## CHECK Fritz partition name (singlenode / multinode); uncomment + set
unset SLURM_EXPORT_ENV
set -euo pipefail

# ---- which tip (array index -> tip basename) -------------------------------
TIPS=(
  Al_pure_20x20x70_normal  Al_pure_20x20x70_rot08.6_1  Al_pure_20x20x70_rot18.1_2  Al_pure_20x20x70_rot20.7_3
  Al_pure_25x25x50_normal  Al_pure_25x25x50_rot12.2_2  Al_pure_25x25x50_rot17.8_1  Al_pure_25x25x50_rot29.1_3
  Al_pure_30x30x50_normal  Al_pure_30x30x50_rot23.2_1  Al_pure_30x30x50_rot25.2_3  Al_pure_30x30x50_rot28.2_2
)
TIP="${TIPS[$SLURM_ARRAY_TASK_ID]}"
MAX_RESUBMIT=4                       # bounded resume chain (full tip ~17-55h on CPU)
RESUB="${RESUB:-0}"

# ---- environment -----------------------------------------------------------
module add python 2>/dev/null || true   ## CHECK cluster module to expose conda; or `module load python`
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate al_diffapt                ## built once by scripts/build_al_env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# ---- paths -----------------------------------------------------------------
PROJ="${WORK}/hpc_job"
CODE="$PROJ/code/diffaptsim"             # DiffAPTsim repo synced here (DIFFSIM_REPO in config.env)
DATA="$PROJ/data/al"                     # the 12 *.txt tips + Al.cfg + meshgen.ini
OUT="$PROJ/results/al/$TIP"
mkdir -p "$OUT" "$PROJ/logs"
NATOMS="$(head -1 "$DATA/$TIP.txt" | awk '{print $2}')"

echo "=== tip $SLURM_ARRAY_TASK_ID : $TIP ($NATOMS atoms) | resubmit $RESUB | node $(hostname) ==="

# ---- 1. TAPSim C++ mesh (once per tip) -------------------------------------
if [ ! -f "$OUT/sampleMesh.bin" ]; then
  echo "[mesh] meshgen $TIP ..."
  ( cd "$OUT" && cp "$DATA/meshgen.ini" . \
    && "$CODE/tapsim/bin/meshgen" "$DATA/$TIP.txt" sampleMesh.bin --create-config-template=_auto.cfg )
fi

# ---- 2. DiffAPTsim = modified TAPSim (resume-capable) ----------------------
cd "$CODE"
set +e
python examples/full_tip_run.py "$OUT" \
  --node "$OUT/sampleMesh.bin" --mesh input \
  --cfg "$DATA/Al.cfg" --mode tapsim --deform --precond amg \
  --name "$TIP" --chunk 5000 --max-events "$NATOMS"
RC=$?
set -e

# ---- 3. resubmit if not finished (walltime hit) ----------------------------
DONE_EV="$(tail -1 "$OUT/${TIP}_fulltip.csv" 2>/dev/null | cut -d, -f1 || echo 0)"
if [ "${DONE_EV:-0}" -ge "$((NATOMS - 5000))" ] || [ "$RC" -eq 0 ]; then
  echo "=== $TIP COMPLETE at $DONE_EV / $NATOMS events ==="
elif [ "$RESUB" -lt "$MAX_RESUBMIT" ]; then
  echo "=== $TIP at $DONE_EV ev, walltime hit -> resubmitting (chain $((RESUB+1))) ==="
  RESUB=$((RESUB+1)) sbatch --export=ALL,RESUB=$((RESUB+1)) \
        --array="$SLURM_ARRAY_TASK_ID" "$0"
else
  echo "=== $TIP stopped at $DONE_EV ev after $MAX_RESUBMIT resubmits (raise MAX_RESUBMIT) ==="
fi
